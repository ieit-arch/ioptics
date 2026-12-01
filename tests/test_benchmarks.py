import os
import sys

# Ensure repository root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
import torch

from benchmarks.benchmark_baseline import benchmark_fn, run_benchmarks
from benchmarks.benchmark_training_methods import (
    run_experiment1_static_mismatch,
    run_experiment5_architecture_universality,
    run_level1_scalability_and_fidelity,
    run_level2_convergence_efficiency,
    run_level3_hardware_robustness,
)
from benchmarks.metrics import (
    AsyncHybridDifferentiator,
    AutogradDifferentiator,
    InSituAdjointDifferentiator,
    MultiSampleBernoulliDifferentiator,
    NoisyParameterShiftDifferentiator,
    OpticalPassTracker,
    PhysicsAwareHybridDifferentiator,
    compute_gradient_metrics,
)
from benchmarks.plot_benchmark_results import (
    plot_fig1_scalability_and_fidelity,
    plot_fig2_three_axis_convergence,
    plot_fig3_thermal_crosstalk_robustness,
    plot_fig4_adc_quantization_heatmap,
    plot_v3_fig5_clements_vs_fcarray_universality,
)
from benchmarks.tasks import (
    build_method_suite,
    build_optical_classifier,
    get_digits8_task,
    get_digits16_task,
    get_iris_task,
    get_xor_task,
    set_model_backward_type,
)
from ioptics.backward_functions import BackwardType
from ioptics.simulator import Simulator


def test_benchmark_fn_returns_valid_stats():
    def simple_add():
        a = torch.ones(10, 10)
        return a + a

    stats = benchmark_fn(simple_add, warmup=1, repeats=3)
    assert "median_ms" in stats
    assert "mean_ms" in stats
    assert "std_ms" in stats
    assert stats["median_ms"] > 0.0
    assert stats["max_ms"] >= stats["min_ms"]


def test_run_benchmarks_smoke():
    # Smoke test on small scale N=2,4
    results = run_benchmarks(scales=[2, 4], repeats=2, warmup=1, skip_param_shift_threshold=2)
    assert "metadata" in results
    assert "benchmarks" in results
    assert "N_2" in results["benchmarks"]
    assert "N_4" in results["benchmarks"]
    assert "transfer_matrix_build_ms" in results["benchmarks"]["N_4"]
    assert "forward_b1_ms" in results["benchmarks"]["N_4"]
    assert "backward_adjoint_ms" in results["benchmarks"]["N_4"]


def test_task_bundles_and_datasets():
    # 1. Iris
    iris = get_iris_task(seed=42)
    assert iris.input_dim == 4
    assert iris.num_classes == 3
    assert iris.X_train.shape == (120, 4)
    assert iris.X_test.shape == (30, 4)
    assert iris.X_train.min() >= 0.0
    assert iris.X_test.min() >= 0.0
    assert iris.y_train.min() >= 0 and iris.y_train.max() < 3

    # 2. XOR
    xor = get_xor_task(seed=42)
    assert xor.input_dim == 4
    assert xor.num_classes == 2
    assert xor.X_train.shape == (128, 4)
    assert xor.X_test.shape == (32, 4)
    assert xor.X_train.min() >= 0.0
    # Optical power P = |E|^2 sums to total power 10.0 mW
    assert torch.allclose(torch.sum(xor.X_train**2, dim=-1), torch.tensor(10.0), atol=1e-5)

    # 3. Digits-8
    d8 = get_digits8_task(seed=42)
    assert d8.input_dim == 8
    assert d8.num_classes == 4
    assert d8.X_train.shape == (576, 8)
    assert d8.X_test.shape == (144, 8)
    assert d8.X_train.min() >= 0.0

    # 4. Digits-16
    d16 = get_digits16_task(seed=42)
    assert d16.input_dim == 16
    assert d16.num_classes == 4
    assert d16.X_train.shape == (576, 16)
    assert d16.X_test.shape == (144, 16)
    assert d16.X_train.min() >= 0.0


def test_autograd_and_adjoint_differentiators_alignment():
    torch.manual_seed(42)
    model_def = build_optical_classifier(num_ports=4, num_classes=3, depth=2, backward_type=BackwardType.DEFAULT)
    model_adj = build_optical_classifier(num_ports=4, num_classes=3, depth=2, backward_type=BackwardType.ADJOINT_VARIANT)
    model_adj.load_state_dict(model_def.state_dict())

    x = torch.rand(4, 4) * 2.0
    y = torch.tensor([0, 1, 2, 0])
    loss_fn = torch.nn.CrossEntropyLoss()

    diff = AutogradDifferentiator()
    g_def = diff.differentiate(model_def, x, loss_fn, y_label=y)
    g_adj = diff.differentiate(model_adj, x, loss_fn, y_label=y)

    assert torch.isfinite(g_def).all()
    assert torch.isfinite(g_adj).all()
    assert torch.norm(g_def) > 1e-4

    metrics = compute_gradient_metrics(g_adj, g_def)
    assert metrics["cosine_similarity"] > 0.9999
    assert metrics["rel_l2_error"] < 1e-4


def test_noisy_param_shift_and_bernoulli_differentiators():
    torch.manual_seed(42)
    sim = Simulator()
    model = build_optical_classifier(num_ports=4, num_classes=3, depth=2)
    x = torch.rand(2, 4) * 2.0
    y = torch.tensor([1, 2])
    loss_fn = torch.nn.CrossEntropyLoss()

    # Save original weights to verify restoration
    orig_params = [p.clone() for p in model.parameters()]

    # 1. NoisyParameterShiftDifferentiator
    nps_diff = NoisyParameterShiftDifferentiator(simulator=sim)
    g_nps = nps_diff.differentiate(model, x, loss_fn, y_label=y)
    assert torch.isfinite(g_nps).all()
    assert g_nps.shape[0] == sum(p.numel() for p in model.parameters() if p.requires_grad)

    for p_orig, p_cur in zip(orig_params, model.parameters()):
        assert torch.allclose(p_orig, p_cur), "Parameters were not restored after NoisyParameterShift"

    # 2. MultiSampleBernoulliDifferentiator
    ms_diff = MultiSampleBernoulliDifferentiator(samples=3, step_size=0.05, eta=0.25, simulator=sim)
    g_ms = ms_diff.differentiate(model, x, loss_fn, y_label=y)
    assert torch.isfinite(g_ms).all()
    assert g_ms.shape[0] == sum(p.numel() for p in model.parameters() if p.requires_grad)

    for p_orig, p_cur in zip(orig_params, model.parameters()):
        assert torch.allclose(p_orig, p_cur), "Parameters were not restored after MultiSampleBernoulli"

    # 3. PhysicsAwareHybridDifferentiator
    pat_diff = PhysicsAwareHybridDifferentiator(simulator=sim)
    g_pat = pat_diff.differentiate(model, x, loss_fn, y_label=y)
    assert torch.isfinite(g_pat).all()
    assert g_pat.shape[0] == sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 4. AsyncHybridDifferentiator
    async_diff = AsyncHybridDifferentiator(simulator=sim)
    g_async = async_diff.differentiate(model, x, loss_fn, y_label=y)
    assert torch.isfinite(g_async).all()
    assert g_async.shape[0] == sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 5. InSituAdjointDifferentiator (Scheme A with coherent noise)
    in_situ_adj_diff = InSituAdjointDifferentiator(simulator=sim, coherent_noise=True)
    g_is_adj = in_situ_adj_diff.differentiate(model, x, loss_fn, y_label=y)
    assert torch.isfinite(g_is_adj).all()
    assert g_is_adj.shape[0] == sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_optical_pass_tracker():
    tracker = OpticalPassTracker()
    assert tracker.cumulative_diff_passes == 0
    assert tracker.cumulative_eval_passes == 0
    assert tracker.total_passes == 0

    # Record passes for various methods
    p_trans = tracker.record_diff_passes("in_silico_transfer")
    assert p_trans == 0
    p_is_adj = tracker.record_diff_passes("in_situ_adjoint")
    assert p_is_adj == 2
    p_def = tracker.record_diff_passes("default")
    assert p_def == 1
    p_adj = tracker.record_diff_passes("adjoint")
    assert p_adj == 2
    p_pat = tracker.record_diff_passes("hybrid_pat")
    assert p_pat == 1
    p_async = tracker.record_diff_passes("async_hybrid")
    assert p_async == 1
    p_ps = tracker.record_diff_passes("param_shift", num_params=10)
    assert p_ps == 21
    p_bern = tracker.record_diff_passes("bernoulli", samples=4)
    assert p_bern == 8

    # Record eval passes
    p_eval = tracker.record_eval_passes(count=5)
    assert p_eval == 5

    assert tracker.cumulative_diff_passes == 0 + 2 + 1 + 2 + 1 + 1 + 21 + 8
    assert tracker.cumulative_eval_passes == 5
    assert tracker.total_passes == 36 + 5

    # State dict round-trip
    state = tracker.state_dict()
    new_tracker = OpticalPassTracker()
    new_tracker.load_state_dict(state)
    assert new_tracker.cumulative_diff_passes == tracker.cumulative_diff_passes
    assert new_tracker.cumulative_eval_passes == tracker.cumulative_eval_passes


def test_v3_build_method_suite():
    suite = build_method_suite(num_ports=4, num_classes=3, depth=1)
    assert "in_silico_transfer" in suite
    assert "in_situ_adjoint" in suite
    assert "async_hybrid" in suite
    assert "physical_bernoulli" in suite
    assert isinstance(suite["in_situ_adjoint"].differentiator, InSituAdjointDifferentiator)
    assert isinstance(suite["async_hybrid"].differentiator, AsyncHybridDifferentiator)
    assert isinstance(suite["physical_bernoulli"].differentiator, MultiSampleBernoulliDifferentiator)


def test_compute_gradient_metrics():
    g1 = torch.tensor([1.0, 2.0, 3.0])
    g2 = torch.tensor([1.0, 2.0, 3.0])
    m_identical = compute_gradient_metrics(g1, g2)
    assert abs(m_identical["cosine_similarity"] - 1.0) < 1e-6
    assert abs(m_identical["rel_l2_error"]) < 1e-6

    g_ortho = torch.tensor([-2.0, 1.0, 0.0])
    m_ortho = compute_gradient_metrics(g_ortho, g1)
    assert abs(m_ortho["cosine_similarity"]) < 1e-6

    g_opposite = torch.tensor([-1.0, -2.0, -3.0])
    m_opp = compute_gradient_metrics(g_opposite, g1)
    assert abs(m_opp["cosine_similarity"] - (-1.0)) < 1e-6


def test_training_benchmark_quick_end_to_end(tmp_path):
    out_dir = str(tmp_path / "results")

    # 1. Run Level 1 (micro scalability & fidelity)
    d1 = run_level1_scalability_and_fidelity(quick=True, output_dir=out_dir, seed=42)
    assert "scalability_latency" in d1
    assert "gradient_fidelity" in d1
    f1_file = tmp_path / "results" / "level1_scalability_fidelity.json"
    assert f1_file.exists()

    # 2. Run Level 2 (convergence & optical passes) with multiple seeds
    d2 = run_level2_convergence_efficiency(
        quick=True, output_dir=out_dir, seed=42, seeds=[42, 43]
    )
    assert "iris" in d2
    assert "digits8" in d2
    assert "final_test_accuracy_mean" in d2["iris"]["default"]
    assert "final_test_accuracy_std" in d2["iris"]["default"]
    f2_file = tmp_path / "results" / "level2_classification_convergence.json"
    assert f2_file.exists()

    # 3. Run Level 3 (hardware robustness)
    d3 = run_level3_hardware_robustness(quick=True, output_dir=out_dir, seed=42)
    assert "thermal_crosstalk_robustness" in d3
    assert "adc_quantization_grid" in d3
    assert "cascaded_loss_tolerance" in d3
    assert "noisy_param_shift_vs_bernoulli" in d3
    assert "noisy_param_shift" in d3["noisy_param_shift_vs_bernoulli"]
    assert "physical_bernoulli" in d3["noisy_param_shift_vs_bernoulli"]
    f3_file = tmp_path / "results" / "level3_hardware_robustness.json"
    assert f3_file.exists()

    # 4. Test automated visualization pipeline
    plot_dir = tmp_path / "plots"
    plot_fig1_scalability_and_fidelity(d1, plot_dir / "fig1_scalability_and_fidelity.png")
    plot_fig2_three_axis_convergence(d2, plot_dir / "fig2_three_axis_convergence.png")
    plot_fig3_thermal_crosstalk_robustness(d3, plot_dir / "fig3_thermal_crosstalk_robustness.png")
    plot_fig4_adc_quantization_heatmap(d3, plot_dir / "fig4_adc_quantization_heatmap.png")

    for f_name in [
        "fig1_scalability_and_fidelity.png",
        "fig2_three_axis_convergence.png",
        "fig3_thermal_crosstalk_robustness.png",
        "fig4_adc_quantization_heatmap.png",
    ]:
        p = plot_dir / f_name
        assert p.exists(), f"Plot {f_name} was not generated"
        assert p.stat().st_size > 10000, f"Plot {f_name} size is suspiciously small"


def test_v3_experiment1_smoke(tmp_path):
    out_dir = str(tmp_path / "results_v3")
    res = run_experiment1_static_mismatch(quick=True, output_dir=out_dir, seed=42)
    assert "ideal_pretrained_accuracy" in res
    assert "fabrication_phase_noise_sweep" in res
    assert "thermal_crosstalk_sweep" in res
    out_file = tmp_path / "results_v3" / "exp1_static_mismatch.json"
    assert out_file.exists()


def test_set_model_backward_type_updates_both_mesh_and_array_cores() -> None:
    """Verify set_model_backward_type correctly updates both ClementsMesh and FCArray."""
    from ioptics.layers import ClementsMesh, FCArray
    from ioptics.models import OpticalNN

    mesh = ClementsMesh(L=4, backward_type=BackwardType.DEFAULT.value)
    fc = FCArray(N=4, M=3, backward_type=BackwardType.DEFAULT.value)
    model = OpticalNN(mesh, fc)

    assert mesh.backward_type == BackwardType.DEFAULT.value
    assert fc.backward_type == BackwardType.DEFAULT.value

    set_model_backward_type(model, BackwardType.ADJOINT_VARIANT)

    assert mesh.backward_type == BackwardType.ADJOINT_VARIANT.value
    assert fc.backward_type == BackwardType.ADJOINT_VARIANT.value


def test_build_optical_classifier_fc_array_and_adaptive_g() -> None:
    """Verify build_optical_classifier supports topology='fc_array' and scales eo_g adaptively."""
    from ioptics.layers import FCArray
    from ioptics.nonlinear import ElectroOpticActivation

    # 1. Depth=1 FCArray
    m1 = build_optical_classifier(num_ports=4, num_classes=3, depth=1, topology="fc_array")
    assert isinstance(m1[0], FCArray)
    assert m1[0].in_dim == 4
    assert m1[0].out_dim == 3
    x = torch.randn(5, 4)
    out1 = m1(x)
    assert out1.shape == (5, 3)

    # 2. Depth=2 FCArray with adaptive eo_g scaling (1.5 / 4 = 0.375)
    m2 = build_optical_classifier(num_ports=4, num_classes=3, depth=2, topology="fc_array")
    assert isinstance(m2[0], FCArray)
    assert isinstance(m2[1], ElectroOpticActivation)
    assert isinstance(m2[2], FCArray)
    assert m2[0].in_dim == 4 and m2[0].out_dim == 4
    assert m2[2].in_dim == 4 and m2[2].out_dim == 3
    assert m2[1].g == pytest.approx(1.5 / 4.0)
    out2 = m2(x)
    assert out2.shape == (5, 3)

    # 3. Explicit eo_g override is respected
    m2_custom = build_optical_classifier(
        num_ports=4, num_classes=3, depth=2, topology="fc_array", eo_g=0.8
    )
    assert m2_custom[1].g == pytest.approx(0.8)

    # 4. Invalid topology raises ValueError
    with pytest.raises(ValueError, match="Unsupported topology"):
        _ = build_optical_classifier(num_ports=4, num_classes=3, topology="invalid_topo")


def test_v3_build_method_suite_fc_array() -> None:
    """Verify build_method_suite constructs valid suites with topology='fc_array'."""
    from ioptics.layers import FCArray

    suite = build_method_suite(num_ports=4, num_classes=3, depth=2, topology="fc_array")
    assert "in_silico_transfer" in suite
    assert "in_situ_adjoint" in suite
    assert "async_hybrid" in suite
    assert "physical_bernoulli" in suite

    for key, entry in suite.items():
        assert isinstance(entry.model[0], FCArray)
        assert isinstance(entry.model[2], FCArray)
        assert entry.model[0].in_dim == 4 and entry.model[0].out_dim == 4
        assert entry.model[2].in_dim == 4 and entry.model[2].out_dim == 3


def test_v3_experiment5_smoke(tmp_path):
    """Smoke test for Experiment 5 execution and Figure 5 plot generation."""
    out_dir = str(tmp_path / "results_v3")
    res = run_experiment5_architecture_universality(quick=True, output_dir=out_dir, seed=42)

    assert "gradient_universality" in res
    assert "convergence_comparison" in res
    assert "topology_noise_tradeoff" in res

    out_file = tmp_path / "results_v3" / "exp5_architecture_universality.json"
    assert out_file.exists()

    # Test Figure 5 plotting
    plot_file = tmp_path / "plots" / "fig5_clements_vs_fcarray_universality.png"
    plot_v3_fig5_clements_vs_fcarray_universality(res, plot_file)
    assert plot_file.exists()
    assert plot_file.stat().st_size > 10000




