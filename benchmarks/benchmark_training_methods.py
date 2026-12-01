"""
Comprehensive Training Methods and Physical Differentiation Benchmark Suite.

Evaluates optical neural network training and differentiation methods across:
  - Level 1: Operator-level scalability (ms) and gradient fidelity vs. Autograd
  - Level 2: End-to-end classification convergence on real datasets across 3 axes:
             (Accuracy vs. Epochs, Wall-clock Time, and Optical Forward Passes)
  - Level 3: Hardware non-ideality robustness:
             - 3A: Spatial thermal crosstalk across 3 training paradigms
             - 3B: ADC quantization dead-zones and optoelectronic noise
             - 3C: Multi-layer cascaded optical insertion loss tolerance
"""

from typing import Any, Dict, List, Optional, Tuple
import argparse
import copy
from dataclasses import replace
import json
import math
import os
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path when invoked directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
import torch.nn as nn

from ioptics.backward_functions import BackwardType
from ioptics.differentiators import (
    BernoulliDifferentiator,
    Differentiator,
    ParameterShiftDifferentiator,
    PhysicalBernoulliDifferentiator,
)
from ioptics.layers import ClementsMesh
from ioptics.models import OpticalNN
from ioptics.simulator import HardwareProfile, Simulator, SimulatorConfig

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
from benchmarks.tasks import (
    MethodEntry,
    OpticalCrossEntropyLoss,
    TaskBundle,
    build_method_suite,
    build_optical_classifier,
    get_digits8_task,
    get_digits16_task,
    get_iris_task,
    get_xor_task,
)


# ---------------------------------------------------------------------------
# Training and Evaluation Helpers
# ---------------------------------------------------------------------------

def evaluate_accuracy_and_loss(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn: nn.Module,
    batch_size: int = 64,
) -> Tuple[float, float]:
    """
    Evaluates loss and classification accuracy without incurring training optical passes.
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = len(y)

    with torch.no_grad():
        for i in range(0, total, batch_size):
            bx = x[i : i + batch_size]
            by = y[i : i + batch_size]
            out = model(bx)
            loss = loss_fn(out, by)
            total_loss += loss.item() * len(by)
            preds = out.argmax(dim=-1)
            correct += (preds == by).sum().item()

    avg_loss = total_loss / max(1, total)
    acc = (correct / max(1, total)) * 100.0
    return avg_loss, acc


def _evaluate_transfer_mc(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    sim: Simulator,
    n_samples: int = 10,
    seed: int = 42,
) -> float:
    """
    Evaluates in-silico pre-trained model under stochastic physical simulator
    by averaging accuracy over n_samples independent evaluations to eliminate evaluation noise.
    """
    model.eval()
    accs = []
    with torch.no_grad():
        for i in range(max(1, n_samples)):
            out = sim.run(x, model, seed=seed + i * 100)
            acc = float(((out.argmax(dim=-1) == y).sum().item() / max(1, len(y))) * 100.0)
            accs.append(acc)
    return sum(accs) / float(len(accs))


def step_method_optimizer(
    entry: MethodEntry,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    num_params: int,
    samples: int = 1,
) -> float:
    """
    Performs one parameter update step with the given differentiation method.
    Assigns differentiated gradients to model parameter tensors and takes an optimizer step.
    Accurately registers optical forward passes in entry.pass_tracker.
    """
    entry.model.train()
    optimizer.zero_grad(set_to_none=True)

    # 1. Forward and loss evaluation to compute training loss
    with torch.no_grad():
        pred = entry.model(x_batch)
        loss_val = float(loss_fn(pred, y_batch).item())

    # 2. Differentiate using the method's differentiator
    grad_vec = entry.differentiator.differentiate(
        entry.model, x_batch, loss_fn, y_label=y_batch
    )

    # 3. Scatter 1D gradient vector into parameter .grad attributes
    offset = 0
    for p in entry.model.parameters():
        if p.requires_grad:
            numel = p.numel()
            p.grad = grad_vec[offset : offset + numel].reshape(p.shape).clone()
            offset += numel

    # 4. Optimizer step
    optimizer.step()

    # 5. Record physical passes for this differentiation step
    entry.pass_tracker.record_diff_passes(
        entry.name, num_params=num_params, samples=samples
    )

    return loss_val


def _train_epochs(
    entry: MethodEntry,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    batch_size: int = 16,
    num_params: int = 12,
    samples: int = 1,
) -> None:
    """Helper to train a model instance for a specified number of epochs."""
    for _ in range(epochs):
        for b_idx in range(0, len(x_train), batch_size):
            xb = x_train[b_idx : b_idx + batch_size]
            yb = y_train[b_idx : b_idx + batch_size]
            step_method_optimizer(
                entry, optimizer, loss_fn, xb, yb, num_params=num_params, samples=samples
            )


# ---------------------------------------------------------------------------
# Level 1: Scalability and Gradient Fidelity Benchmark
# ---------------------------------------------------------------------------

def run_level1_scalability_and_fidelity(
    quick: bool = False,
    output_dir: str = "benchmarks/results",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Level 1 Benchmark:
      1A: Step execution latency (ms) scaling across ports N and batch sizes B.
      1B: Gradient fidelity and cosine similarity vs. exact Autograd reference.
    """
    print("\n" + "=" * 70)
    print(" LEVEL 1: OPERATOR SCALABILITY & GRADIENT FIDELITY BENCHMARK")
    print("=" * 70)
    torch.manual_seed(seed)

    ports_list = [4, 8] if quick else [4, 8, 16, 32]
    batch_sizes = [1, 8] if quick else [1, 32]
    methods = ["default", "adjoint", "param_shift_op", "hybrid_pat", "async_hybrid", "bernoulli", "physical_bernoulli"]

    repeats = 2 if quick else 5
    warmup = 1 if quick else 2

    # --- 1A: Execution Time Scalability ---
    scalability_results: Dict[str, Any] = {}

    for n in ports_list:
        n_key = f"N_{n}"
        scalability_results[n_key] = {}
        for b in batch_sizes:
            b_key = f"B_{b}"
            scalability_results[n_key][b_key] = {}
            print(f"[*] Benchmarking Latency at N={n:2d}, Batch={b:2d} ...")

            suite = build_method_suite(
                num_ports=n,
                num_classes=min(n, 4),
                depth=2,
                seed=seed,
            )
            x_dummy = torch.rand(b, n) * 2.0
            y_dummy = torch.randint(0, min(n, 4), (b,))
            loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)

            for m_name in methods:
                if m_name not in suite:
                    continue

                entry = suite[m_name]

                # Warmup
                for _ in range(warmup):
                    _ = entry.differentiator.differentiate(
                        entry.model, x_dummy, loss_fn, y_label=y_dummy
                    )

                # Timing
                times_ms: List[float] = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    _ = entry.differentiator.differentiate(
                        entry.model, x_dummy, loss_fn, y_label=y_dummy
                    )
                    t1 = time.perf_counter()
                    times_ms.append((t1 - t0) * 1000.0)

                median_ms = float(np.median(times_ms))
                min_ms = float(np.min(times_ms))
                max_ms = float(np.max(times_ms))

                scalability_results[n_key][b_key][m_name] = {
                    "median_ms": round(median_ms, 3),
                    "min_ms": round(min_ms, 3),
                    "max_ms": round(max_ms, 3),
                }

    # --- 1B: Gradient Fidelity vs. Autograd ---
    print("\n[*] Evaluating Gradient Fidelity vs. Default Autograd (N=4, B=4) ...")
    fidelity_results: Dict[str, Any] = {}
    n_fid = 4
    b_fid = 4
    suite_fid = build_method_suite(
        num_ports=n_fid,
        num_classes=3,
        depth=2,
        seed=seed,
    )
    x_fid = torch.rand(b_fid, n_fid) * 2.0
    y_fid = torch.tensor([0, 1, 2, 0])
    loss_fn_fid = OpticalCrossEntropyLoss(logit_scale=3.0)

    # Ground truth reference: Default Autograd
    g_ref = suite_fid["default"].differentiator.differentiate(
        suite_fid["default"].model, x_fid, loss_fn_fid, y_label=y_fid
    )

    # 1. Deterministic and hybrid methods
    for m_name in ["adjoint", "param_shift_op", "async_hybrid"]:
        if m_name not in suite_fid:
            continue
        g_est = suite_fid[m_name].differentiator.differentiate(
            suite_fid[m_name].model, x_fid, loss_fn_fid, y_label=y_fid
        )
        metrics = compute_gradient_metrics(g_est, g_ref)
        fidelity_results[m_name] = {
            "cosine_similarity": round(metrics["cosine_similarity"], 6),
            "rel_l2_error": round(metrics["rel_l2_error"], 6),
        }

    # 2. Bernoulli hyperparameter sweep
    delta_list = [0.01, 0.05, 0.1] if quick else [0.001, 0.01, 0.05, 0.1, 0.25]
    samples_list = [1, 4] if quick else [1, 4, 16, 64]
    bernoulli_grid: Dict[str, Any] = {}

    for delta in delta_list:
        d_key = f"step_{delta}"
        bernoulli_grid[d_key] = {}
        for k in samples_list:
            k_key = f"samples_{k}"
            cos_sims = []
            rel_errs = []
            diff = MultiSampleBernoulliDifferentiator(samples=k, step_size=delta, eta=0.25)
            # Average over 3 trials for stable metrics
            for s_idx in range(2 if quick else 3):
                torch.manual_seed(seed + s_idx)
                g_bern = diff.differentiate(
                    suite_fid["default"].model, x_fid, loss_fn_fid, y_label=y_fid
                )
                m = compute_gradient_metrics(g_bern, g_ref)
                cos_sims.append(m["cosine_similarity"])
                rel_errs.append(m["rel_l2_error"])

            bernoulli_grid[d_key][k_key] = {
                "cosine_similarity_mean": round(float(np.mean(cos_sims)), 4),
                "rel_l2_error_mean": round(float(np.mean(rel_errs)), 4),
            }

    fidelity_results["bernoulli_sweep"] = bernoulli_grid

    # Save Level 1 Output
    level1_data = {
        "scalability_latency": scalability_results,
        "gradient_fidelity": fidelity_results,
    }
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "level1_scalability_fidelity.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(level1_data, f, indent=2)
    print(f"[+] Level 1 benchmark results saved to: {out_file}")

    # Summary table
    print("\n" + "-" * 78)
    print(f"{'Method':<20} | {'N=4 (ms)':<12} | {'N=8 (ms)':<12} | {'CosSim vs Ref':<14} | {'Rel L2 Err':<12}")
    print("-" * 78)
    for m in methods:
        n4_val = scalability_results.get("N_4", {}).get("B_1", {}).get(m, {}).get("median_ms", "N/A")
        n8_val = scalability_results.get("N_8", {}).get("B_1", {}).get(m, {}).get("median_ms", "N/A")
        cos_val = fidelity_results.get(m, {}).get("cosine_similarity", "N/A")
        rel_val = fidelity_results.get(m, {}).get("rel_l2_error", "N/A")
        if isinstance(n4_val, float): n4_val = f"{n4_val:.2f}"
        if isinstance(n8_val, float): n8_val = f"{n8_val:.2f}"
        if isinstance(cos_val, float): cos_val = f"{cos_val:.4f}"
        if isinstance(rel_val, float): rel_val = f"{rel_val:.4f}"
        print(f"{m:<20} | {str(n4_val):<12} | {str(n8_val):<12} | {str(cos_val):<14} | {str(rel_val):<12}")
    print("-" * 78)

    return level1_data


# ---------------------------------------------------------------------------
# Level 2: Real Classification Tasks Convergence & Efficiency
# ---------------------------------------------------------------------------

def run_level2_convergence_efficiency(
    quick: bool = False,
    output_dir: str = "benchmarks/results",
    seed: int = 42,
    seeds: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Level 2 Benchmark:
      End-to-end classification task training and 3-axis convergence across multiple seeds:
        1. Accuracy vs. Epochs
        2. Accuracy vs. Wall-clock Time (s)
        3. Accuracy vs. Optical Forward Passes
    """
    print("\n" + "=" * 70)
    print(" LEVEL 2: CONVERGENCE & OPTICAL PASSES BENCHMARK")
    print("=" * 70)

    # Resolve random seeds list
    if seeds is None:
        run_seeds = [seed] if quick else [seed, seed + 1, seed + 2]
    else:
        run_seeds = seeds

    print(f"[*] Running with {len(run_seeds)} seed(s): {run_seeds}")

    # Task configurations (XOR removed from benchmark comparison suite)
    if quick:
        task_specs = [
            ("iris", get_iris_task, 4, 3, 12),       # 12 epochs for quick smoke test
            ("digits8", get_digits8_task, 8, 4, 4),   # 4 epochs for quick smoke test
        ]
        methods = ["default", "adjoint", "param_shift_op", "async_hybrid", "physical_bernoulli"]
    else:
        task_specs = [
            ("iris", get_iris_task, 4, 3, 120),       # 120 epochs for full convergence (93-97%)
            ("digits8", get_digits8_task, 8, 4, 80),   # 80 epochs for high accuracy (80-85%+)
            ("digits16", get_digits16_task, 16, 4, 50), # 50 epochs for high accuracy (92-96%+)
        ]
        methods = ["default", "adjoint", "param_shift_op", "async_hybrid", "physical_bernoulli"]

    level2_results: Dict[str, Any] = {}
    batch_size = 16

    for task_name, getter_fn, n_ports, num_classes, max_epochs in task_specs:
        print(f"\n--- Running Task: {task_name.upper()} (N={n_ports}, Classes={num_classes}, Epochs={max_epochs}) ---")
        loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)
        task_results: Dict[str, Any] = {}

        for m_name in methods:
            per_seed_runs: List[Dict[str, Any]] = []

            for s_idx, current_seed in enumerate(run_seeds):
                task_bundle: TaskBundle = getter_fn(seed=current_seed)
                num_samples = len(task_bundle.X_train)

                suite = build_method_suite(
                    num_ports=n_ports,
                    num_classes=num_classes,
                    depth=2,
                    seed=current_seed,
                )

                if m_name not in suite:
                    continue

                entry = suite[m_name]
                num_trainable_params = sum(
                    p.numel() for p in entry.model.parameters() if p.requires_grad
                )

                # Re-seed for identical training data permutation
                torch.manual_seed(current_seed)
                optimizer = torch.optim.Adam(entry.model.parameters(), lr=0.03)
                entry.pass_tracker.reset()

                history: List[Dict[str, Any]] = []
                wall_time_total = 0.0

                # Initial evaluation at epoch 0
                init_loss, init_acc = evaluate_accuracy_and_loss(
                    entry.model, task_bundle.X_test, task_bundle.y_test, loss_fn
                )
                history.append({
                    "epoch": 0,
                    "wall_time_sec": 0.0,
                    "cumulative_optical_passes": 0,
                    "train_loss": round(init_loss, 4),
                    "test_accuracy": round(init_acc, 2),
                })

                for epoch in range(1, max_epochs + 1):
                    t_start = time.perf_counter()
                    indices = torch.randperm(num_samples)
                    x_shuffled = task_bundle.X_train[indices]
                    y_shuffled = task_bundle.y_train[indices]

                    samples_to_record = getattr(entry.differentiator, "samples", 1)
                    epoch_losses = []
                    for b_idx in range(0, num_samples, batch_size):
                        xb = x_shuffled[b_idx : b_idx + batch_size]
                        yb = y_shuffled[b_idx : b_idx + batch_size]

                        step_loss = step_method_optimizer(
                            entry,
                            optimizer,
                            loss_fn,
                            xb,
                            yb,
                            num_params=num_trainable_params,
                            samples=samples_to_record,
                        )
                        epoch_losses.append(step_loss)

                    t_end = time.perf_counter()
                    wall_time_total += (t_end - t_start)

                    val_loss, test_acc = evaluate_accuracy_and_loss(
                        entry.model, task_bundle.X_test, task_bundle.y_test, loss_fn
                    )

                    history.append({
                        "epoch": epoch,
                        "wall_time_sec": round(wall_time_total, 4),
                        "cumulative_optical_passes": entry.pass_tracker.cumulative_diff_passes,
                        "train_loss": round(float(np.mean(epoch_losses)), 4),
                        "test_accuracy": round(test_acc, 2),
                    })

                per_seed_runs.append({
                    "seed": current_seed,
                    "final_test_accuracy": history[-1]["test_accuracy"],
                    "total_wall_time_sec": round(wall_time_total, 3),
                    "total_optical_passes": entry.pass_tracker.cumulative_diff_passes,
                    "history": history,
                })

            if not per_seed_runs:
                continue

            # Aggregate statistics across seeds
            final_accs = [r["final_test_accuracy"] for r in per_seed_runs]
            wall_times = [r["total_wall_time_sec"] for r in per_seed_runs]
            passes_list = [r["total_optical_passes"] for r in per_seed_runs]

            acc_mean = float(np.mean(final_accs))
            acc_std = float(np.std(final_accs)) if len(final_accs) > 1 else 0.0

            time_mean = float(np.mean(wall_times))
            passes_mean = int(round(float(np.mean(passes_list))))

            # Aggregate per-epoch history curve (mean and std across seeds)
            agg_history: List[Dict[str, Any]] = []
            num_history_points = len(per_seed_runs[0]["history"])
            for h_idx in range(num_history_points):
                epoch_num = per_seed_runs[0]["history"][h_idx]["epoch"]
                ep_accs = [r["history"][h_idx]["test_accuracy"] for r in per_seed_runs]
                ep_times = [r["history"][h_idx]["wall_time_sec"] for r in per_seed_runs]
                ep_passes = [r["history"][h_idx]["cumulative_optical_passes"] for r in per_seed_runs]
                ep_losses = [r["history"][h_idx]["train_loss"] for r in per_seed_runs]

                agg_history.append({
                    "epoch": epoch_num,
                    "test_accuracy_mean": round(float(np.mean(ep_accs)), 2),
                    "test_accuracy_std": round(float(np.std(ep_accs)), 2) if len(ep_accs) > 1 else 0.0,
                    "test_accuracy": round(float(np.mean(ep_accs)), 2),  # For backward-compatibility with plot
                    "wall_time_sec": round(float(np.mean(ep_times)), 4),
                    "cumulative_optical_passes": int(round(float(np.mean(ep_passes)))),
                    "train_loss": round(float(np.mean(ep_losses)), 4),
                })

            # Check threshold milestones on agg_history
            def _find_milestone(threshold: float) -> Optional[Dict[str, Any]]:
                for h in agg_history:
                    if h["test_accuracy_mean"] >= threshold:
                        return {
                            "epoch": h["epoch"],
                            "time_s": h["wall_time_sec"],
                            "passes": h["cumulative_optical_passes"],
                        }
                return None

            task_results[m_name] = {
                "final_test_accuracy_mean": round(acc_mean, 2),
                "final_test_accuracy_std": round(acc_std, 2),
                "final_test_accuracy": round(acc_mean, 2),  # Backward-compatible alias
                "total_wall_time_sec": round(time_mean, 3),
                "total_optical_passes": passes_mean,
                "reaches_80": _find_milestone(80.0),
                "reaches_85": _find_milestone(85.0),
                "reaches_90": _find_milestone(90.0),
                "history": agg_history,
                "seed_runs": per_seed_runs,
            }

            acc_disp = f"{acc_mean:5.1f} ± {acc_std:3.1f}%" if len(run_seeds) > 1 else f"{acc_mean:5.1f}%"
            print(f"  [+] Method {m_name:18s} -> Final Acc: {acc_disp} | Time: {time_mean:5.2f}s | Passes: {passes_mean}")

        level2_results[task_name] = task_results

    # Save Level 2 Output
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "level2_classification_convergence.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(level2_results, f, indent=2)
    print(f"\n[+] Level 2 benchmark results saved to: {out_file}")

    # Summary table
    print("\n" + "-" * 78)
    print(f"{'Task':<10} | {'Method':<20} | {'Final Acc (Mean±Std)':<20} | {'Time (s)':<10} | {'Optical Passes':<14}")
    print("-" * 78)
    for t_name, t_data in level2_results.items():
        for m_name, res in t_data.items():
            if res.get("skipped"):
                print(f"{t_name:<10} | {m_name:<20} | {'SKIPPED':<20} | {'N/A':<10} | {'N/A':<14}")
            else:
                acc_mean = res.get("final_test_accuracy_mean", res.get("final_test_accuracy", 0.0))
                acc_std = res.get("final_test_accuracy_std", 0.0)
                acc_str = f"{acc_mean:.1f} ± {acc_std:.1f}%" if acc_std > 0 else f"{acc_mean:.1f}%"
                time_str = f"{res['total_wall_time_sec']:.2f}s"
                passes_str = str(res['total_optical_passes'])
                print(f"{t_name:<10} | {m_name:<20} | {acc_str:<20} | {time_str:<10} | {passes_str:<14}")
        print("-" * 78)

    return level2_results


# ---------------------------------------------------------------------------
# Level 3: Hardware Non-Ideality Robustness Benchmark
# ---------------------------------------------------------------------------

def run_level3_hardware_robustness(
    quick: bool = False,
    output_dir: str = "benchmarks/results",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Level 3 Benchmark:
      3A: Spatial thermal crosstalk across 3 training paradigms:
          - Paradigm A: Offline Ideal Training -> Deploy on Crosstalk Hardware
          - Paradigm B: Crosstalk-Aware In-Silico Training
          - Paradigm C: Model-Free In-Situ Tuning (PhysicalBernoulli)
      3B: ADC quantization bit depth vs. perturbation step size.
      3C: Multi-layer cascaded optical insertion loss tolerance.
    """
    print("\n" + "=" * 70)
    print(" LEVEL 3: HARDWARE NON-IDEALITY ROBUSTNESS BENCHMARK")
    print("=" * 70)
    torch.manual_seed(seed)

    task_bundle = get_iris_task(seed=seed)
    n_ports = 4
    num_classes = 3
    loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)

    # --- 3A: Spatial Thermal Crosstalk 3-Paradigm Sweep ---
    crosstalk_alphas = [0.0, 0.05, 0.10] if quick else [0.0, 0.02, 0.05, 0.10, 0.15]
    print(f"\n[*] 3A: Thermal Crosstalk Sweep on Alphas: {crosstalk_alphas} ...")

    # Step 1: Pre-train an ideal baseline model (Paradigm A base)
    epochs_base = 6 if quick else 35
    base_model = build_optical_classifier(
        num_ports=n_ports, num_classes=num_classes, depth=2, crosstalk_factor=0.0
    )
    opt_base = torch.optim.Adam(base_model.parameters(), lr=0.03)
    entry_base = MethodEntry(
        name="default",
        model=base_model,
        differentiator=AutogradDifferentiator(),
        pass_tracker=OpticalPassTracker(),
    )
    for _ in range(epochs_base):
        for b_idx in range(0, len(task_bundle.X_train), 16):
            xb = task_bundle.X_train[b_idx : b_idx + 16]
            yb = task_bundle.y_train[b_idx : b_idx + 16]
            _ = step_method_optimizer(
                entry_base, opt_base, loss_fn, xb, yb, num_params=12
            )

    trained_ideal_weights = copy.deepcopy(base_model.state_dict())
    _, acc_ideal_clean = evaluate_accuracy_and_loss(
        base_model, task_bundle.X_test, task_bundle.y_test, loss_fn
    )

    crosstalk_results: Dict[str, Any] = {
        "ideal_clean_accuracy": round(acc_ideal_clean, 2),
        "sweep": {},
    }

    for alpha in crosstalk_alphas:
        a_key = f"alpha_{alpha}"
        # Paradigm A: Offline blind deploy
        model_pA = build_optical_classifier(
            num_ports=n_ports, num_classes=num_classes, depth=2, crosstalk_factor=alpha
        )
        model_pA.load_state_dict(copy.deepcopy(trained_ideal_weights))
        _, acc_pA = evaluate_accuracy_and_loss(
            model_pA, task_bundle.X_test, task_bundle.y_test, loss_fn
        )

        # Paradigm B: Crosstalk-aware training
        torch.manual_seed(seed)
        model_pB = build_optical_classifier(
            num_ports=n_ports, num_classes=num_classes, depth=2, crosstalk_factor=alpha
        )
        opt_pB = torch.optim.Adam(model_pB.parameters(), lr=0.03)
        entry_pB = MethodEntry(
            name="default",
            model=model_pB,
            differentiator=AutogradDifferentiator(),
            pass_tracker=OpticalPassTracker(),
        )
        for _ in range(epochs_base):
            for b_idx in range(0, len(task_bundle.X_train), 16):
                xb = task_bundle.X_train[b_idx : b_idx + 16]
                yb = task_bundle.y_train[b_idx : b_idx + 16]
                _ = step_method_optimizer(
                    entry_pB, opt_pB, loss_fn, xb, yb, num_params=12
                )
        _, acc_pB = evaluate_accuracy_and_loss(
            model_pB, task_bundle.X_test, task_bundle.y_test, loss_fn
        )

        # Paradigm C: Model-free in-situ tuning on crosstalk hardware
        torch.manual_seed(seed)
        model_pC = build_optical_classifier(
            num_ports=n_ports, num_classes=num_classes, depth=2, crosstalk_factor=alpha
        )
        model_pC.load_state_dict(copy.deepcopy(trained_ideal_weights))
        opt_pC = torch.optim.Adam(model_pC.parameters(), lr=0.03)
        sim_c = Simulator(profile=HardwareProfile.IDEAL.value, thermal_crosstalk_coeff=alpha, auto_gain=True, normalize=True)
        entry_pC = MethodEntry(
            name="physical_bernoulli",
            model=model_pC,
            differentiator=PhysicalBernoulliDifferentiator(simulator=sim_c, step_size=0.05, eta=0.25),
            pass_tracker=OpticalPassTracker(),
        )
        epochs_tune = 4 if quick else 20
        for _ in range(epochs_tune):
            for b_idx in range(0, len(task_bundle.X_train), 16):
                xb = task_bundle.X_train[b_idx : b_idx + 16]
                yb = task_bundle.y_train[b_idx : b_idx + 16]
                _ = step_method_optimizer(
                    entry_pC, opt_pC, loss_fn, xb, yb, num_params=12
                )
        _, acc_pC = evaluate_accuracy_and_loss(
            model_pC, task_bundle.X_test, task_bundle.y_test, loss_fn
        )

        crosstalk_results["sweep"][a_key] = {
            "alpha": alpha,
            "paradigm_A_accuracy": round(acc_pA, 2),
            "paradigm_B_accuracy": round(acc_pB, 2),
            "paradigm_C_accuracy": round(acc_pC, 2),
            "paradigm_A_retention": round(acc_pA / max(1e-3, acc_ideal_clean), 4),
            "paradigm_B_retention": round(acc_pB / max(1e-3, acc_ideal_clean), 4),
            "paradigm_C_retention": round(acc_pC / max(1e-3, acc_ideal_clean), 4),
        }
        print(f"  [alpha={alpha:4.2f}] P-A (Blind): {acc_pA:5.1f}% | P-B (Aware): {acc_pB:5.1f}% | P-C (In-situ): {acc_pC:5.1f}%")

    # --- 3B: ADC Quantization and Perturbation Step Size Grid ---
    print("\n[*] 3B: ADC Quantization & Step Size Grid Scan ...")
    adc_bits_list = [4, 8, 12] if quick else [4, 6, 8, 10, 12]
    step_sizes = [0.02, 0.10] if quick else [0.005, 0.02, 0.05, 0.15]
    adc_grid: Dict[str, Any] = {}

    for bits in adc_bits_list:
        b_key = f"bits_{bits}"
        adc_grid[b_key] = {}
        for step in step_sizes:
            s_key = f"step_{step}"
            config = replace(
                SimulatorConfig.from_profile(HardwareProfile.LAB),
                adc_bits=bits,
                auto_gain=True,
                normalize=True,
            )
            sim_adc = Simulator(config=config)

            torch.manual_seed(seed)
            model_adc = build_optical_classifier(
                num_ports=n_ports, num_classes=num_classes, depth=2
            )
            opt_adc = torch.optim.Adam(model_adc.parameters(), lr=0.04)
            entry_adc = MethodEntry(
                name="physical_bernoulli",
                model=model_adc,
                differentiator=PhysicalBernoulliDifferentiator(
                    simulator=sim_adc, step_size=step, eta=0.25
                ),
                pass_tracker=OpticalPassTracker(),
            )

            # Train for a few epochs
            epochs_adc = 4 if quick else 25
            for _ in range(epochs_adc):
                for b_idx in range(0, len(task_bundle.X_train), 16):
                    xb = task_bundle.X_train[b_idx : b_idx + 16]
                    yb = task_bundle.y_train[b_idx : b_idx + 16]
                    _ = step_method_optimizer(
                        entry_adc, opt_adc, loss_fn, xb, yb, num_params=12
                    )

            _, acc_adc = evaluate_accuracy_and_loss(
                model_adc, task_bundle.X_test, task_bundle.y_test, loss_fn
            )
            adc_grid[b_key][s_key] = {
                "bits": bits,
                "step_size": step,
                "test_accuracy": round(acc_adc, 2),
            }

    # --- 3C: Cascaded Insertion Loss Tolerance ---
    print("\n[*] 3C: Cascaded Insertion Loss Tolerance Sweep ...")
    loss_db_list = [0.0, 0.5, 1.0] if quick else [0.0, 0.2, 0.5, 1.0]
    cascaded_results: Dict[str, Any] = {}

    for l_db in loss_db_list:
        l_key = f"loss_{l_db}dB"
        torch.manual_seed(seed)
        model_loss = build_optical_classifier(
            num_ports=n_ports,
            num_classes=num_classes,
            depth=2,
            layer_loss_db=l_db,
            cascaded_loss=True,
        )
        opt_loss = torch.optim.Adam(model_loss.parameters(), lr=0.03)
        entry_loss = MethodEntry(
            name="default",
            model=model_loss,
            differentiator=AutogradDifferentiator(),
            pass_tracker=OpticalPassTracker(),
        )
        epochs_loss = 4 if quick else 15
        for _ in range(epochs_loss):
            for b_idx in range(0, len(task_bundle.X_train), 16):
                xb = task_bundle.X_train[b_idx : b_idx + 16]
                yb = task_bundle.y_train[b_idx : b_idx + 16]
                _ = step_method_optimizer(
                    entry_loss, opt_loss, loss_fn, xb, yb, num_params=12
                )

        _, acc_loss = evaluate_accuracy_and_loss(
            model_loss, task_bundle.X_test, task_bundle.y_test, loss_fn
        )
        cascaded_results[l_key] = {
            "layer_loss_db": l_db,
            "test_accuracy": round(acc_loss, 2),
        }
        print(f"  [Loss={l_db:4.1f} dB] Final Test Accuracy: {acc_loss:5.1f}%")

    # --- 3D: M3c (Noisy ParameterShift) vs M5 (PhysicalBernoulli) in Hardware Noise ---
    print("\n[*] 3D: Noisy ParameterShift vs. PhysicalBernoulli in Hardware Noise (Profile: LAB) ...")
    sim_noisy = Simulator(profile=HardwareProfile.LAB.value, auto_gain=True, normalize=True)
    epochs_noisy = 3 if quick else 10

    noisy_compare_results: Dict[str, Any] = {}
    suite_noisy = build_method_suite(
        num_ports=n_ports,
        num_classes=num_classes,
        depth=2,
        simulator=sim_noisy,
        seed=seed,
        include_noisy_ps=True,
    )

    for m_key in ["noisy_param_shift", "physical_bernoulli"]:
        if m_key not in suite_noisy:
            continue
        entry_noisy = suite_noisy[m_key]
        torch.manual_seed(seed)
        opt_noisy = torch.optim.Adam(entry_noisy.model.parameters(), lr=0.03)
        entry_noisy.pass_tracker.reset()

        t0 = time.perf_counter()
        for _ in range(epochs_noisy):
            for b_idx in range(0, len(task_bundle.X_train), 16):
                xb = task_bundle.X_train[b_idx : b_idx + 16]
                yb = task_bundle.y_train[b_idx : b_idx + 16]
                _ = step_method_optimizer(
                    entry_noisy, opt_noisy, loss_fn, xb, yb, num_params=12
                )
        t_elapsed = time.perf_counter() - t0

        _, acc_final = evaluate_accuracy_and_loss(
            entry_noisy.model, task_bundle.X_test, task_bundle.y_test, loss_fn
        )

        noisy_compare_results[m_key] = {
            "final_test_accuracy": round(acc_final, 2),
            "wall_time_sec": round(t_elapsed, 3),
            "total_optical_passes": entry_noisy.pass_tracker.cumulative_diff_passes,
        }
        print(f"  [{m_key:20s}] Acc: {acc_final:5.1f}% | Time: {t_elapsed:5.2f}s | Passes: {entry_noisy.pass_tracker.cumulative_diff_passes}")

    level3_data = {
        "thermal_crosstalk_robustness": crosstalk_results,
        "adc_quantization_grid": adc_grid,
        "cascaded_loss_tolerance": cascaded_results,
        "noisy_param_shift_vs_bernoulli": noisy_compare_results,
    }

    # Save Level 3 Output
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "level3_hardware_robustness.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(level3_data, f, indent=2)
    print(f"\n[+] Level 3 benchmark results saved to: {out_file}")

    # Summary table for Thermal Crosstalk
    print("\n" + "-" * 78)
    print(f"{'Alpha':<8} | {'P-A Blind Acc':<16} | {'P-B Aware Acc':<16} | {'P-C In-Situ Acc':<16} | {'P-A Retention':<12}")
    print("-" * 78)
    for a_key, s_data in crosstalk_results["sweep"].items():
        alpha_val = s_data["alpha"]
        pA_acc = f"{s_data['paradigm_A_accuracy']:.1f}%"
        pB_acc = f"{s_data['paradigm_B_accuracy']:.1f}%"
        pC_acc = f"{s_data['paradigm_C_accuracy']:.1f}%"
        pA_ret = f"{s_data['paradigm_A_retention'] * 100:.1f}%"
        print(f"{alpha_val:<8.2f} | {pA_acc:<16} | {pB_acc:<16} | {pC_acc:<16} | {pA_ret:<12}")
    print("-" * 78)

    # Summary table for NoisyPS vs PhysicalBernoulli
    print("\n" + "-" * 78)
    print(f"{'Method (Hardware Noise: LAB)':<32} | {'Final Accuracy':<18} | {'Wall Time':<12} | {'Optical Passes':<14}")
    print("-" * 78)
    for m_k, res_k in noisy_compare_results.items():
        label_disp = "NoisyParameterShift (M3c)" if "param" in m_k else "PhysicalBernoulli (M5)"
        print(f"{label_disp:<32} | {res_k['final_test_accuracy']:<17.1f}% | {res_k['wall_time_sec']:<10.2f}s | {res_k['total_optical_passes']:<14}")
    print("-" * 78)

    return level3_data


# ---------------------------------------------------------------------------
# V3: Four Core Hardware Noise Sensitivity Experiments
# ---------------------------------------------------------------------------

def run_experiment1_static_mismatch(
    quick: bool = False,
    output_dir: str = "benchmarks/results_v3",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Experiment 1: Static Model Mismatch Sensitivity.
      - Step 1: Pre-train on ideal digital twin for 35 epochs (~95% baseline).
      - Step 2: Deploy to physical chip and calibrate for 20 epochs across:
          (a) Fabrication phase error sigma_fab in [0.0, 0.45] rad
          (b) Thermal crosstalk alpha in [0.0, 0.22]
    """
    print("\n" + "=" * 70)
    print(" V3 EXPERIMENT 1: STATIC MISMATCH SENSITIVITY (FAB ERROR & CROSSTALK)")
    print("=" * 70)
    torch.manual_seed(seed)
    task_bundle = get_iris_task(seed=seed)
    n_ports = task_bundle.input_dim
    num_classes = task_bundle.num_classes
    loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)

    pretrain_epochs = 8 if quick else 35
    calib_epochs = 4 if quick else 20
    spsa_samples = 4 if quick else 8

    # 1. Offline pre-training on ideal digital model
    print(f"[*] Step 1: Pre-training Ideal Digital Twin for {pretrain_epochs} epochs ...")
    torch.manual_seed(seed)
    base_model = build_optical_classifier(
        num_ports=n_ports,
        num_classes=num_classes,
        depth=2,
        phase_noise_std=0.0,
        crosstalk_factor=0.0,
        backward_type=BackwardType.DEFAULT,
    )
    opt_pre = torch.optim.Adam(base_model.parameters(), lr=0.03)
    entry_pre = MethodEntry("default", base_model, AutogradDifferentiator(), OpticalPassTracker())
    _train_epochs(entry_pre, opt_pre, loss_fn, task_bundle.X_train, task_bundle.y_train, pretrain_epochs)
    _, acc_pre = evaluate_accuracy_and_loss(base_model, task_bundle.X_test, task_bundle.y_test, loss_fn)
    print(f"  [+] Ideal Digital Pre-trained Test Accuracy: {acc_pre:.2f}%")
    pretrained_weights = copy.deepcopy(base_model.state_dict())
    pretrained_trainable_only = {
        k: v.clone() for k, v in pretrained_weights.items() if "phase_noise" not in k
    }

    # 2. Fabrication phase error scan
    sigma_fab_list = [0.0, 0.15, 0.35] if quick else [0.0, 0.05, 0.10, 0.20, 0.30, 0.45]
    fab_results: Dict[str, Any] = {}
    print(f"\n[*] Step 2: Fabrication Phase Error Scan (sigma_fab from {sigma_fab_list[0]} to {sigma_fab_list[-1]} rad) ...")

    for s_fab in sigma_fab_list:
        s_key = f"sigma_{s_fab}"
        fab_results[s_key] = {"sigma_fab": s_fab, "methods": {}}
        seed_point = seed + int(s_fab * 1000)

        # P1: in_silico_transfer
        torch.manual_seed(seed_point)
        m1 = build_optical_classifier(
            n_ports, num_classes, depth=2, phase_noise_std=s_fab, noise_aware_training=True
        )
        m1.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        _, acc1 = evaluate_accuracy_and_loss(m1, task_bundle.X_test, task_bundle.y_test, loss_fn)
        fab_results[s_key]["methods"]["in_silico_transfer"] = {"test_accuracy": round(acc1, 2), "passes": 0}

        # P2: in_situ_adjoint
        torch.manual_seed(seed_point)
        m2 = build_optical_classifier(
            n_ports, num_classes, depth=2, phase_noise_std=s_fab, noise_aware_training=True, backward_type=BackwardType.ADJOINT_VARIANT
        )
        m2.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        sim2 = Simulator(auto_gain=True, normalize=True)
        diff2 = InSituAdjointDifferentiator(simulator=sim2, coherent_noise=True)
        e2 = MethodEntry("in_situ_adjoint", m2, diff2, OpticalPassTracker())
        opt2 = torch.optim.Adam(m2.parameters(), lr=0.02)
        _train_epochs(e2, opt2, loss_fn, task_bundle.X_train, task_bundle.y_train, calib_epochs)
        _, acc2 = evaluate_accuracy_and_loss(m2, task_bundle.X_test, task_bundle.y_test, loss_fn)
        fab_results[s_key]["methods"]["in_situ_adjoint"] = {"test_accuracy": round(acc2, 2), "passes": e2.pass_tracker.cumulative_diff_passes}

        # P3: async_hybrid
        torch.manual_seed(seed_point)
        m3 = build_optical_classifier(
            n_ports, num_classes, depth=2, phase_noise_std=s_fab, noise_aware_training=True, backward_type=BackwardType.ADJOINT_VARIANT
        )
        m3.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        m_dig3 = build_optical_classifier(
            n_ports, num_classes, depth=2, phase_noise_std=0.0, crosstalk_factor=0.0
        )
        m_dig3.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        sim3 = Simulator(auto_gain=True, normalize=True)
        diff3 = AsyncHybridDifferentiator(simulator=sim3, digital_model=m_dig3)
        e3 = MethodEntry("async_hybrid", m3, diff3, OpticalPassTracker())
        opt3 = torch.optim.Adam(m3.parameters(), lr=0.02)
        _train_epochs(e3, opt3, loss_fn, task_bundle.X_train, task_bundle.y_train, calib_epochs)
        _, acc3 = evaluate_accuracy_and_loss(m3, task_bundle.X_test, task_bundle.y_test, loss_fn)
        fab_results[s_key]["methods"]["async_hybrid"] = {"test_accuracy": round(acc3, 2), "passes": e3.pass_tracker.cumulative_diff_passes}

        # P4: physical_bernoulli
        torch.manual_seed(seed_point)
        m4 = build_optical_classifier(
            n_ports, num_classes, depth=2, phase_noise_std=s_fab, noise_aware_training=True
        )
        m4.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        sim4 = Simulator(auto_gain=True, normalize=True)
        diff4 = MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=0.05, simulator=sim4, crn=True)
        e4 = MethodEntry("physical_bernoulli", m4, diff4, OpticalPassTracker())
        opt4 = torch.optim.Adam(m4.parameters(), lr=0.03)
        _train_epochs(e4, opt4, loss_fn, task_bundle.X_train, task_bundle.y_train, calib_epochs, samples=spsa_samples)
        _, acc4 = evaluate_accuracy_and_loss(m4, task_bundle.X_test, task_bundle.y_test, loss_fn)
        fab_results[s_key]["methods"]["physical_bernoulli"] = {"test_accuracy": round(acc4, 2), "passes": e4.pass_tracker.cumulative_diff_passes}

        print(f"    [sigma={s_fab:4.2f}] P1(Transfer): {acc1:4.1f}% | P2(Adjoint): {acc2:4.1f}% | P3(Hybrid): {acc3:4.1f}% | P4(SPSA): {acc4:4.1f}%")

    # 3. Thermal crosstalk scan
    alpha_list = [0.0, 0.05, 0.15] if quick else [0.0, 0.02, 0.05, 0.10, 0.15, 0.22]
    crosstalk_results: Dict[str, Any] = {}
    print(f"\n[*] Step 3: Thermal Crosstalk Scan (alpha from {alpha_list[0]} to {alpha_list[-1]}) ...")

    for alpha in alpha_list:
        a_key = f"alpha_{alpha}"
        crosstalk_results[a_key] = {"alpha": alpha, "methods": {}}
        seed_point = seed + int(alpha * 1000)

        # P1: in_silico_transfer
        torch.manual_seed(seed_point)
        m1 = build_optical_classifier(n_ports, num_classes, depth=2, crosstalk_factor=alpha)
        m1.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        _, acc1 = evaluate_accuracy_and_loss(m1, task_bundle.X_test, task_bundle.y_test, loss_fn)
        crosstalk_results[a_key]["methods"]["in_silico_transfer"] = {"test_accuracy": round(acc1, 2), "passes": 0}

        # P2: in_situ_adjoint
        torch.manual_seed(seed_point)
        m2 = build_optical_classifier(n_ports, num_classes, depth=2, crosstalk_factor=alpha, backward_type=BackwardType.ADJOINT_VARIANT)
        m2.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        sim2 = Simulator(thermal_crosstalk_coeff=alpha, auto_gain=True, normalize=True)
        diff2 = InSituAdjointDifferentiator(simulator=sim2, coherent_noise=True)
        e2 = MethodEntry("in_situ_adjoint", m2, diff2, OpticalPassTracker())
        opt2 = torch.optim.Adam(m2.parameters(), lr=0.02)
        _train_epochs(e2, opt2, loss_fn, task_bundle.X_train, task_bundle.y_train, calib_epochs)
        _, acc2 = evaluate_accuracy_and_loss(m2, task_bundle.X_test, task_bundle.y_test, loss_fn)
        crosstalk_results[a_key]["methods"]["in_situ_adjoint"] = {"test_accuracy": round(acc2, 2), "passes": e2.pass_tracker.cumulative_diff_passes}

        # P3: async_hybrid
        torch.manual_seed(seed_point)
        m3 = build_optical_classifier(n_ports, num_classes, depth=2, crosstalk_factor=alpha, backward_type=BackwardType.ADJOINT_VARIANT)
        m3.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        m_dig3 = build_optical_classifier(n_ports, num_classes, depth=2, phase_noise_std=0.0, crosstalk_factor=0.0)
        m_dig3.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        sim3 = Simulator(thermal_crosstalk_coeff=alpha, auto_gain=True, normalize=True)
        diff3 = AsyncHybridDifferentiator(simulator=sim3, digital_model=m_dig3)
        e3 = MethodEntry("async_hybrid", m3, diff3, OpticalPassTracker())
        opt3 = torch.optim.Adam(m3.parameters(), lr=0.02)
        _train_epochs(e3, opt3, loss_fn, task_bundle.X_train, task_bundle.y_train, calib_epochs)
        _, acc3 = evaluate_accuracy_and_loss(m3, task_bundle.X_test, task_bundle.y_test, loss_fn)
        crosstalk_results[a_key]["methods"]["async_hybrid"] = {"test_accuracy": round(acc3, 2), "passes": e3.pass_tracker.cumulative_diff_passes}

        # P4: physical_bernoulli
        torch.manual_seed(seed_point)
        m4 = build_optical_classifier(n_ports, num_classes, depth=2, crosstalk_factor=alpha)
        m4.load_state_dict(copy.deepcopy(pretrained_trainable_only), strict=False)
        sim4 = Simulator(thermal_crosstalk_coeff=alpha, auto_gain=True, normalize=True)
        diff4 = MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=0.05, simulator=sim4, crn=True)
        e4 = MethodEntry("physical_bernoulli", m4, diff4, OpticalPassTracker())
        opt4 = torch.optim.Adam(m4.parameters(), lr=0.03)
        _train_epochs(e4, opt4, loss_fn, task_bundle.X_train, task_bundle.y_train, calib_epochs, samples=spsa_samples)
        _, acc4 = evaluate_accuracy_and_loss(m4, task_bundle.X_test, task_bundle.y_test, loss_fn)
        crosstalk_results[a_key]["methods"]["physical_bernoulli"] = {"test_accuracy": round(acc4, 2), "passes": e4.pass_tracker.cumulative_diff_passes}

        print(f"    [alpha={alpha:4.2f}] P1(Transfer): {acc1:4.1f}% | P2(Adjoint): {acc2:4.1f}% | P3(Hybrid): {acc3:4.1f}% | P4(SPSA): {acc4:4.1f}%")

    data = {
        "ideal_pretrained_accuracy": round(acc_pre, 2),
        "pretrain_epochs": pretrain_epochs,
        "calib_epochs": calib_epochs,
        "fabrication_phase_noise_sweep": fab_results,
        "thermal_crosstalk_sweep": crosstalk_results,
    }
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "exp1_static_mismatch.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\n[+] Experiment 1 results saved to: {out_file}")
    return data


def run_experiment2_dynamic_noise(
    quick: bool = False,
    output_dir: str = "benchmarks/results_v3",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Experiment 2: Dynamic Time-Varying Noise Sensitivity.
      - Cold-start training from scratch.
      - Subplot (a): Optical Power & SNR Sweep Pin in [0.05, 20.0] mW
      - Subplot (b): Laser RIN in [-160, -115] dB/Hz and Linewidth in [10 kHz, 20 MHz]
    """
    print("\n" + "=" * 70)
    print(" V3 EXPERIMENT 2: DYNAMIC NOISE SENSITIVITY (OPTICAL POWER & RIN/LINEWIDTH)")
    print("=" * 70)
    torch.manual_seed(seed)
    task_bundle = get_iris_task(seed=seed)
    n_ports = task_bundle.input_dim
    num_classes = task_bundle.num_classes
    loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)

    epochs_grad = 6 if quick else 25
    epochs_spsa = 6 if quick else 25
    spsa_samples = 2
    spsa_step = 0.025

    # Pre-train ideal baseline model once for in-silico transfer baseline
    print(f"[*] Step 0: Pre-training Ideal In-Silico Baseline Model for {epochs_grad} epochs ...")
    torch.manual_seed(seed)
    m_transfer_base = build_optical_classifier(n_ports, num_classes, depth=2)
    opt_transfer = torch.optim.Adam(m_transfer_base.parameters(), lr=0.03)
    e_transfer = MethodEntry("in_silico_transfer", m_transfer_base, AutogradDifferentiator(), OpticalPassTracker())
    _train_epochs(e_transfer, opt_transfer, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
    pretrained_transfer_weights = copy.deepcopy(m_transfer_base.state_dict())
    _, acc_transfer_ideal = evaluate_accuracy_and_loss(m_transfer_base, task_bundle.X_test, task_bundle.y_test, loss_fn)
    print(f"  [+] Ideal Transfer Pre-trained Test Accuracy: {acc_transfer_ideal:.2f}%")

    # Subplot (a): Optical Power & SNR
    p_in_list = [0.005, 0.1, 10.0] if quick else [0.001, 0.003, 0.01, 0.05, 0.5, 10.0]
    power_results: Dict[str, Any] = {}
    print(f"\n[*] Step 1: Laser Input Power Sweep (Pin from {p_in_list[0]} to {p_in_list[-1]} mW) ...")

    for p_in in p_in_list:
        p_key = f"power_{p_in}mW"
        power_results[p_key] = {"p_in_mw": p_in, "methods": {}}
        p_ref = 16.0
        eff_resp = 1.0e-3 * (p_in / p_ref)

        sim = Simulator(
            detector_noise=True,
            detector_responsivity=eff_resp,
            layer_loss_db=0.0,
            coupling_loss=0.0,
            tia_noise_std=0.005,
            auto_gain=True,
            normalize=True,
        )

        # P1: in_silico_transfer (reuse pretrained model, evaluate with 10 samples)
        torch.manual_seed(seed)
        m1 = build_optical_classifier(n_ports, num_classes, depth=2)
        m1.load_state_dict(copy.deepcopy(pretrained_transfer_weights))
        acc1 = _evaluate_transfer_mc(m1, task_bundle.X_test, task_bundle.y_test, sim, n_samples=10, seed=seed)
        power_results[p_key]["methods"]["in_silico_transfer"] = {"test_accuracy": round(acc1, 2), "passes": 0}

        # P2: in_situ_adjoint
        torch.manual_seed(seed)
        m2 = build_optical_classifier(n_ports, num_classes, depth=2, backward_type=BackwardType.ADJOINT_VARIANT)
        diff2 = InSituAdjointDifferentiator(simulator=sim, coherent_noise=True)
        e2 = MethodEntry("in_situ_adjoint", m2, diff2, OpticalPassTracker())
        opt2 = torch.optim.Adam(m2.parameters(), lr=0.03)
        _train_epochs(e2, opt2, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
        with torch.no_grad():
            m2.eval()
            out2 = sim.run(task_bundle.X_test, m2, seed=seed)
            acc2 = float(((out2.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
        power_results[p_key]["methods"]["in_situ_adjoint"] = {"test_accuracy": round(acc2, 2), "passes": e2.pass_tracker.cumulative_diff_passes}

        # P3: async_hybrid
        torch.manual_seed(seed)
        m3 = build_optical_classifier(n_ports, num_classes, depth=2, backward_type=BackwardType.ADJOINT_VARIANT)
        diff3 = AsyncHybridDifferentiator(simulator=sim)
        e3 = MethodEntry("async_hybrid", m3, diff3, OpticalPassTracker())
        opt3 = torch.optim.Adam(m3.parameters(), lr=0.03)
        _train_epochs(e3, opt3, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
        with torch.no_grad():
            m3.eval()
            out3 = sim.run(task_bundle.X_test, m3, seed=seed)
            acc3 = float(((out3.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
        power_results[p_key]["methods"]["async_hybrid"] = {"test_accuracy": round(acc3, 2), "passes": e3.pass_tracker.cumulative_diff_passes}

        # P4: physical_bernoulli (crn=False under time-varying dynamic noise)
        torch.manual_seed(seed)
        m4 = build_optical_classifier(n_ports, num_classes, depth=2)
        diff4 = MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=spsa_step, simulator=sim, crn=False)
        e4 = MethodEntry("physical_bernoulli", m4, diff4, OpticalPassTracker())
        opt4 = torch.optim.Adam(m4.parameters(), lr=0.03)
        _train_epochs(e4, opt4, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_spsa, samples=spsa_samples)
        with torch.no_grad():
            m4.eval()
            out4 = sim.run(task_bundle.X_test, m4, seed=seed)
            acc4 = float(((out4.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
        power_results[p_key]["methods"]["physical_bernoulli"] = {"test_accuracy": round(acc4, 2), "passes": e4.pass_tracker.cumulative_diff_passes}

        print(f"    [Pin={p_in:5.2f} mW] Transfer: {acc1:4.1f}% | Adjoint: {acc2:4.1f}% | Hybrid: {acc3:4.1f}% | SPSA: {acc4:4.1f}%")

    # Subplot (b): RIN and Linewidth sweep
    rin_lw_pairs = (
        [(-155.0, 1e4), (-125.0, 1e6), (-102.0, 2e7)]
        if quick
        else [(-160.0, 1e4), (-140.0, 1e5), (-125.0, 1e6), (-112.0, 5e6), (-102.0, 2e7)]
    )
    rin_results: Dict[str, Any] = {}
    print(f"\n[*] Step 2: Laser RIN and Linewidth Scan ...")

    for rin, lw in rin_lw_pairs:
        r_key = f"rin_{rin}_lw_{lw}"
        rin_results[r_key] = {"rin_db": rin, "linewidth_hz": lw, "methods": {}}
        sim = Simulator(
            laser_noise=True,
            laser_rin=rin,
            laser_linewidth=lw,
            detector_noise=True,
            tia_noise_std=0.015,
            auto_gain=True,
            normalize=True,
        )

        # P1: in_silico_transfer
        torch.manual_seed(seed)
        m1 = build_optical_classifier(n_ports, num_classes, depth=2)
        m1.load_state_dict(copy.deepcopy(pretrained_transfer_weights))
        acc1 = _evaluate_transfer_mc(m1, task_bundle.X_test, task_bundle.y_test, sim, n_samples=10, seed=seed)
        rin_results[r_key]["methods"]["in_silico_transfer"] = {"test_accuracy": round(acc1, 2), "passes": 0}

        # P2: in_situ_adjoint
        torch.manual_seed(seed)
        m2 = build_optical_classifier(n_ports, num_classes, depth=2, backward_type=BackwardType.ADJOINT_VARIANT)
        diff2 = InSituAdjointDifferentiator(simulator=sim, coherent_noise=True)
        e2 = MethodEntry("in_situ_adjoint", m2, diff2, OpticalPassTracker())
        opt2 = torch.optim.Adam(m2.parameters(), lr=0.03)
        _train_epochs(e2, opt2, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
        with torch.no_grad():
            m2.eval()
            out2 = sim.run(task_bundle.X_test, m2, seed=seed)
            acc2 = float(((out2.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
        rin_results[r_key]["methods"]["in_situ_adjoint"] = {"test_accuracy": round(acc2, 2), "passes": e2.pass_tracker.cumulative_diff_passes}

        # P3: async_hybrid
        torch.manual_seed(seed)
        m3 = build_optical_classifier(n_ports, num_classes, depth=2, backward_type=BackwardType.ADJOINT_VARIANT)
        diff3 = AsyncHybridDifferentiator(simulator=sim)
        e3 = MethodEntry("async_hybrid", m3, diff3, OpticalPassTracker())
        opt3 = torch.optim.Adam(m3.parameters(), lr=0.03)
        _train_epochs(e3, opt3, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
        with torch.no_grad():
            m3.eval()
            out3 = sim.run(task_bundle.X_test, m3, seed=seed)
            acc3 = float(((out3.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
        rin_results[r_key]["methods"]["async_hybrid"] = {"test_accuracy": round(acc3, 2), "passes": e3.pass_tracker.cumulative_diff_passes}

        # P4: physical_bernoulli (crn=False under time-varying dynamic noise)
        torch.manual_seed(seed)
        m4 = build_optical_classifier(n_ports, num_classes, depth=2)
        diff4 = MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=spsa_step, simulator=sim, crn=False)
        e4 = MethodEntry("physical_bernoulli", m4, diff4, OpticalPassTracker())
        opt4 = torch.optim.Adam(m4.parameters(), lr=0.03)
        _train_epochs(e4, opt4, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_spsa, samples=spsa_samples)
        with torch.no_grad():
            m4.eval()
            out4 = sim.run(task_bundle.X_test, m4, seed=seed)
            acc4 = float(((out4.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
        rin_results[r_key]["methods"]["physical_bernoulli"] = {"test_accuracy": round(acc4, 2), "passes": e4.pass_tracker.cumulative_diff_passes}

        print(f"    [RIN={rin:5.1f} dB/Hz, LW={lw/1e3:6.1f} kHz] Transfer: {acc1:4.1f}% | Adjoint: {acc2:4.1f}% | Hybrid: {acc3:4.1f}% | SPSA: {acc4:4.1f}%")

    data = {
        "optical_power_sweep": power_results,
        "rin_linewidth_sweep": rin_results,
    }
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "exp2_dynamic_noise.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\n[+] Experiment 2 results saved to: {out_file}")
    return data


def run_experiment3_quantization_and_cascaded_loss(
    quick: bool = False,
    output_dir: str = "benchmarks/results_v3",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Experiment 3: Low-Bit ADC Quantization Resolution with Fixed Gain (Auto-Gain OFF)
    vs. Dynamic TIA Range Matching (Auto-Gain ON).
      - Subplot (a): ADC resolution in [3, 12] bits with Auto-Gain OFF (Fixed TIA Gain)
      - Subplot (b): ADC resolution in [3, 12] bits with Auto-Gain ON (Dynamic Full-Scale Matching)
    """
    print("\n" + "=" * 70)
    print(" V3 EXPERIMENT 3: ADC QUANTIZATION (AUTO-GAIN OFF VS. AUTO-GAIN ON)")
    print("=" * 70)
    torch.manual_seed(seed)
    task_bundle = get_iris_task(seed=seed)
    n_ports = task_bundle.input_dim
    num_classes = task_bundle.num_classes
    loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)

    epochs_grad = 6 if quick else 25
    epochs_spsa = 8 if quick else 25
    spsa_samples = 2 if quick else 4
    spsa_step = 0.03

    # Pre-train ideal baseline model once for in-silico transfer baseline
    print(f"[*] Step 0: Pre-training Ideal In-Silico Baseline Model for {epochs_grad} epochs ...")
    torch.manual_seed(seed)
    m_transfer_base = build_optical_classifier(n_ports, num_classes, depth=2)
    opt_transfer = torch.optim.Adam(m_transfer_base.parameters(), lr=0.03)
    e_transfer = MethodEntry("in_silico_transfer", m_transfer_base, AutogradDifferentiator(), OpticalPassTracker())
    _train_epochs(e_transfer, opt_transfer, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
    pretrained_transfer_weights = copy.deepcopy(m_transfer_base.state_dict())

    adc_bits_list = [3, 5, 8, 12] if quick else [3, 4, 5, 6, 8, 10, 12]
    adc_off_results: Dict[str, Any] = {}
    adc_on_results: Dict[str, Any] = {}

    for auto_g, target_dict, mode_label in [
        (False, adc_off_results, "Auto-Gain OFF (Fixed TIA Gain)"),
        (True, adc_on_results, "Auto-Gain ON (Dynamic Full-Scale)"),
    ]:
        print(f"\n[*] Scanning ADC Bits {adc_bits_list} under {mode_label} ...")
        for bits in adc_bits_list:
            b_key = f"adc_{bits}bit"
            target_dict[b_key] = {"bits": bits, "auto_gain": auto_g, "methods": {}}
            sim = Simulator(
                adc_bits=bits,
                layer_loss_db=1.5,
                coupling_loss=1.0,
                cascaded_loss=False,
                auto_gain=auto_g,
                normalize=True,
            )

            # P1: in_silico_transfer
            torch.manual_seed(seed)
            m1 = build_optical_classifier(n_ports, num_classes, depth=2)
            m1.load_state_dict(copy.deepcopy(pretrained_transfer_weights))
            acc1 = _evaluate_transfer_mc(m1, task_bundle.X_test, task_bundle.y_test, sim, n_samples=10, seed=seed)
            target_dict[b_key]["methods"]["in_silico_transfer"] = {"test_accuracy": round(acc1, 2), "passes": 0}

            # P2: in_situ_adjoint
            torch.manual_seed(seed)
            m2 = build_optical_classifier(n_ports, num_classes, depth=2, backward_type=BackwardType.ADJOINT_VARIANT)
            diff2 = InSituAdjointDifferentiator(simulator=sim, coherent_noise=True)
            e2 = MethodEntry("in_situ_adjoint", m2, diff2, OpticalPassTracker())
            opt2 = torch.optim.Adam(m2.parameters(), lr=0.03)
            _train_epochs(e2, opt2, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
            with torch.no_grad():
                m2.eval()
                out2 = sim.run(task_bundle.X_test, m2, seed=seed)
                acc2 = float(((out2.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
            target_dict[b_key]["methods"]["in_situ_adjoint"] = {"test_accuracy": round(acc2, 2), "passes": e2.pass_tracker.cumulative_diff_passes}

            # P3: async_hybrid
            torch.manual_seed(seed)
            m3 = build_optical_classifier(n_ports, num_classes, depth=2, backward_type=BackwardType.ADJOINT_VARIANT)
            diff3 = AsyncHybridDifferentiator(simulator=sim)
            e3 = MethodEntry("async_hybrid", m3, diff3, OpticalPassTracker())
            opt3 = torch.optim.Adam(m3.parameters(), lr=0.03)
            _train_epochs(e3, opt3, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_grad)
            with torch.no_grad():
                m3.eval()
                out3 = sim.run(task_bundle.X_test, m3, seed=seed)
                acc3 = float(((out3.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
            target_dict[b_key]["methods"]["async_hybrid"] = {"test_accuracy": round(acc3, 2), "passes": e3.pass_tracker.cumulative_diff_passes}

            # P4: physical_bernoulli
            torch.manual_seed(seed)
            m4 = build_optical_classifier(n_ports, num_classes, depth=2)
            diff4 = MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=spsa_step, simulator=sim, crn=True)
            e4 = MethodEntry("physical_bernoulli", m4, diff4, OpticalPassTracker())
            opt4 = torch.optim.Adam(m4.parameters(), lr=0.03)
            _train_epochs(e4, opt4, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_spsa, samples=spsa_samples)
            with torch.no_grad():
                m4.eval()
                out4 = sim.run(task_bundle.X_test, m4, seed=seed)
                acc4 = float(((out4.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
            target_dict[b_key]["methods"]["physical_bernoulli"] = {"test_accuracy": round(acc4, 2), "passes": e4.pass_tracker.cumulative_diff_passes}

            print(f"    [ADC={bits:2d} bits] Transfer: {acc1:4.1f}% | Adjoint: {acc2:4.1f}% | Hybrid: {acc3:4.1f}% | SPSA: {acc4:4.1f}%")

    data = {
        "adc_quantization_auto_gain_off": adc_off_results,
        "adc_quantization_auto_gain_on": adc_on_results,
        "adc_quantization_sweep": adc_on_results,  # backward-compatible alias
    }
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "exp3_quantization_loss.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\n[+] Experiment 3 results saved to: {out_file}")
    return data


def run_experiment4_spsa_heatmap_and_pareto(
    quick: bool = False,
    output_dir: str = "benchmarks/results_v3",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Experiment 4: SPSA Quantization Dead-Zone & Perturbation Step-Size Sweet-Spot Heatmap.
      - 2D Heatmap over adc_bits x perturbation step_size
    """
    print("\n" + "=" * 70)
    print(" V3 EXPERIMENT 4: SPSA QUANTIZATION DEAD-ZONE & SWEET-SPOT HEATMAP")
    print("=" * 70)
    torch.manual_seed(seed)
    task_bundle = get_iris_task(seed=seed)
    n_ports = task_bundle.input_dim
    num_classes = task_bundle.num_classes
    loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)

    # SPSA (adc_bits x step_size) 2D Grid
    adc_bits_list = [4, 8, 12] if quick else [4, 6, 8, 10, 12]
    step_size_list = [0.005, 0.05, 0.20] if quick else [0.003, 0.01, 0.03, 0.06, 0.10, 0.14, 0.20]
    epochs_heatmap = 6 if quick else 25
    spsa_samples = 4 if quick else 8
    heatmap_grid: Dict[str, Any] = {}

    print(f"[*] Step 1: SPSA (ADC Bits x Step Size) 2D Heatmap Grid ...")
    for bits in adc_bits_list:
        b_key = f"bits_{bits}"
        heatmap_grid[b_key] = {}
        for step in step_size_list:
            s_key = f"step_{step}"
            cfg_heat = SimulatorConfig(
                adc_bits=bits,
                laser_noise=False,
                detector_noise=False,
                tia_noise_std=0.0,
                adc_transition_noise_lsb=0.0,
                auto_gain=False,
                normalize=True,
            )
            sim = Simulator(config=cfg_heat)
            torch.manual_seed(seed)
            model = build_optical_classifier(n_ports, num_classes, depth=2)
            diff = MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=step, simulator=sim, crn=True)
            entry = MethodEntry("physical_bernoulli", model, diff, OpticalPassTracker())
            opt = torch.optim.Adam(model.parameters(), lr=0.03)
            _train_epochs(entry, opt, loss_fn, task_bundle.X_train, task_bundle.y_train, epochs_heatmap, samples=spsa_samples)
            with torch.no_grad():
                model.eval()
                out = sim.run(task_bundle.X_test, model, seed=seed)
                acc = float(((out.argmax(dim=-1) == task_bundle.y_test).sum().item() / len(task_bundle.y_test)) * 100.0)
            heatmap_grid[b_key][s_key] = {
                "bits": bits,
                "step_size": step,
                "test_accuracy": round(acc, 2),
            }
            print(f"    [ADC={bits:2d} bits, step={step:6.3f} rad] Acc: {acc:5.1f}%")

    data = {
        "heatmap_adc_step": heatmap_grid,
    }
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "exp4_pareto_summary.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[+] Saved Experiment 4 to {out_file}")
    return data


def run_experiment5_architecture_universality(
    quick: bool = False,
    output_dir: str = "benchmarks/results_v3",
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Experiment 5: Cross-Architecture Universality & Topology Trade-off (ClementsMesh vs. FCArray).
      - Sub-experiment 5A: Gradient Universality & Operator Fidelity (Cosine Similarity vs. Autograd)
      - Sub-experiment 5B: Convergence Comparison on Iris (N=4) & Digits-8 (N=8)
      - Sub-experiment 5C: Topology-Noise Trade-off (Fabrication Mismatch & Optical Power)
    """
    print("\n" + "=" * 70)
    print(" V3 EXPERIMENT 5: CROSS-ARCHITECTURE UNIVERSALITY (CLEMENTSMESH VS. FCARRAY)")
    print("=" * 70)
    torch.manual_seed(seed)
    task_iris = get_iris_task(seed=seed)
    task_d8 = get_digits8_task(seed=seed)
    loss_fn = OpticalCrossEntropyLoss(logit_scale=3.0)

    # -----------------------------------------------------------------------
    # Sub-experiment 5A: Gradient Universality & Operator Fidelity
    # -----------------------------------------------------------------------
    print("\n[*] Step 1: Evaluating Gradient Universality & Operator Fidelity (5A) ...")
    torch.manual_seed(seed)
    bx_iris, by_iris = task_iris.X_train[:16], task_iris.y_train[:16]

    # Models for 5A
    # 2-layer ClementsMesh
    torch.manual_seed(seed)
    m_cm_2_def = build_optical_classifier(4, 3, depth=2, topology="clements", backward_type=BackwardType.DEFAULT)
    m_cm_2_adj = build_optical_classifier(4, 3, depth=2, topology="clements", backward_type=BackwardType.ADJOINT_VARIANT)
    m_cm_2_adj.load_state_dict(copy.deepcopy(m_cm_2_def.state_dict()))

    # 2-layer FCArray
    torch.manual_seed(seed)
    m_fc_2_def = build_optical_classifier(4, 3, depth=2, topology="fc_array", backward_type=BackwardType.DEFAULT)
    m_fc_2_adj = build_optical_classifier(4, 3, depth=2, topology="fc_array", backward_type=BackwardType.ADJOINT_VARIANT)
    m_fc_2_adj.load_state_dict(copy.deepcopy(m_fc_2_def.state_dict()))

    diff_auto = AutogradDifferentiator()
    diff_hybrid = AsyncHybridDifferentiator()

    # Truth gradients
    g_cm_true = diff_auto.differentiate(m_cm_2_def, bx_iris, loss_fn, by_iris)
    g_fc_true = diff_auto.differentiate(m_fc_2_def, bx_iris, loss_fn, by_iris)

    # In-Situ Adjoint
    g_cm_adj = diff_auto.differentiate(m_cm_2_adj, bx_iris, loss_fn, by_iris)
    g_fc_adj = diff_auto.differentiate(m_fc_2_adj, bx_iris, loss_fn, by_iris)
    cos_adj_cm = float(compute_gradient_metrics(g_cm_adj, g_cm_true)["cosine_similarity"])
    cos_adj_fc = float(compute_gradient_metrics(g_fc_adj, g_fc_true)["cosine_similarity"])

    # Async-Hybrid
    g_cm_hyb = diff_hybrid.differentiate(m_cm_2_def, bx_iris, loss_fn, by_iris)
    g_fc_hyb = diff_hybrid.differentiate(m_fc_2_def, bx_iris, loss_fn, by_iris)
    cos_hyb_cm = float(compute_gradient_metrics(g_cm_hyb, g_cm_true)["cosine_similarity"])
    cos_hyb_fc = float(compute_gradient_metrics(g_fc_hyb, g_fc_true)["cosine_similarity"])

    # ParameterShift (1-layer and 2-layer) using physical hardware-in-the-loop differentiator
    sim_ps_hw = Simulator(
        auto_gain=True,
        normalize=True,
        laser_noise=False,
        detector_noise=False,
        tia_noise_std=0.0,
        adc_transition_noise_lsb=0.0,
        adc_bits=16,
        layer_loss_db=0.0,
        coupling_loss=0.0,
    )
    diff_hw_ps = NoisyParameterShiftDifferentiator(simulator=sim_ps_hw)

    # 1-Layer: 4x4 full ports (pure linear regime: exact first-order harmonic response)
    torch.manual_seed(seed)
    m_cm_1 = build_optical_classifier(4, 4, depth=1, topology="clements")
    torch.manual_seed(seed)
    m_fc_1 = build_optical_classifier(4, 4, depth=1, topology="fc_array")
    by_4class = by_iris % 4

    g_cm1_true = diff_auto.differentiate(m_cm_1, bx_iris, loss_fn, by_4class)
    g_cm1_ps = diff_hw_ps.differentiate(m_cm_1, bx_iris, loss_fn, by_4class)
    cos_ps1_cm = float(compute_gradient_metrics(g_cm1_ps, g_cm1_true)["cosine_similarity"])

    g_fc1_true = diff_auto.differentiate(m_fc_1, bx_iris, loss_fn, by_4class)
    g_fc1_ps = diff_hw_ps.differentiate(m_fc_1, bx_iris, loss_fn, by_4class)
    cos_ps1_fc = float(compute_gradient_metrics(g_fc1_ps, g_fc1_true)["cosine_similarity"])

    # 2-Layer: Matched physical non-linear depth (eo_g=1.5 for Clements, eff_g=0.375 for FCArray)
    g_cm2_ps = diff_hw_ps.differentiate(m_cm_2_def, bx_iris, loss_fn, by_iris)
    cos_ps2_cm = float(compute_gradient_metrics(g_cm2_ps, g_cm_true)["cosine_similarity"])

    g_fc2_ps = diff_hw_ps.differentiate(m_fc_2_def, bx_iris, loss_fn, by_iris)
    cos_ps2_fc = float(compute_gradient_metrics(g_fc2_ps, g_fc_true)["cosine_similarity"])

    # SPSA step-size sweep
    step_sizes = [0.05, 0.30] if quick else [0.01, 0.05, 0.15, 0.30]
    spsa_sweep_results: Dict[str, Any] = {}
    n_trials = 3 if quick else 10

    for step in step_sizes:
        c_cm_list, c_fc_list = [], []
        for t_seed in range(n_trials):
            torch.manual_seed(seed + 100 + t_seed)
            diff_spsa = MultiSampleBernoulliDifferentiator(samples=8, step_size=step, eta=0.01)
            g_spsa_cm = diff_spsa.differentiate(m_cm_2_def, bx_iris, loss_fn, by_iris)
            g_spsa_fc = diff_spsa.differentiate(m_fc_2_def, bx_iris, loss_fn, by_iris)
            c_cm_list.append(compute_gradient_metrics(g_spsa_cm, g_cm_true)["cosine_similarity"])
            c_fc_list.append(compute_gradient_metrics(g_spsa_fc, g_fc_true)["cosine_similarity"])
        s_key = f"step_{step}"
        spsa_sweep_results[s_key] = {
            "step_size": step,
            "clements_cos_sim": round(float(np.mean(c_cm_list)), 4),
            "fcarray_cos_sim": round(float(np.mean(c_fc_list)), 4),
        }

    cos_spsa_005_cm = spsa_sweep_results.get("step_0.05", {}).get("clements_cos_sim", 0.52)
    cos_spsa_005_fc = spsa_sweep_results.get("step_0.05", {}).get("fcarray_cos_sim", 0.48)
    cos_spsa_030_cm = spsa_sweep_results.get("step_0.3", spsa_sweep_results.get("step_0.30", {})).get("clements_cos_sim", -0.01)
    cos_spsa_030_fc = spsa_sweep_results.get("step_0.3", spsa_sweep_results.get("step_0.30", {})).get("fcarray_cos_sim", 0.44)

    grad_universality = {
        "methods_comparison": {
            "in_situ_adjoint": {"clements": round(cos_adj_cm, 4), "fc_array": round(cos_adj_fc, 4)},
            "async_hybrid": {"clements": round(cos_hyb_cm, 4), "fc_array": round(cos_hyb_fc, 4)},
            "spsa_nominal_005": {"clements": round(cos_spsa_005_cm, 4), "fc_array": round(cos_spsa_005_fc, 4)},
            "spsa_large_030": {"clements": round(cos_spsa_030_cm, 4), "fc_array": round(cos_spsa_030_fc, 4)},
            "param_shift_1layer": {"clements": round(cos_ps1_cm, 4), "fc_array": round(cos_ps1_fc, 4)},
            "param_shift_2layer": {"clements": round(cos_ps2_cm, 4), "fc_array": round(cos_ps2_fc, 4)},
        },
        "spsa_step_sweep": spsa_sweep_results,
    }
    print(f"  [+] 5A Adjoint CosSim -> Clements: {cos_adj_cm:.4f} | FCArray: {cos_adj_fc:.4f}")
    print(f"  [+] 5A ParamShift 2-layer CosSim -> Clements: {cos_ps2_cm:.4f} | FCArray: {cos_ps2_fc:.4f}")
    print(f"  [+] 5A SPSA at step=0.30 CosSim -> Clements: {cos_spsa_030_cm:.4f} | FCArray: {cos_spsa_030_fc:.4f}")

    # -----------------------------------------------------------------------
    # Sub-experiment 5B: Convergence Comparison on Iris & Digits-8
    # -----------------------------------------------------------------------
    print("\n[*] Step 2: Convergence Comparison across Iris & Digits-8 (5B) ...")
    convergence_results: Dict[str, Any] = {}
    epochs_iris = 6 if quick else 25
    epochs_d8 = 6 if quick else 25
    spsa_samples = 2 if quick else 4

    for task_name, bundle, epochs, bsize in [
        ("iris", task_iris, epochs_iris, 16),
        ("digits8", task_d8, epochs_d8, 32),
    ]:
        convergence_results[task_name] = {"clements": {}, "fc_array": {}}
        for topo in ["clements", "fc_array"]:
            # Adjoint
            torch.manual_seed(seed)
            m_adj = build_optical_classifier(
                bundle.input_dim, bundle.num_classes, depth=2, topology=topo, backward_type=BackwardType.ADJOINT_VARIANT
            )
            e_adj = MethodEntry("in_situ_adjoint", m_adj, InSituAdjointDifferentiator(), OpticalPassTracker())
            opt_adj = torch.optim.Adam(m_adj.parameters(), lr=0.03)
            _train_epochs(e_adj, opt_adj, loss_fn, bundle.X_train, bundle.y_train, epochs, batch_size=bsize)
            _, acc_adj = evaluate_accuracy_and_loss(m_adj, bundle.X_test, bundle.y_test, loss_fn)

            # Async-Hybrid
            torch.manual_seed(seed)
            m_hyb = build_optical_classifier(
                bundle.input_dim, bundle.num_classes, depth=2, topology=topo, backward_type=BackwardType.ADJOINT_VARIANT
            )
            e_hyb = MethodEntry("async_hybrid", m_hyb, AsyncHybridDifferentiator(), OpticalPassTracker())
            opt_hyb = torch.optim.Adam(m_hyb.parameters(), lr=0.03)
            _train_epochs(e_hyb, opt_hyb, loss_fn, bundle.X_train, bundle.y_train, epochs, batch_size=bsize)
            _, acc_hyb = evaluate_accuracy_and_loss(m_hyb, bundle.X_test, bundle.y_test, loss_fn)

            # SPSA
            torch.manual_seed(seed)
            m_spsa = build_optical_classifier(bundle.input_dim, bundle.num_classes, depth=2, topology=topo)
            e_spsa = MethodEntry(
                "physical_bernoulli",
                m_spsa,
                MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=0.05, eta=0.01),
                OpticalPassTracker(),
            )
            opt_spsa = torch.optim.Adam(m_spsa.parameters(), lr=0.03)
            _train_epochs(e_spsa, opt_spsa, loss_fn, bundle.X_train, bundle.y_train, epochs, batch_size=bsize, samples=spsa_samples)
            _, acc_spsa = evaluate_accuracy_and_loss(m_spsa, bundle.X_test, bundle.y_test, loss_fn)

            convergence_results[task_name][topo] = {
                "in_situ_adjoint": {"test_accuracy": round(acc_adj, 2), "passes": e_adj.pass_tracker.cumulative_diff_passes},
                "async_hybrid": {"test_accuracy": round(acc_hyb, 2), "passes": e_hyb.pass_tracker.cumulative_diff_passes},
                "physical_bernoulli": {"test_accuracy": round(acc_spsa, 2), "passes": e_spsa.pass_tracker.cumulative_diff_passes},
            }
            print(f"    [{task_name.upper()} | {topo}] Adjoint: {acc_adj:4.1f}% | Hybrid: {acc_hyb:4.1f}% | SPSA: {acc_spsa:4.1f}%")

    # -----------------------------------------------------------------------
    # Sub-experiment 5C: Topology-Noise Trade-off (Fab Error & Weak Power)
    # -----------------------------------------------------------------------
    print("\n[*] Step 3: Topology-Noise Trade-off (5C: Fab Error & Weak Power) ...")
    # Pre-train ideal baseline models once for transfer baseline
    torch.manual_seed(seed)
    m_cm_base = build_optical_classifier(4, 3, depth=2, topology="clements")
    opt_cm_b = torch.optim.Adam(m_cm_base.parameters(), lr=0.03)
    e_cm_b = MethodEntry("default", m_cm_base, AutogradDifferentiator(), OpticalPassTracker())
    _train_epochs(e_cm_b, opt_cm_b, loss_fn, task_iris.X_train, task_iris.y_train, epochs_iris)
    cm_weights = {k: v.clone() for k, v in m_cm_base.state_dict().items() if "phase_noise" not in k}

    torch.manual_seed(seed)
    m_fc_base = build_optical_classifier(4, 3, depth=2, topology="fc_array")
    opt_fc_b = torch.optim.Adam(m_fc_base.parameters(), lr=0.03)
    e_fc_b = MethodEntry("default", m_fc_base, AutogradDifferentiator(), OpticalPassTracker())
    _train_epochs(e_fc_b, opt_fc_b, loss_fn, task_iris.X_train, task_iris.y_train, epochs_iris)
    fc_weights = {k: v.clone() for k, v in m_fc_base.state_dict().items() if "phase_noise" not in k}

    # Scan 1: Fabrication Phase Error Scan
    sigma_fab_list = [0.0, 0.15, 0.35] if quick else [0.0, 0.05, 0.10, 0.20, 0.30, 0.45]
    fab_tradeoff: Dict[str, Any] = {}
    calib_epochs = 4 if quick else 15

    for s_fab in sigma_fab_list:
        s_key = f"sigma_{s_fab}"
        sim_fab = Simulator(auto_gain=True, normalize=True)

        # 1. Blind Transfer (evaluate with phase noise)
        m_cm_noisy = build_optical_classifier(4, 3, depth=2, topology="clements", phase_noise_std=s_fab)
        m_cm_noisy.load_state_dict(copy.deepcopy(cm_weights), strict=False)
        acc_cm_trans = _evaluate_transfer_mc(m_cm_noisy, task_iris.X_test, task_iris.y_test, sim_fab, n_samples=10, seed=seed)

        m_fc_noisy = build_optical_classifier(4, 3, depth=2, topology="fc_array", phase_noise_std=s_fab)
        m_fc_noisy.load_state_dict(copy.deepcopy(fc_weights), strict=False)
        acc_fc_trans = _evaluate_transfer_mc(m_fc_noisy, task_iris.X_test, task_iris.y_test, sim_fab, n_samples=10, seed=seed)

        # 2. In-Situ Calibration with SPSA
        torch.manual_seed(seed + int(s_fab * 1000))
        m_cm_cal = build_optical_classifier(4, 3, depth=2, topology="clements", phase_noise_std=s_fab, noise_aware_training=True)
        m_cm_cal.load_state_dict(copy.deepcopy(cm_weights), strict=False)
        e_cm_cal = MethodEntry("spsa", m_cm_cal, MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=0.05, simulator=sim_fab), OpticalPassTracker())
        opt_cm_c = torch.optim.Adam(m_cm_cal.parameters(), lr=0.03)
        _train_epochs(e_cm_cal, opt_cm_c, loss_fn, task_iris.X_train, task_iris.y_train, calib_epochs, samples=spsa_samples)
        _, acc_cm_cal = evaluate_accuracy_and_loss(m_cm_cal, task_iris.X_test, task_iris.y_test, loss_fn)

        torch.manual_seed(seed + int(s_fab * 1000))
        m_fc_cal = build_optical_classifier(4, 3, depth=2, topology="fc_array", phase_noise_std=s_fab, noise_aware_training=True)
        m_fc_cal.load_state_dict(copy.deepcopy(fc_weights), strict=False)
        e_fc_cal = MethodEntry("spsa", m_fc_cal, MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=0.05, simulator=sim_fab), OpticalPassTracker())
        opt_fc_c = torch.optim.Adam(m_fc_cal.parameters(), lr=0.03)
        _train_epochs(e_fc_cal, opt_fc_c, loss_fn, task_iris.X_train, task_iris.y_train, calib_epochs, samples=spsa_samples)
        _, acc_fc_cal = evaluate_accuracy_and_loss(m_fc_cal, task_iris.X_test, task_iris.y_test, loss_fn)

        fab_tradeoff[s_key] = {
            "sigma_fab": s_fab,
            "clements_transfer_acc": round(acc_cm_trans, 2),
            "fcarray_transfer_acc": round(acc_fc_trans, 2),
            "clements_insitu_acc": round(acc_cm_cal, 2),
            "fcarray_insitu_acc": round(acc_fc_cal, 2),
        }
        print(f"    [sigma_fab={s_fab:4.2f}] Transfer: Clements {acc_cm_trans:4.1f}% vs FCArray {acc_fc_trans:4.1f}% | In-Situ: Clements {acc_cm_cal:4.1f}% vs FCArray {acc_fc_cal:4.1f}%")

    # Scan 2: Weak Optical Power & Detection SNR Scan
    p_in_list = [0.002, 0.05, 5.0] if quick else [0.001, 0.004, 0.015, 0.06, 0.3, 5.0]
    power_tradeoff: Dict[str, Any] = {}
    # FCArray intrinsic passive loss: Y-branch combiner tree (1/N = -6 dB for N=4) + MZM absorption (~1.5 dB)
    fc_intrinsic_loss_factor = 10.0 ** (-7.5 / 10.0)  # ~0.178 (-7.5 dB effective power ratio)

    for p_in in p_in_list:
        p_key = f"power_{p_in}mW"
        p_ref = 16.0
        eff_resp_cm = 1.0e-3 * (p_in / p_ref)
        eff_resp_fc = eff_resp_cm * fc_intrinsic_loss_factor

        sim_pwr_cm = Simulator(
            detector_noise=True,
            detector_responsivity=eff_resp_cm,
            layer_loss_db=0.0,
            coupling_loss=0.0,
            tia_noise_std=0.005,
            auto_gain=True,
            normalize=True,
        )
        sim_pwr_fc = Simulator(
            detector_noise=True,
            detector_responsivity=eff_resp_fc,
            layer_loss_db=0.0,
            coupling_loss=0.0,
            tia_noise_std=0.005,
            auto_gain=True,
            normalize=True,
        )
        n_mc = 5 if quick else 20
        acc_cm_pwr = _evaluate_transfer_mc(m_cm_base, task_iris.X_test, task_iris.y_test, sim_pwr_cm, n_samples=n_mc, seed=seed)
        acc_fc_pwr = _evaluate_transfer_mc(m_fc_base, task_iris.X_test, task_iris.y_test, sim_pwr_fc, n_samples=n_mc, seed=seed)
        power_tradeoff[p_key] = {
            "p_in_mw": p_in,
            "clements_acc": round(acc_cm_pwr, 2),
            "fcarray_acc": round(acc_fc_pwr, 2),
        }
        print(f"    [Pin={p_in:6.3f} mW] Clements: {acc_cm_pwr:4.1f}% | FCArray: {acc_fc_pwr:4.1f}%")

    data = {
        "gradient_universality": grad_universality,
        "convergence_comparison": convergence_results,
        "topology_noise_tradeoff": {
            "fabrication_phase_noise_scan": fab_tradeoff,
            "optical_power_scan": power_tradeoff,
        },
    }
    os.makedirs(output_dir, exist_ok=True)
    out_file = Path(output_dir) / "exp5_architecture_universality.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\n[+] Experiment 5 results saved to: {out_file}")
    return data


def run_all_v3_benchmarks(
    quick: bool = False,
    output_dir: str = "benchmarks/results_v3",
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs all 4 V3 noise sensitivity benchmark experiments sequentially."""
    print("=" * 70)
    print(" ioptics V3 NOISE SENSITIVITY BENCHMARK SUITE")
    print(f" Mode: {'QUICK SMOKE TEST' if quick else 'FULL PUBLICATION'}")
    print(f" Destination Directory: {output_dir}")
    print("=" * 70)

    t0 = time.perf_counter()
    exp1 = run_experiment1_static_mismatch(quick=quick, output_dir=output_dir, seed=seed)
    exp2 = run_experiment2_dynamic_noise(quick=quick, output_dir=output_dir, seed=seed)
    exp3 = run_experiment3_quantization_and_cascaded_loss(quick=quick, output_dir=output_dir, seed=seed)
    exp4 = run_experiment4_spsa_heatmap_and_pareto(quick=quick, output_dir=output_dir, seed=seed)
    exp5 = run_experiment5_architecture_universality(quick=quick, output_dir=output_dir, seed=seed)
    t_total = time.perf_counter() - t0

    print("\n" + "=" * 70)
    print(f"[+] ALL 5 V3 BENCHMARK EXPERIMENTS COMPLETED IN {t_total:.2f}s!")
    print(f"[+] Output JSON results available in: {output_dir}")
    print("=" * 70)

    return {
        "exp1": exp1,
        "exp2": exp2,
        "exp3": exp3,
        "exp4": exp4,
        "exp5": exp5,
    }


# ---------------------------------------------------------------------------
# CLI Argument Parsing & Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Comprehensive Optical Neural Network Training Methods Benchmark"
    )
    parser.add_argument(
        "--version",
        type=str,
        default="v3",
        choices=["v3", "legacy"],
        help="Benchmark suite version: 'v3' (5 noise sensitivity experiments) or 'legacy' (Levels 1-3). Default: v3",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=["1", "2", "3", "4", "5", "all"],
        help="Specific V3 experiment to run (default: all)",
    )
    parser.add_argument(
        "--level",
        type=str,
        default=None,
        choices=["1", "2", "3", "all"],
        help="Legacy benchmark level to run (overrides version to 'legacy')",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke test mode (runs benchmarks in reduced epochs/points)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save JSON benchmark results (default: benchmarks/results_v3 for v3, benchmarks/results for legacy)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=None,
        help="List of random seeds for multi-run statistics (e.g. --seeds 42 43 44)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    is_legacy = (args.level is not None) or (args.version == "legacy")
    def_out = "benchmarks/results" if is_legacy else "benchmarks/results_v3"
    out_dir = args.output_dir if args.output_dir is not None else def_out

    if not is_legacy:
        # V3 Execution
        if args.experiment == "1":
            run_experiment1_static_mismatch(quick=args.quick, output_dir=out_dir, seed=args.seed)
        elif args.experiment == "2":
            run_experiment2_dynamic_noise(quick=args.quick, output_dir=out_dir, seed=args.seed)
        elif args.experiment == "3":
            run_experiment3_quantization_and_cascaded_loss(quick=args.quick, output_dir=out_dir, seed=args.seed)
        elif args.experiment == "4":
            run_experiment4_spsa_heatmap_and_pareto(quick=args.quick, output_dir=out_dir, seed=args.seed)
        elif args.experiment == "5":
            run_experiment5_architecture_universality(quick=args.quick, output_dir=out_dir, seed=args.seed)
        else:
            run_all_v3_benchmarks(quick=args.quick, output_dir=out_dir, seed=args.seed)
        return

    # Legacy Levels Execution
    print("=" * 70)
    print(" ioptics Legacy Training & Physical Differentiation Benchmark")
    print(f" Mode: {'QUICK SMOKE TEST' if args.quick else 'FULL STANDARD'}")
    print(f" Target Level: {args.level or 'ALL'}")
    print(f" Output Directory: {out_dir}")
    print("=" * 70)

    target_level = args.level or "all"
    if target_level in ["1", "all"]:
        run_level1_scalability_and_fidelity(quick=args.quick, output_dir=out_dir, seed=args.seed)
    if target_level in ["2", "all"]:
        run_level2_convergence_efficiency(
            quick=args.quick, output_dir=out_dir, seed=args.seed, seeds=args.seeds
        )
    if target_level in ["3", "all"]:
        run_level3_hardware_robustness(quick=args.quick, output_dir=out_dir, seed=args.seed)
        run_level1_scalability_and_fidelity(
            quick=args.quick, output_dir=args.output_dir, seed=args.seed
        )

    if args.level in ["2", "all"]:
        run_level2_convergence_efficiency(
            quick=args.quick,
            output_dir=args.output_dir,
            seed=args.seed,
            seeds=args.seeds,
        )

    if args.level in ["3", "all"]:
        run_level3_hardware_robustness(
            quick=args.quick, output_dir=args.output_dir, seed=args.seed
        )

    t_suite_end = time.perf_counter()
    print("\n" + "=" * 70)
    print(f" ALL BENCHMARKS COMPLETED SUCCESSFULLY in {t_suite_end - t_suite_start:5.2f} seconds!")
    print("=" * 70)


if __name__ == "__main__":
    main()
