"""
Metrics, differentiators, and optical pass trackers for training benchmarks.
"""

from typing import Dict, List, Optional, Tuple
import math
import torch
from torch.distributions import Bernoulli
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from ioptics.components import bump_global_param_epoch
from ioptics.differentiators import (
    Differentiator,
    _validate_common,
    _validate_scalar_loss,
)
from ioptics.simulator import Simulator


def scale_logits(x: torch.Tensor, logit_scale: float = 3.0, eps: float = 1e-2) -> torch.Tensor:
    """
    Standardizes output port optical power / ADC voltage and scales by logit_scale.
    For K <= 2 (binary tasks), applies centered temperature scaling to prevent zero-gradient singularity.
    Uses eps = 1e-2 (1% full scale) to prevent gradient explosion on flat quantized outputs (e.g. low-bit ADC).
    """
    if x.shape[-1] <= 2:
        return (x - x.mean(dim=-1, keepdim=True)) * logit_scale
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp(min=eps)
    return (x - mean) / std * logit_scale


class PhysicsAwareHybridDifferentiator(Differentiator):
    """
    M4 (hybrid_pat): Single-model Physics-Aware Training (PAT).
    Executes Simulator forward under torch.no_grad() (1 optical pass) and backpropagates
    the hardware error through the digital Adjoint/Autograd graph in a single backward pass.
    """

    def __init__(self, simulator: Optional[Simulator] = None, logit_scale: float = 3.0):
        if simulator is None:
            self.simulator = Simulator(auto_gain=True, normalize=True)
        else:
            self.simulator = simulator
        self.logit_scale = float(logit_scale)

    def differentiate(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        loss_fn: callable,
        y_label: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        trainable_params = _validate_common(model, inputs, loss_fn, y_label)
        model.zero_grad(set_to_none=True)

        # 1. Digital forward (builds graph & caches column transfer matrices)
        out_dig = model(inputs)
        out_dig_scaled = scale_logits(out_dig, self.logit_scale)

        # 2. Fast no_grad physical forward measurement (1 optical pass, preserves base column cache)
        with torch.no_grad():
            out_phy = self.simulator.run(inputs, model)
            out_phy_scaled = scale_logits(out_phy.to(out_dig.dtype), self.logit_scale)

        # 3. Single-pass Straight-Through Estimator on scaled logits
        out_ste = out_dig_scaled + (out_phy_scaled - out_dig_scaled).detach()
        loss = loss_fn(out_ste, y_label)
        _validate_scalar_loss(loss)
        loss.backward()

        return torch.cat([
            p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=inputs.device)
            for p in trainable_params
        ])


class AsyncHybridDifferentiator(Differentiator):
    """
    M5 / P3 (async_hybrid): Accelerated Asynchronous Dual-Gradient Hybrid Differentiator
    (aligned with examples/async_hybrid_iris_example.ipynb).
    Fuses physical output error grad_phy and digital output error grad_dig at the output layer
    before running a SINGLE backward pass through the optical network (2x faster than notebook).
    """

    def __init__(
        self,
        simulator: Optional[Simulator] = None,
        blend_alpha: float = 0.85,
        logit_scale: float = 3.0,
        digital_model: Optional[torch.nn.Module] = None,
    ):
        if simulator is None:
            self.simulator = Simulator(auto_gain=True, normalize=True)
        else:
            self.simulator = simulator
        self.blend_alpha = float(blend_alpha)
        self.logit_scale = float(logit_scale)
        self.digital_model = digital_model

    def differentiate(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        loss_fn: callable,
        y_label: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        trainable_params = _validate_common(model, inputs, loss_fn, y_label)
        model.zero_grad(set_to_none=True)

        # 1. Fast no_grad physical measurement + leaf gradient dL_phy / dy_phy (single scaling by loss_fn)
        with torch.no_grad():
            raw_phy = self.simulator.run(inputs, model)

        y_phy_leaf = raw_phy.detach().requires_grad_(True)
        loss_phy = loss_fn(y_phy_leaf, y_label)
        _validate_scalar_loss(loss_phy)
        grad_out_phy = torch.autograd.grad(loss_phy, y_phy_leaf)[0]

        # 2. Digital twin forward with leaf gradient dL_dig / dy_dig (single scaling by loss_fn)
        dig_model = self.digital_model if self.digital_model is not None else model
        if self.digital_model is not None:
            for p_dig, p_phy in zip(self.digital_model.parameters(), model.parameters()):
                p_dig.data.copy_(p_phy.data)
            self.digital_model.zero_grad(set_to_none=True)

        out_dig = dig_model(inputs)
        y_dig_leaf = out_dig.detach().requires_grad_(True)
        loss_dig = loss_fn(y_dig_leaf, y_label)
        _validate_scalar_loss(loss_dig)
        grad_out_dig = torch.autograd.grad(loss_dig, y_dig_leaf)[0]

        # 3. Linear Jacobian-transpose fusion at output layer -> SINGLE backward() pass on out_dig
        grad_out_blended = (
            self.blend_alpha * grad_out_phy.to(out_dig.dtype)
            + (1.0 - self.blend_alpha) * grad_out_dig
        )
        out_dig.backward(grad_out_blended)

        target_params = [p for p in dig_model.parameters() if p.requires_grad]
        return torch.cat([
            p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=inputs.device)
            for p in target_params
        ])


class InSituAdjointDifferentiator(Differentiator):
    """
    P2 (in_situ_adjoint): All-Optical In-Situ Adjoint Field Propagation Differentiator
    (Scheme A: Coherent measurement + laser linewidth noise injection).

    1. Forward: Measures noisy physical output out_phy = simulator.run(inputs, physical_model)
       and computes output-layer loss gradient grad_out_phy.
    2. Backward: Propagates through the physical optical chip using optical reciprocity
       (BackwardType.ADJOINT_VARIANT on physical_model) to cancel static fabrication errors.
    3. Noise Injection: Injects equivalent coherent interference noise xi_coh based on
       laser linewidth (Delta nu) and detector shot noise (I_signal / sigma_shot),
       faithfully reproducing interference phase blurring from high-linewidth lasers.
    """

    def __init__(
        self,
        simulator: Optional[Simulator] = None,
        logit_scale: float = 3.0,
        kappa_lw: float = 0.05,
        kappa_shot: float = 0.05,
        delta_nu_0: float = 1e5,
        coherent_noise: bool = True,
    ):
        self.simulator = simulator if simulator is not None else Simulator(auto_gain=True, normalize=True)
        self.logit_scale = float(logit_scale)
        self.kappa_lw = float(kappa_lw)
        self.kappa_shot = float(kappa_shot)
        self.delta_nu_0 = float(delta_nu_0)
        self.coherent_noise = bool(coherent_noise)

    def differentiate(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        loss_fn: callable,
        y_label: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        trainable_params = _validate_common(model, inputs, loss_fn, y_label)
        model.zero_grad(set_to_none=True)

        # 1. No-grad physical forward measurement
        with torch.no_grad():
            raw_phy = self.simulator.run(inputs, model)

        # 2. Compute output-layer error gradient grad_out_phy (single scaling by loss_fn)
        y_phy_leaf = raw_phy.detach().requires_grad_(True)
        loss_phy = loss_fn(y_phy_leaf, y_label)
        _validate_scalar_loss(loss_phy)
        grad_out_phy = torch.autograd.grad(loss_phy, y_phy_leaf)[0]

        # 3. In-situ adjoint backward propagation through the physical model
        out_model = model(inputs)
        out_model.backward(grad_out_phy.to(out_model.dtype))

        g_adj = torch.cat([
            p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=inputs.device)
            for p in trainable_params
        ])

        # 4. Coherent interference & linewidth noise injection (Scheme A)
        if self.coherent_noise and g_adj.norm() > 1e-8:
            cfg = self.simulator.config
            delta_nu = float(cfg.laser_linewidth) if cfg.laser_noise else 0.0
            lw_term = self.kappa_lw * (delta_nu / max(1.0, self.delta_nu_0))

            shot_term = 0.0
            if cfg.detector_noise:
                p_avg = float(torch.mean(torch.abs(raw_phy)).clamp(min=1e-6).item())
                i_sig = max(float(cfg.detector_responsivity * p_avg + cfg.detector_dark_current), 1e-12)
                sigma_shot = math.sqrt(2.0 * float(cfg.electron_charge) * i_sig * float(cfg.detector_bandwidth))
                shot_term = self.kappa_shot * min(sigma_shot / i_sig, 10.0)

            rel_var = max(0.0, lw_term + shot_term)
            if rel_var > 0.0:
                sigma_coh = math.sqrt(rel_var) * float(g_adj.norm().item())
                xi_coh = torch.randn_like(g_adj) * sigma_coh
                g_adj = g_adj + xi_coh

        return g_adj


class AutogradDifferentiator(Differentiator):
    """
    Unified differentiator wrapper for computational graph gradients.

    Supports both PyTorch native Autograd (BackwardType.DEFAULT) and
    adjoint field propagation (BackwardType.ADJOINT_VARIANT), returning
    a flattened 1D gradient vector corresponding to all trainable parameters.
    """

    def differentiate(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        loss_fn: callable,
        y_label: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        trainable_params = _validate_common(model, inputs, loss_fn, y_label)

        # Clear existing gradients
        model.zero_grad(set_to_none=True)

        outputs = model(inputs)
        loss = loss_fn(outputs, y_label)
        _validate_scalar_loss(loss)

        loss.backward()

        grad_list: List[torch.Tensor] = []
        for p in trainable_params:
            if p.grad is not None:
                grad_list.append(p.grad.detach().reshape(-1))
            else:
                grad_list.append(torch.zeros(p.numel(), device=inputs.device, dtype=p.dtype))

        return torch.cat(grad_list)


class NoisyParameterShiftDifferentiator(Differentiator):
    """
    Hardware-in-the-loop parameter shift differentiator adhering to the chain rule.

    Computes parameter gradients using physical simulator evaluations:
        d L / d theta_i = sum_j (d L / d y_j) * [y_j(theta_i + pi/2) - y_j(theta_i - pi/2)] / 2
    where y is the measured physical output from simulator.run(inputs, model),
    and d L / d y is obtained via digital autograd on the loss function.
    """

    def __init__(self, simulator: Optional[Simulator] = None, shift: float = math.pi * 0.5):
        self.simulator = simulator if simulator is not None else Simulator()
        self.shift = float(shift)

    def differentiate(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        loss_fn: callable,
        y_label: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        trainable_params = _validate_common(model, inputs, loss_fn, y_label)

        # 1. Measure baseline output and compute dL/dy via digital Autograd
        with torch.no_grad():
            output_measured = self.simulator.run(inputs, model)

        output_leaf = output_measured.detach().clone().requires_grad_(True)
        loss = loss_fn(output_leaf, y_label)
        _validate_scalar_loss(loss)

        dL_dy = torch.autograd.grad(loss, output_leaf, allow_unused=True)[0]
        if dL_dy is None:
            dL_dy = torch.zeros_like(output_leaf)

        # 2. Iterate each trainable parameter, apply +/- shift, and compute chain-rule gradient
        param_grads: List[torch.Tensor] = []
        with torch.no_grad():
            for param in trainable_params:
                orig_data = param.data.clone()
                p_grad_elements = torch.zeros_like(param.data)

                # Iterate through all scalar elements in the parameter tensor
                num_elements = param.data.numel()
                for idx in range(num_elements):
                    # + shift
                    param.data.view(-1)[idx] = orig_data.view(-1)[idx] + self.shift
                    bump_global_param_epoch()
                    y_plus = self.simulator.run(inputs, model)

                    # - shift
                    param.data.view(-1)[idx] = orig_data.view(-1)[idx] - self.shift
                    bump_global_param_epoch()
                    y_minus = self.simulator.run(inputs, model)

                    # Restore scalar
                    param.data.view(-1)[idx] = orig_data.view(-1)[idx]
                    bump_global_param_epoch()

                    # dy / d theta_i = (y_plus - y_minus) / 2
                    dy_dtheta = (y_plus - y_minus) * 0.5
                    # Chain rule: sum over all batch and output dimensions
                    p_grad_elements.view(-1)[idx] = (dL_dy * dy_dtheta).sum()

                # Restore parameter tensor completely to avoid float drift
                param.data.copy_(orig_data)
                bump_global_param_epoch()
                param_grads.append(p_grad_elements.reshape(-1))

        return torch.cat(param_grads)


class MultiSampleBernoulliDifferentiator(Differentiator):
    """
    P4 (physical_bernoulli): Multi-sample Bernoulli (SPSA) differentiator.
    100% Model-free in-situ stochastic perturbation differentiator.

    Key enhancements for v3:
      - Adaptive effective gain: eta_eff = eta * (sqrt(D) / step_size)
        Decouples gradient magnitude from parameter dimension D, faithfully
        preserving the paper's scalar projection s * delta_pi direction while
        eliminating the 1/sqrt(D) starvation under high parameter counts.
      - In-step Common Random Numbers (CRN): Synchronizes the random seed of
        the physical simulator between +delta_pi and -delta_pi evaluations,
        eliminating the noise squared amplification from instantaneous RIN fluctuations.
    """

    def __init__(
        self,
        samples: int = 8,
        step_size: float = 0.05,
        eta: float = 1.0,
        adaptive_gain: bool = True,
        crn: bool = True,
        simulator: Optional[Simulator] = None,
    ):
        if not (isinstance(samples, int) and samples >= 1):
            raise ValueError(f"samples must be an integer >= 1, got {samples}")
        if not (isinstance(step_size, (int, float)) and step_size > 0 and math.isfinite(step_size)):
            raise ValueError("step_size must be a finite positive number")
        if not (isinstance(eta, (int, float)) and eta > 0 and math.isfinite(eta)):
            raise ValueError("eta must be a finite positive number")

        self.samples = samples
        self.step_size = float(step_size)
        self.eta = float(eta)
        self.adaptive_gain = bool(adaptive_gain)
        self.crn = bool(crn)
        self.simulator = simulator

    def _eval_forward(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        if self.simulator is not None:
            return self.simulator.run(inputs, model, seed=seed)
        return model(inputs)

    def differentiate(
        self,
        model: torch.nn.Module,
        inputs: torch.Tensor,
        loss_fn: callable,
        y_label: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        trainable_params = _validate_common(model, inputs, loss_fn, y_label)

        params_vector_origin = parameters_to_vector(trainable_params)
        num_params = params_vector_origin.numel()
        device = inputs.device

        accum_gradient = torch.zeros(num_params, device=device, dtype=params_vector_origin.dtype)

        probs = torch.full((num_params,), 0.5, device=device)
        bernoulli_dist = Bernoulli(probs)

        # Dimension-adaptive effective gain: eta_eff = eta * (sqrt(D) / step_size)
        if self.adaptive_gain:
            eta_eff = self.eta * (math.sqrt(num_params) / max(1e-6, self.step_size))
        else:
            eta_eff = self.eta

        try:
            for _ in range(self.samples):
                delta_pi = (bernoulli_dist.sample() * 2.0 - 1.0) * self.step_size

                # Synchronize seed for Common Random Numbers (CRN)
                crn_seed = int(torch.randint(0, 2**31 - 1, (1,)).item()) if self.crn else None

                # + perturbation
                vector_to_parameters(params_vector_origin + delta_pi, trainable_params)
                bump_global_param_epoch()
                out_plus = self._eval_forward(model, inputs, seed=crn_seed)
                loss_plus = loss_fn(out_plus, y_label)
                _validate_scalar_loss(loss_plus)

                # - perturbation
                vector_to_parameters(params_vector_origin - delta_pi, trainable_params)
                bump_global_param_epoch()
                out_minus = self._eval_forward(model, inputs, seed=crn_seed)
                loss_minus = loss_fn(out_minus, y_label)
                _validate_scalar_loss(loss_minus)

                # SPSA gradient estimation
                norm_delta = torch.norm(delta_pi)
                s = (loss_plus - loss_minus) / (2.0 * norm_delta.clamp(min=1e-8))
                sample_grad = eta_eff * s * delta_pi
                accum_gradient.add_(sample_grad)
        finally:
            # Guarantee parameter restoration
            vector_to_parameters(params_vector_origin, trainable_params)
            bump_global_param_epoch()

        return accum_gradient / float(self.samples)


class OpticalPassTracker:
    """
    Tracks and distinguishes physical optical passes used for gradient differentiation
    versus non-intrusive logging/evaluation passes.
    """

    def __init__(self):
        self.cumulative_diff_passes: int = 0
        self.cumulative_eval_passes: int = 0

    def reset(self) -> None:
        self.cumulative_diff_passes = 0
        self.cumulative_eval_passes = 0

    def record_diff_passes(
        self,
        method_name: str,
        num_params: int = 0,
        samples: int = 1,
        count: Optional[int] = None,
    ) -> int:
        """
        Record optical forward passes incurred during one gradient differentiation step.

        Standard pass accounting:
          - In-Silico Transfer: 0 passes (purely digital offline training, no on-chip training passes)
          - Default / Autograd: 1 pass (digital twin reference)
          - Async-Hybrid: 1 pass (physical forward measurement)
          - In-Situ Adjoint: 2 passes (forward field + in-situ adjoint field)
          - ParameterShift: 2 * P + 1 passes (or 2 * P if baseline reused)
          - PhysicalBernoulli / SPSA: 2 * samples passes (e.g. 16 passes for K=8)
        """
        if count is not None:
            inc = int(count)
        else:
            norm_name = method_name.lower().replace("-", "_").replace(" ", "_")
            if "transfer" in norm_name or "in_silico" in norm_name:
                inc = 0
            elif "default" in norm_name or "autograd" in norm_name:
                inc = 1
            elif "hybrid" in norm_name or "pat" in norm_name:
                inc = 1
            elif "adjoint" in norm_name:
                inc = 2
            elif "param" in norm_name or "ps" in norm_name:
                inc = 2 * num_params + 1
            elif "bernoulli" in norm_name or "spsa" in norm_name:
                inc = 2 * max(1, samples)
            else:
                inc = 1

        self.cumulative_diff_passes += inc
        return inc

    def record_eval_passes(self, count: int = 1) -> int:
        """Record evaluation/inference passes (excluded from training physical cost)."""
        inc = int(count)
        self.cumulative_eval_passes += inc
        return inc

    @property
    def total_passes(self) -> int:
        return self.cumulative_diff_passes + self.cumulative_eval_passes

    def state_dict(self) -> Dict[str, int]:
        return {
            "cumulative_diff_passes": self.cumulative_diff_passes,
            "cumulative_eval_passes": self.cumulative_eval_passes,
            "total_passes": self.total_passes,
        }

    def load_state_dict(self, state: Dict[str, int]) -> None:
        self.cumulative_diff_passes = int(state.get("cumulative_diff_passes", 0))
        self.cumulative_eval_passes = int(state.get("cumulative_eval_passes", 0))


def compute_gradient_metrics(
    grad_est: torch.Tensor, grad_ref: torch.Tensor
) -> Dict[str, float]:
    """
    Computes fidelity metrics between estimated gradients and reference gradients.

    Args:
        grad_est: Estimated gradient tensor (1D).
        grad_ref: Reference ground-truth gradient tensor (1D).

    Returns:
        dict containing cosine_similarity, rel_l2_error, grad_est_norm, grad_ref_norm.
    """
    g_est = grad_est.detach().reshape(-1).to(dtype=torch.float64)
    g_ref = grad_ref.detach().reshape(-1).to(dtype=torch.float64)

    norm_est = torch.norm(g_est)
    norm_ref = torch.norm(g_ref)

    eps = 1e-12
    denom = (norm_est * norm_ref).clamp(min=eps)
    cos_sim = torch.dot(g_est, g_ref) / denom
    cos_sim_clamped = torch.clamp(cos_sim, -1.0, 1.0).item()

    rel_l2 = (torch.norm(g_est - g_ref) / norm_ref.clamp(min=eps)).item()

    return {
        "cosine_similarity": cos_sim_clamped,
        "rel_l2_error": rel_l2,
        "grad_est_norm": norm_est.item(),
        "grad_ref_norm": norm_ref.item(),
    }
