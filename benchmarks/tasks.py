"""
Classification task loaders and optical model builders for training benchmarks.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import copy
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits, load_iris
from sklearn.model_selection import train_test_split

from ioptics.backward_functions import BackwardType
from ioptics.differentiators import (
    BernoulliDifferentiator,
    Differentiator,
    ParameterShiftDifferentiator,
    PhysicalBernoulliDifferentiator,
)
from ioptics.layers import ClementsMesh, CoreLayer, MeshCore, FCArray, ArrayCore
from ioptics.models import OpticalNN
from ioptics.nonlinear import AbsSquared, ElectroOpticActivation
from ioptics.simulator import Simulator

from .metrics import (
    AsyncHybridDifferentiator,
    AutogradDifferentiator,
    InSituAdjointDifferentiator,
    MultiSampleBernoulliDifferentiator,
    NoisyParameterShiftDifferentiator,
    OpticalPassTracker,
    PhysicsAwareHybridDifferentiator,
    scale_logits,
)


class OpticalCrossEntropyLoss(torch.nn.Module):
    """
    Standardizes output port optical power / ADC voltage per sample and scales by temperature factor.
    Eliminates high-temperature Softmax saturation while keeping OpticalNN purely physical.
    Uses eps = 1e-2 to prevent gradient explosion when low-bit ADC quantizes outputs to identical levels.
    """

    def __init__(self, logit_scale: float = 3.0, eps: float = 1e-2):
        super().__init__()
        self.logit_scale = float(logit_scale)
        self.eps = float(eps)
        self.ce = torch.nn.CrossEntropyLoss()

    def scale_logits(self, x: torch.Tensor) -> torch.Tensor:
        return scale_logits(x, logit_scale=self.logit_scale, eps=self.eps)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.ce(self.scale_logits(logits), target)


@dataclass
class TaskBundle:
    """Standardized container for classification benchmark datasets."""

    X_train: torch.Tensor
    y_train: torch.Tensor
    X_test: torch.Tensor
    y_test: torch.Tensor
    input_dim: int
    num_classes: int
    task_name: str

    def __post_init__(self):
        if self.X_train.min() < 0.0 or self.X_test.min() < 0.0:
            raise ValueError(f"Task {self.task_name}: optical power inputs must be non-negative (>= 0)")
        if self.X_train.shape[1] != self.input_dim or self.X_test.shape[1] != self.input_dim:
            raise ValueError(f"Task {self.task_name}: port dimension mismatch with input_dim {self.input_dim}")
        if self.y_train.dtype != torch.long or self.y_test.dtype != torch.long:
            raise ValueError(f"Task {self.task_name}: target labels must be torch.long")


def _min_max_scale_optical(
    x_train: np.ndarray,
    x_test: np.ndarray,
    p_min: float = 0.2,
    p_max: float = 4.0,
    eps: float = 1e-8,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Per-feature min-max scale to absolute optical power [p_min, p_max] mW,
    followed by electric field amplitude conversion E = sqrt(P).
    Preserves absolute geometric scale (prevents Iris Class 1 & 2 dimensional collapse).
    """
    min_val = x_train.min(axis=0, keepdims=True)
    max_val = x_train.max(axis=0, keepdims=True)
    denom = np.maximum(eps, max_val - min_val)

    p_train = np.clip((x_train - min_val) / denom * (p_max - p_min) + p_min, p_min, None)
    p_test = np.clip((x_test - min_val) / denom * (p_max - p_min) + p_min, p_min, None)

    e_train = np.sqrt(p_train)
    e_test = np.sqrt(p_test)

    return torch.tensor(e_train, dtype=torch.float32), torch.tensor(e_test, dtype=torch.float32)


def get_iris_task(seed: int = 42, p_total: float = 16.0) -> TaskBundle:
    """
    Iris 3-class biological classification task (N=4 ports).

    Native 4 continuous features (sepal/petal length and width) 1:1 aligned
    with 4 optical waveguides, scaled with constant total optical power P0 = 16.0 mW.
    """
    data = load_iris()
    X = data.data
    y = data.target

    X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
        X, y, test_size=30, random_state=seed, stratify=y
    )

    X_train, X_test = _min_max_scale_optical(X_train_np, X_test_np, p_total=p_total)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    return TaskBundle(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        input_dim=4,
        num_classes=3,
        task_name="iris",
    )


def get_xor_task(seed: int = 42, total_power: float = 10.0) -> TaskBundle:
    """
    XOR 4-quadrant non-linear decision boundary task (N=4 ports).

    Generates 160 samples (128 train / 32 test) with 2 classes.
    2D inputs (x1, x2) in [-1, 1]^2 are encoded into 4 optical waveguides
    using dual-rail power allocation with constant total injection P0 = 10.0 mW:
        p0 = (P0 / 4) * (1 + x1)
        p1 = (P0 / 4) * (1 - x1)
        p2 = (P0 / 4) * (1 + x2)
        p3 = (P0 / 4) * (1 - x2)
    """
    rng = np.random.RandomState(seed)
    samples_per_quad = 40  # 4 * 40 = 160 total samples

    quads = [
        (1.0, 1.0, 1),    # Q1: x1 > 0, x2 > 0 -> class 1
        (-1.0, 1.0, 0),   # Q2: x1 < 0, x2 > 0 -> class 0
        (-1.0, -1.0, 1),  # Q3: x1 < 0, x2 < 0 -> class 1
        (1.0, -1.0, 0),   # Q4: x1 > 0, x2 < 0 -> class 0
    ]

    x1_list, x2_list, y_list = [], [], []
    for s1, s2, label in quads:
        # Generate samples strictly away from coordinate axes to avoid boundary ambiguity
        u1 = rng.uniform(0.1, 0.95, size=samples_per_quad) * s1
        u2 = rng.uniform(0.1, 0.95, size=samples_per_quad) * s2
        x1_list.append(u1)
        x2_list.append(u2)
        y_list.append(np.full(samples_per_quad, label, dtype=np.int64))

    x1_arr = np.concatenate(x1_list)
    x2_arr = np.concatenate(x2_list)
    y_arr = np.concatenate(y_list)

    # 4-port dual rail encoding with electric field amplitude E = sqrt(P)
    p_unit = total_power / 4.0
    p0 = p_unit * (1.0 + x1_arr)
    p1 = p_unit * (1.0 - x1_arr)
    p2 = p_unit * (1.0 + x2_arr)
    p3 = p_unit * (1.0 - x2_arr)
    X_4ports = np.sqrt(np.clip(np.column_stack([p0, p1, p2, p3]), 1e-8, None))

    X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
        X_4ports, y_arr, test_size=32, random_state=seed, stratify=y_arr
    )

    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    X_test = torch.tensor(X_test_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    return TaskBundle(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        input_dim=4,
        num_classes=2,
        task_name="xor",
    )


def get_digits8_task(seed: int = 42, p_total: float = 16.0) -> TaskBundle:
    """
    Digits-8 handwritten digit classification task (N=8 ports).

    Filters digits 0, 1, 2, 3 (4 classes, ~720 samples).
    Images are pooled to 8 continuous dimensions (2x4 spatial grid)
    and scaled with constant total optical power P0 = 16.0 mW.
    """
    data = load_digits()
    mask = data.target < 4
    X_raw = data.data[mask]
    y_raw = data.target[mask]

    X_t = torch.tensor(X_raw, dtype=torch.float32).reshape(-1, 1, 8, 8)
    X_8 = F.adaptive_avg_pool2d(X_t, (2, 4)).reshape(-1, 8).numpy()

    X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
        X_8, y_raw, test_size=0.2, random_state=seed, stratify=y_raw
    )

    X_train, X_test = _min_max_scale_optical(X_train_np, X_test_np, p_total=p_total)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    return TaskBundle(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        input_dim=8,
        num_classes=4,
        task_name="digits8",
    )


def get_digits16_task(seed: int = 42, p_total: float = 16.0) -> TaskBundle:
    """
    Digits-16 handwritten digit classification task (N=16 ports).

    Filters digits 0, 1, 2, 3 (4 classes, ~720 samples).
    Images are pooled to 16 continuous dimensions (4x4 spatial grid)
    and scaled with constant total optical power P0 = 16.0 mW.
    """
    data = load_digits()
    mask = data.target < 4
    X_raw = data.data[mask]
    y_raw = data.target[mask]

    X_t = torch.tensor(X_raw, dtype=torch.float32).reshape(-1, 1, 8, 8)
    X_16 = F.adaptive_avg_pool2d(X_t, (4, 4)).reshape(-1, 16).numpy()

    X_train_np, X_test_np, y_train_np, y_test_np = train_test_split(
        X_16, y_raw, test_size=0.2, random_state=seed, stratify=y_raw
    )

    X_train, X_test = _min_max_scale_optical(X_train_np, X_test_np, p_total=p_total)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    y_test = torch.tensor(y_test_np, dtype=torch.long)

    return TaskBundle(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        input_dim=16,
        num_classes=4,
        task_name="digits16",
    )


def build_optical_classifier(
    num_ports: int,
    num_classes: int,
    depth: int = 2,
    topology: str = "clements",
    crosstalk_factor: float = 0.0,
    layer_loss_db: float = 0.0,
    cascaded_loss: bool = False,
    backward_type: Union[BackwardType, str] = BackwardType.DEFAULT,
    phase_noise_std: float = 0.0,
    noise_aware_training: bool = False,
    eo_alpha: float = 0.1,
    eo_g: Optional[float] = 1.5,
    eo_phi_b: Optional[float] = 0.5,
) -> OpticalNN:
    """
    Construct standardized optical classification model supporting:
      - topology="clements": Unitary MZI Mesh (ClementsMesh)
      - topology="fc_array": Non-unitary Fully-Connected MZM Array (FCArray)
    """
    bwd_str = backward_type.value if isinstance(backward_type, BackwardType) else backward_type
    topo = topology.lower().strip()
    if topo not in ("clements", "fc_array"):
        raise ValueError(f"Unsupported topology: {topology}. Choose from 'clements', 'fc_array'.")

    if topo == "fc_array":
        # Adaptively scale electro-optic gain g to avoid chaotic non-linear phase wrap-around
        # caused by constructive power summation across N input channels in FCArray.
        eff_g = eo_g if (eo_g is not None and eo_g != 1.5) else (1.5 / max(1, num_ports))

        if depth == 1:
            layer = FCArray(
                in_dim=num_ports,
                out_dim=num_classes,
                phase_noise_std=phase_noise_std,
                noise_aware_training=noise_aware_training,
                backward_type=bwd_str,
                insertion_loss_db=layer_loss_db,
                thermal_crosstalk_coeff=crosstalk_factor,
            )
            return OpticalNN(layer, AbsSquared())

        layer1 = FCArray(
            in_dim=num_ports,
            out_dim=num_ports,
            phase_noise_std=phase_noise_std,
            noise_aware_training=noise_aware_training,
            backward_type=bwd_str,
            insertion_loss_db=layer_loss_db,
            thermal_crosstalk_coeff=crosstalk_factor,
        )
        if eff_g is not None and eo_phi_b is not None:
            eo = ElectroOpticActivation(alpha=eo_alpha, g=eff_g, phi_b=eo_phi_b)
        else:
            eo = ElectroOpticActivation(alpha=eo_alpha)
        layer2 = FCArray(
            in_dim=num_ports,
            out_dim=num_classes,
            phase_noise_std=phase_noise_std,
            noise_aware_training=noise_aware_training,
            backward_type=bwd_str,
            insertion_loss_db=layer_loss_db,
            thermal_crosstalk_coeff=crosstalk_factor,
        )
        return OpticalNN(layer1, eo, layer2, AbsSquared())

    out_slice = slice(0, num_classes) if num_classes < num_ports else None

    if depth == 1:
        mesh = ClementsMesh(
            L=num_ports,
            output_ports=out_slice,
            phase_noise_std=phase_noise_std,
            noise_aware_training=noise_aware_training,
            backward_type=bwd_str,
            insertion_loss_db=layer_loss_db,
            thermal_crosstalk_coeff=crosstalk_factor,
        )
        return OpticalNN(mesh, AbsSquared())

    mesh1 = ClementsMesh(
        L=num_ports,
        output_ports=None,
        phase_noise_std=phase_noise_std,
        noise_aware_training=noise_aware_training,
        backward_type=bwd_str,
        insertion_loss_db=layer_loss_db,
        thermal_crosstalk_coeff=crosstalk_factor,
    )
    if eo_g is not None and eo_phi_b is not None:
        eo = ElectroOpticActivation(alpha=eo_alpha, g=eo_g, phi_b=eo_phi_b)
    else:
        eo = ElectroOpticActivation(alpha=eo_alpha)
    mesh2 = ClementsMesh(
        L=num_ports,
        output_ports=out_slice,
        phase_noise_std=phase_noise_std,
        noise_aware_training=noise_aware_training,
        backward_type=bwd_str,
        insertion_loss_db=layer_loss_db,
        thermal_crosstalk_coeff=crosstalk_factor,
    )
    return OpticalNN(mesh1, eo, mesh2, AbsSquared())


@dataclass
class MethodEntry:
    """Descriptor for one differentiation strategy in the benchmark suite."""

    name: str
    model: OpticalNN
    differentiator: Differentiator
    pass_tracker: OpticalPassTracker

    def __iter__(self):
        """Allows unpacking as (model, differentiator, method_name)."""
        yield self.model
        yield self.differentiator
        yield self.name


def set_model_backward_type(
    model: torch.nn.Module,
    backward_type: Union[BackwardType, str],
) -> None:
    """Sets backward_type on all optical mesh and array core modules in the model and clears caches."""
    bwd_str = backward_type.value if isinstance(backward_type, BackwardType) else backward_type
    for m in model.modules():
        if isinstance(m, CoreLayer):
            m.backward_type = bwd_str
            m.invalidate_cache()


def build_method_suite(
    num_ports: int,
    num_classes: int,
    depth: int = 2,
    topology: str = "clements",
    crosstalk_factor: float = 0.0,
    layer_loss_db: float = 0.0,
    simulator: Optional[Simulator] = None,
    seed: int = 42,
    spsa_samples: int = 8,
    include_legacy: bool = False,
    include_noisy_ps: bool = False,
) -> Dict[str, MethodEntry]:
    """
    Builds homogeneous model instances for hardware-implementable training paradigms.
    All models share the exact same initial parameter weights snapshot.

    Standard v3 Paradigms:
      - P1 (in_silico_transfer): Offline digital twin Autograd training, direct transfer to chip
      - P2 (in_situ_adjoint): All-optical in-situ adjoint field propagation (Scheme A)
      - P3 (async_hybrid): Accelerated dual-gradient asynchronous hybrid training
      - P4 (physical_bernoulli): Multi-sample in-situ stochastic perturbation (SPSA) with CRN
    """
    torch.manual_seed(seed)
    base_model = build_optical_classifier(
        num_ports=num_ports,
        num_classes=num_classes,
        depth=depth,
        topology=topology,
        crosstalk_factor=crosstalk_factor,
        layer_loss_db=layer_loss_db,
        backward_type=BackwardType.DEFAULT,
    )
    initial_state_dict = copy.deepcopy(base_model.state_dict())

    def _clone_model(bwd_type: BackwardType) -> OpticalNN:
        m = build_optical_classifier(
            num_ports=num_ports,
            num_classes=num_classes,
            depth=depth,
            topology=topology,
            crosstalk_factor=crosstalk_factor,
            layer_loss_db=layer_loss_db,
            backward_type=bwd_type,
        )
        m.load_state_dict(copy.deepcopy(initial_state_dict))
        return m

    sim = simulator if simulator is not None else Simulator(auto_gain=True, normalize=True)

    suite: Dict[str, MethodEntry] = {}

    # P1: In-Silico Transfer (Zero-Shot / Offline Digital Twin)
    m_transfer = _clone_model(BackwardType.DEFAULT)
    suite["in_silico_transfer"] = MethodEntry(
        name="in_silico_transfer",
        model=m_transfer,
        differentiator=AutogradDifferentiator(),
        pass_tracker=OpticalPassTracker(),
    )

    # P2: In-Situ Adjoint (All-Optical Reciprocity + Scheme A coherent noise injection)
    m_in_situ_adj = _clone_model(BackwardType.ADJOINT_VARIANT)
    suite["in_situ_adjoint"] = MethodEntry(
        name="in_situ_adjoint",
        model=m_in_situ_adj,
        differentiator=InSituAdjointDifferentiator(simulator=sim),
        pass_tracker=OpticalPassTracker(),
    )

    # P3: Async-Hybrid (Dual-gradient output fusion, 1 optical pass/step)
    m_async_hybrid = _clone_model(BackwardType.ADJOINT_VARIANT)
    suite["async_hybrid"] = MethodEntry(
        name="async_hybrid",
        model=m_async_hybrid,
        differentiator=AsyncHybridDifferentiator(simulator=sim),
        pass_tracker=OpticalPassTracker(),
    )

    # P4: PhysicalBernoulli (100% Model-free multi-K SPSA with in-step CRN)
    m_phys_bernoulli = _clone_model(BackwardType.DEFAULT)
    suite["physical_bernoulli"] = MethodEntry(
        name="physical_bernoulli",
        model=m_phys_bernoulli,
        differentiator=MultiSampleBernoulliDifferentiator(
            samples=spsa_samples,
            step_size=0.05,
            simulator=sim,
            crn=True,
        ),
        pass_tracker=OpticalPassTracker(),
    )

    # Standard digital reference baselines for comparison & backward compatibility
    suite["default"] = suite["in_silico_transfer"]
    m_adjoint = _clone_model(BackwardType.ADJOINT_VARIANT)
    suite["adjoint"] = MethodEntry(
        name="adjoint",
        model=m_adjoint,
        differentiator=AutogradDifferentiator(),
        pass_tracker=OpticalPassTracker(),
    )

    if include_legacy:
        # Legacy/ideal baselines for comparison
        m_bernoulli = _clone_model(BackwardType.DEFAULT)
        suite["bernoulli"] = MethodEntry(
            name="bernoulli",
            model=m_bernoulli,
            differentiator=MultiSampleBernoulliDifferentiator(samples=spsa_samples, step_size=0.05, simulator=None),
            pass_tracker=OpticalPassTracker(),
        )
        m_ps_op = _clone_model(BackwardType.PARAMETER_SHIFT)
        suite["param_shift_op"] = MethodEntry(
            name="param_shift_op",
            model=m_ps_op,
            differentiator=AutogradDifferentiator(),
            pass_tracker=OpticalPassTracker(),
        )

    # Optional M3c: NoisyParameterShift (Hardware-in-the-loop chain-rule ParameterShift)
    if include_noisy_ps:
        m_noisy_ps = _clone_model(BackwardType.DEFAULT)
        suite["noisy_param_shift"] = MethodEntry(
            name="noisy_param_shift",
            model=m_noisy_ps,
            differentiator=NoisyParameterShiftDifferentiator(simulator=sim),
            pass_tracker=OpticalPassTracker(),
        )

    return suite
