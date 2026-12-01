# ioptics

`ioptics` is a PyTorch-based framework for integrated optical neural networks.
It provides optical components, mesh/array layers, differentiators, and a hardware-aware simulator.

## Installation

From source:

```bash
pip install .
```

For development (editable install + dev dependencies):

```bash
pip install -e ".[dev]"
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import torch
import ioptics as iop

# Build a small optical model
model = iop.OpticalNN(
    iop.ClementsMesh(4),
    iop.AbsSquared(),
)

x = torch.randn(8, 4, dtype=torch.complex64)
y = model(x)
print("Model output shape:", y.shape)

# Optional: run hardware-aware simulation
sim = iop.Simulator(profile=iop.HardwareProfile.LAB.value)
y_sim = sim.run(
    x,
    model,
    mode=iop.ExecutionMode.STOCHASTIC.value,
    seed=42,
    output_domain=iop.OutputDomain.POWER.value,
)
print("Sim output shape:", y_sim.shape)
```

## Run Tests

```bash
pytest tests/
```

## Reproducing Benchmarks and Figures

To run the hardware-aware training benchmark suite (static mismatch, dynamic laser noise, ADC quantization, hyperparameter sensitivity, and cross-topology universality):

```bash
python benchmarks/benchmark_training_methods.py
```

Sample benchmark output files are provided in `benchmarks/results_v3/*.json` (and `benchmarks/baseline_results.json`). To regenerate the publication vector PDF figures directly from these outputs:

```bash
python benchmarks/plot_benchmark_results.py
```

Generated figures are written to `benchmarks/results_v3/plots/` by default (or specify a custom directory via `--output-dir`).

## Repository Layout

- `ioptics/` — core package (components, layers, models, differentiators, simulator)
- `benchmarks/` — benchmark suites (`benchmark_baseline.py`, `benchmark_training_methods.py`), plotting script (`plot_benchmark_results.py`), and sample benchmark outputs (`results_v3/*.json`)
- `tests/` — unit and regression tests
- `examples/` — notebooks demonstrating typical workflows

## License

This project is licensed under the Apache License 2.0. See the `LICENSE` file for details.
