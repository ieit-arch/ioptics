"""
Automated Academic-Grade Visualization Pipeline for ioptics Benchmarks.

Parses JSON results from benchmarks/results/ and produces 4 publication-quality
figures saved to benchmarks/results/plots/:
  1. fig1_scalability_and_fidelity.png
     - Panel A: Operator Step Latency Scaling vs. Port Count N
     - Panel B: Bernoulli SPSA Gradient Cosine Similarity vs. Sample Count K
  2. fig2_three_axis_convergence.png
     - 3-Axis Classification Convergence:
       Panel A: Accuracy vs. Epochs
       Panel B: Accuracy vs. Wall-clock Time (s)
       Panel C: Accuracy vs. Optical Forward Passes
  3. fig3_thermal_crosstalk_robustness.png
     - Classification Accuracy and Retention under Spatial Thermal Crosstalk (Paradigms A, B, C)
  4. fig4_adc_quantization_heatmap.png
     - 2D Heatmap of ADC Bit Depth vs. Perturbation Step Size
"""

from typing import Any, Dict, List, Optional
import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Global Style & Color Configurations (dataviz compliant)
# ---------------------------------------------------------------------------

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial", "Liberation Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9,
    "figure.titlesize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "grid.color": "#CBD5E1",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.8,
    "lines.markersize": 6.5,
})

METHOD_COLORS: Dict[str, str] = {
    "default": "#1F77B4",             # Classic Deep Blue
    "adjoint": "#2CA02C",             # Forest Green
    "param_shift_op": "#17BECF",      # Cyan/Teal
    "async_hybrid": "#FF7F0E",        # Vibrant Amber (Single Primary Hybrid Method)
    "bernoulli": "#9467BD",           # Muted Purple
    "physical_bernoulli": "#D62728",  # Crimson Red
}

METHOD_LABELS: Dict[str, str] = {
    "default": "Default (Autograd)",
    "adjoint": "Adjoint (All-Optical)",
    "param_shift_op": "ParamShift (Op-Level)",
    "async_hybrid": "Async-Hybrid (Dual-Grad)",
    "bernoulli": "Bernoulli (Ideal SPSA)",
    "physical_bernoulli": "PhysicalBernoulli (In-Situ SPSA)",
}

METHOD_MARKERS: Dict[str, str] = {
    "default": "o",
    "adjoint": "s",
    "param_shift_op": "^",
    "async_hybrid": "D",
    "bernoulli": "v",
    "physical_bernoulli": "P",
}

# ---------------------------------------------------------------------------
# V3 Standard Hardware Paradigms Palette (Consistent Across All 4 Figures)
# ---------------------------------------------------------------------------

PARADIGM_COLORS: Dict[str, str] = {
    "in_silico_transfer": "#64748B",   # Slate Grey (Baseline Reference)
    "in_situ_adjoint": "#1F77B4",      # Classic Deep Blue
    "async_hybrid": "#2CA02C",         # Forest Green
    "physical_bernoulli": "#FF7F0E",   # Vibrant Amber
}

PARADIGM_LABELS: Dict[str, str] = {
    "in_silico_transfer": "In-Silico Transfer (0x)",
    "in_situ_adjoint": "In-Situ Adjoint (2x)",
    "async_hybrid": "Async-Hybrid (1x)",
    "physical_bernoulli": "PhysicalBernoulli (SPSA)",
}

PARADIGM_MARKERS: Dict[str, str] = {
    "in_silico_transfer": "o",
    "in_situ_adjoint": "s",
    "async_hybrid": "D",
    "physical_bernoulli": "^",
}

PARADIGM_LINESTYLES: Dict[str, str] = {
    "in_silico_transfer": "--",
    "in_situ_adjoint": "-",
    "async_hybrid": "-",
    "physical_bernoulli": "-",
}


# ---------------------------------------------------------------------------
# Figure 1: Scalability and Gradient Fidelity
# ---------------------------------------------------------------------------

def plot_fig1_scalability_and_fidelity(
    level1_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    Fig 1:
      Panel A: Latency (ms) vs. Port Count N (Batch=1)
      Panel B: Bernoulli Cosine Similarity vs. Number of Perturbation Samples K
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # --- Panel A: Scalability Latency vs. N ---
    sc_data = level1_data.get("scalability_latency", {})
    # Extract available N values
    n_keys = sorted([k for k in sc_data.keys() if k.startswith("N_")], key=lambda x: int(x.split("_")[1]))
    n_values = [int(k.split("_")[1]) for k in n_keys]

    for m_key, color in METHOD_COLORS.items():
        latencies = []
        valid_ns = []
        for n_k, n_val in zip(n_keys, n_values):
            b_dict = sc_data[n_k].get("B_1", {})
            m_info = b_dict.get(m_key)
            if m_info and not m_info.get("skipped") and m_info.get("median_ms") is not None:
                latencies.append(m_info["median_ms"])
                valid_ns.append(n_val)

        if valid_ns:
            ax1.plot(
                valid_ns,
                latencies,
                label=METHOD_LABELS.get(m_key, m_key),
                color=color,
                marker=METHOD_MARKERS.get(m_key, "o"),
            )

    ax1.set_xlabel("Optical Waveguide Port Dimension $N$")
    ax1.set_ylabel("Step Execution Latency (ms)")
    ax1.set_title("(a) Step Latency Scaling vs. Port Count $N$ (Batch=1)")
    ax1.set_xticks(n_values)
    ax1.set_yscale("log")
    ax1.legend(frameon=True, framealpha=0.9, loc="upper left")

    # --- Panel B: Bernoulli Gradient Cosine Similarity ---
    fid_data = level1_data.get("gradient_fidelity", {})
    b_sweep = fid_data.get("bernoulli_sweep", {})

    # Extract steps and sample counts
    step_keys = sorted(b_sweep.keys(), key=lambda x: float(x.split("_")[1]))
    step_colors = ["#4A90E2", "#E67E22", "#27AE60", "#8E44AD", "#C0392B"]

    if step_keys:
        first_step = b_sweep[step_keys[0]]
        sample_keys = sorted(first_step.keys(), key=lambda x: int(x.split("_")[1]))
        sample_vals = [int(x.split("_")[1]) for x in sample_keys]

        for s_idx, s_key in enumerate(step_keys):
            step_val = float(s_key.split("_")[1])
            c_sims = []
            for k_key in sample_keys:
                item = b_sweep[s_key].get(k_key, {})
                c_sims.append(item.get("cosine_similarity_mean", 0.0))

            color = step_colors[s_idx % len(step_colors)]
            ax2.plot(
                sample_vals,
                c_sims,
                label=f"Step $\\Delta = {step_val}$",
                color=color,
                marker="o",
                linewidth=1.8,
            )

        ax2.set_xlabel("Perturbation Averaging Samples $K$")
        ax2.set_ylabel("Cosine Similarity vs. Autograd Ref")
        ax2.set_title("(b) Bernoulli Gradient Fidelity vs. Samples $K$")
        ax2.set_xticks(sample_vals)
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(frameon=True, framealpha=0.9, loc="lower right")
    else:
        ax2.text(0.5, 0.5, "No Bernoulli Sweep Data Available", ha="center", va="center")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved Figure 1: {output_path}")


# ---------------------------------------------------------------------------
# Figure 2: Three-Axis Convergence
# ---------------------------------------------------------------------------

def plot_fig2_three_axis_convergence(
    level2_data: Dict[str, Any],
    output_path: Path,
    task_name: Optional[str] = None,
) -> None:
    """
    Fig 2:
      Panel A: Test Accuracy (%) vs. Epochs
      Panel B: Test Accuracy (%) vs. Wall-clock Time (s)
      Panel C: Test Accuracy (%) vs. Cumulative Optical Forward Passes
    """
    if not level2_data:
        print("[!] No Level 2 data available to plot Fig 2.")
        return

    # Select representative task (prefer 'digits16' as primary showcase, then 'iris' or first available)
    if task_name is None:
        if "digits16" in level2_data:
            task_name = "digits16"
        elif "iris" in level2_data:
            task_name = "iris"
        else:
            task_name = list(level2_data.keys())[0]

    t_data = level2_data.get(task_name, {})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.4))

    for m_key, color in METHOD_COLORS.items():
        if m_key not in t_data:
            continue
        m_res = t_data[m_key]
        if m_res.get("skipped"):
            continue

        history = m_res.get("history", [])
        if not history:
            continue

        epochs = [h["epoch"] for h in history]
        accs = [h.get("test_accuracy_mean", h.get("test_accuracy", 0.0)) for h in history]
        acc_stds = [h.get("test_accuracy_std", 0.0) for h in history]
        times = [h["wall_time_sec"] for h in history]
        passes = [h["cumulative_optical_passes"] for h in history]

        marker = METHOD_MARKERS.get(m_key, "o")
        label = METHOD_LABELS.get(m_key, m_key)

        # Panel A: Acc vs. Epochs (with shaded error bands if multi-seed)
        ax1.plot(epochs, accs, label=label, color=color, marker=marker)
        if any(s > 0 for s in acc_stds):
            arr_accs = np.array(accs)
            arr_stds = np.array(acc_stds)
            ax1.fill_between(
                epochs,
                np.clip(arr_accs - arr_stds, 0, 100),
                np.clip(arr_accs + arr_stds, 0, 100),
                color=color,
                alpha=0.15,
            )

        # Panel B: Acc vs. Time (s)
        ax2.plot(times, accs, label=label, color=color, marker=marker)

        # Panel C: Acc vs. Optical Passes
        ax3.plot(passes, accs, label=label, color=color, marker=marker)

    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title(f"(a) Accuracy vs. Epochs [{task_name.upper()}]")
    ax1.set_ylim(0, 105)
    ax1.legend(frameon=True, framealpha=0.9, loc="lower right")

    ax2.set_xlabel("Wall-Clock Time (s)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title(f"(b) Accuracy vs. Wall-Clock Time [{task_name.upper()}]")
    ax2.set_ylim(0, 105)

    ax3.set_xlabel("Cumulative Optical Forward Passes")
    ax3.set_ylabel("Test Accuracy (%)")
    ax3.set_title(f"(c) Accuracy vs. Optical Passes [{task_name.upper()}]")
    ax3.set_xscale("log")
    ax3.set_ylim(0, 105)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved Figure 2: {output_path}")


# ---------------------------------------------------------------------------
# Figure 3: Thermal Crosstalk Robustness
# ---------------------------------------------------------------------------

def plot_fig3_thermal_crosstalk_robustness(
    level3_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    Fig 3:
      Panel A: Absolute Test Accuracy (%) across Paradigms A, B, C vs. Alpha
      Panel B: Accuracy Retention (%) vs. Alpha
      Panel C: M3c (NoisyParameterShift) vs. M5 (PhysicalBernoulli) in Hardware Noise
    """
    tc_data = level3_data.get("thermal_crosstalk_robustness", {})
    sweep = tc_data.get("sweep", {})
    noisy_compare = level3_data.get("noisy_param_shift_vs_bernoulli", {})

    if not sweep:
        print("[!] No Thermal Crosstalk data available for Fig 3.")
        return

    alphas = []
    acc_A = []
    acc_B = []
    acc_C = []
    ret_A = []
    ret_B = []
    ret_C = []

    for a_key in sorted(sweep.keys(), key=lambda x: float(sweep[x]["alpha"])):
        item = sweep[a_key]
        alphas.append(item["alpha"])
        acc_A.append(item["paradigm_A_accuracy"])
        acc_B.append(item["paradigm_B_accuracy"])
        acc_C.append(item["paradigm_C_accuracy"])
        ret_A.append(item["paradigm_A_retention"] * 100.0)
        ret_B.append(item["paradigm_B_retention"] * 100.0)
        ret_C.append(item["paradigm_C_retention"] * 100.0)

    # 3-panel figure if noisy_compare exists, else 2-panel
    has_noisy = bool(noisy_compare)
    fig_cols = 3 if has_noisy else 2
    fig_width = 16.5 if has_noisy else 11.5
    fig, axes = plt.subplots(1, fig_cols, figsize=(fig_width, 4.6))
    ax1, ax2 = axes[0], axes[1]

    pA_color = "#E74C3C"  # Coral Red (Blind deploy)
    pB_color = "#2980B9"  # Royal Blue (Aware calibrate)
    pC_color = "#27AE60"  # Emerald Green (In-situ tuning)

    # Panel A: Absolute Accuracy
    ax1.plot(alphas, acc_A, label="Paradigm A: Offline Blind Deploy", color=pA_color, marker="o", linestyle="--")
    ax1.plot(alphas, acc_B, label="Paradigm B: Crosstalk-Aware In-Silico", color=pB_color, marker="s", linestyle="-")
    ax1.plot(alphas, acc_C, label="Paradigm C: Model-Free In-Situ Tuning", color=pC_color, marker="^", linestyle="-.")

    ax1.set_xlabel("Thermal Crosstalk Coefficient $\\alpha$")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("(a) Accuracy vs. Crosstalk $\\alpha$")
    ax1.set_ylim(0, 105)
    ax1.legend(frameon=True, framealpha=0.9, loc="lower left")

    # Panel B: Retention Ratio
    ax2.plot(alphas, ret_A, label="Paradigm A (Blind)", color=pA_color, marker="o", linestyle="--")
    ax2.plot(alphas, ret_B, label="Paradigm B (Aware)", color=pB_color, marker="s", linestyle="-")
    ax2.plot(alphas, ret_C, label="Paradigm C (In-situ)", color=pC_color, marker="^", linestyle="-.")

    ax2.axhline(100.0, color="#7F8C8D", linestyle=":", label="100% Ideal Reference")
    ax2.set_xlabel("Thermal Crosstalk Coefficient $\\alpha$")
    ax2.set_ylabel("Accuracy Retention (%)")
    ax2.set_title("(b) Retention vs. Clean Model")
    ax2.legend(frameon=True, framealpha=0.9, loc="lower left")

    # Panel C: NoisyPS vs PhysicalBernoulli Bar Comparison
    if has_noisy:
        ax3 = axes[2]
        m_keys = ["noisy_param_shift", "physical_bernoulli"]
        bar_labels = ["NoisyPS (M3c)", "PhysBern (M5)"]
        bar_colors = ["#FF7F0E", "#D62728"]
        acc_vals = [noisy_compare.get(k, {}).get("final_test_accuracy", 0.0) for k in m_keys]
        passes_vals = [noisy_compare.get(k, {}).get("total_optical_passes", 0) for k in m_keys]

        x_indices = np.arange(len(bar_labels))
        bars = ax3.bar(x_indices, acc_vals, width=0.45, color=bar_colors, alpha=0.85, edgecolor="#334155")
        ax3.set_xticks(x_indices)
        ax3.set_xticklabels(bar_labels)
        ax3.set_ylabel("Final Test Accuracy (%)")
        ax3.set_ylim(0, 105)
        ax3.set_title("(c) In-Situ Tuning under Hardware Noise (LAB)")

        for b_idx, (bar, p_val) in enumerate(zip(bars, passes_vals)):
            height = bar.get_height()
            ax3.annotate(
                f"{height:.1f}%\n({p_val} passes)",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved Figure 3: {output_path}")


# ---------------------------------------------------------------------------
# Figure 4: ADC Quantization and Perturbation Heatmap
# ---------------------------------------------------------------------------

def plot_fig4_adc_quantization_heatmap(
    level3_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    Fig 4:
      2D Heatmap of ADC Bit Depth vs. Perturbation Step Size
    """
    adc_grid = level3_data.get("adc_quantization_grid", {})
    if not adc_grid:
        print("[!] No ADC Quantization Grid data available for Fig 4.")
        return

    # Extract unique bits and steps
    bit_keys = sorted(adc_grid.keys(), key=lambda x: int(x.split("_")[1]))
    bits_list = [int(k.split("_")[1]) for k in bit_keys]

    first_b = adc_grid[bit_keys[0]]
    step_keys = sorted(first_b.keys(), key=lambda x: float(x.split("_")[1]))
    steps_list = [float(k.split("_")[1]) for k in step_keys]

    matrix = np.zeros((len(bits_list), len(steps_list)))

    for r_idx, b_k in enumerate(bit_keys):
        for c_idx, s_k in enumerate(step_keys):
            item = adc_grid[b_k].get(s_k, {})
            matrix[r_idx, c_idx] = item.get("test_accuracy", 0.0)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    # Reverse rows so higher bit depth is at the top
    matrix_disp = matrix[::-1, :]
    bits_disp = bits_list[::-1]

    im = ax.imshow(
        matrix_disp,
        cmap="Blues",
        aspect="auto",
        vmin=0.0,
        vmax=100.0,
        origin="upper",
    )

    # Set axis ticks and labels
    ax.set_xticks(range(len(steps_list)))
    ax.set_xticklabels([f"{s:g}" for s in steps_list])
    ax.set_yticks(range(len(bits_disp)))
    ax.set_yticklabels([f"{b} bits" for b in bits_disp])

    ax.set_xlabel("Perturbation Step Size $\\Delta$ (rad)")
    ax.set_ylabel("ADC Quantization Resolution")
    ax.set_title("In-Situ Classification Accuracy vs. ADC Resolution & Step Size")

    # Annotate cell values with high contrast ink
    for r in range(len(bits_disp)):
        for c in range(len(steps_list)):
            val = matrix_disp[r, c]
            text_color = "#FFFFFF" if val > 65.0 else "#0F172A"
            ax.text(
                c,
                r,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="bold",
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Test Accuracy (%)")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved Figure 4: {output_path}")


# ---------------------------------------------------------------------------
# V3 Core Noise Sensitivity Figures
# ---------------------------------------------------------------------------

def plot_v3_fig1_static_mismatch_sensitivity(
    exp1_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    V3 Figure 1: Static Model Mismatch Sensitivity.
      - Panel (a): Fabrication Phase Noise Scan (sigma_fab rad)
      - Panel (b): Spatial Thermal Crosstalk Scan (alpha)
    """
    fab_data = exp1_data.get("fabrication_phase_noise_sweep", {})
    xtalk_data = exp1_data.get("thermal_crosstalk_sweep", {})
    ideal_acc = exp1_data.get("ideal_pretrained_accuracy", 93.3)

    if not fab_data or not xtalk_data:
        print("[!] Missing Experiment 1 data for Figure 1.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # --- Panel (a): Fabrication phase noise ---
    sigma_keys = sorted(fab_data.keys(), key=lambda x: float(fab_data[x]["sigma_fab"]))
    sigmas = [float(fab_data[k]["sigma_fab"]) for k in sigma_keys]

    for p_key, color in PARADIGM_COLORS.items():
        accs = [fab_data[k]["methods"].get(p_key, {}).get("test_accuracy", np.nan) for k in sigma_keys]
        ax1.plot(
            sigmas,
            accs,
            label=PARADIGM_LABELS.get(p_key, p_key),
            color=color,
            marker=PARADIGM_MARKERS.get(p_key, "o"),
            linestyle=PARADIGM_LINESTYLES.get(p_key, "-"),
            linewidth=2.0,
        )

    ax1.axhline(ideal_acc, color="#94A3B8", linestyle=":", linewidth=1.5, label=f"Ideal Digital Ceiling ({ideal_acc:.1f}%)")
    ax1.set_xlabel("Fabrication Phase Noise Standard Deviation $\\sigma_{\\mathrm{fab}}$ (rad)")
    ax1.set_ylabel("Test Accuracy (%)")
    ax1.set_title("(a) Fabrication Phase Noise Sensitivity (Post-Calib)")
    ax1.set_ylim(20, 102)
    ax1.legend(frameon=True, framealpha=0.9, loc="lower left")

    # --- Panel (b): Spatial thermal crosstalk ---
    alpha_keys = sorted(xtalk_data.keys(), key=lambda x: float(xtalk_data[x]["alpha"]))
    alphas = [float(xtalk_data[k]["alpha"]) for k in alpha_keys]

    for p_key, color in PARADIGM_COLORS.items():
        accs = [xtalk_data[k]["methods"].get(p_key, {}).get("test_accuracy", np.nan) for k in alpha_keys]
        ax2.plot(
            alphas,
            accs,
            label=PARADIGM_LABELS.get(p_key, p_key),
            color=color,
            marker=PARADIGM_MARKERS.get(p_key, "o"),
            linestyle=PARADIGM_LINESTYLES.get(p_key, "-"),
            linewidth=2.0,
        )

    ax2.axhline(ideal_acc, color="#94A3B8", linestyle=":", linewidth=1.5, label=f"Ideal Digital Ceiling ({ideal_acc:.1f}%)")
    ax2.set_xlabel("Thermal Crosstalk Coupling Coefficient $\\alpha$")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("(b) Spatial Thermal Crosstalk Sensitivity (Post-Calib)")
    ax2.set_ylim(20, 102)
    ax2.legend(frameon=True, framealpha=0.9, loc="lower left")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved V3 Figure 1: {output_path}")


def plot_v3_fig2_dynamic_noise_sensitivity(
    exp2_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    V3 Figure 2: Dynamic Time-Varying Noise Sensitivity.
      - Panel (a): Optical Power & Detection SNR (Pin mW)
      - Panel (b): Laser Linewidth and RIN Degeneration
    """
    pwr_data = exp2_data.get("optical_power_sweep", {})
    rin_data = exp2_data.get("rin_linewidth_sweep", {})

    if not pwr_data or not rin_data:
        print("[!] Missing Experiment 2 data for Figure 2.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # --- Panel (a): Optical Power & Detection SNR ---
    p_keys = sorted(pwr_data.keys(), key=lambda x: float(pwr_data[x]["p_in_mw"]))
    p_vals = [float(pwr_data[k]["p_in_mw"]) for k in p_keys]

    for p_key, color in PARADIGM_COLORS.items():
        accs = [pwr_data[k]["methods"].get(p_key, {}).get("test_accuracy", np.nan) for k in p_keys]
        ax1.plot(
            p_vals,
            accs,
            label=PARADIGM_LABELS.get(p_key, p_key),
            color=color,
            marker=PARADIGM_MARKERS.get(p_key, "o"),
            linestyle=PARADIGM_LINESTYLES.get(p_key, "-"),
            linewidth=2.0,
        )

    ax1.set_xlabel("Total Optical Input Power $P_{\\mathrm{in}}$ (mW, Log Scale)")
    ax1.set_ylabel("Cold-Start Test Accuracy (%)")
    ax1.set_title("(a) Detection SNR Sensitivity vs. Optical Power $P_{\\mathrm{in}}$")
    ax1.set_xscale("log")
    ax1.set_ylim(20, 102)
    ax1.legend(frameon=True, framealpha=0.9, loc="lower right")

    # --- Panel (b): Laser Linewidth & RIN ---
    rin_keys = sorted(rin_data.keys(), key=lambda x: float(rin_data[x]["linewidth_hz"]))
    lw_vals = [float(rin_data[k]["linewidth_hz"]) / 1e3 for k in rin_keys]

    for p_key, color in PARADIGM_COLORS.items():
        accs = [rin_data[k]["methods"].get(p_key, {}).get("test_accuracy", np.nan) for k in rin_keys]
        ax2.plot(
            lw_vals,
            accs,
            label=PARADIGM_LABELS.get(p_key, p_key),
            color=color,
            marker=PARADIGM_MARKERS.get(p_key, "o"),
            linestyle=PARADIGM_LINESTYLES.get(p_key, "-"),
            linewidth=2.0,
        )

    ax2.set_xlabel("Laser Linewidth $\\Delta \\nu$ (kHz, Log Scale)")
    ax2.set_ylabel("Cold-Start Test Accuracy (%)")
    ax2.set_title("(b) Coherent Interference Blurring vs. Laser Linewidth")
    ax2.set_xscale("log")
    ax2.set_ylim(20, 102)
    ax2.legend(frameon=True, framealpha=0.9, loc="lower left")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved V3 Figure 2: {output_path}")


def plot_v3_fig3_quantization_and_cascaded_loss(
    exp3_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    V3 Figure 3: Low-Bit ADC Quantization Resolution (Auto-Gain OFF vs. Auto-Gain ON).
      - Panel (a): Fixed-Gain Receiver (Auto-Gain OFF, 3-12 bits)
      - Panel (b): Dynamic TIA Range Matching (Auto-Gain ON, 3-12 bits)
    """
    adc_off = exp3_data.get("adc_quantization_auto_gain_off", {})
    adc_on = exp3_data.get("adc_quantization_auto_gain_on", exp3_data.get("adc_quantization_sweep", {}))

    if not adc_off or not adc_on:
        # Fallback to legacy cascaded loss sweep if available
        loss_data = exp3_data.get("cascaded_loss_sweep", {})
        if adc_on and loss_data:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
            b_keys = sorted(adc_on.keys(), key=lambda x: int(adc_on[x]["bits"]))
            bits = [int(adc_on[k]["bits"]) for k in b_keys]
            for p_key, color in PARADIGM_COLORS.items():
                accs = [adc_on[k]["methods"].get(p_key, {}).get("test_accuracy", np.nan) for k in b_keys]
                ax1.plot(
                    bits,
                    accs,
                    label=PARADIGM_LABELS.get(p_key, p_key),
                    color=color,
                    marker=PARADIGM_MARKERS.get(p_key, "o"),
                    linestyle=PARADIGM_LINESTYLES.get(p_key, "-"),
                    linewidth=2.0,
                )
            ax1.set_xlabel("ADC Quantization Resolution (Bits)")
            ax1.set_ylabel("Test Accuracy (%)")
            ax1.set_title("(a) Performance vs. ADC Quantization Resolution")
            ax1.set_xticks(bits)
            ax1.set_ylim(0, 102)
            ax1.legend(frameon=True, framealpha=0.9, loc="lower right")

            l_keys = sorted(loss_data.keys(), key=lambda x: float(loss_data[x]["layer_loss_db"]))
            losses = [float(loss_data[k]["layer_loss_db"]) for k in l_keys]
            hyb_on = [loss_data[k]["auto_gain_on"].get("async_hybrid_acc", np.nan) for k in l_keys]
            hyb_off = [loss_data[k]["auto_gain_off"].get("async_hybrid_acc", np.nan) for k in l_keys]
            adj_on = [loss_data[k]["auto_gain_on"].get("in_situ_adjoint_acc", np.nan) for k in l_keys]
            adj_off = [loss_data[k]["auto_gain_off"].get("in_situ_adjoint_acc", np.nan) for k in l_keys]

            ax2.plot(losses, hyb_on, label="Async-Hybrid (Auto-Gain ON)", color="#2CA02C", marker="D", linewidth=2.2)
            ax2.plot(losses, hyb_off, label="Async-Hybrid (Auto-Gain OFF)", color="#2CA02C", marker="o", linestyle="--", alpha=0.7)
            ax2.fill_between(losses, hyb_off, hyb_on, color="#2CA02C", alpha=0.15)
            ax2.plot(losses, adj_on, label="In-Situ Adjoint (Auto-Gain ON)", color="#1F77B4", marker="s", linewidth=2.2)
            ax2.plot(losses, adj_off, label="In-Situ Adjoint (Auto-Gain OFF)", color="#1F77B4", marker="v", linestyle="--", alpha=0.7)
            ax2.fill_between(losses, adj_off, adj_on, color="#1F77B4", alpha=0.12)
            ax2.set_xlabel("Cascaded Waveguide Insertion Loss (dB / column)")
            ax2.set_ylabel("Test Accuracy (%)")
            ax2.set_title("(b) Cascaded Loss Tolerance & Auto-Gain Dynamic Matching")
            ax2.set_ylim(0, 102)
            ax2.legend(frameon=True, framealpha=0.9, loc="lower left", fontsize=8.5)
            plt.tight_layout()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=300)
            plt.close()
            print(f"[+] Saved V3 Figure 3 (Legacy mode): {output_path}")
            return

        print("[!] Missing Experiment 3 Auto-Gain OFF/ON data for Figure 3.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)

    for ax, dataset, panel_title in [
        (ax1, adc_off, "(a) Fixed-Gain Receiver (Auto-Gain OFF)"),
        (ax2, adc_on, "(b) Dynamic Range Matching (Auto-Gain ON)"),
    ]:
        b_keys = sorted(dataset.keys(), key=lambda x: int(dataset[x]["bits"]))
        bits = [int(dataset[k]["bits"]) for k in b_keys]

        for p_key, color in PARADIGM_COLORS.items():
            accs = [dataset[k]["methods"].get(p_key, {}).get("test_accuracy", np.nan) for k in b_keys]
            ax.plot(
                bits,
                accs,
                label=PARADIGM_LABELS.get(p_key, p_key),
                color=color,
                marker=PARADIGM_MARKERS.get(p_key, "o"),
                linestyle=PARADIGM_LINESTYLES.get(p_key, "-"),
                linewidth=2.0,
            )

        ax.set_xlabel("ADC Quantization Resolution (Bits)")
        ax.set_title(panel_title)
        ax.set_xticks(bits)
        ax.set_ylim(20, 102)
        ax.legend(frameon=True, framealpha=0.9, loc="lower right")

    ax1.set_ylabel("Test Accuracy (%)")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved V3 Figure 3: {output_path}")


def plot_v3_fig4_adc_step_heatmap_and_pareto(
    exp4_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    V3 Figure 4: SPSA Quantization Dead-Zone & Perturbation Step-Size Sweet-Spot Heatmap.
      - 2D Heatmap over ADC Resolution vs. Perturbation Step Size
    """
    heatmap_data = exp4_data.get("heatmap_adc_step", {})

    if not heatmap_data:
        print("[!] Missing Experiment 4 heatmap data for Figure 4.")
        return

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    # --- SPSA Heatmap ---
    b_keys = sorted(heatmap_data.keys(), key=lambda x: int(x.split("_")[1]))
    bits_list = [int(k.split("_")[1]) for k in b_keys]

    first_b = heatmap_data[b_keys[0]]
    s_keys = sorted(first_b.keys(), key=lambda x: float(x.split("_")[1]))
    step_list = [float(k.split("_")[1]) for k in s_keys]

    matrix = np.zeros((len(bits_list), len(step_list)))
    for r, b_k in enumerate(b_keys):
        for c, s_k in enumerate(s_keys):
            matrix[r, c] = heatmap_data[b_k].get(s_k, {}).get("test_accuracy", 0.0)

    matrix_disp = matrix[::-1, :]
    bits_disp = bits_list[::-1]

    im = ax.imshow(matrix_disp, cmap="Blues", aspect="auto", vmin=30.0, vmax=100.0, origin="upper")
    ax.set_xticks(range(len(step_list)))
    ax.set_xticklabels([f"{s:g}" for s in step_list])
    ax.set_yticks(range(len(bits_disp)))
    ax.set_yticklabels([f"{b} bits" for b in bits_disp])
    ax.set_xlabel(r"Perturbation Step Size $\Delta$ (rad)")
    ax.set_ylabel("ADC Quantization Resolution")
    ax.set_title("SPSA LSB Dead-Zone & Step-Size Sweet-Spot Heatmap")

    for r in range(len(bits_disp)):
        for c in range(len(step_list)):
            val = matrix_disp[r, c]
            txt_color = "#FFFFFF" if val > 75.0 else "#0F172A"
            ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontweight="bold", fontsize=9.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Test Accuracy (%)")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved V3 Figure 4: {output_path}")


def plot_v3_fig5_clements_vs_fcarray_universality(
    exp5_data: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    V3 Figure 5: Cross-Architecture Universality and Topology-Noise Trade-off (ClementsMesh vs. FCArray).
      - Panel (a): Gradient Cosine Similarity & Universality (Grouped Bar Chart)
      - Panel (b): Static Fabrication Phase Error Robustness (Transfer vs. In-Situ)
      - Panel (c): Detection SNR vs. Input Optical Power (Lossless Unitary vs. Dissipative Non-Unitary)
    """
    grad_data = exp5_data.get("gradient_universality", {}).get("methods_comparison", {})
    fab_data = exp5_data.get("topology_noise_tradeoff", {}).get("fabrication_phase_noise_scan", {})
    pwr_data = exp5_data.get("topology_noise_tradeoff", {}).get("optical_power_scan", {})

    if not grad_data or not fab_data or not pwr_data:
        print("[!] Missing Experiment 5 data for Figure 5.")
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18.0, 5.0))

    # --- Panel (a): Gradient Cosine Similarity & Universality ---
    keys = [
        "in_situ_adjoint",
        "async_hybrid",
        "spsa_nominal_005",
        "spsa_large_030",
        "param_shift_1layer",
        "param_shift_2layer",
    ]
    labels = [
        "In-Situ\nAdjoint",
        "Async\nHybrid",
        "SPSA\n(Step 0.05)",
        "SPSA\n(Step 0.30)",
        "ParamShift\n(1-Layer)",
        "ParamShift\n(2-Layer)",
    ]
    cm_vals = [grad_data.get(k, {}).get("clements", 0.0) for k in keys]
    fc_vals = [grad_data.get(k, {}).get("fc_array", 0.0) for k in keys]

    x_idx = np.arange(len(keys))
    w = 0.35

    rects1 = ax1.bar(
        x_idx - w / 2,
        cm_vals,
        width=w,
        label="ClementsMesh (Unitary)",
        color="#1F77B4",
        edgecolor="#0F4C81",
        alpha=0.9,
    )
    rects2 = ax1.bar(
        x_idx + w / 2,
        fc_vals,
        width=w,
        label="FCArray (Non-Unitary)",
        color="#FF7F0E",
        edgecolor="#C65D03",
        alpha=0.9,
    )

    for rect in rects1:
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        ax1.text(rect.get_x() + rect.get_width() / 2.0, h, f"{h:.2f}", ha="center", va=va, fontsize=8.0, fontweight="bold")
    for rect in rects2:
        h = rect.get_height()
        va = "bottom" if h >= 0 else "top"
        ax1.text(rect.get_x() + rect.get_width() / 2.0, h, f"{h:.2f}", ha="center", va=va, fontsize=8.0, fontweight="bold")

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylabel("Gradient Cosine Similarity vs. Autograd")
    ax1.set_ylim(-0.15, 1.15)
    ax1.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.8)
    ax1.axhline(1.0, color="#CBD5E1", linestyle=":", linewidth=0.8)
    ax1.set_title("(a) Cross-Architecture Gradient Fidelity")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.9)

    # --- Panel (b): Static Fabrication Phase Error Robustness ---
    s_keys = sorted(fab_data.keys(), key=lambda x: float(fab_data[x]["sigma_fab"]))
    sigmas = [float(fab_data[k]["sigma_fab"]) for k in s_keys]
    cm_trans = [fab_data[k].get("clements_transfer_acc", np.nan) for k in s_keys]
    fc_trans = [fab_data[k].get("fcarray_transfer_acc", np.nan) for k in s_keys]
    cm_insitu = [fab_data[k].get("clements_insitu_acc", np.nan) for k in s_keys]
    fc_insitu = [fab_data[k].get("fcarray_insitu_acc", np.nan) for k in s_keys]

    ax2.plot(sigmas, fc_trans, label="FCArray (Blind Transfer)", color="#FF7F0E", linestyle="--", marker="s", linewidth=1.8)
    ax2.plot(sigmas, cm_trans, label="ClementsMesh (Blind Transfer)", color="#1F77B4", linestyle="--", marker="o", linewidth=1.8)
    ax2.plot(sigmas, fc_insitu, label="FCArray (In-Situ SPSA)", color="#D62728", linestyle="-", marker="^", linewidth=2.0)
    ax2.plot(sigmas, cm_insitu, label="ClementsMesh (In-Situ SPSA)", color="#2CA02C", linestyle="-", marker="D", linewidth=2.0)
    ax2.set_xlabel(r"Fabrication Phase Noise $\sigma_{\mathrm{fab}}$ (rad)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_ylim(20, 102)
    ax2.set_title("(b) Phase Mismatch: Cascading vs. Parallel")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8.5)

    # --- Panel (c): Optical Power & Detection SNR Limit ---
    p_keys = sorted(pwr_data.keys(), key=lambda x: float(pwr_data[x]["p_in_mw"]))
    p_vals = [float(pwr_data[k]["p_in_mw"]) for k in p_keys]
    cm_pwr = [pwr_data[k].get("clements_acc", np.nan) for k in p_keys]
    fc_pwr = [pwr_data[k].get("fcarray_acc", np.nan) for k in p_keys]

    ax3.plot(p_vals, cm_pwr, label="ClementsMesh (Unitary / Lossless)", color="#1F77B4", marker="o", linewidth=2.0)
    ax3.plot(p_vals, fc_pwr, label="FCArray (Non-Unitary / Dissipative)", color="#FF7F0E", marker="s", linewidth=2.0)
    ax3.set_xscale("log")
    ax3.set_xlabel(r"Optical Input Power $P_{\mathrm{in}}$ (mW, Log Scale)")
    ax3.set_ylabel("Test Accuracy (%)")
    ax3.set_ylim(20, 102)
    ax3.set_title("(c) Optical Power & Detection SNR Limit")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.9)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved V3 Figure 5: {output_path}")


def plot_all_v3_figures(
    input_dir: Path,
    output_dir: Path,
) -> None:
    """Loads all 5 V3 experiment JSON outputs and generates publication-grade figures."""
    print("=" * 70)
    print(" Generating ioptics V3 Publication-Grade Visualizations")
    print(f" Source Directory: {input_dir}")
    print(f" Target Directory: {output_dir}")
    print("=" * 70)

    # 1. Figure 1
    f1_json = input_dir / "exp1_static_mismatch.json"
    if f1_json.exists():
        with open(f1_json, "r", encoding="utf-8") as f:
            d1 = json.load(f)
        plot_v3_fig1_static_mismatch_sensitivity(d1, output_dir / "fig1_static_mismatch_sensitivity.pdf")
    else:
        print(f"[-] Missing: {f1_json}")

    # 2. Figure 2
    f2_json = input_dir / "exp2_dynamic_noise.json"
    if f2_json.exists():
        with open(f2_json, "r", encoding="utf-8") as f:
            d2 = json.load(f)
        plot_v3_fig2_dynamic_noise_sensitivity(d2, output_dir / "fig2_dynamic_noise_sensitivity.pdf")
    else:
        print(f"[-] Missing: {f2_json}")

    # 3. Figure 3
    f3_json = input_dir / "exp3_quantization_loss.json"
    if f3_json.exists():
        with open(f3_json, "r", encoding="utf-8") as f:
            d3 = json.load(f)
        plot_v3_fig3_quantization_and_cascaded_loss(d3, output_dir / "fig3_quantization_and_cascaded_loss.pdf")
    else:
        print(f"[-] Missing: {f3_json}")

    # 4. Figure 4
    f4_json = input_dir / "exp4_pareto_summary.json"
    if f4_json.exists():
        with open(f4_json, "r", encoding="utf-8") as f:
            d4 = json.load(f)
        plot_v3_fig4_adc_step_heatmap_and_pareto(d4, output_dir / "fig4_adc_step_heatmap_and_pareto.pdf")
    else:
        print(f"[-] Missing: {f4_json}")

    # 5. Figure 5
    f5_json = input_dir / "exp5_architecture_universality.json"
    if f5_json.exists():
        with open(f5_json, "r", encoding="utf-8") as f:
            d5 = json.load(f)
        plot_v3_fig5_clements_vs_fcarray_universality(d5, output_dir / "fig5_clements_vs_fcarray_universality.pdf")
    else:
        print(f"[-] Missing: {f5_json}")

    print("\n[+] All V3 Figure rendering finished successfully.")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Automated Academic Visualization for ioptics Benchmarks"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="benchmarks/results_v3",
        help="Directory containing benchmark JSON results (default: benchmarks/results_v3)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmarks/results_v3/plots",
        help="Directory to save generated PNG plots (default: benchmarks/results_v3/plots)",
    )
    parser.add_argument(
        "--version",
        type=str,
        default="auto",
        choices=["auto", "v3", "legacy"],
        help="Benchmark version to plot: 'v3', 'legacy', or 'auto' detection (default: auto)",
    )
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)

    print("=" * 70)
    print(" ioptics Academic Benchmark Visualization Pipeline")
    print(f" Input Directory:  {in_dir}")
    print(f" Output Directory: {out_dir}")
    print("=" * 70)

    # Detect V3 vs Legacy
    is_v3 = (args.version == "v3") or (args.version == "auto" and (in_dir / "exp1_static_mismatch.json").exists())

    if is_v3:
        plot_all_v3_figures(in_dir, out_dir)
        return

    # Legacy plotting
    # 1. Load Level 1 and generate Fig 1
    f1_json = in_dir / "level1_scalability_fidelity.json"
    if f1_json.exists():
        with open(f1_json, "r", encoding="utf-8") as f:
            d1 = json.load(f)
        plot_fig1_scalability_and_fidelity(d1, out_dir / "fig1_scalability_and_fidelity.png")
    else:
        print(f"[!] File not found: {f1_json}")

    # 2. Load Level 2 and generate Fig 2
    f2_json = in_dir / "level2_classification_convergence.json"
    if f2_json.exists():
        with open(f2_json, "r", encoding="utf-8") as f:
            d2 = json.load(f)
        plot_fig2_three_axis_convergence(d2, out_dir / "fig2_three_axis_convergence.png")
    else:
        print(f"[!] File not found: {f2_json}")

    # 3. Load Level 3 and generate Fig 3 & Fig 4
    f3_json = in_dir / "level3_hardware_robustness.json"
    if f3_json.exists():
        with open(f3_json, "r", encoding="utf-8") as f:
            d3 = json.load(f)
        plot_fig3_thermal_crosstalk_robustness(d3, out_dir / "fig3_thermal_crosstalk_robustness.png")
        plot_fig4_adc_quantization_heatmap(d3, out_dir / "fig4_adc_quantization_heatmap.png")
    else:
        print(f"[!] File not found: {f3_json}")
    if f2_json.exists():
        with open(f2_json, "r", encoding="utf-8") as f:
            d2 = json.load(f)
        # Primary Fig 2 (defaults to digits16 showcase)
        plot_fig2_three_axis_convergence(d2, out_dir / "fig2_three_axis_convergence.png")
        # Per-task convergence plots for detailed inspection
        for t_k in d2.keys():
            plot_fig2_three_axis_convergence(
                d2, out_dir / f"fig2_{t_k}_three_axis_convergence.png", task_name=t_k
            )
    else:
        print(f"[!] File not found: {f2_json}")

    # 3. Load Level 3 and generate Fig 3 & Fig 4
    f3_json = in_dir / "level3_hardware_robustness.json"
    if f3_json.exists():
        with open(f3_json, "r", encoding="utf-8") as f:
            d3 = json.load(f)
        plot_fig3_thermal_crosstalk_robustness(d3, out_dir / "fig3_thermal_crosstalk_robustness.png")
        plot_fig4_adc_quantization_heatmap(d3, out_dir / "fig4_adc_quantization_heatmap.png")
    else:
        print(f"[!] File not found: {f3_json}")

    print("\n" + "=" * 70)
    print(" ALL FIGURES GENERATED SUCCESSFULLY!")
    print(f" Check output directory: {out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
