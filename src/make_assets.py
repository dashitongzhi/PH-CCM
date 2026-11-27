"""Publication-grade vector figure & LaTeX table generator for Paper 7 (PH-CCM)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd


plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.22,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DOMAINS = [
    "Quadrotor-Payload",
    "IEEE-39Bus-Grid",
    "FluidThermal-PDE-2D",
    "Biological-GRN",
]
SHORT_DOM = {
    "Quadrotor-Payload": "Quadrotor",
    "IEEE-39Bus-Grid": "IEEE 39-Bus",
    "FluidThermal-PDE-2D": "2D PDE",
    "Biological-GRN": "Bio GRN",
}
PALETTE = {
    "PH-CCM": "#0072B2",
    "Standard-CCM": "#D55E00",
    "Neural-Lyapunov": "#6A3D9A",
    "NMPC": "#009E73",
    "Safe-RL": "#CC79A7",
}


def make_fig1_architecture(fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.55)
    ax.axis("off")

    boxes = [
        (0.15, 0.86, 2.15, 1.86, "#eef6fc", "#0072B2",
         "1. Port-Hamiltonian\nStructured Plant $f_\\theta(x)$\n$(J_\\theta(x)-R_\\theta(x))\\nabla H_\\theta(x)$\n$H_\\theta$ $\\mu_H$-strongly convex"),
        (2.58, 0.86, 2.25, 1.86, "#f2f9f5", "#009E73",
         "2. Spectral-Norm CCM\nDual Metric $W_\\phi(x)\\succ 0$\n$W^{-1}\\sim\\nabla^2 H$ Alignment\nLMI $\\mathcal{F}(x)\\preceq 0$"),
        (5.11, 0.86, 2.42, 1.86, "#fff5ee", "#D55E00",
         "3. Formal Certificates\nThm 1: $\\delta$-ISS Tracking\nThm 2: Spectral $L_{\\mathcal{F}}^{(2)}$ Ball\nThm 3: PAC-Bayes ($N=10^6$)"),
        (7.81, 0.86, 2.04, 1.86, "#f5f2fb", "#6A3D9A",
         "4. Geodesic Control\n$u(t) = u^*(t) +$\n$\\int_0^1 K(\\gamma(s))\\gamma_s(s)\\,ds$\nClosed-Loop Rollout"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=1.35
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.8, linespacing=1.28)

    for x0, x1 in [(2.34, 2.54), (4.87, 5.07), (7.57, 7.77)]:
        ax.annotate("", xy=(x1, 1.79), xytext=(x0, 1.79),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", lw=1.4, color="#334155"))

    # Feedback return arrow from closed-loop block back to metric/geodesic synthesis
    ax.annotate("", xy=(3.80, 0.86), xytext=(8.80, 0.86),
                arrowprops=dict(arrowstyle="-|>,head_width=0.2,head_length=0.28", lw=1.1, ls="--", color="#64748b",
                                connectionstyle="arc3,rad=0.12"))
    ax.text(6.30, 0.44, "Measured perturbed state $x(t)$ under mismatch $\\Delta_m$ & disturbances $w(t)$",
            ha="center", va="center", fontsize=6.7, color="#475569", style="italic")

    ax.text(5.0, 3.22, "PH-CCM: Port-Hamiltonian Contraction Synthesis and Block-Diagonal PAC-Bayes Certification",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax.text(5.0, 0.14,
            "Layerwise spectral normalization + $L_2$-ball projected residuals yield non-vacuous PAC-Bayes & $\\delta$-ISS guarantees up to $n=128$ (OOD to $n=256$)",
            ha="center", va="center", fontsize=6.7, color="#334155")

    fig.tight_layout(pad=0.15)
    fig.savefig(fig_dir / "p7_fig1_phccm_architecture.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2_benchmark(res_dir: Path, fig_dir: Path) -> None:
    df = pd.read_csv(res_dir / "benchmark_4domains_5seeds.csv")
    df_st = pd.read_csv(res_dir / "stat_tests.csv")
    n_seeds = int(df["seed"].nunique())
    methods = ["PH-CCM", "Standard-CCM", "Neural-Lyapunov", "NMPC", "Safe-RL"]

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.15), sharex=True)
    x = np.arange(len(DOMAINS))
    width = 0.15
    rng = np.random.default_rng(7)

    for metric, ax, ylabel, title in [
        ("rmse_track", axes[0], "Tracking RMSE ($\\downarrow$)", f"(a) Multi-Domain Closed-Loop Tracking Error ({n_seeds} Seeds, Dots & Mean $\\pm$ SD)"),
        ("bound_viol_rate", axes[1], "State Bound Viol. ($\\downarrow$)", "(b) Safety Envelope Violation Rate Under Nominal Mismatch & Disturbance"),
    ]:
        for idx, m in enumerate(methods):
            means, stds = [], []
            offset = (idx - 2.0) * width
            for d_idx, d in enumerate(DOMAINS):
                sub = df[(df["domain"] == d) & (df["method"] == m)][metric].to_numpy()
                means.append(sub.mean())
                stds.append(sub.std(ddof=1))
                jitter = rng.uniform(-width * 0.22, width * 0.22, size=len(sub))
                ax.scatter(np.full(len(sub), d_idx + offset) + jitter, sub, s=7, color="#0f172a", alpha=0.52, zorder=4)
            ax.bar(x + offset, means, width, yerr=stds, capsize=1.8, color=PALETTE[m], alpha=0.88, label=m, edgecolor="#1e293b", linewidth=0.4, zorder=2)
            if metric == "rmse_track" and m != "PH-CCM":
                for d_idx, d in enumerate(DOMAINS):
                    qr = df_st[(df_st["domain"] == d) & (df_st["baseline"] == m) & (df_st["metric"] == "rmse_track")]
                    if len(qr) > 0 and float(qr["baseline_mean"].iloc[0]) > float(qr["phccm_mean"].iloc[0]):
                        qv = float(qr["q_bh_fdr"].iloc[0])
                        star = "**" if qv < 0.01 else ("*" if qv < 0.05 else "")
                        if star:
                            ax.text(d_idx + offset, (means[d_idx] + stds[d_idx]) * 1.15, star, ha="center", va="bottom", fontsize=7.2, color="#b91c1c", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if metric == "rmse_track":
            ax.set_yscale("log")
            ax.set_ylim(0.10, 24.0)
            ax.legend(ncol=5, loc="upper center", frameon=True, framealpha=0.92, bbox_to_anchor=(0.5, 1.03))

    axes[1].set_xticks(x)
    axes[1].set_xticklabels([SHORT_DOM[d] for d in DOMAINS])
    fig.tight_layout(pad=0.55)
    fig.savefig(fig_dir / "p7_fig2_4domain_benchmark.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3_quadrotor(res_dir: Path, fig_dir: Path) -> None:
    npz = np.load(res_dir / "trajectories.npz")
    x_ph = npz["Quadrotor-Payload__PH-CCM__x"]
    x_ref = npz["Quadrotor-Payload__PH-CCM__ref"]
    x_st = npz["Quadrotor-Payload__Standard-CCM__x"]
    x_ly = npz["Quadrotor-Payload__Neural-Lyapunov__x"]
    x_mp = npz["Quadrotor-Payload__NMPC__x"]
    t = np.arange(x_ph.shape[0]) * 0.02

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.38))
    ax = axes[0]
    ax.plot(x_ref[:, 0, 0], x_ref[:, 0, 1], "k--", lw=1.2, label="Ref.")
    ax.plot(x_ph[:, 0, 0], x_ph[:, 0, 1], color=PALETTE["PH-CCM"], lw=1.6, label="PH-CCM")
    ax.plot(x_st[:, 0, 0], x_st[:, 0, 1], color=PALETTE["Standard-CCM"], lw=1.2, alpha=0.85, label="Std-CCM")
    ax.plot(x_ly[:, 0, 0], x_ly[:, 0, 1], color=PALETTE["Neural-Lyapunov"], lw=1.1, alpha=0.8, label="N-Lyap.")
    ax.set_title("(a) $(p_x,p_z)$ Path", fontsize=8.5)
    ax.set_xlabel("$p_x$ (m)")
    ax.set_ylabel("$p_z$ (m)")
    ax.legend(loc="best", frameon=True, framealpha=0.9, fontsize=6.0)

    ax = axes[1]
    for arr, name, col in [
        (x_ph, "PH-CCM", PALETTE["PH-CCM"]),
        (x_st, "Std-CCM", PALETTE["Standard-CCM"]),
        (x_ly, "N-Lyap.", PALETTE["Neural-Lyapunov"]),
        (x_mp, "NMPC", PALETTE["NMPC"]),
    ]:
        swing = np.abs(arr[:, :, 6]).mean(axis=1)
        ax.plot(t, swing, color=col, lw=1.35, label=name)
    ax.set_title("(b) Mean Swing $|q_p(t)|$", fontsize=8.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$|q_p|$ (rad)")

    ax = axes[2]
    for arr, name, col in [
        (x_ph, "PH-CCM", PALETTE["PH-CCM"]),
        (x_st, "Std-CCM", PALETTE["Standard-CCM"]),
        (x_ly, "N-Lyap.", PALETTE["Neural-Lyapunov"]),
        (x_mp, "NMPC", PALETTE["NMPC"]),
    ]:
        err = np.linalg.norm(arr - x_ref, axis=-1)
        ax.plot(t, err.mean(axis=1), color=col, lw=1.4, label=name)
    ax.set_title("(c) Error Norm $\\|e(t)\\|_2$", fontsize=8.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$\\|x(t)-x^*(t)\\|_2$")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.0)

    fig.suptitle("Quadrotor with Elastic Suspended Payload ($n=8$, $\\pm 30\\%$ Mismatch & Wind Gusts)", fontsize=9.0, fontweight="bold", y=1.01)
    fig.tight_layout(pad=0.5)
    fig.savefig(fig_dir / "p7_fig3_quadrotor_payload.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4_ieee39bus(res_dir: Path, fig_dir: Path) -> None:
    npz = np.load(res_dir / "trajectories.npz")
    x_ph = npz["IEEE-39Bus-Grid__PH-CCM__x"]
    x_st = npz["IEEE-39Bus-Grid__Standard-CCM__x"]
    x_ly = npz["IEEE-39Bus-Grid__Neural-Lyapunov__x"]
    t = np.arange(x_ph.shape[0]) * 0.015

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.38))
    ax = axes[0]
    ax.axvspan(0.15, 0.45, color="#fecaca", alpha=0.45, label="3-Phase Fault")
    for g in range(5):
        ax.plot(t, x_ph[:, 0, g], lw=1.05, alpha=0.85, label="PH-CCM $\\delta_{1..5}$" if g == 0 else None, color=PALETTE["PH-CCM"])
        ax.plot(t, x_ly[:, 0, g], lw=0.85, ls=":", alpha=0.65, label="N-Lyap. $\\delta_{1..5}$" if g == 0 else None, color=PALETTE["Neural-Lyapunov"])
    ax.set_title("(a) Rotor Angles $\\Delta\\delta_i(t)$", fontsize=8.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle Dev. (rad)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=5.9)

    ax = axes[1]
    ax.axvspan(0.15, 0.45, color="#fecaca", alpha=0.45)
    for arr, name, col in [
        (x_ph, "PH-CCM", PALETTE["PH-CCM"]),
        (x_st, "Std-CCM", PALETTE["Standard-CCM"]),
        (x_ly, "N-Lyap.", PALETTE["Neural-Lyapunov"]),
    ]:
        freq_rms = np.sqrt(np.mean(arr[:, :, 10:20] ** 2, axis=(1, 2)))
        ax.plot(t, freq_rms, color=col, lw=1.45, label=name)
    ax.set_title("(b) Frequency RMS $\\omega(t)$", fontsize=8.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Freq. RMS (pu)")
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=6.0)

    ax = axes[2]
    ax.axvspan(0.15, 0.45, color="#fecaca", alpha=0.45)
    for arr, name, col in [
        (x_ph, "PH-CCM", PALETTE["PH-CCM"]),
        (x_st, "Std-CCM", PALETTE["Standard-CCM"]),
        (x_ly, "N-Lyap.", PALETTE["Neural-Lyapunov"]),
    ]:
        emf_rms = np.sqrt(np.mean(arr[:, :, 20:30] ** 2, axis=(1, 2)))
        ax.plot(t, emf_rms, color=col, lw=1.45, label=name)
    ax.set_title("(c) Transient EMF $\\Delta E'_q(t)$", fontsize=8.5)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("EMF RMS (pu)")

    fig.suptitle("IEEE 39-Bus 10-Generator Power Grid Transient Stability ($n=30$, Fault $t\\in[0.15,0.45]$ s)", fontsize=9.0, fontweight="bold", y=1.01)
    fig.tight_layout(pad=0.5)
    fig.savefig(fig_dir / "p7_fig4_ieee39bus_transient.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig5_pde_grn(res_dir: Path, fig_dir: Path) -> None:
    npz = np.load(res_dir / "trajectories.npz")
    p_ph = npz["FluidThermal-PDE-2D__PH-CCM__x"]
    p_st = npz["FluidThermal-PDE-2D__Standard-CCM__x"]
    p_ly = npz["FluidThermal-PDE-2D__Neural-Lyapunov__x"]
    g_ph = npz["Biological-GRN__PH-CCM__x"]
    g_ref = npz["Biological-GRN__PH-CCM__ref"]
    g_st = npz["Biological-GRN__Standard-CCM__x"]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.40), layout="constrained")
    # (a) 2D PDE final state heatmap under PH-CCM vs norm decay
    ax = axes[0]
    t_p = np.arange(p_ph.shape[0]) * 0.02
    ax.plot(t_p, np.linalg.norm(p_ph, axis=-1).mean(axis=1), color=PALETTE["PH-CCM"], lw=1.5, label="PH-CCM")
    ax.plot(t_p, np.linalg.norm(p_st, axis=-1).mean(axis=1), color=PALETTE["Standard-CCM"], lw=1.3, label="Std-CCM")
    ax.plot(t_p, np.linalg.norm(p_ly, axis=-1).mean(axis=1), color=PALETTE["Neural-Lyapunov"], lw=1.2, label="Neural-Lyap.")
    ax.set_title("(a) 2D PDE ($n=64$) Energy Decay")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("$\\|u_{\\mathrm{PDE}}(t)\\|_2$")
    ax.legend(loc="upper right", frameon=True)

    # (b) 2D PDE spatial residual snapshot at T_final under PH-CCM
    ax = axes[1]
    field = p_ph[-1, 0].reshape(8, 8)
    im = ax.imshow(field, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_title("(b) Final PDE Field (PH-CCM)")
    ax.set_xlabel("Grid $x$")
    ax.set_ylabel("Grid $y$")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # (c) Biological GRN Gene 0 circadian tracking
    ax = axes[2]
    t_g = np.arange(g_ph.shape[0]) * 0.025
    ax.plot(t_g, g_ref[:, 0, 0], "k--", lw=1.2, label="Target $x_1^*$")
    ax.plot(t_g, g_ph[:, 0, 0], color=PALETTE["PH-CCM"], lw=1.4, label="PH-CCM")
    ax.plot(t_g, g_st[:, 0, 0], color=PALETTE["Standard-CCM"], lw=1.1, alpha=0.8, label="Std-CCM")
    ax.set_title("(c) Bio GRN Circadian Tracking")
    ax.set_xlabel("Time (h)")
    ax.set_ylabel("Gene 1 Conc.")
    ax.legend(loc="lower right", frameon=True)

    fig.savefig(fig_dir / "p7_fig5_pde_grn_control.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig6_stress_iss(res_dir: Path, fig_dir: Path) -> None:
    df_s = pd.read_csv(res_dir / "disturbance_stress_test.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.15), sharex=True)
    axes_flat = axes.flatten()

    markers = {
        "PH-CCM": "o",
        "Standard-CCM": "s",
        "Neural-Lyapunov": "^",
        "NMPC": "D",
        "Safe-RL": "v",
    }
    for ax, d in zip(axes_flat, DOMAINS):
        sub_d = df_s[df_s["domain"] == d]
        ph_sub = sub_d[sub_d["method"] == "PH-CCM"].sort_values("severity")
        y_floor = max(0.05, float(sub_d["terminal_err"].min()) * 0.55)
        ax.fill_between(
            ph_sub["severity"],
            y_floor,
            ph_sub["thm1_iss_bound"],
            color="#009E73",
            alpha=0.10,
            label="Certified Tube ($\\leq$ Thm. 1)" if ax is axes_flat[0] else None,
        )
        for m in ["PH-CCM", "Standard-CCM", "Neural-Lyapunov", "NMPC", "Safe-RL"]:
            sm = sub_d[sub_d["method"] == m].sort_values("severity")
            ax.plot(
                sm["severity"],
                sm["terminal_err"],
                marker=markers[m],
                ms=3.2,
                lw=1.45 if m == "PH-CCM" else 1.15,
                color=PALETTE[m],
                zorder=5 if m == "PH-CCM" else 3,
                label=m if ax is axes_flat[0] else None,
            )
        ax.plot(
            ph_sub["severity"],
            ph_sub["thm1_iss_bound"],
            color="#0f172a",
            ls="--",
            lw=1.15,
            zorder=4,
            label="Thm. 1 $\\delta$-ISS Bound" if ax is axes_flat[0] else None,
        )
        ax.set_yscale("log")
        ax.set_ylim(y_floor, float(ph_sub["thm1_iss_bound"].max()) * 2.2)
        ax.set_title(SHORT_DOM[d])
        ax.set_ylabel("Terminal Error $\\|e_T\\|_2$ (log)")
    axes_flat[2].set_xlabel("Disturbance & Mismatch Severity ($\\times$ Nominal)")
    axes_flat[3].set_xlabel("Disturbance & Mismatch Severity ($\\times$ Nominal)")
    axes_flat[0].legend(ncol=2, loc="upper left", fontsize=5.3, frameon=True, framealpha=0.92)

    fig.tight_layout(pad=0.6)
    fig.subplots_adjust(wspace=0.26)
    fig.savefig(fig_dir / "p7_fig6_disturbance_iss_stress.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig7_certificates_ablations(res_dir: Path, fig_dir: Path) -> None:
    df_c = pd.read_csv(res_dir / "formal_certificates.csv")
    df_ab = pd.read_csv(res_dir / "ablation_study.csv")
    n_val = int(df_c["n_val_states"].iloc[0]) if "n_val_states" in df_c.columns else 100_000
    n_val_lbl = "10^6" if n_val >= 1_000_000 else ("10^5" if n_val == 100_000 else f"{n_val:,}")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))

    # (a) PAC-Bayes Certification Upper Bound across models
    ax = axes[0]
    models = ["PH-CCM (Full)", "PH-CCM (No Lip-SN)", "Standard-CCM"]
    cols = ["#0072B2", "#D55E00", "#6A3D9A"]
    x = np.arange(len(DOMAINS))
    w = 0.25
    for i, (mod, col) in enumerate(zip(models, cols)):
        vals = [df_c[(df_c["domain"] == d) & (df_c["model"] == mod)]["pac_bayes_bound"].iloc[0] for d in DOMAINS]
        bars = ax.bar(x + (i - 1) * w, vals, w, color=col, label=mod, edgecolor="#1e293b", linewidth=0.4)
        if i == 0:
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() * 0.5,
                    v + 0.025,
                    f"{v*100:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=4.8,
                    color="#005587",
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.82),
                    zorder=5,
                )
    ax.axhline(0.05, color="#009E73", ls=":", lw=1.05, label="5% Target (0.05)")
    ax.axhline(0.25, color="#b91c1c", ls="--", lw=0.9, label="Non-Vacuous (0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_DOM[d] for d in DOMAINS], rotation=18)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("PAC-Bayes Viol. Bound ($\\downarrow$)")
    ax.set_title(f"(a) Thm. 3 PAC-Bayes ($N={n_val_lbl}$)")
    ax.legend(loc="upper left", fontsize=5.3, frameon=True, framealpha=0.92)

    # (b) Global Spectral Lipschitz Bound L_F (log scale)
    ax = axes[1]
    for i, (mod, col) in enumerate(zip(models, cols)):
        vals = [df_c[(df_c["domain"] == d) & (df_c["model"] == mod)]["L_F_bound"].iloc[0] for d in DOMAINS]
        ax.bar(x + (i - 1) * w, vals, w, color=col, edgecolor="#1e293b", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_DOM[d] for d in DOMAINS], rotation=18)
    ax.set_ylabel("Lipschitz Bound $L_{\\mathcal{F}}$ ($\\downarrow$)")
    ax.set_title("(b) Thm. 2 Spectral Bound")

    # (c) Single-Factor Ablation RMSE across 4 domains with 5-seed overlay dots
    ax = axes[2]
    variants = ["PH-CCM (Full)", "PH-only (IDA-PBC)", "CCM-only (No PH)", "PH-CCM (No Lip-SN)"]
    vcols = ["#0072B2", "#009E73", "#E69F00", "#D55E00"]
    w4 = 0.19
    rng = np.random.default_rng(707)
    for i, (var, col) in enumerate(zip(variants, vcols)):
        means = []
        xpos = x + (i - 1.5) * w4
        for j, d in enumerate(DOMAINS):
            pts = df_ab[(df_ab["domain"] == d) & (df_ab["variant"] == var)]["rmse_track"].to_numpy()
            means.append(float(np.mean(pts)))
            jitter = rng.uniform(-w4 * 0.22, w4 * 0.22, size=len(pts))
            ax.scatter(np.full_like(pts, xpos[j]) + jitter, pts, s=6, color="#0f172a", alpha=0.55, zorder=4)
        ax.bar(xpos, means, w4, color=col, label=var, edgecolor="#1e293b", linewidth=0.4, zorder=2)
    ax.set_yscale("log")
    ax.set_ylim(0.10, 18.0)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_DOM[d] for d in DOMAINS], rotation=18)
    ax.set_ylabel("Tracking RMSE ($\\downarrow$)")
    n_ab_seeds = int(df_ab["seed"].nunique())
    ax.set_title(f"(c) {n_ab_seeds}-Seed Ablation Study")
    ax.legend(loc="upper right", fontsize=5.5, frameon=True, framealpha=0.92)

    fig.tight_layout(pad=0.6)
    fig.savefig(fig_dir / "p7_fig7_certificates_ablations.pdf", bbox_inches="tight")
    plt.close(fig)


def _fmt_min(val_str: str, is_best: bool) -> str:
    return f"\\textbf{{{val_str}}}" if is_best else val_str


def make_fig8_highdim_scaling(res_dir: Path, fig_dir: Path) -> None:
    p_hd = res_dir / "highdim_pde_scaling.csv"
    if not p_hd.exists():
        return
    df_h = pd.read_csv(p_hd)
    dims = sorted(df_h["n_dim"].unique().tolist())

    p_supp = res_dir / "pareto_and_multiseed_certs.csv"
    has_pareto = p_supp.exists()
    n_cols = 4 if has_pareto else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(7.2, 2.25))
    methods = [("PH-CCM", PALETTE["PH-CCM"], "o", "-"), ("Standard-CCM", PALETTE["Standard-CCM"], "s", "--"), ("NMPC", PALETTE["NMPC"], "^", "-.")]

    # (a) OOD Tracking RMSE vs State Dimension n=64..256
    ax = axes[0]
    for m, col, mk, ls in methods:
        sm = df_h[df_h["method"] == m].groupby("n_dim")["rmse_ood25"].agg(["mean", "std"]).reset_index()
        ax.errorbar(sm["n_dim"], sm["mean"], yerr=sm["std"].fillna(0.0), color=col, marker=mk, ls=ls, lw=1.35, ms=3.8, capsize=1.8, label=m)
    ax.set_xticks(dims)
    ax.set_xlabel("State Dimension $n$")
    ax.set_ylabel("OOD $2.2\\times$ RMSE ($\\downarrow$)")
    ax.set_title("(a) OOD Scaling ($n=64..256$)", fontsize=8.0)
    ax.legend(loc="upper left", fontsize=5.3, frameon=True)

    # (b) PAC-Bayes Certification Bound vs State Dimension
    ax = axes[1]
    for m, col, mk, ls in methods[:2]:
        sm = df_h[(df_h["method"] == m) & df_h["pac_bayes_bound"].notna()].sort_values("n_dim")
        ax.plot(sm["n_dim"], sm["pac_bayes_bound"] * 100.0, color=col, marker=mk, ls=ls, lw=1.4, ms=3.8, label=m)
    ax.axhline(5.0, color="#009E73", ls=":", lw=1.0, label="5% Target")
    ax.set_xticks(dims)
    ax.set_xlabel("State Dimension $n$")
    ax.set_ylabel("PAC-Bayes Bound (%) $\\downarrow$")
    ax.set_title("(b) High-Dim Certification", fontsize=8.0)
    ax.legend(loc="center right", fontsize=5.3, frameon=True)

    # (c) Exclusive GPU Inference Latency (ms/step)
    ax = axes[2]
    for m, col, mk, ls in methods:
        sm = df_h[df_h["method"] == m].groupby("n_dim")["infer_ms_step"].mean().reset_index()
        ax.plot(sm["n_dim"], sm["infer_ms_step"], color=col, marker=mk, ls=ls, lw=1.35, ms=3.8, label=m)
    ax.set_xticks(dims)
    ax.set_xlabel("State Dimension $n$")
    ax.set_ylabel("Step Latency (ms) $\\downarrow$")
    ax.set_title("(c) GPU Inference Latency", fontsize=8.0)

    # (d) R-Sweep Pareto Frontier (Quadrotor-Payload, N=400k A100)
    if has_pareto:
        df_p = pd.read_csv(p_supp)
        supp_env_p = json.loads((res_dir / "supp_environment.json").read_text(encoding="utf-8")) if (res_dir / "supp_environment.json").exists() else {}
        n_par = int(supp_env_p.get("n_val_pareto", supp_env_p.get("n_val_states", 50_000)))
        n_par_lbl = "4\\times 10^5" if n_par == 400_000 else ("10^6" if n_par >= 1_000_000 else f"{n_par // 1000}k")
        pr = df_p[(df_p["experiment"] == "pareto_r_sweep") & (df_p["domain"] == "Quadrotor-Payload")].copy()
        pr["r_sort"] = pr["r_ball"].astype(float)
        grp = pr.groupby("r_sort")[["rmse_track", "pac_bayes_bound"]].mean().reset_index().sort_values("r_sort")
        ax = axes[3]
        ax.plot(grp["pac_bayes_bound"] * 100.0, grp["rmse_track"], "-o", color=PALETTE["PH-CCM"], lw=1.4, ms=4.2)
        for _, row in grp.iterrows():
            r_v = row["r_sort"]
            lbl = "$R=\\infty$" if np.isinf(r_v) else f"$R={r_v:.2f}$"
            if np.isinf(r_v):
                dx, dy_pt = -21.0, 6.0
            elif abs(r_v - 0.65) < 1e-6:
                dx, dy_pt = 5.0, -2.0
            elif abs(r_v - 0.90) < 1e-6:
                dx, dy_pt = 5.0, 1.5
            elif abs(r_v - 1.12) < 1e-6:
                dx, dy_pt = 5.0, 4.0
            elif abs(r_v - 1.50) < 1e-6:
                dx, dy_pt = 6.0, 2.0
            elif abs(r_v - 2.20) < 1e-6:
                dx, dy_pt = 5.0, 4.0
            else:
                dx, dy_pt = 4.0, 0.0
            ax.annotate(lbl, (row["pac_bayes_bound"] * 100.0, row["rmse_track"]), xytext=(dx, dy_pt),
                        textcoords="offset points", fontsize=5.0, color="#1e293b", fontweight=("bold" if abs(r_v - 1.12) < 1e-6 else "normal"))
        ax.set_xlim(1.0, 51.5)
        ax.set_ylim(0.56, 0.98)
        ax.set_xlabel(f"PAC-Bayes Bound (%) ($N={n_par_lbl}$)")
        ax.set_ylabel("Quadrotor RMSE ($\\downarrow$)")
        ax.set_title("(d) $L_2$-Ball Pareto ($R$-Sweep)", fontsize=8.0)

    fig.tight_layout(pad=0.45)
    fig.savefig(fig_dir / "p7_fig8_highdim_pde_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def generate_tables(res_dir: Path, tab_dir: Path) -> None:
    df = pd.read_csv(res_dir / "benchmark_4domains_5seeds.csv")
    df_st = pd.read_csv(res_dir / "stat_tests.csv")
    n_seeds = int(df["seed"].nunique())
    seed_word = "Ten-Seed" if n_seeds == 10 else f"{n_seeds}-Seed"
    methods = ["PH-CCM", "Standard-CCM", "Neural-Lyapunov", "NMPC", "Safe-RL"]

    # Table 1: Main 4-domain multi-seed benchmark (honest per-domain column-best bolding)
    t1_rows = []
    for d in DOMAINS:
        stats_d = {}
        for m in methods:
            sub = df[(df["domain"] == d) & (df["method"] == m)]
            stats_d[m] = (
                float(sub["rmse_track"].mean()),
                float(sub["rmse_track"].std(ddof=1)),
                float(sub["terminal_err"].mean()),
                float(sub["terminal_err"].std(ddof=1)),
                float(sub["ctrl_effort"].mean()),
                float(sub["infer_ms_step"].mean()),
            )
        best_rmse = min(v[0] for v in stats_d.values())
        best_term = min(v[2] for v in stats_d.values())
        best_eff = min(v[4] for v in stats_d.values())
        best_ms = min(v[5] for v in stats_d.values())

        for idx, m in enumerate(methods):
            rm_m, rm_s, te_m, te_s, ef_m, ms_m = stats_d[m]
            dom_cell = SHORT_DOM[d] if idx == 0 else ""
            m_cell = "\\textbf{PH-CCM}" if m == "PH-CCM" else m
            q_row = df_st[(df_st["domain"] == d) & (df_st["baseline"] == m) & (df_st["metric"] == "rmse_track")]
            sig = ""
            if m != "PH-CCM" and len(q_row) > 0:
                qv = float(q_row["q_bh_fdr"].iloc[0])
                sig = "$^{**}$" if qv < 0.01 else ("$^*$" if qv < 0.05 else "")
            rmse_cell = _fmt_min(f"{rm_m:.4f}$\\pm${rm_s:.4f}", abs(rm_m - best_rmse) < 1e-12) + sig
            term_cell = _fmt_min(f"{te_m:.3f}$\\pm${te_s:.3f}", abs(te_m - best_term) < 1e-12)
            eff_cell = _fmt_min(f"{ef_m:.2f}", abs(ef_m - best_eff) < 1e-12)
            ms_cell = _fmt_min(f"{ms_m:.2f}", abs(ms_m - best_ms) < 1e-12)
            t1_rows.append(f"{dom_cell} & {m_cell} & {rmse_cell} & {term_cell} & {eff_cell} & {ms_cell} \\\\")
        if d != DOMAINS[-1]:
            t1_rows.append("\\cmidrule(lr){1-6}")

    tab_main = "\n".join([
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Cross-Domain {seed_word} Tracking Performance Under Nominal Disturbance and Model Mismatch (Mean $\\pm$ SD; Bold = Domain Best; $^*$ BH-FDR $q<0.05$, $^{{**}}$ $q<0.01$ vs.\\ PH-CCM)}}",
        "\\label{tab:main_4domains}",
        "\\setlength{\\tabcolsep}{6.5pt}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Domain & Controller & Track RMSE $\\downarrow$ & Terminal $\\|e_T\\|_2$ $\\downarrow$ & Control Effort $\\downarrow$ & Step Time (ms) $\\downarrow$ \\\\",
        "\\midrule",
        *t1_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    (tab_dir / "tab_main_4domains.tex").write_text(tab_main, encoding="utf-8")

    # Table 2: Formal Certificates (with Delta_{m,p95})
    df_c = pd.read_csv(res_dir / "formal_certificates.csv")
    n_val = int(df_c["n_val_states"].iloc[0]) if "n_val_states" in df_c.columns else 100_000
    n_val_tex = f"{n_val:,}".replace(",", "{,}")
    cert_models = ["PH-CCM (Full)", "PH-CCM (No Lip-SN)", "Standard-CCM"]
    t2_rows = []
    for d in DOMAINS:
        rows_d = {mod: df_c[(df_c["domain"] == d) & (df_c["model"] == mod)].iloc[0] for mod in cert_models}
        best_emp = min(float(r["emp_viol_det"]) for r in rows_d.values())
        best_pb = min(float(r["pac_bayes_bound"]) for r in rows_d.values())
        best_lf = min(float(r["L_F_bound"]) for r in rows_d.values())
        best_kw = min(float(r["kappa_w"]) for r in rows_d.values())
        best_dm = min(float(r["delta_m_p95"]) for r in rows_d.values())
        best_kl = min(float(r["kl_qp"]) for r in rows_d.values())
        for idx, mod in enumerate(cert_models):
            r = rows_d[mod]
            dom_cell = SHORT_DOM[d] if idx == 0 else ""
            mod_cell = "\\textbf{PH-CCM (Full)}" if mod == "PH-CCM (Full)" else mod
            emp_cell = _fmt_min(f"{r['emp_viol_det']*100:.2f}\\%", abs(float(r["emp_viol_det"]) - best_emp) < 1e-12)
            pb_cell = _fmt_min(f"{r['pac_bayes_bound']*100:.2f}\\%", abs(float(r["pac_bayes_bound"]) - best_pb) < 1e-12)
            lf_cell = _fmt_min(f"{r['L_F_bound']:.1f}", abs(float(r["L_F_bound"]) - best_lf) < 1e-12)
            kw_cell = _fmt_min(f"{r['kappa_w']:.2f}", abs(float(r["kappa_w"]) - best_kw) < 1e-12)
            dm_cell = _fmt_min(f"{r['delta_m_p95']:.2f}", abs(float(r["delta_m_p95"]) - best_dm) < 1e-12)
            kl_cell = _fmt_min(f"{r['kl_qp']:.1f}", abs(float(r["kl_qp"]) - best_kl) < 1e-12)
            t2_rows.append(f"{dom_cell} & {mod_cell} & {emp_cell} & {pb_cell} & {lf_cell} & {kw_cell} & {dm_cell} & {kl_cell} \\\\")
        if d != DOMAINS[-1]:
            t2_rows.append("\\cmidrule(lr){1-8}")
    tab_cert = "\n".join([
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Formal Sensitivity, Residual Drift, and PAC-Bayes Certificates ($N={n_val_tex}$ Held-Out States, $M=1{{,}}200$, $1-\\delta=0.99$; Bold = Domain Best)}}",
        "\\label{tab:certificates}",
        "\\setlength{\\tabcolsep}{4.8pt}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "Domain & Architecture & Emp.\\ Viol.\\ $\\downarrow$ & PAC-Bayes Bound $\\downarrow$ & Sensitivity $L_{\\mathcal{F}}^{(1)}$ $\\downarrow$ & Metric $\\kappa_W$ $\\downarrow$ & Drift $\\Delta_{m,p95}$ $\\downarrow$ & $\\mathrm{KL}(Q\\|P)$ $\\downarrow$ \\\\",
        "\\midrule",
        *t2_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    (tab_dir / "tab_certificates.tex").write_text(tab_cert, encoding="utf-8")

    # Table 3: Ablation Study (2-column table* with Mean +- SD and full diagnostics)
    df_ab = pd.read_csv(res_dir / "ablation_study.csv")
    ab_vars = ["PH-CCM (Full)", "PH-only (IDA-PBC)", "CCM-only (No PH)", "PH-CCM (No Lip-SN)"]
    t3_rows = []
    for d in DOMAINS:
        stats_ab = {}
        for var in ab_vars:
            sub = df_ab[(df_ab["domain"] == d) & (df_ab["variant"] == var)]
            stats_ab[var] = (
                float(sub["rmse_track"].mean()),
                float(sub["rmse_track"].std(ddof=1)),
                float(sub["terminal_err"].mean()),
                float(sub["terminal_err"].std(ddof=1)),
                float(sub["ctrl_effort"].mean()),
                float(sub["bound_viol_rate"].mean()),
                float(sub["infer_ms_step"].mean()),
            )
        best_r = min(v[0] for v in stats_ab.values())
        best_t = min(v[2] for v in stats_ab.values())
        best_e = min(v[4] for v in stats_ab.values())
        best_v = min(v[5] for v in stats_ab.values())
        for idx, var in enumerate(ab_vars):
            r_m, r_s, t_m, t_s, e_m, v_m, ms_m = stats_ab[var]
            dom_cell = SHORT_DOM[d] if idx == 0 else ""
            var_cell = "\\textbf{PH-CCM (Full)}" if var == "PH-CCM (Full)" else var
            r_str = _fmt_min(f"{r_m:.4f}$\\pm${r_s:.4f}", abs(r_m - best_r) < 1e-12)
            t_str = _fmt_min(f"{t_m:.3f}$\\pm${t_s:.3f}", abs(t_m - best_t) < 1e-12)
            e_str = _fmt_min(f"{e_m:.2f}", abs(e_m - best_e) < 1e-12)
            v_str = _fmt_min(f"{v_m*100:.1f}\\%", abs(v_m - best_v) < 1e-12)
            t3_rows.append(f"{dom_cell} & {var_cell} & {r_str} & {t_str} & {e_str} & {v_str} & {ms_m:.2f} \\\\")
        if d != DOMAINS[-1]:
            t3_rows.append("\\cmidrule(lr){1-7}")
    tab_ab = "\n".join([
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{Single-Factor Ablation of Port-Hamiltonian Structure, CCM Metric, and Spectral Normalization ({n_seeds} Seeds, Mean $\\pm$ SD; Bold = Domain Best)}}",
        "\\label{tab:ablations}",
        "\\setlength{\\tabcolsep}{5.2pt}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Domain & Variant & Track RMSE $\\downarrow$ & Terminal $\\|e_T\\|_2$ $\\downarrow$ & Effort $\\downarrow$ & Bound Viol.\\ $\\downarrow$ & Step Time (ms) \\\\",
        "\\midrule",
        *t3_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    (tab_dir / "tab_ablations.tex").write_text(tab_ab, encoding="utf-8")

    # Table 4: Extreme Disturbance Stress Test (3x nominal, all 5 controllers)
    df_s = pd.read_csv(res_dir / "disturbance_stress_test.csv")
    t4_rows = []
    for d in DOMAINS:
        sub = df_s[(df_s["domain"] == d) & (np.isclose(df_s["severity"], 3.0))]
        vals = {r["method"]: float(r["terminal_err"]) for _, r in sub.iterrows()}
        iss_b = float(sub[sub["method"] == "PH-CCM"]["thm1_iss_bound"].iloc[0])
        v_ph = vals["PH-CCM"]
        v_st = vals["Standard-CCM"]
        v_ly = vals["Neural-Lyapunov"]
        v_rl = vals["Safe-RL"]
        v_mp = vals["NMPC"]
        best_err = min(v_ph, v_st, v_ly, v_rl, v_mp)
        t4_rows.append(
            f"{SHORT_DOM[d]} & {_fmt_min(f'{v_ph:.3f}', abs(v_ph - best_err) < 1e-12)} & {iss_b:.1f} & "
            f"{_fmt_min(f'{v_st:.3f}', abs(v_st - best_err) < 1e-12)} & "
            f"{_fmt_min(f'{v_ly:.3f}', abs(v_ly - best_err) < 1e-12)} & "
            f"{_fmt_min(f'{v_rl:.3f}', abs(v_rl - best_err) < 1e-12)} & "
            f"{_fmt_min(f'{v_mp:.3f}', abs(v_mp - best_err) < 1e-12)} \\\\"
        )
    tab_st = "\n".join([
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\caption{Extreme $3\\times$ Disturbance \\& Mismatch Stress Test vs.\\ Theorem 1 $\\delta$-ISS Bound (Bold = Best Tracking)}",
        "\\label{tab:stress3x}",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Domain & PH-CCM & Thm.1 & Std-CCM & N-Lyap. & Safe-RL & NMPC \\\\",
        "\\midrule",
        *t4_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])
    (tab_dir / "tab_stress3x.tex").write_text(tab_st, encoding="utf-8")

    # Table 5: High-Dimensional PDE Scaling (n=64, 128, 256)
    p_hd = res_dir / "highdim_pde_scaling.csv"
    if p_hd.exists():
        df_h = pd.read_csv(p_hd)
        t5_rows = []
        for n_d in sorted(df_h["n_dim"].unique().tolist()):
            m_d = int(df_h[df_h["n_dim"] == n_d]["m_dim"].iloc[0])
            for idx, mod in enumerate(["PH-CCM", "Standard-CCM", "NMPC"]):
                sub = df_h[(df_h["n_dim"] == n_d) & (df_h["method"] == mod)]
                dim_cell = f"$({n_d},{m_d})$" if idx == 0 else ""
                m_cell = "\\textbf{PH-CCM}" if mod == "PH-CCM" else ("Std-CCM" if mod == "Standard-CCM" else mod)
                rn = sub["rmse_nom"].mean()
                ro = sub["rmse_ood25"].mean()
                ms = sub["infer_ms_step"].mean()
                pb_sub = sub[sub["pac_bayes_bound"].notna()]
                pb_str = f"{pb_sub['pac_bayes_bound'].iloc[0]*100:.2f}\\%" if len(pb_sub) > 0 else "--"
                t5_rows.append(f"{dim_cell} & {m_cell} & {rn:.4f} & {ro:.4f} & {pb_str} & {ms:.2f} \\\\")
            if n_d != max(df_h["n_dim"].unique().tolist()):
                t5_rows.append("\\cmidrule(lr){1-6}")
        tab_hd = "\n".join([
            "\\begin{table}[t]",
            "\\centering",
            "\\scriptsize",
            "\\caption{High-Dimensional 2D PDE Scaling ($n=64..256$, $2.2\\times$ OOD Stress + $1.25\\times$ Init., Idle A100 Latency)}",
            "\\label{tab:highdim_pde}",
            "\\setlength{\\tabcolsep}{2.2pt}",
            "\\begin{tabular}{llrrrr}",
            "\\toprule",
            "$(n,m)$ & Method & Nom.\\ RMSE & $2.2\\times$ OOD & PAC-Bayes & ms/step \\\\",
            "\\midrule",
            *t5_rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ])
        (tab_dir / "tab_highdim_pde.tex").write_text(tab_hd, encoding="utf-8")

    # Table 6: 5-Seed Certificate Repeatability & Exact 2nd-Order Lipschitz Audit
    p_supp = res_dir / "pareto_and_multiseed_certs.csv"
    if p_supp.exists():
        df_supp = pd.read_csv(p_supp)
        supp_env_t = json.loads((res_dir / "supp_environment.json").read_text(encoding="utf-8")) if (res_dir / "supp_environment.json").exists() else {}
        n_ms_val = int(supp_env_t.get("n_val_multiseed", supp_env_t.get("n_val_states", 50_000)))
        n_ms_mc = int(supp_env_t.get("n_mc_multiseed", supp_env_t.get("n_mc_draws", 240)))
        n_ms_tex = f"{n_ms_val:,}".replace(",", "{,}")
        m_ms_tex = f"{n_ms_mc:,}".replace(",", "{,}")
        hw_tex = "NVIDIA A100 FP32" if supp_env_t.get("cuda_available", False) else "Strict IEEE FP32"
        ms_df = df_supp[df_supp["experiment"] == "multiseed_certs"]
        t6_rows = []
        for d in DOMAINS:
            for idx, mod in enumerate(["PH-CCM (Full)", "Standard-CCM"]):
                sub = ms_df[(ms_df["domain"] == d) & (ms_df["model"] == mod)]
                dom_cell = SHORT_DOM[d] if idx == 0 else ""
                m_cell = "\\textbf{PH-CCM}" if mod.startswith("PH-CCM") else "Std-CCM"
                pb_m, pb_s = sub["pac_bayes_bound"].mean() * 100.0, sub["pac_bayes_bound"].std(ddof=1) * 100.0
                pb_mx = sub["pac_bayes_bound"].max() * 100.0
                kl_m = sub["kl_qp"].mean()
                l2_m = sub["L_F_2nd_bound"].mean()
                le_m = sub["L_F_emp_local"].mean()
                t6_rows.append(
                    f"{dom_cell} & {m_cell} & {pb_m:.2f}$\\pm${pb_s:.2f}\\% & {pb_mx:.2f}\\% & "
                    f"{kl_m:.0f} & {l2_m:.2e} & {le_m:.2f} \\\\"
                )
            if d != DOMAINS[-1]:
                t6_rows.append("\\cmidrule(lr){1-7}")
        tab_ms = "\n".join([
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{Five-Seed Certificate Repeatability and Exact Second-Order Theorem 2 Lipschitz Audit ($N={n_ms_tex}$, $M={m_ms_tex}$, {hw_tex})}}",
            "\\label{tab:multiseed_certs}",
            "\\setlength{\\tabcolsep}{5.2pt}",
            "\\begin{tabular}{llrrrrr}",
            "\\toprule",
            "Domain & Architecture & PAC-Bayes (Mean$\\pm$SD) $\\downarrow$ & Worst-Seed $\\downarrow$ & Mean $\\mathrm{KL}(Q\\|P)$ $\\downarrow$ & Exact $L_{\\mathcal{F}}^{(2)}$ & Emp.\\ $\\hat{L}_{\\mathcal{F}}^{\\mathrm{emp}}$ \\\\",
            "\\midrule",
            *t6_rows,
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table*}",
        ])
        (tab_dir / "tab_multiseed_certs.tex").write_text(tab_ms, encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    fig_dir = root / "manuscript" / "figures"
    tab_dir = root / "manuscript" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_architecture(fig_dir)
    make_fig2_benchmark(res_dir, fig_dir)
    make_fig3_quadrotor(res_dir, fig_dir)
    make_fig4_ieee39bus(res_dir, fig_dir)
    make_fig5_pde_grn(res_dir, fig_dir)
    make_fig6_stress_iss(res_dir, fig_dir)
    make_fig7_certificates_ablations(res_dir, fig_dir)
    make_fig8_highdim_scaling(res_dir, fig_dir)
    generate_tables(res_dir, tab_dir)
    print("Generated all 8 Paper 7 PDF figures and 6 LaTeX tables.")


if __name__ == "__main__":
    main()
