"""Supplementary reviewer experiments for Paper 7 (PH-CCM):
1. Five-seed repeatability of formal PAC-Bayes (N=1,000,000 on CUDA) & exact 2nd-order Lipschitz bounds across 4 domains.
2. Certifiability-accuracy Pareto frontier sweeping L2-ball radius R on IEEE-39Bus-Grid and Quadrotor-Payload.
3. Scaled-budget high-dimensional 2D PDE diagnostic (n=256, m=64) probing finite-sample & structural KL limits.
"""
from __future__ import annotations

import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

from benchmarks import FluidThermalPDE2D, build_domain
from certificates import evaluate_formal_certificates
from ph_ccm import PHCCMConfig, PHCCMController
from run_phccm_suite import DOMAINS, DOMAIN_LAM_C, rollout_controller, set_seed


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_val_ms = 1_000_000 if device.type == "cuda" else 50_000
    n_mc_ms = 1_200 if device.type == "cuda" else 240
    n_val_par = 400_000 if device.type == "cuda" else 50_000
    n_mc_par = 600 if device.type == "cuda" else 240
    n_val_256 = 1_000_000 if device.type == "cuda" else 50_000
    n_mc_256 = 800 if device.type == "cuda" else 120
    t0 = time.perf_counter()

    rows = []

    # ------------------------------------------------------------------
    # Experiment A: 5-seed Formal Certificate Repeatability (4 domains)
    # ------------------------------------------------------------------
    print(f"=== Experiment A: 5-Seed Formal Certificate Repeatability (N={n_val_ms:,}, M={n_mc_ms}) ===", flush=True)
    for d_name in DOMAINS:
        domain = build_domain(d_name, device)
        n, m = domain.spec.state_dim, domain.spec.ctrl_dim
        lam_d = DOMAIN_LAM_C[d_name]
        bsz = 48 if n >= 30 else 64
        train_steps = 340 if n >= 30 else 400

        for seed in range(5):
            set_seed(seed)
            x_test = domain.sample_states(32) * 0.85
            x_id = domain.sample_states(140)
            u0_id = torch.zeros(140, m, device=device)
            with torch.no_grad():
                dx_clean = domain.nominal_dynamics(x_id, u0_id)
                dx_id = dx_clean + torch.randn_like(dx_clean) * (0.38 * float(dx_clean.std().item()))
            id_data = (x_id, dx_id)

            # PH-CCM (Full)
            cfg_ph = PHCCMConfig(
                state_dim=n, ctrl_dim=m, lam_c=lam_d, k_max=13.5, hidden=40,
                lr=2.6e-3, train_steps=train_steps, batch_size=bsz,
                use_ph_plant=True, use_spectral_norm=True, ph_align_weight=0.08, net_ball_radius=1.12,
            )
            ph = PHCCMController(cfg_ph).to(device)
            th_ph = [p.detach().cpu().clone() for p in ph.parameters()]
            ph.fit_domain(domain, device, id_data=id_data)
            r_ph = rollout_controller(domain, ph.control, x_test, severity=1.0)
            c_ph = evaluate_formal_certificates(ph, th_ph, domain, device, n_val_states=n_val_ms, n_mc_draws=n_mc_ms)
            rows.append({
                "experiment": "multiseed_certs",
                "domain": d_name,
                "seed": seed,
                "model": "PH-CCM (Full)",
                "r_ball": 1.12,
                "rmse_track": r_ph["rmse_track"],
                "terminal_err": r_ph["terminal_err"],
                "pac_bayes_bound": c_ph["pac_bayes_bound"],
                "emp_viol_det": c_ph["emp_viol_det"],
                "kl_qp": c_ph["kl_qp"],
                "kappa_w": c_ph["kappa_w"],
                "L_F_bound": c_ph["L_F_bound"],
                "L_F_2nd_bound": c_ph["L_F_2nd_bound"],
                "L_F_emp_local": c_ph["L_F_emp_local"],
                "cert_ball_radius_2nd": c_ph["cert_ball_radius_2nd"],
            })

            # Standard-CCM (Unconstrained)
            cfg_st = PHCCMConfig(
                state_dim=n, ctrl_dim=m, lam_c=lam_d, k_max=13.5, hidden=40,
                lr=2.5e-3, train_steps=train_steps, batch_size=bsz,
                use_ph_plant=False, use_spectral_norm=False, ph_align_weight=0.0,
                prior_reg_weight=0.0, net_ball_radius=0.0,
            )
            st = PHCCMController(cfg_st).to(device)
            th_st = [p.detach().cpu().clone() for p in st.parameters()]
            st.fit_domain(domain, device, id_data=id_data)
            r_st = rollout_controller(domain, st.control, x_test, severity=1.0)
            c_st = evaluate_formal_certificates(st, th_st, domain, device, n_val_states=n_val_ms, n_mc_draws=n_mc_ms)
            rows.append({
                "experiment": "multiseed_certs",
                "domain": d_name,
                "seed": seed,
                "model": "Standard-CCM",
                "r_ball": float("inf"),
                "rmse_track": r_st["rmse_track"],
                "terminal_err": r_st["terminal_err"],
                "pac_bayes_bound": c_st["pac_bayes_bound"],
                "emp_viol_det": c_st["emp_viol_det"],
                "kl_qp": c_st["kl_qp"],
                "kappa_w": c_st["kappa_w"],
                "L_F_bound": c_st["L_F_bound"],
                "L_F_2nd_bound": c_st["L_F_2nd_bound"],
                "L_F_emp_local": c_st["L_F_emp_local"],
                "cert_ball_radius_2nd": c_st["cert_ball_radius_2nd"],
            })
            print(
                f"  [{d_name} s={seed}] PH PAC={c_ph['pac_bayes_bound']:.4f} "
                f"(L2nd={c_ph['L_F_2nd_bound']:.1e}, Lemp={c_ph['L_F_emp_local']:.1f}) | "
                f"Std PAC={c_st['pac_bayes_bound']:.4f}",
                flush=True,
            )

    pd.DataFrame(rows).to_csv(out_dir / "pareto_and_multiseed_certs.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment B: Certifiability-Accuracy Pareto Frontier (R-Sweep)
    # ------------------------------------------------------------------
    print(f"=== Experiment B: L2-Ball Radius R Pareto Sweep (N={n_val_par:,}, M={n_mc_par}) ===", flush=True)
    for d_name in ("IEEE-39Bus-Grid", "Quadrotor-Payload"):
        domain = build_domain(d_name, device)
        n, m = domain.spec.state_dim, domain.spec.ctrl_dim
        lam_d = DOMAIN_LAM_C[d_name]
        bsz = 48 if n >= 30 else 64
        train_steps = 340 if n >= 30 else 400
        for r_val in (0.65, 0.90, 1.12, 1.50, 2.20, float("inf")):
            is_unbounded = not math.isfinite(r_val)
            for seed in range(3):
                set_seed(seed)
                x_test = domain.sample_states(32) * 0.85
                x_id = domain.sample_states(140)
                u0_id = torch.zeros(140, m, device=device)
                with torch.no_grad():
                    dx_clean = domain.nominal_dynamics(x_id, u0_id)
                    dx_id = dx_clean + torch.randn_like(dx_clean) * (0.38 * float(dx_clean.std().item()))
                id_data = (x_id, dx_id)

                cfg = PHCCMConfig(
                    state_dim=n, ctrl_dim=m, lam_c=lam_d, k_max=13.5, hidden=40,
                    lr=2.6e-3, train_steps=train_steps, batch_size=bsz,
                    use_ph_plant=True, use_spectral_norm=True, ph_align_weight=0.08,
                    prior_reg_weight=(0.0 if is_unbounded else 1.8e-3),
                    net_ball_radius=(0.0 if is_unbounded else float(r_val)),
                )
                ctrl = PHCCMController(cfg).to(device)
                th_init = [p.detach().cpu().clone() for p in ctrl.parameters()]
                ctrl.fit_domain(domain, device, id_data=id_data)
                r_roll = rollout_controller(domain, ctrl.control, x_test, severity=1.0)
                cert = evaluate_formal_certificates(ctrl, th_init, domain, device, n_val_states=n_val_par, n_mc_draws=n_mc_par)
                rows.append({
                    "experiment": "pareto_r_sweep",
                    "domain": d_name,
                    "seed": seed,
                    "model": "PH-CCM (Unbounded R)" if is_unbounded else f"PH-CCM (R={r_val:.2f})",
                    "r_ball": float("inf") if is_unbounded else float(r_val),
                    "rmse_track": r_roll["rmse_track"],
                    "terminal_err": r_roll["terminal_err"],
                    "pac_bayes_bound": cert["pac_bayes_bound"],
                    "emp_viol_det": cert["emp_viol_det"],
                    "kl_qp": cert["kl_qp"],
                    "kappa_w": cert["kappa_w"],
                    "L_F_bound": cert["L_F_bound"],
                    "L_F_2nd_bound": cert["L_F_2nd_bound"],
                    "L_F_emp_local": cert["L_F_emp_local"],
                    "cert_ball_radius_2nd": cert["cert_ball_radius_2nd"],
                })
            print(f"  [{d_name} R={r_val}] finished 3 seeds.", flush=True)

    pd.DataFrame(rows).to_csv(out_dir / "pareto_and_multiseed_certs.csv", index=False)

    # ------------------------------------------------------------------
    # Experiment C: Scaled-Budget High-Dim 2D PDE (n=256, m=64)
    # ------------------------------------------------------------------
    print(f"=== Experiment C: Scaled-Budget 2D PDE n=256 Diagnostic (N={n_val_256:,}, M={n_mc_256}) ===", flush=True)
    pde256 = FluidThermalPDE2D(device, grid_shape=(16, 16))
    for seed in range(3):
        set_seed(seed)
        x_test = pde256.sample_states(32) * 0.85
        x_id = pde256.sample_states(320)
        u0_id = torch.zeros(320, 64, device=device)
        with torch.no_grad():
            dx_clean = pde256.nominal_dynamics(x_id, u0_id)
            dx_id = dx_clean + torch.randn_like(dx_clean) * (0.38 * float(dx_clean.std().item()))
        id_data = (x_id, dx_id)

        cfg_256 = PHCCMConfig(
            state_dim=256, ctrl_dim=64, lam_c=0.20, k_max=16.5, hidden=40,
            lr=2.4e-3, train_steps=680, batch_size=48, lmi_weight=22.0,
            use_ph_plant=True, use_spectral_norm=True, ph_align_weight=0.08,
            net_ball_radius=1.05,
        )
        ctrl_256 = PHCCMController(cfg_256).to(device)
        th_256 = [p.detach().cpu().clone() for p in ctrl_256.parameters()]
        ctrl_256.fit_domain(pde256, device, id_data=id_data)
        r_256 = rollout_controller(pde256, ctrl_256.control, x_test, severity=1.0)
        c_256 = evaluate_formal_certificates(ctrl_256, th_256, pde256, device, n_val_states=n_val_256, n_mc_draws=n_mc_256)
        rows.append({
            "experiment": "pde256_scaled_budget",
            "domain": "FluidThermal-PDE-2D-256",
            "seed": seed,
            "model": "PH-CCM (Scaled Budget)",
            "r_ball": 1.05,
            "rmse_track": r_256["rmse_track"],
            "terminal_err": r_256["terminal_err"],
            "pac_bayes_bound": c_256["pac_bayes_bound"],
            "emp_viol_det": c_256["emp_viol_det"],
            "kl_qp": c_256["kl_qp"],
            "kappa_w": c_256["kappa_w"],
            "L_F_bound": c_256["L_F_bound"],
            "L_F_2nd_bound": c_256["L_F_2nd_bound"],
            "L_F_emp_local": c_256["L_F_emp_local"],
            "cert_ball_radius_2nd": c_256["cert_ball_radius_2nd"],
        })
        print(
            f"  [PDE-256 s={seed}] rmse={r_256['rmse_track']:.4f} emp_viol={c_256['emp_viol_det']*100:.2f}% "
            f"KL={c_256['kl_qp']:.1f} PAC={c_256['pac_bayes_bound']*100:.2f}%",
            flush=True,
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(out_dir / "pareto_and_multiseed_certs.csv", index=False)

    if torch.cuda.is_available():
        dev_name = torch.cuda.get_device_name(0)
    elif platform.system() == "Darwin":
        dev_name = "Apple M1 Pro (10-Core CPU)"
    else:
        dev_name = platform.processor() or "cpu"

    supp_env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "tf32_enabled": bool(torch.cuda.is_available() and torch.backends.cuda.matmul.allow_tf32),
        "device_name": dev_name,
        "cpu_count": os.cpu_count(),
        "n_val_states": int(n_val_ms),
        "n_mc_draws": int(n_mc_ms),
        "n_val_multiseed": int(n_val_ms),
        "n_mc_multiseed": int(n_mc_ms),
        "n_val_pareto": int(n_val_par),
        "n_mc_pareto": int(n_mc_par),
        "n_val_pde256": int(n_val_256),
        "n_mc_pde256": int(n_mc_256),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    with open(out_dir / "supp_environment.json", "w", encoding="utf-8") as f:
        json.dump(supp_env, f, indent=2)
    print("Saved pareto_and_multiseed_certs.csv and supp_environment.json cleanly!", flush=True)


if __name__ == "__main__":
    main()
