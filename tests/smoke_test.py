"""Offline CPU regression & mathematical unit tests for Paper 7 (PH-CCM)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from baselines import NeuralLyapunovController, NMPCController, PHOnlyController, SafeRLController
from benchmarks import build_domain
from certificates import (
    audit_geodesic_quadrature_defect,
    decompose_block_pac_bayes_kl,
    evaluate_formal_certificates,
    theorem1_delta_iss_bound,
)
from ph_ccm import PHCCMConfig, PHCCMController


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cpu")

    domain_names = [
        "Quadrotor-Payload",
        "IEEE-39Bus-Grid",
        "FluidThermal-PDE-2D",
        "Biological-GRN",
    ]
    for name in domain_names:
        dom = build_domain(name, device)
        n, m = dom.spec.state_dim, dom.spec.ctrl_dim
        cfg = PHCCMConfig(state_dim=n, ctrl_dim=m, hidden=32, train_steps=6, batch_size=8)
        ctrl = PHCCMController(cfg)
        theta_init = [p.detach().clone() for p in ctrl.parameters()]

        # Verify Port-Hamiltonian skew-symmetry of J(x) and PSD of R(x) & Hess H(x)
        x = dom.sample_states(6)
        J, R = ctrl.plant.J_and_R(x)
        assert torch.allclose(J + J.transpose(-1, -2), torch.zeros_like(J), atol=1e-5), "J(x) must be skew-symmetric"
        eig_R = torch.linalg.eigvalsh(R)
        assert torch.all(eig_R > 0.0), "R(x) must be strictly positive definite"
        eig_H = torch.linalg.eigvalsh(ctrl.plant.hess_hamiltonian(x))
        assert torch.all(eig_H >= ctrl.plant.mu_h - 1e-4), "Hess H(x) must satisfy strong convexity bound"

        # Verify structural zero-equilibrium preservation f_theta(0) = 0
        f_zero = ctrl.plant(torch.zeros(1, n))
        assert torch.allclose(f_zero, torch.zeros_like(f_zero), atol=1e-6), "Port-Hamiltonian drift must satisfy f_theta(0) = 0"

        stats = ctrl.fit_domain(dom, device)
        assert np.isfinite(stats["dyn_mse"])

        xs, us = dom.target_trajectory(torch.tensor(0.0), 6)
        u = ctrl.control(x, xs, us)
        assert u.shape == (6, m) and torch.isfinite(u).all()

        cert = evaluate_formal_certificates(ctrl, theta_init, dom, device, n_val_states=30, n_mc_draws=4)
        assert cert["L_F_bound"] > 0.0 and cert["L_F_2nd_bound"] > 0.0 and 0.0 <= cert["pac_bayes_bound"] <= 1.0
        assert cert["L_F_emp_local"] <= cert["L_F_2nd_bound"], (
            f"Empirical local Lipschitz {cert['L_F_emp_local']} exceeded analytical 2nd-order bound {cert['L_F_2nd_bound']} on {name}"
        )
        iss_b = theorem1_delta_iss_bound(1.0, cert["kappa_w"], cfg.lam_c, 0.1, 0.2, 2.0)
        iss_b_ref = theorem1_delta_iss_bound(1.0, cert["kappa_w"], cfg.lam_c, 0.1, 0.2, 2.0, delta_ref=0.05)
        iss_b_geo = theorem1_delta_iss_bound(1.0, cert["kappa_w"], cfg.lam_c, 0.1, 0.2, 2.0, delta_ref=0.05, delta_geo=0.02, b_bar=1.5)
        assert iss_b > 0.0 and iss_b_ref > iss_b and iss_b_geo > iss_b_ref

        q_audit = audit_geodesic_quadrature_defect(ctrl, x, xs, us, q_ref=15, iters_ref=3)
        assert q_audit["zero_err_defect"] < 1e-6 and np.isfinite(q_audit["max_u_defect"])

    # Verify exact block-diagonal KL structural parameter count at n=256, m=64 (Section VIII & Appendix C)
    cfg_256 = PHCCMConfig(state_dim=256, ctrl_dim=64, hidden=40, train_steps=1)
    ctrl_256 = PHCCMController(cfg_256)
    init_256 = [p.detach().clone() for p in ctrl_256.parameters()]
    kl_256 = decompose_block_pac_bayes_kl(ctrl_256, init_256)
    assert int(kl_256["d_struct"]) == 24864 and int(kl_256["d_k0"]) == 16384 and int(kl_256["d_net"]) == 379936
    assert 58000.0 <= kl_256["kl_struct_var"] <= 59000.0

    # Verify all baselines execute cleanly on Quadrotor-Payload
    dom = build_domain("Quadrotor-Payload", device)
    x = dom.sample_states(6)
    xs, us = dom.target_trajectory(torch.tensor(0.0), 6)
    nl = NeuralLyapunovController(8, 2, 32)
    nl.fit_domain(dom, device, train_steps=4, batch_size=8)
    assert torch.isfinite(nl.control(x, xs, us)).all()

    mpc = NMPCController(dom, horizon=3, opt_iters=2)
    assert torch.isfinite(mpc.control(x, xs, us, 0.0)).all()

    rl = SafeRLController(8, 2, 32)
    rl.fit_domain(dom, device, epochs=2, batch_size=8)
    assert torch.isfinite(rl.control(x, xs, us)).all()

    po = PHOnlyController(8, 2, 32)
    po.fit_domain(dom, device, train_steps=4, batch_size=8)
    assert torch.isfinite(po.control(x, xs, us, dom.B_matrix(x))).all()

    print("Paper 7 smoke_test PASSED across all 4 domains and baselines")


if __name__ == "__main__":
    main()
