"""Formal safety & stability certificate evaluators for Paper 7 (PH-CCM).

Implements:
1. Theorem 1 (delta-ISS Robustness Bound):
   ||x(t) - x*(t)|| <= sqrt(kappa_W) * exp(-lam_c * t) * ||x0 - x0*|| + (sqrt(kappa_W) / lam_c) * (Delta_m + w_bar + Delta_ref)
2. Theorem 2 (Deterministic Spectral-Norm Lipschitz Ball Certificate):
   - First-order spectral-norm sensitivity index L_F_bound (archived in formal_certificates.csv)
   - Exact second-order operator chain-rule Lipschitz bound L_F_2nd_bound + empirical local ratio L_F_emp_local
3. Theorem 3 (Block-Diagonal PAC-Bayes Generalization Certificate):
   Block-diagonal Gaussian prior P vs. posterior Q over structural & neural weights,
   evaluated over N held-out validation states S and M i.i.d. posterior draws with
   exact full-pool mini-batch sampling from S and Maurer kl-inversion.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch


_SILU_D1_MAX = 1.10
_SILU_D2_MAX = 0.50
_TANH_D2_MAX = 4.0 / (3.0 * math.sqrt(3.0))


def kl_bernoulli(q: float, p: float) -> float:
    q = min(max(q, 1e-12), 1.0 - 1e-12)
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return q * math.log(q / p) + (1.0 - q) * math.log((1.0 - q) / (1.0 - p))


def kl_inv_upper(q: float, bound: float, tol: float = 1e-9) -> float:
    """Largest p in [q, 1] such that kl(q || p) <= bound."""
    if bound <= 0.0:
        return q
    lo = min(max(q, 0.0), 1.0)
    hi = 1.0 - 1e-12
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if kl_bernoulli(q, mid) <= bound:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(lo)


def _linear_factors(net: torch.nn.Module) -> List[float]:
    """Return spectral norms and _ScaleLayer multipliers in forward order for a 2-layer MLP."""
    factors: List[float] = []
    cur = 1.0
    for mod in net.modules():
        if isinstance(mod, torch.nn.Linear):
            if cur != 1.0:
                factors.append(cur)
                cur = 1.0
            factors.append(float(torch.linalg.norm(mod.weight, ord=2).item()))
        elif hasattr(mod, "scale"):
            if factors:
                factors[-1] *= float(mod.scale)
            else:
                cur *= float(mod.scale)
    if cur != 1.0:
        factors.append(cur)
    return factors


def _mlp_d1_d2(net: torch.nn.Module) -> Tuple[float, float]:
    """Exact 1st-order and 2nd-order operator Lipschitz bounds for a SiLU MLP."""
    factors = _linear_factors(net)
    if not factors:
        return 0.0, 0.0
    if len(factors) == 1:
        return factors[0], 0.0
    if len(factors) == 2:
        s1, s2 = factors
        return _SILU_D1_MAX * s2 * s1, _SILU_D2_MAX * s2 * (s1 ** 2)
    # General depth >= 2 bound via recursive chain rule
    d1, d2 = factors[0], 0.0
    for s in factors[1:]:
        d2 = s * (_SILU_D2_MAX * (d1 ** 2) + _SILU_D1_MAX * d2)
        d1 = s * _SILU_D1_MAX * d1
    return float(d1), float(d2)


def _domain_state_and_B_bounds(domain) -> Tuple[float, float, float]:
    """Return (sup_{x in X} ||x||_2, sup_{x in X} ||B(x)||_2, sup_{x in X} ||DB(x)||_op)."""
    if domain is None:
        return 5.0, 1.0, 0.0
    name = domain.spec.name
    if name == "Quadrotor-Payload":
        scales = math.sqrt(1.4**2 + 1.4**2 + 0.55**2 + 1.5**2 + 1.5**2 + 1.2**2 + 0.55**2 + 1.2**2)
        m_tot = float(domain.m_q + domain.m_p)
        b_bar = math.sqrt((1.0 / m_tot) ** 2 + (1.0 / float(domain.I_q)) ** 2)
        db_bar = 1.0 / m_tot
        return float(scales), float(b_bar), float(db_bar)
    if name == "IEEE-39Bus-Grid":
        r_x = math.sqrt(10.0 * (0.65**2 + 0.90**2 + 0.40**2))
        B0 = domain.B_matrix(torch.zeros(1, domain.spec.state_dim, device=domain.device))[0]
        b_bar = float(torch.linalg.norm(B0, ord=2).item())
        return float(r_x), b_bar, 0.0
    if name.startswith("FluidThermal-PDE"):
        r_x = 2.0 * math.sqrt(float(domain.spec.state_dim))
        B0 = domain.B_matrix(torch.zeros(1, domain.spec.state_dim, device=domain.device))[0]
        b_bar = float(torch.linalg.norm(B0, ord=2).item())
        return float(r_x), b_bar, 0.0
    if name == "Biological-GRN":
        r_x = 1.4 * math.sqrt(float(domain.spec.state_dim))
        B0 = domain.B_matrix(torch.zeros(1, domain.spec.state_dim, device=domain.device))[0]
        b_bar = float(torch.linalg.norm(B0, ord=2).item())
        return float(r_x), b_bar, 0.0
    B0 = domain.B_matrix(torch.zeros(1, domain.spec.state_dim, device=domain.device))[0]
    return 2.5 * math.sqrt(float(domain.spec.state_dim)), float(torch.linalg.norm(B0, ord=2).item()), 0.0


@torch.no_grad()
def compute_spectral_lipschitz_bound(controller, domain=None) -> Dict[str, float]:
    """Compute first-order sensitivity index and exact second-order operator Lipschitz bound on F(x)."""
    w_min, w_max = controller.metric.metric_bounds()
    kappa_w = w_max / max(w_min, 1e-6)

    def _net_lip(net: torch.nn.Module) -> float:
        lip = 1.0
        for mod in net.modules():
            if isinstance(mod, torch.nn.Linear):
                s = float(torch.linalg.norm(mod.weight, ord=2).item())
                lip *= s
            elif hasattr(mod, "scale"):
                lip *= float(mod.scale)
        return lip

    lip_C = _net_lip(controller.metric.C_net)
    lip_K = _net_lip(controller.gain.K_net) * controller.gain.k_max * 0.5
    if hasattr(controller.plant, "S_net"):
        lip_S = _net_lip(controller.plant.S_net)
        lip_G = _net_lip(controller.plant.G_net)
        lip_grad_H = controller.plant.lipschitz_bound_grad_h()
        lip_plant = (2.2 * lip_S + 1.5 * lip_G + 2.0) * lip_grad_H
    else:
        lip_plant = _net_lip(controller.plant)
        lip_grad_H = 0.0

    # Legacy 1st-order spectral-norm sensitivity index (kept for Table IV continuity)
    L_F = 2.0 * (lip_plant * w_max + lip_K * w_max + 2.0 * lip_C)

    # Exact 2nd-order chain-rule operator Lipschitz constant L_F^{(2)}
    r_x, b_bar, l_b = _domain_state_and_B_bounds(domain)
    c_max = float(controller.metric.c_max)
    c0_b = (0.5 * c_max) * torch.tanh(controller.metric._C0_mat())
    c0_norm = float(torch.linalg.norm(c0_b, ord=2).item())
    c_bar = c0_norm + c_max

    d1_C, d2_C = _mlp_d1_d2(controller.metric.C_net)
    c_scale = c_max / math.sqrt(float(controller.metric.n * controller.metric.rank))
    # C_phi(x) = c_scale * tanh(MLP(x)), ||C_phi||_2 <= c_max
    l_C1 = c_scale * d1_C
    l_C2 = c_scale * (d2_C + _TANH_D2_MAX * (d1_C ** 2))
    # W(x) = w_min I + C0 C0^T + C_phi C_phi^T => ||DW|| <= 2 c_max l_C1, ||D^2 W|| <= 2(l_C1^2 + c_max l_C2)
    l_W1 = 2.0 * c_max * l_C1
    l_W2 = 2.0 * (l_C1 ** 2 + c_max * l_C2)

    # Gain K(x) = k_base + 0.5 K_res(x)
    k_max = float(controller.gain.k_max)
    k_base = k_max * torch.tanh(controller.gain.K0)
    k_bar = float(torch.linalg.norm(k_base, ord=2).item()) + 0.5 * k_max * (
        math.sqrt(float(controller.gain.r_k)) if getattr(controller.gain, "use_low_rank", False)
        else math.sqrt(float(controller.gain.m * controller.gain.n))
    )
    d1_K, _ = _mlp_d1_d2(controller.gain.K_net)
    if getattr(controller.gain, "use_low_rank", False):
        k_mult = 0.5 * k_max / math.sqrt(float(controller.gain.r_k))
        # ||D(UV^T)|| <= 2 * sqrt(r_k) * d1_K * k_mult (since ||U||_F, ||V||_F <= sqrt(n*r_k), ||U||_2 <= sqrt(r_k) etc.)
        n_k = math.sqrt(float(max(controller.gain.m, controller.gain.n) * controller.gain.r_k))
        l_K1 = 2.0 * k_mult * n_k * d1_K
    else:
        l_K1 = 0.5 * k_max * d1_K

    # Plant f_theta(x) first and second derivatives
    if hasattr(controller.plant, "S_net"):
        pl = controller.plant
        Q_mat = pl._Q_mat(pl.W_H.weight.device, pl.W_H.weight.dtype)
        sig_Q = float(torch.linalg.norm(Q_mat, ord=2).item())
        sig_WH = float(torch.linalg.norm(pl.W_H.weight, ord=2).item())
        pot_w = torch.clamp(torch.exp(pl.log_pot_w), max=3.0)
        sum_pot = float(pot_w.sum().item())
        m_H = sig_Q + float(pot_w.max().item()) * (sig_WH ** 2)
        l_d2H = _TANH_D2_MAX * sum_pot * (sig_WH ** 3)
        grad_h_bar = m_H * r_x

        J0_sk, R0_ps = pl._J0_R0_mats()
        j0_norm = 2.0 * float(torch.linalg.norm(J0_sk, ord=2).item())
        r0_norm = float(pl.r_min) + float(torch.linalg.norm(R0_ps, ord=2).item())
        rk = float(pl.rank)
        half = float(max(1, pl.rank // 2))
        jr_bar = j0_norm + 2.0 * (2.2 ** 2) * float(pl.n) * half + r0_norm + ((1.5 ** 2) * float(pl.n) * rk) / rk
        f_bar = jr_bar * grad_h_bar

        d1_S, d2_S = _mlp_d1_d2(pl.S_net)
        d1_G, d2_G = _mlp_d1_d2(pl.G_net)
        # S_asym = S1 S2^T - S2 S1^T with ||S_i||_2 <= 2.2 sqrt(n * half)
        s_frob = 2.2 * math.sqrt(float(pl.n * half))
        l_S1 = 2.2 * d1_S
        l_S2 = 2.2 * (d2_S + _TANH_D2_MAX * (d1_S ** 2))
        l_J1 = 4.0 * s_frob * l_S1
        l_J2 = 4.0 * (l_S1 ** 2 + s_frob * l_S2)

        g_frob = 1.5 * math.sqrt(float(pl.n * rk))
        l_G1 = 1.5 * d1_G
        l_G2 = 1.5 * (d2_G + _TANH_D2_MAX * (d1_G ** 2))
        l_R1 = (2.0 / rk) * g_frob * l_G1
        l_R2 = (2.0 / rk) * (l_G1 ** 2 + g_frob * l_G2)

        l_JR1 = l_J1 + l_R1
        l_JR2 = l_J2 + l_R2
        l_f1 = l_JR1 * grad_h_bar + jr_bar * m_H
        l_f2 = l_JR2 * grad_h_bar + 2.0 * l_JR1 * m_H + jr_bar * l_d2H
    else:
        # Fallback for unstructured 2-layer SiLU MLP in Standard-CCM
        d1_P, d2_P = _mlp_d1_d2(controller.plant)
        l_f1 = d1_P
        l_f2 = d2_P
        f_bar = l_f1 * r_x + 1.0

    lam_c = float(controller.cfg.lam_c)
    L_F_2nd = (
        2.0 * (l_f2 * w_max + l_f1 * l_W1 + l_b * k_bar * w_max + b_bar * l_K1 * w_max + b_bar * k_bar * l_W1)
        + (l_W2 * f_bar + l_W1 * l_f1)
        + 2.0 * lam_c * l_W1
    )

    return {
        "w_min": float(w_min),
        "w_max": float(w_max),
        "kappa_w": float(kappa_w),
        "lip_plant": float(lip_plant),
        "lip_C": float(lip_C),
        "lip_K": float(lip_K),
        "lip_grad_H": float(lip_grad_H),
        "L_F_bound": float(L_F),
        "L_F_2nd_bound": float(L_F_2nd),
    }


@torch.no_grad()
def estimate_empirical_local_lipschitz(
    controller,
    domain,
    n_pairs: int = 128,
    step_eps: float = 5e-3,
) -> float:
    """Measure local operator ratio ||F(x + dx) - F(x)||_2 / ||dx||_2 on random domain pairs."""
    xs = domain.sample_states(n_pairs)
    dx = torch.randn_like(xs)
    dx = dx / torch.norm(dx, dim=-1, keepdim=True).clamp(min=1e-8) * step_eps
    xs2 = xs + dx
    F1 = controller.ccm_lmi_matrix(xs, domain.B_matrix(xs))
    F2 = controller.ccm_lmi_matrix(xs2, domain.B_matrix(xs2))
    diff_norm = torch.linalg.matrix_norm(F2 - F1, ord=2)
    ratio = diff_norm / torch.norm(dx, dim=-1).clamp(min=1e-12)
    return float(ratio.max().item())


def theorem1_delta_iss_bound(
    init_err: float,
    kappa_w: float,
    lam_c: float,
    delta_m: float,
    w_bar: float,
    T: float,
    delta_ref: float = 0.0,
    delta_geo: float = 0.0,
    b_bar: float = 1.0,
) -> float:
    """Theorem 1 analytical terminal tracking error upper bound (including reference & geodesic quadrature defects)."""
    sqrt_k = math.sqrt(max(kappa_w, 1.0))
    total_pert = delta_m + w_bar + delta_ref + b_bar * delta_geo
    return float(
        sqrt_k * math.exp(-lam_c * T) * init_err
        + (sqrt_k / max(lam_c, 1e-6)) * total_pert
    )


@torch.no_grad()
def decompose_block_pac_bayes_kl(
    controller,
    theta_init: List[torch.Tensor],
    sigma_q_struct: float = 0.0070,
    sigma_p_struct: float = 0.12,
    sigma_net: float = 0.0120,
) -> Dict[str, float]:
    """Exact block-diagonal Gaussian KL decomposition across structural matrices (incl. K0) and MLP blocks."""
    is_struct_fn = getattr(
        controller,
        "is_struct_param",
        lambda n: any(k in n for k in ("L_H", "J0", "R0", "C0", "K0", "log_pot_w")),
    )
    d_struct = 0
    d_k0 = 0
    d_net = 0
    sq_struct = 0.0
    sq_net = 0.0
    for (pname, p_cur), p_init in zip(controller.named_parameters(), theta_init):
        diff_sq = float(((p_cur.detach() - p_init.to(p_cur.device)) ** 2).sum().item())
        if is_struct_fn(pname):
            d_struct += p_cur.numel()
            if "K0" in pname:
                d_k0 += p_cur.numel()
            sq_struct += diff_sq
        else:
            d_net += p_cur.numel()
            sq_net += diff_sq
    ratio_s = (sigma_q_struct ** 2) / (sigma_p_struct ** 2)
    kl_struct_var = 0.5 * float(d_struct) * (ratio_s - 1.0 - math.log(ratio_s))
    kl_struct_disp = 0.5 * sq_struct / (sigma_p_struct ** 2)
    kl_net_disp = 0.5 * sq_net / (sigma_net ** 2)
    return {
        "d_struct": float(d_struct),
        "d_k0": float(d_k0),
        "k0_struct_frac": float(d_k0 / max(d_struct, 1)),
        "d_net": float(d_net),
        "kl_struct_var": float(kl_struct_var),
        "kl_struct_disp": float(kl_struct_disp),
        "kl_net_disp": float(kl_net_disp),
        "kl_total": float(kl_struct_var + kl_struct_disp + kl_net_disp),
    }


def audit_geodesic_quadrature_defect(
    controller,
    x: torch.Tensor,
    x_star: torch.Tensor,
    u_star: torch.Tensor,
    q_ref: int = 25,
    iters_ref: int = 4,
) -> Dict[str, float]:
    """Quantify deployed (Q=5, I_geo=1) bubble quadrature actuation error vs high-order Gauss-Legendre reference."""
    controller.eval()
    u_deploy = controller.control(x, x_star, u_star)
    u_eq = controller.control(x_star, x_star, u_star)
    zero_err_defect = float(torch.norm(u_eq - u_star, dim=-1).max().item())

    # High-order Gauss-Legendre nodes on [0, 1] with multi-step bubble refinement
    xi, wi = np.polynomial.legendre.leggauss(q_ref)
    s_ref = torch.tensor(0.5 * (xi + 1.0), dtype=x.dtype, device=x.device).view(1, q_ref, 1)
    w_ref = torch.tensor(0.5 * wi, dtype=x.dtype, device=x.device).view(1, q_ref, 1)

    B, n = x.shape
    diff = x - x_star
    with torch.enable_grad():
        c = torch.zeros_like(diff, requires_grad=True)
        for _ in range(iters_ref):
            bubble = 4.0 * s_ref * (1.0 - s_ref)
            dbubble = 4.0 * (1.0 - 2.0 * s_ref)
            gamma = x_star.unsqueeze(1) + s_ref * diff.unsqueeze(1) + bubble * c.unsqueeze(1)
            gamma_s = diff.unsqueeze(1) + dbubble * c.unsqueeze(1)
            W_flat = controller.metric(gamma.reshape(B * q_ref, n))
            sol = torch.linalg.solve(W_flat, gamma_s.reshape(B * q_ref, n, 1)).squeeze(-1)
            e_nodes = (gamma_s.reshape(B * q_ref, n) * sol).sum(dim=-1).view(B, q_ref, 1)
            energy = (e_nodes * w_ref).sum()
            grad_c = torch.autograd.grad(energy, c)[0]
            c = (c - 0.15 * grad_c).detach().requires_grad_(True)
    with torch.no_grad():
        bubble = 4.0 * s_ref * (1.0 - s_ref)
        dbubble = 4.0 * (1.0 - 2.0 * s_ref)
        gamma = x_star.unsqueeze(1) + s_ref * diff.unsqueeze(1) + bubble * c.detach().unsqueeze(1)
        gamma_s = diff.unsqueeze(1) + dbubble * c.detach().unsqueeze(1)
        K_flat = controller.gain(gamma.reshape(B * q_ref, n))
        du_flat = torch.bmm(K_flat, gamma_s.reshape(B * q_ref, n, 1)).squeeze(-1)
        u_ref = u_star + (du_flat.view(B, q_ref, controller.cfg.ctrl_dim) * w_ref).sum(dim=1)
        u_diff = torch.norm(u_deploy - u_ref, dim=-1)
        e_norm = torch.norm(diff, dim=-1).clamp(min=1e-8)

    return {
        "zero_err_defect": zero_err_defect,
        "max_u_defect": float(u_diff.max().item()),
        "mean_u_defect": float(u_diff.mean().item()),
        "max_rel_u_per_state_err": float((u_diff / e_norm).max().item()),
    }


@torch.no_grad()
def evaluate_formal_certificates(
    controller,
    theta_init: List[torch.Tensor],
    domain,
    device: torch.device,
    n_val_states: int = 100_000,
    sigma_pairs: Tuple[Tuple[float, float], ...] = ((0.0020, 0.005), (0.0035, 0.0075), (0.0050, 0.0095), (0.0070, 0.012)),
    n_mc_draws: int = 240,
    delta_conf: float = 0.01,
) -> Dict[str, float]:
    """Evaluate empirical violation, Theorem 2 Lipschitz bounds, and Theorem 3 full-pool PAC-Bayes bound."""
    controller.eval()
    # 1) Evaluate deterministic nominal controller on N held-out validation states S
    if device.type == "cuda":
        chunk = 512 if domain.spec.state_dim > 128 else (2048 if domain.spec.state_dim > 32 else 8192)
    else:
        chunk = 500 if domain.spec.state_dim > 32 else 2000
    eig_vals = []
    mismatch_errs = []
    pool_xs_cpu = []
    n_done = 0
    while n_done < n_val_states:
        bsz = min(chunk, n_val_states - n_done)
        xs = domain.sample_states(bsz)
        pool_xs_cpu.append(xs.cpu())
        with torch.no_grad():
            B_mat = domain.B_matrix(xs)
            u0 = torch.zeros(bsz, domain.spec.ctrl_dim, device=device)
            dx_nom = domain.nominal_dynamics(xs, u0)
            f_hat = controller.f_hat(xs)
            mismatch_errs.append(torch.norm(dx_nom - f_hat, dim=-1).cpu())
        F = controller.ccm_lmi_matrix(xs, B_mat)
        with torch.no_grad():
            ev = torch.linalg.eigvalsh(F)[:, -1].cpu()
            eig_vals.append(ev)
        n_done += bsz

    all_xs_pool = torch.cat(pool_xs_cpu, dim=0)
    all_ev = torch.cat(eig_vals, dim=0).numpy()
    all_mm = torch.cat(mismatch_errs, dim=0).numpy()
    emp_viol_det = float((all_ev > 0.0).mean())
    eig_max_p99 = float(np.quantile(all_ev, 0.99))
    eig_max_mean = float(all_ev.mean())
    delta_m_p95 = float(np.quantile(all_mm, 0.95))

    lip_info = compute_spectral_lipschitz_bound(controller, domain=domain)
    lip_info["L_F_emp_local"] = estimate_empirical_local_lipschitz(controller, domain)

    # 2) Separate structural vs. MLP displacements & parameter counts for block-diagonal Gaussian KL
    is_struct_fn = getattr(
        controller,
        "is_struct_param",
        lambda n: any(k in n for k in ("L_H", "J0", "R0", "C0", "K0", "log_pot_w")),
    )
    named_cur = [(pname, p.detach().clone(), is_struct_fn(pname)) for pname, p in controller.named_parameters()]
    sq_struct = 0.0
    sq_net = 0.0
    d_struct = 0
    d_net = 0
    for (_, p_cur, is_s), p_init in zip(named_cur, theta_init):
        diff_sq = float(((p_cur - p_init.to(device)) ** 2).sum().item())
        if is_s:
            sq_struct += diff_sq
            d_struct += p_cur.numel()
        else:
            sq_net += diff_sq
            d_net += p_cur.numel()
    n_params = d_struct + d_net

    # 3) Union-bound over block-diagonal Gaussian prior/posterior pairs with exact full-pool S mini-batching
    n_mc_states = min(n_val_states, 512 if device.type == "cuda" else 200)
    sigma_p_struct = 0.12  # Data-independent block-diagonal prior scale for low-dim structural matrices
    K_grid = len(sigma_pairs)
    delta_1 = delta_conf * 0.5 / float(K_grid)
    delta_2 = delta_conf * 0.5 / float(K_grid)

    best_bound = 1.0
    best_sigma = sigma_pairs[0][1]
    best_kl = 0.0
    best_mc_viol = 1.0

    for sig_qs, sig_net in sigma_pairs:
        ratio_s = (sig_qs ** 2) / (sigma_p_struct ** 2)
        kl_struct = 0.5 * (
            sq_struct / (sigma_p_struct ** 2)
            + float(d_struct) * (ratio_s - 1.0 - math.log(ratio_s))
        )
        kl_net = sq_net / (2.0 * (sig_net ** 2))
        kl_qp = kl_struct + kl_net

        mc_viol_t = []
        for _ in range(n_mc_draws):
            idx_mc = torch.randint(0, n_val_states, (n_mc_states,))
            xs_mc = all_xs_pool[idx_mc].to(device)
            B_mc = domain.B_matrix(xs_mc)
            with torch.no_grad():
                for (_, p_cur, is_s), p in zip(named_cur, controller.parameters()):
                    sig_draw = sig_qs if is_s else sig_net
                    p.copy_(p_cur + torch.randn_like(p_cur) * sig_draw)
            F_mc = controller.ccm_lmi_matrix(xs_mc, B_mc)
            with torch.no_grad():
                ev_mc = torch.linalg.eigvalsh(F_mc)[:, -1]
                mc_viol_t.append((ev_mc > 0.0).float().mean())

        r_hat_mc = float(torch.stack(mc_viol_t).mean().item())
        r_emp_post = kl_inv_upper(r_hat_mc, math.log(2.0 / delta_2) / float(n_mc_draws))
        pac_rhs = (kl_qp + math.log(2.0 * math.sqrt(float(n_val_states)) / delta_1)) / float(n_val_states)
        bound_val = kl_inv_upper(r_emp_post, pac_rhs)
        if bound_val < best_bound:
            best_bound = bound_val
            best_sigma = sig_net
            best_kl = kl_qp
            best_mc_viol = r_hat_mc

    # Restore exact deterministic trained parameters
    with torch.no_grad():
        for (_, p_cur, _), p in zip(named_cur, controller.parameters()):
            p.copy_(p_cur)

    # Certified Lipschitz ball radius around median test state
    med_margin = max(0.0, -float(np.median(all_ev)))
    cert_radius = med_margin / max(lip_info["L_F_bound"], 1e-6)
    cert_radius_2nd = med_margin / max(lip_info["L_F_2nd_bound"], 1e-6)

    return {
        "n_val_states": int(n_val_states),
        "n_params": int(n_params),
        "kl_qp": float(best_kl),
        "sigma_prior": float(best_sigma),
        "emp_viol_det": emp_viol_det,
        "mc_post_viol": float(best_mc_viol),
        "pac_bayes_bound": float(best_bound),
        "eig_max_mean": eig_max_mean,
        "eig_max_p99": eig_max_p99,
        "delta_m_p95": delta_m_p95,
        "cert_ball_radius": float(cert_radius),
        "cert_ball_radius_2nd": float(cert_radius_2nd),
        **lip_info,
    }
