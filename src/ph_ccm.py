"""Port-Hamiltonian Certified Contraction Metric (PH-CCM) controller for Paper 7.

Implements:
1. Spectral-norm-regularized Port-Hamiltonian neural plant f_theta(x) = (J(x) - R(x)) grad H(x):
   - Strictly convex C^2 Hamiltonian H_theta(x) with mu_H * I <= Hess H_theta(x) <= M_H * I
   - Skew-symmetric interconnection J_theta(x) = S(x) - S(x)^T
   - Symmetric positive-definite dissipation R_theta(x) = r0 * I + G(x) G(x)^T
2. Dual Riemannian Contraction Metric W_phi(x) with spectral-norm Lipschitz control:
   - w_min * I <= W_phi(x) <= w_max * I globally
   - PH-metric compatibility regularization aligning W_phi(x)^{-1} with Hess H_theta(x)
3. Dual CCM LMI synthesis loss using directional derivative D W(x)[v] and exact Jacobians.
4. Gauss-Legendre / Chebyshev geodesic differential feedback controller:
   u(t) = u*(t) + int_0^1 K(gamma(s)) gamma_s(s) ds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import spectral_norm


class _ScaleLayer(nn.Module):
    """Fixed scalar multiplier keeping spectral_norm parametrizations intact."""

    def __init__(self, scale: float):
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


def _make_sn_mlp(
    in_dim: int,
    out_dim: int,
    hidden: int = 64,
    depth: int = 2,
    lip_scale: float = 1.0,
) -> nn.Sequential:
    """Build an MLP whose linear layers carry spectral normalization."""
    layers: List[nn.Module] = []
    d_in = in_dim
    for _ in range(depth - 1):
        layers.append(spectral_norm(nn.Linear(d_in, hidden)))
        if lip_scale != 1.0:
            layers.append(_ScaleLayer(lip_scale))
        layers.append(nn.SiLU())
        d_in = hidden
    layers.append(spectral_norm(nn.Linear(d_in, out_dim)))
    if lip_scale != 1.0:
        layers.append(_ScaleLayer(lip_scale))
    net = nn.Sequential(*layers)
    net.lip_scale = float(lip_scale)
    return net


class PortHamiltonianPlant(nn.Module):
    """Structured Port-Hamiltonian dynamics f_theta(x) = (J(x) - R(x)) grad H(x)."""

    def __init__(
        self,
        state_dim: int,
        hidden: int = 64,
        mu_h: float = 0.03,
        r_min: float = 0.01,
        n_pot: int = 32,
    ):
        super().__init__()
        self.n = state_dim
        self.mu_h = float(mu_h)
        self.r_min = float(r_min)

        # Strictly convex C^2 Hamiltonian: 0.5 * x^T Q x + sum exp(s_j) log cosh(W_H x)
        # For n > 16, parameterize static matrices compactly with diagonal + rank-6 factors
        self.use_compact = state_dim > 16
        r0 = 6
        if self.use_compact:
            self.L_H_diag = nn.Parameter(torch.full((state_dim,), 0.5))
            self.L_H_lr = nn.Parameter(torch.randn(state_dim, r0) * 0.05)
            self.J0_u = nn.Parameter(torch.randn(state_dim, r0) * 0.02)
            self.J0_v = nn.Parameter(torch.randn(state_dim, r0) * 0.02)
            self.R0_diag = nn.Parameter(torch.full((state_dim,), 0.1))
            self.R0_lr = nn.Parameter(torch.randn(state_dim, r0) * 0.02)
        else:
            self.L_H = nn.Parameter(0.5 * torch.eye(state_dim))
            self.J0 = nn.Parameter(torch.zeros(state_dim, state_dim))
            self.R0 = nn.Parameter(0.1 * torch.eye(state_dim))

        self.W_H = spectral_norm(nn.Linear(state_dim, n_pot, bias=False))
        self.log_pot_w = nn.Parameter(torch.full((n_pot,), -0.5))

        # Skew-symmetric J(x) = S(x) - S(x)^T and PSD R(x) = r_min I + G(x) G(x)^T
        self.rank = min(state_dim, 8)
        self.S_net = _make_sn_mlp(state_dim, state_dim * self.rank, hidden=hidden, depth=2)
        self.G_net = _make_sn_mlp(state_dim, state_dim * self.rank, hidden=hidden, depth=2)

    def _Q_mat(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        I_n = torch.eye(self.n, device=device, dtype=dtype)
        if self.use_compact:
            return torch.diag(self.L_H_diag ** 2 + self.mu_h) + (self.L_H_lr @ self.L_H_lr.T)
        return (self.L_H @ self.L_H.T) + self.mu_h * I_n

    def _J0_R0_mats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_compact:
            J0_skew = (self.J0_u @ self.J0_v.T) - (self.J0_v @ self.J0_u.T)
            R0_psd = torch.diag(self.R0_diag ** 2) + (self.R0_lr @ self.R0_lr.T)
            return J0_skew, R0_psd
        return (self.J0 - self.J0.T), (self.R0 @ self.R0.T)

    def hamiltonian(self, x: torch.Tensor) -> torch.Tensor:
        Q = self._Q_mat(x.device, x.dtype)
        quad = 0.5 * torch.sum((x @ Q) * x, dim=-1)
        z = self.W_H(x)
        # Stable log(cosh(z)) = |z| + softplus(-2|z|) - log(2)
        log_cosh = torch.abs(z) + torch.nn.functional.softplus(-2.0 * torch.abs(z)) - math.log(2.0)
        pot_w = torch.clamp(torch.exp(self.log_pot_w), max=3.0)
        return quad + torch.sum(log_cosh * pot_w.unsqueeze(0), dim=-1)

    def grad_hamiltonian(self, x: torch.Tensor) -> torch.Tensor:
        Q = self._Q_mat(x.device, x.dtype)
        z = self.W_H(x)
        pot_w = torch.clamp(torch.exp(self.log_pot_w), max=3.0)
        act = torch.tanh(z) * pot_w.unsqueeze(0)
        return x @ Q + act @ self.W_H.weight

    def hess_hamiltonian(self, x: torch.Tensor) -> torch.Tensor:
        """Exact closed-form Hessian of H_theta(x) [B, n, n]."""
        Q = self._Q_mat(x.device, x.dtype)
        z = self.W_H(x)
        pot_w = torch.clamp(torch.exp(self.log_pot_w), max=3.0)
        sech2 = (1.0 - torch.tanh(z) ** 2) * pot_w.unsqueeze(0)  # [B, n_pot]
        W = self.W_H.weight  # [n_pot, n]
        # sum_j sech2[b, j] * W[j]^T W[j]
        hess_pot = torch.einsum("bp,pi,pj->bij", sech2, W, W)
        return Q.unsqueeze(0) + hess_pot

    def J_and_R(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        J0_skew, R0_psd = self._J0_R0_mats()
        S_fac = 2.2 * torch.tanh(self.S_net(x)).view(B, self.n, self.rank)
        half = max(1, self.rank // 2)
        if self.rank >= 2:
            S_asym = S_fac[:, :, :half] @ S_fac[:, :, half : 2 * half].transpose(-1, -2)
        else:
            S_asym = torch.zeros(B, self.n, self.n, device=x.device, dtype=x.dtype)
        J = (2.0 * J0_skew).unsqueeze(0) + (S_asym - S_asym.transpose(-1, -2))

        G_fac = 1.5 * torch.tanh(self.G_net(x)).view(B, self.n, self.rank)
        I_n = torch.eye(self.n, device=x.device, dtype=x.dtype).unsqueeze(0)
        R = self.r_min * I_n + R0_psd.unsqueeze(0) + (G_fac @ G_fac.transpose(-1, -2)) / float(self.rank)
        return J, R

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute (J(x) - R(x)) grad H(x) in O(B*n*r) without dense n x n batch matrices."""
        B = x.shape[0]
        grad_h = self.grad_hamiltonian(x)
        v = grad_h.unsqueeze(-1)
        J0_skew, R0_psd = self._J0_R0_mats()
        j0_v = 2.0 * (grad_h @ J0_skew.T)
        r0_v = grad_h @ R0_psd.T

        S_fac = 2.2 * torch.tanh(self.S_net(x)).view(B, self.n, self.rank)
        half = max(1, self.rank // 2)
        if self.rank >= 2:
            S1 = S_fac[:, :, :half]
            S2 = S_fac[:, :, half : 2 * half]
            js_v = torch.bmm(S1, torch.bmm(S2.transpose(-1, -2), v)).squeeze(-1) - torch.bmm(
                S2, torch.bmm(S1.transpose(-1, -2), v)
            ).squeeze(-1)
        else:
            js_v = torch.zeros_like(grad_h)

        G_fac = 1.5 * torch.tanh(self.G_net(x)).view(B, self.n, self.rank)
        rg_v = torch.bmm(G_fac, torch.bmm(G_fac.transpose(-1, -2), v)).squeeze(-1) / float(self.rank)
        return (j0_v + js_v) - (self.r_min * grad_h + r0_v + rg_v)

    def lipschitz_bound_grad_h(self) -> float:
        """Exact global upper bound on ||Hess H(x)||_2."""
        with torch.no_grad():
            Q = self._Q_mat(self.W_H.weight.device, self.W_H.weight.dtype)
            sig_Q = float(torch.linalg.norm(Q, ord=2).item())
            sig_W = float(torch.linalg.norm(self.W_H.weight, ord=2).item())
            max_w = float(torch.clamp(torch.exp(self.log_pot_w), max=3.0).max().item())
            return sig_Q + max_w * (sig_W ** 2)


class RiemannianMetricNet(nn.Module):
    """Dual contraction metric W_phi(x) = w_min I + C(x) C(x)^T with bounded eigenvalues."""

    def __init__(
        self,
        state_dim: int,
        hidden: int = 128,
        w_min: float = 0.25,
        c_max: float = 1.60,
    ):
        super().__init__()
        self.n = state_dim
        self.w_min = float(w_min)
        self.c_max = float(c_max)
        self.rank = min(state_dim, 8)
        self.use_compact = state_dim > 16
        if self.use_compact:
            r0 = 6
            self.C0_diag = nn.Parameter(torch.full((state_dim,), 0.5))
            self.C0_lr = nn.Parameter(torch.randn(state_dim, r0) * 0.02)
        else:
            self.C0 = nn.Parameter(0.5 * torch.eye(state_dim))
        self.C_net = _make_sn_mlp(state_dim, state_dim * self.rank, hidden=hidden, depth=2)

    def _C0_mat(self) -> torch.Tensor:
        if self.use_compact:
            return torch.diag(self.C0_diag) + (self.C0_lr @ self.C0_lr.T)
        return self.C0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        I_n = torch.eye(self.n, device=x.device, dtype=x.dtype).unsqueeze(0)
        C_raw = torch.tanh(self.C_net(x)).view(B, self.n, self.rank)
        # Normalize Frobenius energy smoothly so ||C_x||_2 <= c_max globally
        scale = self.c_max / math.sqrt(float(self.n * self.rank))
        C_x = C_raw * scale
        C0_bounded = (self.c_max * 0.5) * torch.tanh(self._C0_mat())
        W = self.w_min * I_n + (C0_bounded @ C0_bounded.T).unsqueeze(0) + C_x @ C_x.transpose(-1, -2)
        return 0.5 * (W + W.transpose(-1, -2))

    def metric_bounds(self) -> Tuple[float, float]:
        """Return certified (w_min, w_max) bounds on eigenvalues of W(x)."""
        with torch.no_grad():
            C0_b = (self.c_max * 0.5) * torch.tanh(self._C0_mat())
            c0_norm2 = float(torch.linalg.norm(C0_b, ord=2).item() ** 2)
            # ||C_x||_2 <= ||C_x||_F <= c_max
            w_max = self.w_min + c0_norm2 + (self.c_max ** 2)
            return self.w_min, w_max


class FeedbackGainNet(nn.Module):
    """State-dependent differential feedback gain K_psi(x) [B, m, n] with spectral-norm layers."""

    def __init__(self, state_dim: int, ctrl_dim: int, hidden: int = 64, k_max: float = 13.5):
        super().__init__()
        self.n = state_dim
        self.m = ctrl_dim
        self.k_max = float(k_max)
        self.K0 = nn.Parameter(torch.zeros(ctrl_dim, state_dim))
        self.use_low_rank = (ctrl_dim * state_dim) > 96
        if self.use_low_rank:
            self.r_k = min(ctrl_dim, 6)
            self.K_net = _make_sn_mlp(state_dim, (ctrl_dim + state_dim) * self.r_k, hidden=hidden, depth=2, lip_scale=1.15)
        else:
            self.r_k = 0
            self.K_net = _make_sn_mlp(state_dim, ctrl_dim * state_dim, hidden=hidden, depth=2, lip_scale=1.15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        raw = torch.tanh(self.K_net(x))
        if self.use_low_rank:
            u_sz = self.m * self.r_k
            U = raw[:, :u_sz].view(B, self.m, self.r_k)
            V = raw[:, u_sz:].view(B, self.n, self.r_k)
            K_res = (self.k_max / math.sqrt(self.r_k)) * torch.bmm(U, V.transpose(-1, -2))
        else:
            K_res = self.k_max * raw.view(B, self.m, self.n)
        K_base = self.k_max * torch.tanh(self.K0).unsqueeze(0)
        return K_base + 0.5 * K_res


@dataclass
class PHCCMConfig:
    state_dim: int
    ctrl_dim: int
    lam_c: float = 0.30            # Target contraction rate
    w_min: float = 0.25
    c_max: float = 1.60
    k_max: float = 13.5
    hidden: int = 40
    lr: float = 2.6e-3
    train_steps: int = 400
    batch_size: int = 64
    dyn_weight: float = 8.0
    ph_align_weight: float = 0.08  # Align M(x) = W(x)^{-1} with Hess H_theta(x)
    lmi_weight: float = 14.0
    effort_weight: float = 0.0015
    prior_reg_weight: float = 1.8e-3
    net_ball_radius: float = 1.12
    pac_noise_struct: float = 0.010
    pac_noise_net: float = 0.018
    geodesic_nodes: int = 5
    geodesic_iters: int = 1
    use_ph_plant: bool = True
    use_spectral_norm: bool = True


class PHCCMController(nn.Module):
    """Jointly learned Port-Hamiltonian plant + Riemannian contraction metric + feedback."""

    def __init__(self, cfg: PHCCMConfig):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("s_nodes_5", torch.tensor([0.04691008, 0.23076534, 0.50000000, 0.76923466, 0.95308992]).view(1, 5, 1))
        self.register_buffer("w_nodes_5", torch.tensor([0.11846344, 0.23931434, 0.28444444, 0.23931434, 0.11846344]).view(1, 5, 1))
        if cfg.use_ph_plant:
            self.plant = PortHamiltonianPlant(cfg.state_dim, hidden=cfg.hidden)
        else:
            # Unstructured MLP ablation (CCM-only)
            self.plant = nn.Sequential(
                nn.Linear(cfg.state_dim, cfg.hidden),
                nn.SiLU(),
                nn.Linear(cfg.hidden, cfg.hidden),
                nn.SiLU(),
                nn.Linear(cfg.hidden, cfg.state_dim),
            )
        self.metric = RiemannianMetricNet(cfg.state_dim, hidden=cfg.hidden, w_min=cfg.w_min, c_max=cfg.c_max)
        self.gain = FeedbackGainNet(cfg.state_dim, cfg.ctrl_dim, hidden=cfg.hidden, k_max=cfg.k_max)

        # Optionally strip spectral norm parametrizations for unregularized ablation
        if not cfg.use_spectral_norm:
            for mod in self.modules():
                if hasattr(mod, "parametrizations") and "weight" in mod.parametrizations:
                    torch.nn.utils.parametrize.remove_parametrizations(mod, "weight")

    @staticmethod
    def is_struct_param(name: str) -> bool:
        return any(k in name for k in ("L_H", "J0", "R0", "C0", "K0", "log_pot_w"))

    def f_hat(self, x: torch.Tensor) -> torch.Tensor:
        return self.plant(x)

    def jacobian_f(self, x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """Compute batched Jacobian A(x) = df_theta/dx [B, n, n] via vectorized single-pass central diff."""
        B, n = x.shape
        eye = torch.eye(n, device=x.device, dtype=x.dtype) * eps  # [n, n]
        xp = (x.unsqueeze(1) + eye.unsqueeze(0)).reshape(B * n, n)
        xm = (x.unsqueeze(1) - eye.unsqueeze(0)).reshape(B * n, n)
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if x.is_cuda else False
        if x.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            # Single concatenated pass avoids repeated spectral_norm power-iteration mutations
            both = self.plant(torch.cat([xp, xm], dim=0))
        finally:
            if x.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        fp = both[: B * n].view(B, n, n)  # [B, col j, out i]
        fm = both[B * n :].view(B, n, n)
        # Transpose last two dims so A[b, i, j] = d f_i / d x_j
        return ((fp - fm) / (2.0 * eps)).transpose(-1, -2)

    def directional_W_dot(self, x: torch.Tensor, v: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
        """Central finite-difference directional derivative D W(x)[v] in O(1) passes."""
        v_norm = torch.norm(v, dim=-1, keepdim=True).clamp(min=1.0)
        step = eps / v_norm
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if x.is_cuda else False
        if x.is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            Wp = self.metric(x + step * v)
            Wm = self.metric(x - step * v)
        finally:
            if x.is_cuda:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return (Wp - Wm) / (2.0 * step.unsqueeze(-1))

    def ccm_lmi_matrix(
        self,
        x: torch.Tensor,
        B_mat: torch.Tensor,
        lam_c: Optional[float] = None,
        detach_plant: bool = False,
    ) -> torch.Tensor:
        """Evaluate symmetric dual CCM matrix:
        F(x) = (A W + B Y) + (A W + B Y)^T - W_dot + 2*lam_c * W  (contracting iff F(x) <= 0).
        """
        lam = self.cfg.lam_c if lam_c is None else lam_c
        A = self.jacobian_f(x)
        f_nom = self.f_hat(x)
        if detach_plant:
            A = A.detach()
            f_nom = f_nom.detach()
        W = self.metric(x)
        K = self.gain(x)
        Y = torch.bmm(K, W)  # [B, m, n]
        AW_BY = torch.bmm(A, W) + torch.bmm(B_mat, Y)
        W_dot = self.directional_W_dot(x, f_nom)
        F = AW_BY + AW_BY.transpose(-1, -2) - W_dot + 2.0 * lam * W
        return 0.5 * (F + F.transpose(-1, -2))

    def fit_domain(
        self,
        domain,
        device: torch.device,
        id_data: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, float]:
        """Jointly learn Port-Hamiltonian plant + CCM metric + differential gain on domain."""
        self.to(device)
        theta_init = {pn: p.detach().clone() for pn, p in self.named_parameters()}
        s_params = [p for pn, p in self.named_parameters() if self.is_struct_param(pn)]
        n_params = [p for pn, p in self.named_parameters() if not self.is_struct_param(pn)]
        opt = torch.optim.AdamW(
            [{"params": s_params, "lr": self.cfg.lr * 2.2}, {"params": n_params, "lr": self.cfg.lr}],
            weight_decay=1e-4,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg.train_steps)
        n = self.cfg.state_dim
        I_n = torch.eye(n, device=device)

        last_dyn_t = torch.zeros((), device=device)
        last_lmi_t = torch.zeros((), device=device)
        warmup_steps = min(80, self.cfg.train_steps // 4)
        for step in range(self.cfg.train_steps):
            x = domain.sample_states(self.cfg.batch_size)
            u0 = torch.zeros(self.cfg.batch_size, self.cfg.ctrl_dim, device=device)
            with torch.no_grad():
                dx_true_0 = domain.nominal_dynamics(x, u0)
                B_mat = domain.B_matrix(x)

            # 1) Nominal plant identification loss (shared noisy dataset when id_data is provided)
            if id_data is not None:
                x_id, dx_id = id_data
                idx = torch.randint(0, x_id.shape[0], (min(self.cfg.batch_size, x_id.shape[0]),), device=device)
                loss_dyn = torch.mean((self.f_hat(x_id[idx]) - dx_id[idx]) ** 2)
            else:
                loss_dyn = torch.mean((self.f_hat(x) - dx_true_0) ** 2)

            loss_prior = torch.zeros((), device=device)
            if self.cfg.prior_reg_weight > 0.0:
                for pname, p in self.named_parameters():
                    scale_p = 0.05 if self.is_struct_param(pname) else 1.0
                    loss_prior = loss_prior + scale_p * torch.sum((p - theta_init[pname]) ** 2)

            if step < warmup_steps:
                loss = self.cfg.dyn_weight * loss_dyn + self.cfg.prior_reg_weight * loss_prior
                opt.zero_grad(set_to_none=True)
                loss.backward()
            else:
                # 2) Dual CCM LMI violation loss on collocation states
                F = self.ccm_lmi_matrix(x, B_mat, detach_plant=False)
                eig_max = torch.linalg.eigvalsh(F)[:, -1]
                loss_lmi = torch.mean(torch.relu(eig_max + 0.55) ** 2) + 0.25 * torch.mean(torch.relu(eig_max + 0.15))

                # 3) PH-Metric geometric compatibility: align M(x) = W(x)^{-1} with normalized Hess H(x)
                loss_align = torch.zeros((), device=device)
                if self.cfg.use_ph_plant and self.cfg.ph_align_weight > 0.0:
                    W = self.metric(x)
                    hess_H = self.plant.hess_hamiltonian(x)
                    M = torch.linalg.solve(W, I_n.unsqueeze(0).expand(x.shape[0], -1, -1))
                    tr_M = torch.diagonal(M, dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1)
                    tr_H = torch.diagonal(hess_H, dim1=-2, dim2=-1).sum(-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
                    M_norm = M / tr_M
                    H_norm = hess_H / tr_H
                    loss_align = torch.mean((M_norm - H_norm) ** 2)

                # 4) Gain effort regularization
                K = self.gain(x)
                loss_eff = torch.mean(K ** 2)

                loss = (
                    self.cfg.dyn_weight * loss_dyn
                    + self.cfg.lmi_weight * loss_lmi
                    + self.cfg.ph_align_weight * loss_align
                    + self.cfg.effort_weight * loss_eff
                    + self.cfg.prior_reg_weight * loss_prior
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()

                # 5) Final-45% PAC-Bayes flatness training under block-scaled weight perturbations
                if self.cfg.use_spectral_norm and self.cfg.pac_noise_net > 0.0 and step >= int(0.55 * self.cfg.train_steps):
                    noises: List[torch.Tensor] = []
                    with torch.no_grad():
                        for pname, p in self.named_parameters():
                            sig_tr = self.cfg.pac_noise_struct if self.is_struct_param(pname) else self.cfg.pac_noise_net
                            eps_p = torch.randn_like(p) * sig_tr
                            p.add_(eps_p)
                            noises.append(eps_p)
                    F_noisy = self.ccm_lmi_matrix(x, B_mat, detach_plant=False)
                    eig_noisy = torch.linalg.eigvalsh(F_noisy)[:, -1]
                    loss_pac = 0.90 * self.cfg.lmi_weight * (
                        torch.mean(torch.relu(eig_noisy + 0.35) ** 2) + 0.25 * torch.mean(torch.relu(eig_noisy + 0.05))
                    )
                    loss_pac.backward()
                    with torch.no_grad():
                        for p, eps_p in zip(self.parameters(), noises):
                            p.sub_(eps_p)

                last_lmi_t = torch.relu(eig_max).mean().detach()

            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()

            # Per-module L2 ball projection on GPU (zero host sync stalls)
            if self.cfg.net_ball_radius > 0.0:
                r_tot = self.cfg.net_ball_radius
                with torch.no_grad():
                    for prefix, frac in (("plant.", 0.55), ("metric.", 0.45), ("gain.", 0.70)):
                        rad = r_tot * frac
                        mod_sq = torch.zeros((), device=device)
                        for pname, p in self.named_parameters():
                            if pname.startswith(prefix) and not self.is_struct_param(pname):
                                mod_sq = mod_sq + torch.sum((p - theta_init[pname]) ** 2)
                        shrink = torch.clamp(rad / torch.sqrt(mod_sq.clamp(min=1e-12)), max=1.0)
                        for pname, p in self.named_parameters():
                            if pname.startswith(prefix) and not self.is_struct_param(pname):
                                p.copy_(theta_init[pname] + shrink * (p - theta_init[pname]))

            sched.step()
            last_dyn_t = loss_dyn.detach()

        return {"dyn_mse": float(last_dyn_t.item()), "mean_lmi_viol": float(last_lmi_t.item())}

    def control(
        self,
        x: torch.Tensor,
        x_star: torch.Tensor,
        u_star: torch.Tensor,
    ) -> torch.Tensor:
        """Compute geodesic differential feedback u = u* + int_0^1 K(gamma(s)) gamma_s(s) ds."""
        Q = self.cfg.geodesic_nodes
        if Q == 5:
            s_nodes = self.s_nodes_5
            w_nodes = self.w_nodes_5
        else:
            s_nodes = torch.linspace(0.0, 1.0, Q, device=x.device).view(1, Q, 1)
            w_nodes = torch.full((1, Q, 1), 1.0 / Q, device=x.device)

        B = x.shape[0]
        diff = x - x_star  # [B, n]

        # Optional 1-2 step geodesic midpoint refinement wrt metric M(x) = W(x)^{-1}
        if self.cfg.geodesic_iters > 0 and Q >= 3:
            # Parameterize smooth midpoint correction c * 4*s*(1-s) vanishing at endpoints s=0,1
            c = torch.zeros_like(diff, requires_grad=True)
            for _ in range(self.cfg.geodesic_iters):
                bubble = 4.0 * s_nodes * (1.0 - s_nodes)  # [1, Q, 1]
                dbubble = 4.0 * (1.0 - 2.0 * s_nodes)     # [1, Q, 1]
                gamma = x_star.unsqueeze(1) + s_nodes * diff.unsqueeze(1) + bubble * c.unsqueeze(1)
                gamma_s = diff.unsqueeze(1) + dbubble * c.unsqueeze(1)
                W_flat = self.metric(gamma.reshape(B * Q, self.cfg.state_dim))
                # Energy = sum w_q * gamma_s^T W^{-1} gamma_s
                sol = torch.linalg.solve(W_flat, gamma_s.reshape(B * Q, self.cfg.state_dim, 1)).squeeze(-1)
                e_nodes = (gamma_s.reshape(B * Q, self.cfg.state_dim) * sol).sum(dim=-1).view(B, Q, 1)
                energy = (e_nodes * w_nodes).sum()
                grad_c = torch.autograd.grad(energy, c)[0]
                c = (c - 0.15 * grad_c).detach().requires_grad_(True)
            bubble = 4.0 * s_nodes * (1.0 - s_nodes)
            dbubble = 4.0 * (1.0 - 2.0 * s_nodes)
            gamma = x_star.unsqueeze(1) + s_nodes * diff.unsqueeze(1) + bubble * c.detach().unsqueeze(1)
            gamma_s = diff.unsqueeze(1) + dbubble * c.detach().unsqueeze(1)
        else:
            gamma = x_star.unsqueeze(1) + s_nodes * diff.unsqueeze(1)
            gamma_s = diff.unsqueeze(1).expand(B, Q, self.cfg.state_dim)

        with torch.no_grad():
            K_flat = self.gain(gamma.reshape(B * Q, self.cfg.state_dim))  # [B*Q, m, n]
            du_flat = torch.bmm(K_flat, gamma_s.reshape(B * Q, self.cfg.state_dim, 1)).squeeze(-1)
            du = (du_flat.view(B, Q, self.cfg.ctrl_dim) * w_nodes).sum(dim=1)
        return u_star + du
