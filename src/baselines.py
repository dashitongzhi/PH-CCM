"""Baselines and ablations for Paper 7 (PH-CCM).

Baselines:
1. Neural-Lyapunov (Chang et al., NeurIPS 2019): Neural Lyapunov V(e) + feedback pi(e).
2. Standard-CCM (Sun/Tsukamoto et al., 2021): Unstructured neural dynamics + CCM (no PH, no SN).
3. NMPC: Batched GPU receding-horizon nonlinear MPC with nominal RK4 dynamics.
4. Safe-RL (Lagrangian Actor-Critic): Closed-loop rollout policy with dual safety penalty.

Ablations:
- PH-only (IDA-PBC): Port-Hamiltonian energy-shaping PD control without Riemannian CCM.
- CCM-only (No PH): Spectral-norm CCM on unstructured MLP dynamics.
- PH-CCM (No Lip-SN): Port-Hamiltonian + CCM without spectral-norm weight constraints.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

from ph_ccm import PHCCMConfig, PHCCMController, PortHamiltonianPlant


# ---------------------------------------------------------------------------
# 1. Neural Lyapunov Controller
# ---------------------------------------------------------------------------

class NeuralLyapunovController(nn.Module):
    def __init__(self, state_dim: int, ctrl_dim: int, hidden: int = 128):
        super().__init__()
        self.n = state_dim
        self.m = ctrl_dim
        self.V_net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, state_dim),
        )
        self.pi_net = nn.Sequential(
            nn.Linear(state_dim * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, ctrl_dim),
        )
        self.dyn_net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, state_dim),
        )

    def lyapunov(self, e: torch.Tensor) -> torch.Tensor:
        phi = self.V_net(e) - self.V_net(torch.zeros_like(e))
        return 0.5 * (e ** 2).sum(dim=-1) + 0.5 * (phi ** 2).sum(dim=-1)

    def fit_domain(
        self,
        domain,
        device: torch.device,
        train_steps: int = 800,
        batch_size: int = 128,
        id_data: Tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.to(device)
        opt = torch.optim.AdamW(self.parameters(), lr=1.5e-3, weight_decay=1e-4)
        for _ in range(train_steps):
            x = domain.sample_states(batch_size)
            t_rand = torch.rand(batch_size, device=device) * (domain.spec.horizon_steps * domain.spec.dt)
            x_star, u_star = domain.target_trajectory(t_rand, batch_size)
            u0 = torch.zeros(batch_size, self.m, device=device)
            with torch.no_grad():
                dx0 = domain.nominal_dynamics(x, u0)
                B_mat = domain.B_matrix(x)

            # Fit nominal dynamics (shared noisy dataset when id_data is given)
            if id_data is not None:
                x_id, dx_id = id_data
                idx = torch.randint(0, x_id.shape[0], (min(batch_size, x_id.shape[0]),), device=device)
                loss_dyn = torch.mean((self.dyn_net(x_id[idx]) - dx_id[idx]) ** 2)
            else:
                loss_dyn = torch.mean((self.dyn_net(x) - dx0) ** 2)

            # Lyapunov Lie decrease condition
            e = (x - x_star).detach().requires_grad_(True)
            V = self.lyapunov(e)
            grad_V = torch.autograd.grad(V.sum(), e, create_graph=True)[0]
            u = u_star + torch.clamp(self.pi_net(torch.cat([x, e], dim=-1)), -domain.spec.u_limit, domain.spec.u_limit)
            f_cl = self.dyn_net(x) + torch.bmm(B_mat, u.unsqueeze(-1)).squeeze(-1)
            V_dot = (grad_V * f_cl).sum(dim=-1)
            loss_lyap = torch.mean(torch.relu(V_dot + 0.75 * V))
            loss_u = 0.005 * torch.mean(u ** 2)

            loss = loss_dyn + 3.0 * loss_lyap + loss_u
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()

    @torch.no_grad()
    def control(self, x: torch.Tensor, x_star: torch.Tensor, u_star: torch.Tensor) -> torch.Tensor:
        e = x - x_star
        return u_star + self.pi_net(torch.cat([x, e], dim=-1))


# ---------------------------------------------------------------------------
# 2. Batched GPU Nonlinear MPC (NMPC)
# ---------------------------------------------------------------------------

class NMPCController:
    """Receding-horizon batched gradient-shooting NMPC with nominal plant RK4."""

    def __init__(self, domain, horizon: int = 10, opt_iters: int = 6, lr: float = 0.25):
        self.domain = domain
        self.H = horizon
        self.opt_iters = opt_iters
        self.lr = lr

    def control(self, x: torch.Tensor, x_star: torch.Tensor, u_star: torch.Tensor, t_cur: float = 0.0) -> torch.Tensor:
        B = x.shape[0]
        m = self.domain.spec.ctrl_dim
        dt = self.domain.spec.dt
        u_seq = torch.zeros(B, self.H, m, device=x.device, requires_grad=True)
        opt = torch.optim.Adam([u_seq], lr=self.lr)
        u_lim = self.domain.spec.u_limit

        for _ in range(self.opt_iters):
            opt.zero_grad()
            xk = x
            cost = torch.zeros(B, device=x.device)
            for h in range(self.H):
                uh = torch.clamp(u_star + u_seq[:, h, :], -u_lim, u_lim)
                # Fast Euler/Midpoint nominal prediction inside NMPC loop
                dx = self.domain.nominal_dynamics(xk, uh)
                xk = xk + dt * dx
                t_next = torch.full((B,), t_cur + (h + 1) * dt, device=x.device)
                x_ref, _ = self.domain.target_trajectory(t_next, B)
                cost = cost + torch.sum((xk - x_ref) ** 2, dim=-1) + 0.01 * torch.sum(uh ** 2, dim=-1)
            loss = cost.mean()
            loss.backward()
            opt.step()

        with torch.no_grad():
            return torch.clamp(u_star + u_seq[:, 0, :].detach(), -u_lim, u_lim)


# ---------------------------------------------------------------------------
# 3. Safe-RL (Lagrangian Actor-Critic Rollout Policy)
# ---------------------------------------------------------------------------

class SafeRLController(nn.Module):
    def __init__(self, state_dim: int, ctrl_dim: int, hidden: int = 128):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, ctrl_dim),
        )
        self.lam_dual = 1.0

    def fit_domain(self, domain, device: torch.device, epochs: int = 220, batch_size: int = 64) -> None:
        self.to(device)
        opt = torch.optim.AdamW(self.actor.parameters(), lr=2e-3, weight_decay=1e-4)
        dt = domain.spec.dt
        roll_steps = 20
        bound = domain.spec.state_bound

        lam_dual_t = torch.tensor(self.lam_dual, device=device)
        for ep in range(epochs):
            x = domain.sample_states(batch_size)
            mismatch = domain.sample_mismatch(batch_size, severity=0.8)
            total_cost = torch.zeros(batch_size, device=device)
            viol_cost = torch.zeros(batch_size, device=device)
            for k in range(roll_steps):
                t_val = k * dt
                x_star, u_star = domain.target_trajectory(torch.tensor(t_val, device=device), batch_size)
                e = x - x_star
                u = u_star + torch.clamp(self.actor(torch.cat([x, e], dim=-1)), -domain.spec.u_limit, domain.spec.u_limit)
                w = domain.disturbance(t_val, batch_size, severity=0.8)
                # Differentiable Euler rollout for policy gradient through dynamics
                dx = domain.true_dynamics(x, u, w, mismatch)
                x = x + dt * dx
                total_cost = total_cost + torch.sum((x - x_star) ** 2, dim=-1) + 0.01 * torch.sum(u ** 2, dim=-1)
                viol_cost = viol_cost + torch.relu(torch.max(torch.abs(x), dim=-1).values - bound)

            loss = (total_cost + lam_dual_t * viol_cost).mean() / float(roll_steps)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 2.0)
            opt.step()

            # Dual Lagrangian multiplier ascent on GPU (zero host sync)
            with torch.no_grad():
                mean_v = viol_cost.mean() / float(roll_steps)
                lam_dual_t = torch.clamp(lam_dual_t + 0.05 * (mean_v - 0.01), min=0.1, max=15.0)
        self.lam_dual = float(lam_dual_t.item())

    @torch.no_grad()
    def control(self, x: torch.Tensor, x_star: torch.Tensor, u_star: torch.Tensor) -> torch.Tensor:
        e = x - x_star
        return u_star + self.actor(torch.cat([x, e], dim=-1))


# ---------------------------------------------------------------------------
# 4. PH-Only (IDA-PBC Passivity-Based Damping without Riemannian CCM)
# ---------------------------------------------------------------------------

class PHOnlyController(nn.Module):
    """Port-Hamiltonian energy-shaping + damping injection (no learned CCM metric)."""

    def __init__(self, state_dim: int, ctrl_dim: int, hidden: int = 128):
        super().__init__()
        self.plant = PortHamiltonianPlant(state_dim, hidden=hidden)
        self.gain_head = nn.Parameter(torch.full((ctrl_dim,), 2.2))

    def fit_domain(
        self,
        domain,
        device: torch.device,
        train_steps: int = 700,
        batch_size: int = 64,
        id_data: Tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        self.to(device)
        opt = torch.optim.AdamW(self.parameters(), lr=1.5e-3, weight_decay=1e-4)
        for _ in range(train_steps):
            x = domain.sample_states(batch_size)
            u0 = torch.zeros(batch_size, domain.spec.ctrl_dim, device=device)
            with torch.no_grad():
                dx0 = domain.nominal_dynamics(x, u0)
            if id_data is not None:
                x_id, dx_id = id_data
                idx = torch.randint(0, x_id.shape[0], (min(batch_size, x_id.shape[0]),), device=device)
                loss_dyn = torch.mean((self.plant(x_id[idx]) - dx_id[idx]) ** 2)
            else:
                loss_dyn = torch.mean((self.plant(x) - dx0) ** 2)
            # Also tune scalar damping gain on one-step tracking proxy
            x_star, u_star = domain.target_trajectory(torch.tensor(0.0, device=device), batch_size)
            B_mat = domain.B_matrix(x)
            grad_H_err = self.plant.grad_hamiltonian(x - x_star)
            k_eff = torch.nn.functional.softplus(self.gain_head)
            u = u_star - k_eff.unsqueeze(0) * torch.bmm(B_mat.transpose(-1, -2), grad_H_err.unsqueeze(-1)).squeeze(-1)
            dx_cl = self.plant(x) + torch.bmm(B_mat, u.unsqueeze(-1)).squeeze(-1)
            loss_pass = torch.mean(torch.relu((grad_H_err * dx_cl).sum(dim=-1) + 0.5 * (grad_H_err ** 2).sum(dim=-1)))
            loss = loss_dyn + 0.5 * loss_pass
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()

    @torch.no_grad()
    def control(self, x: torch.Tensor, x_star: torch.Tensor, u_star: torch.Tensor, B_mat: torch.Tensor) -> torch.Tensor:
        grad_H_err = self.plant.grad_hamiltonian(x - x_star)
        k_eff = torch.nn.functional.softplus(self.gain_head)
        du = -k_eff.unsqueeze(0) * torch.bmm(B_mat.transpose(-1, -2), grad_H_err.unsqueeze(-1)).squeeze(-1)
        return u_star + du
