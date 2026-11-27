"""Four cross-domain nonlinear control benchmarks (GPU-batched RK4) for Paper 7 (PH-CCM).

Domains:
1. QuadrotorPayload (n=8, m=2): Under-actuated planar quadrotor with elastic suspended payload,
   aerodynamic drag, +-30% payload mass mismatch, and wind gusts.
2. IEEE39BusGrid (n=30, m=10): 10-generator IEEE 39-bus New England power grid transient stability
   (rotor angle delta, frequency omega, transient EMF E'q) under 3-phase fault & load shocks.
3. FluidThermalPDE2D (n=64, m=16): 2D Burgers / advection-diffusion-reaction thermal-fluid PDE on
   an 8x8 spatial grid with 16 localized actuators and Reynolds viscosity mismatch.
4. BioGRN (n=6, m=3): Nonlinear Hill-kinetics 6-gene regulatory cascade with transcriptional burst
   disturbances and kinetic degradation parameter drift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch


@dataclass
class DomainSpec:
    name: str
    state_dim: int
    ctrl_dim: int
    dt: float
    horizon_steps: int
    u_limit: float
    state_bound: float
    nominal_disturbance: float
    mismatch_scale: float


class BaseControlDomain:
    spec: DomainSpec

    def __init__(self, device: torch.device):
        self.device = device

    def sample_states(self, n: int, rng: torch.Generator | None = None) -> torch.Tensor:
        raise NotImplementedError

    def target_trajectory(self, t: torch.Tensor, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (x_star [B, n], u_star [B, m]) equilibrium/reference at time t."""
        raise NotImplementedError

    def true_dynamics(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        w: torch.Tensor,
        mismatch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def nominal_dynamics(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        w0 = torch.zeros_like(x)
        return self.true_dynamics(x, u, w0, mismatch=None)

    def B_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """Control effectiveness matrix B(x) [B, n, m] for affine-in-control systems."""
        raise NotImplementedError

    def sample_mismatch(self, batch_size: int, severity: float = 1.0) -> Dict[str, torch.Tensor]:
        return {}

    def disturbance(self, t: float, batch_size: int, severity: float = 1.0) -> torch.Tensor:
        raise NotImplementedError

    def step_rk4(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        t: float,
        dt: float,
        w: torch.Tensor,
        mismatch: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        u_clamped = torch.clamp(u, -self.spec.u_limit, self.spec.u_limit)
        k1 = self.true_dynamics(x, u_clamped, w, mismatch)
        k2 = self.true_dynamics(x + 0.5 * dt * k1, u_clamped, w, mismatch)
        k3 = self.true_dynamics(x + 0.5 * dt * k2, u_clamped, w, mismatch)
        k4 = self.true_dynamics(x + dt * k3, u_clamped, w, mismatch)
        return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ---------------------------------------------------------------------------
# 1. Planar Quadrotor + Elastic Suspended Payload (n=8, m=2)
# ---------------------------------------------------------------------------

class QuadrotorPayload(BaseControlDomain):
    def __init__(self, device: torch.device):
        super().__init__(device)
        self.spec = DomainSpec(
            name="Quadrotor-Payload",
            state_dim=8,
            ctrl_dim=2,
            dt=0.02,
            horizon_steps=200,
            u_limit=12.0,
            state_bound=2.5,
            nominal_disturbance=0.65,
            mismatch_scale=0.30,
        )
        self.m_q = 1.2
        self.m_p = 0.35
        self.I_q = 0.08
        self.l_p = 0.65
        self.g = 9.81
        self.c_drag = 0.25
        self.c_p = 0.35

    def sample_states(self, n: int, rng=None) -> torch.Tensor:
        scales = torch.tensor([1.4, 1.4, 0.55, 1.5, 1.5, 1.2, 0.55, 1.2], device=self.device)
        return (torch.rand(n, 8, device=self.device) * 2.0 - 1.0) * scales

    def target_trajectory(self, t: torch.Tensor, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Smooth figure-8 / hover-shift reference in (px, pz)
        if t.ndim == 0:
            tt = t.expand(batch_size)
        else:
            tt = t
        px = 0.6 * torch.sin(0.9 * tt)
        vx = 0.6 * 0.9 * torch.cos(0.9 * tt)
        pz = 0.35 * torch.sin(1.8 * tt)
        vz = 0.35 * 1.8 * torch.cos(1.8 * tt)
        x_star = torch.stack([px, pz, torch.zeros_like(px), vx, vz, torch.zeros_like(px), torch.zeros_like(px), torch.zeros_like(px)], dim=-1)
        u_star = torch.zeros(batch_size, 2, device=self.device)
        return x_star, u_star

    def B_matrix(self, x: torch.Tensor) -> torch.Tensor:
        Bsz = x.shape[0]
        theta = torch.clamp(x[:, 2], -1.1, 1.1)
        B = torch.zeros(Bsz, 8, 2, device=x.device, dtype=x.dtype)
        m_tot = self.m_q + self.m_p
        B[:, 3, 0] = -torch.sin(theta) / m_tot
        B[:, 4, 0] = torch.cos(theta) / m_tot
        B[:, 5, 1] = 1.0 / self.I_q
        return B

    def sample_mismatch(self, batch_size: int, severity: float = 1.0) -> Dict[str, torch.Tensor]:
        s = self.spec.mismatch_scale * severity
        return {
            "mass_mult": 1.0 + (torch.rand(batch_size, 1, device=self.device) * 2.0 - 1.0) * s,
            "inertia_mult": 1.0 + (torch.rand(batch_size, 1, device=self.device) * 2.0 - 1.0) * s,
        }

    def disturbance(self, t: float, batch_size: int, severity: float = 1.0) -> torch.Tensor:
        amp = self.spec.nominal_disturbance * severity
        w = torch.zeros(batch_size, 8, device=self.device)
        gust_x = amp * (0.7 * math.sin(2.5 * t) + 0.5 * math.cos(5.3 * t))
        gust_z = amp * 0.6 * math.cos(3.1 * t)
        w[:, 3] = gust_x + torch.randn(batch_size, device=self.device) * (0.20 * amp)
        w[:, 4] = gust_z + torch.randn(batch_size, device=self.device) * (0.20 * amp)
        w[:, 5] = torch.randn(batch_size, device=self.device) * (0.35 * amp)
        w[:, 7] = torch.randn(batch_size, device=self.device) * (0.30 * amp)
        return w

    def true_dynamics(self, x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, mismatch=None) -> torch.Tensor:
        px, pz, th, vx, vz, dth, qp, dqp = [x[:, i] for i in range(8)]
        th_c = torch.clamp(th, -1.25, 1.25)
        qp_c = torch.clamp(qp, -1.25, 1.25)

        m_mult = mismatch["mass_mult"].squeeze(-1) if mismatch else 1.0
        i_mult = mismatch["inertia_mult"].squeeze(-1) if mismatch else 1.0
        m_tot = (self.m_q + self.m_p) * m_mult
        I_eff = self.I_q * i_mult

        thrust = (self.m_q + self.m_p) * self.g + u[:, 0]
        torque = u[:, 1]

        ax = -thrust * torch.sin(th_c) / m_tot - self.c_drag * vx + 0.45 * self.m_p * self.g * torch.sin(qp_c) / m_tot
        az = thrust * torch.cos(th_c) / m_tot - self.g - self.c_drag * vz - 0.15 * self.c_p * qp_c
        ddth = torque / I_eff - 0.15 * dth - 0.35 * torch.sin(th_c - qp_c)
        ddqp = -(self.g / self.l_p) * torch.sin(qp_c) - self.c_p * dqp + 0.35 * ax * torch.cos(qp_c) / self.l_p

        dx = torch.stack([vx, vz, dth, ax, az, ddth, dqp, ddqp], dim=-1)
        return dx + w


# ---------------------------------------------------------------------------
# 2. IEEE 39-Bus New England Power Microgrid (10 Generators, n=30, m=10)
# ---------------------------------------------------------------------------

class IEEE39BusGrid(BaseControlDomain):
    def __init__(self, device: torch.device):
        super().__init__(device)
        self.n_gen = 10
        self.spec = DomainSpec(
            name="IEEE-39Bus-Grid",
            state_dim=30,
            ctrl_dim=10,
            dt=0.015,
            horizon_steps=200,
            u_limit=5.0,
            state_bound=2.0,
            nominal_disturbance=0.55,
            mismatch_scale=0.25,
        )
        # Standard IEEE 39-bus generator inertias H_i and damping D_i (G1..G10)
        H = torch.tensor([500.0, 30.3, 35.8, 28.6, 26.0, 34.8, 26.4, 24.3, 34.5, 42.0], device=device) / 10.0
        D = torch.tensor([4.0, 1.8, 1.9, 1.7, 1.6, 1.9, 1.6, 1.5, 1.8, 2.0], device=device)
        self.M = 2.0 * H / (2.0 * math.pi * 60.0) * 20.0  # scaled per-unit time constant
        self.D = D
        self.Tdo = torch.tensor([7.0, 6.56, 5.7, 5.69, 5.4, 7.3, 5.66, 6.7, 4.79, 10.2], device=device) * 0.3

        # Deterministic Kron-reduced symmetric coupling susceptance B_ij & conductance G_ij
        gen = torch.Generator(device="cpu").manual_seed(39)
        A_rand = torch.rand(10, 10, generator=gen) * 0.65 + 0.25
        B_mat = 0.5 * (A_rand + A_rand.T)
        B_mat.fill_diagonal_(0.0)
        self.B_cpl = B_mat.to(device)
        self.G_cpl = (0.08 * B_mat).to(device)
        self.E_eq = torch.ones(10, device=device)

    def sample_states(self, n: int, rng=None) -> torch.Tensor:
        delta = (torch.rand(n, 10, device=self.device) * 2.0 - 1.0) * 0.65
        omega = (torch.rand(n, 10, device=self.device) * 2.0 - 1.0) * 0.90
        de = (torch.rand(n, 10, device=self.device) * 2.0 - 1.0) * 0.40
        return torch.cat([delta, omega, de], dim=-1)

    def target_trajectory(self, t: torch.Tensor, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_star = torch.zeros(batch_size, 30, device=self.device)
        u_star = torch.zeros(batch_size, 10, device=self.device)
        return x_star, u_star

    def B_matrix(self, x: torch.Tensor) -> torch.Tensor:
        Bsz = x.shape[0]
        B = torch.zeros(Bsz, 30, 10, device=x.device, dtype=x.dtype)
        idx = torch.arange(10, device=x.device)
        B[:, 10 + idx, idx] = 1.0 / self.M
        B[:, 20 + idx, idx] = 0.35 / self.Tdo
        return B

    def sample_mismatch(self, batch_size: int, severity: float = 1.0) -> Dict[str, torch.Tensor]:
        s = self.spec.mismatch_scale * severity
        return {
            "line_trip": 1.0 + (torch.rand(batch_size, 1, device=self.device) * 2.0 - 1.0) * s,
        }

    def disturbance(self, t: float, batch_size: int, severity: float = 1.0) -> torch.Tensor:
        amp = self.spec.nominal_disturbance * severity
        w = torch.zeros(batch_size, 30, device=self.device)
        # 3-phase fault impulse during t in [0.15, 0.45] plus continuous renewable noise
        fault = (2.2 * amp) if (0.15 <= t <= 0.45) else 0.0
        w[:, 10:20] = fault * math.sin(10.0 * t + 0.5) + torch.randn(batch_size, 10, device=self.device) * (0.25 * amp)
        w[:, 20:30] = torch.randn(batch_size, 10, device=self.device) * (0.10 * amp)
        return w

    def true_dynamics(self, x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, mismatch=None) -> torch.Tensor:
        delta = x[:, :10]
        omega = x[:, 10:20]
        de = x[:, 20:30]
        E = torch.clamp(self.E_eq.unsqueeze(0) + de, 0.25, 2.0)

        diff = delta.unsqueeze(2) - delta.unsqueeze(1)  # [B, 10, 10]
        EE = E.unsqueeze(2) * E.unsqueeze(1)
        cpl_scale = mismatch["line_trip"].unsqueeze(-1) if mismatch else 1.0
        p_elec = (EE * (self.B_cpl.unsqueeze(0) * cpl_scale * torch.sin(diff) + self.G_cpl.unsqueeze(0) * (1.0 - torch.cos(diff)))).sum(dim=2)

        ddelta = omega
        domega = (-p_elec - self.D.unsqueeze(0) * omega + u) / self.M.unsqueeze(0)
        dde = (-de - 0.25 * (E - 1.0) + 0.15 * torch.cos(delta) - 0.15 + 0.35 * u) / self.Tdo.unsqueeze(0)
        return torch.cat([ddelta, domega, dde], dim=-1) + w


# ---------------------------------------------------------------------------
# 3. 2D Burgers / Advection-Diffusion-Reaction Fluid-Thermal PDE (n=64, m=16)
# ---------------------------------------------------------------------------

class FluidThermalPDE2D(BaseControlDomain):
    def __init__(self, device: torch.device, grid_shape: Tuple[int, int] = (8, 8)):
        super().__init__(device)
        ny, nx = grid_shape
        self.grid_y = ny
        self.grid_x = nx
        self.grid_n = nx
        sdim = ny * nx
        cdim = sdim // 4
        self.spec = DomainSpec(
            name=f"FluidThermal-PDE-2D" if sdim == 64 else f"FluidThermal-PDE-{sdim}",
            state_dim=sdim,
            ctrl_dim=cdim,
            dt=0.02,
            horizon_steps=150,
            u_limit=6.0,
            state_bound=2.5,
            nominal_disturbance=0.45,
            mismatch_scale=0.30,
        )
        # 2D discrete Laplacian L_2d [sdim, sdim] and Advection operator D_x + D_y on (ny, nx) grid
        def _diff_1d(n_pt: int):
            L1 = -2.0 * torch.eye(n_pt) + torch.diag(torch.ones(n_pt - 1), 1) + torch.diag(torch.ones(n_pt - 1), -1)
            L1[0, -1] = 1.0
            L1[-1, 0] = 1.0
            D1 = 0.5 * (torch.diag(torch.ones(n_pt - 1), 1) - torch.diag(torch.ones(n_pt - 1), -1))
            D1[0, -1] = -0.5
            D1[-1, 0] = 0.5
            return L1, D1

        Ly, Dy = _diff_1d(ny)
        Lx, Dx = _diff_1d(nx)
        Iy, Ix = torch.eye(ny), torch.eye(nx)
        self.L2d = (torch.kron(Iy, Lx) + torch.kron(Ly, Ix)).to(device)
        self.GradSum = (torch.kron(Iy, Dx) + torch.kron(Dy, Ix)).to(device)

        # Localized 2x2 block actuators covering the (ny, nx) spatial grid
        B = torch.zeros(sdim, cdim, device=device)
        a_idx = 0
        for by in range(ny // 2):
            for bx in range(nx // 2):
                for dy in range(2):
                    for dx in range(2):
                        r = by * 2 + dy
                        c = bx * 2 + dx
                        B[r * nx + c, a_idx] = 0.5
                a_idx += 1
        self.B_static = B
        self.nu = 0.18
        self.react = 0.35

    def sample_states(self, n: int, rng=None) -> torch.Tensor:
        # Smooth spatial modes plus random perturbation
        z = torch.randn(n, self.spec.state_dim, device=self.device) * 0.75
        return torch.clamp(z, -2.0, 2.0)

    def target_trajectory(self, t: torch.Tensor, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x_star = torch.zeros(batch_size, self.spec.state_dim, device=self.device)
        u_star = torch.zeros(batch_size, self.spec.ctrl_dim, device=self.device)
        return x_star, u_star

    def B_matrix(self, x: torch.Tensor) -> torch.Tensor:
        return self.B_static.unsqueeze(0).expand(x.shape[0], -1, -1)

    def sample_mismatch(self, batch_size: int, severity: float = 1.0) -> Dict[str, torch.Tensor]:
        s = self.spec.mismatch_scale * severity
        return {
            "nu_mult": 1.0 + (torch.rand(batch_size, 1, device=self.device) * 2.0 - 1.0) * s,
        }

    def disturbance(self, t: float, batch_size: int, severity: float = 1.0) -> torch.Tensor:
        amp = self.spec.nominal_disturbance * severity
        spatial = torch.sin(torch.linspace(0.0, 2.0 * math.pi, self.spec.state_dim, device=self.device) + 3.0 * t).unsqueeze(0)
        return amp * (0.65 * spatial + 0.35 * torch.randn(batch_size, self.spec.state_dim, device=self.device))

    def true_dynamics(self, x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, mismatch=None) -> torch.Tensor:
        nu_eff = self.nu * (mismatch["nu_mult"] if mismatch else 1.0)
        diff_term = nu_eff * (x @ self.L2d.T)
        # Nonlinear Burgers advection: -0.35 * x * (Grad x)
        adv_term = -0.35 * x * (x @ self.GradSum.T)
        # Cubic reaction stabilization / destabilization near saturation
        react_term = self.react * (x - 0.4 * torch.clamp(x, -3.0, 3.0).pow(3))
        ctrl_term = u @ self.B_static.T
        return diff_term + adv_term - react_term + ctrl_term + w


# ---------------------------------------------------------------------------
# 4. Nonlinear Biological Gene Regulatory Network (Hill Kinetics, n=6, m=3)
# ---------------------------------------------------------------------------

class BioGRN(BaseControlDomain):
    def __init__(self, device: torch.device):
        super().__init__(device)
        self.spec = DomainSpec(
            name="Biological-GRN",
            state_dim=6,
            ctrl_dim=3,
            dt=0.025,
            horizon_steps=180,
            u_limit=4.5,
            state_bound=2.5,
            nominal_disturbance=0.40,
            mismatch_scale=0.25,
        )
        # Cooperative 6-gene repressilator-toggle network shifted to homeostatic origin x=0
        self.gamma = torch.tensor([0.9, 1.0, 0.85, 1.1, 0.95, 1.05], device=device)
        # Cyclic mutual repression + cross-module activation adjacency
        W_rep = torch.zeros(6, 6, device=device)
        for i in range(6):
            W_rep[i, (i - 1) % 6] = 1.2
        self.W_rep = W_rep
        W_act = torch.zeros(6, 6, device=device)
        W_act[0, 3] = 0.65
        W_act[2, 5] = 0.65
        W_act[4, 1] = 0.65
        self.W_act = W_act
        B = torch.zeros(6, 3, device=device)
        B[0, 0] = 1.0
        B[2, 1] = 1.0
        B[4, 2] = 1.0
        B[1, 0] = 0.35
        B[3, 1] = 0.35
        B[5, 2] = 0.35
        self.B_static = B

    def sample_states(self, n: int, rng=None) -> torch.Tensor:
        return (torch.rand(n, 6, device=self.device) * 2.0 - 1.0) * 1.4

    def target_trajectory(self, t: torch.Tensor, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if t.ndim == 0:
            tt = t.expand(batch_size)
        else:
            tt = t
        # Target smooth homeostatic circadian modulation on genes 0, 2, 4
        x_star = torch.zeros(batch_size, 6, device=self.device)
        x_star[:, 0] = 0.25 * torch.sin(1.2 * tt)
        x_star[:, 2] = 0.25 * torch.sin(1.2 * tt + 2.09)
        x_star[:, 4] = 0.25 * torch.sin(1.2 * tt + 4.18)
        u_star = torch.zeros(batch_size, 3, device=self.device)
        return x_star, u_star

    def B_matrix(self, x: torch.Tensor) -> torch.Tensor:
        return self.B_static.unsqueeze(0).expand(x.shape[0], -1, -1)

    def sample_mismatch(self, batch_size: int, severity: float = 1.0) -> Dict[str, torch.Tensor]:
        s = self.spec.mismatch_scale * severity
        return {
            "gamma_mult": 1.0 + (torch.rand(batch_size, 6, device=self.device) * 2.0 - 1.0) * s,
        }

    def disturbance(self, t: float, batch_size: int, severity: float = 1.0) -> torch.Tensor:
        amp = self.spec.nominal_disturbance * severity
        burst = 0.6 * amp * math.sin(3.4 * t)
        return burst + torch.randn(batch_size, 6, device=self.device) * (0.45 * amp)

    def true_dynamics(self, x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, mismatch=None) -> torch.Tensor:
        # Map shifted expression x to positive concentration c = softplus(x + 1.0) for Hill kinetics
        c = torch.nn.functional.softplus(x + 1.0)
        hill_rep = 1.0 / (1.0 + c.pow(2.0))
        hill_act = c.pow(2.0) / (1.0 + c.pow(2.0))
        # Center equilibrium offset so f(0, 0) = 0
        c0 = torch.nn.functional.softplus(torch.ones_like(x))
        h_rep0 = 1.0 / (1.0 + c0.pow(2.0))
        h_act0 = c0.pow(2.0) / (1.0 + c0.pow(2.0))

        gamma_eff = self.gamma.unsqueeze(0) * (mismatch["gamma_mult"] if mismatch else 1.0)
        dx = -gamma_eff * x + (hill_rep - h_rep0) @ self.W_rep.T + (hill_act - h_act0) @ self.W_act.T + u @ self.B_static.T
        return dx + w


def build_domain(name: str, device: torch.device) -> BaseControlDomain:
    mapping = {
        "Quadrotor-Payload": QuadrotorPayload,
        "IEEE-39Bus-Grid": IEEE39BusGrid,
        "FluidThermal-PDE-2D": FluidThermalPDE2D,
        "Biological-GRN": BioGRN,
    }
    if name not in mapping:
        raise KeyError(f"Unknown domain {name}; choices: {list(mapping.keys())}")
    return mapping[name](device)
