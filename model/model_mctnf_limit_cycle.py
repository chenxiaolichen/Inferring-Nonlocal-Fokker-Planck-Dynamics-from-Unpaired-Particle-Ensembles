"""MCTNF and inverse parameters for the 2D Levy limit-cycle example."""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
from torch import nn


Tensor = torch.Tensor
LOG_2PI = math.log(2.0 * math.pi)


def ensure_t(t: Tensor | float, n: int, device: torch.device) -> Tensor:
    if torch.is_tensor(t):
        out = t.to(device=device, dtype=torch.float32)
        if out.ndim == 0:
            out = out.reshape(1, 1).repeat(n, 1)
        elif out.ndim == 1:
            out = out.reshape(-1, 1)
        if out.shape[0] == 1 and n != 1:
            out = out.repeat(n, 1)
        return out
    return torch.full((n, 1), float(t), device=device, dtype=torch.float32)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )
        last = self.net[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class TemporalAffineCoupling(nn.Module):
    """Two-dimensional time-conditioned affine coupling."""

    def __init__(
        self,
        swap: bool,
        cond_dim: int,
        hidden: int,
        scale_clip: float,
    ):
        super().__init__()
        self.swap = swap
        self.scale_clip = float(scale_clip)
        self.nn = MLP(1 + cond_dim, hidden, 2)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        gate: Tensor,
        logdet: Tensor,
        reverse: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        if self.swap:
            x_change, x_keep = x[:, :1], x[:, 1:]
        else:
            x_keep, x_change = x[:, :1], x[:, 1:]

        shift_raw, log_scale_raw = self.nn(
            torch.cat([x_keep, cond], dim=-1)
        ).chunk(2, dim=-1)
        shift = gate * shift_raw
        log_scale = gate * self.scale_clip * torch.tanh(log_scale_raw)

        if reverse:
            y_change = (x_change - shift) * torch.exp(-log_scale)
            logdet = logdet - log_scale
        else:
            y_change = x_change * torch.exp(log_scale) + shift
            logdet = logdet + log_scale

        if self.swap:
            return torch.cat([y_change, x_keep], dim=-1), logdet
        return torch.cat([x_keep, y_change], dim=-1), logdet


class TemporalActNorm(nn.Module):
    """Time-gated affine normalization that is identity at t=0."""

    def __init__(self, dim: int = 2, log_scale_clip: float = 2.0):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1, dim))
        self.raw_log_scale = nn.Parameter(torch.zeros(1, dim))
        self.log_scale_clip = float(log_scale_clip)

    def forward(
        self,
        x: Tensor,
        gate: Tensor,
        logdet: Tensor,
        reverse: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        shift = gate * self.bias
        log_scale = gate * self.log_scale_clip * torch.tanh(self.raw_log_scale)
        delta = log_scale.sum(dim=-1, keepdim=True)
        if reverse:
            return (x - shift) * torch.exp(-log_scale), logdet - delta
        return x * torch.exp(log_scale) + shift, logdet + delta


class MCTNF(nn.Module):
    """Temporal normalizing flow representing the normalized density p(x,t)."""

    def __init__(
        self,
        base_mean: Sequence[float],
        base_std: Sequence[float],
        t_max: float,
        layers: int = 12,
        hidden: int = 128,
        scale_clip: float = 1.5,
        time_fourier_modes: int = 0,
    ):
        super().__init__()
        if layers % 2:
            raise ValueError("layers must be even")
        self.register_buffer(
            "base_mean",
            torch.tensor(base_mean, dtype=torch.float32).reshape(1, 2),
        )
        self.register_buffer(
            "base_std",
            torch.tensor(base_std, dtype=torch.float32).reshape(1, 2),
        )
        if torch.any(self.base_std <= 0):
            raise ValueError("base_std entries must be positive")
        self.t_max = float(t_max)
        self.time_fourier_modes = int(time_fourier_modes)
        if self.time_fourier_modes < 0:
            raise ValueError("time_fourier_modes must be non-negative")
        cond_dim = 1 + 2 * self.time_fourier_modes
        self.actnorms = nn.ModuleList(
            [TemporalActNorm(dim=2) for _ in range(layers)]
        )
        self.layers = nn.ModuleList(
            [
                TemporalAffineCoupling(
                    swap=bool(index % 2),
                    cond_dim=cond_dim,
                    hidden=hidden,
                    scale_clip=scale_clip,
                )
                for index in range(layers)
            ]
        )

    def time_features(self, t: Tensor) -> Tuple[Tensor, Tensor]:
        tau = t / max(self.t_max, 1.0e-8)
        features = [tau]
        for mode in range(1, self.time_fourier_modes + 1):
            features.append(torch.sin(mode * math.pi * tau))
            features.append(torch.cos(mode * math.pi * tau) - 1.0)
        return torch.cat(features, dim=-1), tau

    def base_log_prob(self, z: Tensor) -> Tensor:
        q = (z - self.base_mean) / self.base_std
        return (
            -0.5 * q.square()
            - torch.log(self.base_std)
            - 0.5 * LOG_2PI
        ).sum(dim=-1, keepdim=True)

    def base_sample(
        self,
        n: int,
        device: Optional[torch.device] = None,
    ) -> Tensor:
        if device is None:
            device = self.base_mean.device
        return self.base_mean.to(device) + self.base_std.to(device) * torch.randn(
            n,
            2,
            device=device,
        )

    def transform(
        self,
        x: Tensor,
        t: Tensor | float,
        reverse: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        time = ensure_t(t, x.shape[0], x.device)
        cond, gate = self.time_features(time)
        logdet = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        value = x
        if reverse:
            pairs = zip(reversed(self.actnorms), reversed(self.layers))
            for actnorm, layer in pairs:
                value, logdet = layer(
                    value, cond, gate, logdet, reverse=True
                )
                value, logdet = actnorm(
                    value, gate, logdet, reverse=True
                )
        else:
            for actnorm, layer in zip(self.actnorms, self.layers):
                value, logdet = actnorm(
                    value, gate, logdet, reverse=False
                )
                value, logdet = layer(
                    value, cond, gate, logdet, reverse=False
                )
        return value, logdet

    def log_prob(self, x: Tensor, t: Tensor | float) -> Tensor:
        z, logdet = self.transform(x, t, reverse=False)
        return self.base_log_prob(z) + logdet

    @torch.no_grad()
    def sample(
        self,
        n: int,
        t: Tensor | float,
        device: Optional[torch.device] = None,
    ) -> Tensor:
        if device is None:
            device = self.base_mean.device
        z = self.base_sample(n, device=device)
        x, _ = self.transform(z, t, reverse=True)
        return x


class InverseKappaOmega(nn.Module):
    """Bounded trainable Hopf radial, angular and Levy-index parameters."""

    def __init__(
        self,
        init_kappa: float,
        init_omega: float,
        init_alpha: float = 1.2,
        kappa_bounds: Tuple[float, float] = (0.05, 3.0),
        omega_bounds: Tuple[float, float] = (0.05, 4.0),
        alpha_bounds: Tuple[float, float] = (0.5, 1.9),
    ):
        super().__init__()
        self.kappa_bounds = tuple(float(value) for value in kappa_bounds)
        self.omega_bounds = tuple(float(value) for value in omega_bounds)
        self.alpha_bounds = tuple(float(value) for value in alpha_bounds)
        self.raw_kappa = nn.Parameter(
            torch.tensor(float(init_kappa), dtype=torch.float32)
        )
        self.raw_omega = nn.Parameter(
            torch.tensor(float(init_omega), dtype=torch.float32)
        )
        self.raw_alpha = nn.Parameter(
            torch.tensor(float(init_alpha), dtype=torch.float32)
        )
        self.project_()

    def values(self) -> Tuple[Tensor, Tensor, Tensor]:
        return self.raw_kappa, self.raw_omega, self.raw_alpha

    @torch.no_grad()
    def project_(self) -> None:
        self.raw_kappa.clamp_(*self.kappa_bounds)
        self.raw_omega.clamp_(*self.omega_bounds)
        self.raw_alpha.clamp_(*self.alpha_bounds)

    @torch.no_grad()
    def set_values(
        self,
        kappa: float,
        omega: float,
        alpha: Optional[float] = None,
    ) -> None:
        self.raw_kappa.fill_(float(kappa))
        self.raw_omega.fill_(float(omega))
        if alpha is not None:
            self.raw_alpha.fill_(float(alpha))
        self.project_()

    def drift(self, x: Tensor, radius: float) -> Tensor:
        kappa, omega, _ = self.values()
        radius_sq = x.square().sum(dim=-1, keepdim=True)
        radial = (radius * radius - radius_sq) * x
        rotational = torch.stack((-x[:, 1], x[:, 0]), dim=-1)
        return kappa * radial + omega * rotational
