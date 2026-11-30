"""
MCTNF model for the 2D time-dependent inverse fractional Fokker-Planck problem.

This file contains only the learnable model:
    - MCTNF: temporal normalizing flow p_theta(x, t)
    - TemporalAffineCoupling: time-conditioned affine coupling layer
    - InverseABAlphaSigma: bounded trainable equation parameters
"""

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
    """A 2D time-conditioned affine coupling layer.

    The time gate makes the layer exactly the identity at t = 0. If the base
    density is p0, the initial condition is therefore built into the flow.
    """

    def __init__(
        self,
        swap: bool,
        cond_dim: int,
        hidden: int,
        scale_clip: float,
    ):
        super().__init__()
        self.swap = swap
        self.scale_clip = scale_clip
        self.nn = MLP(in_dim=1 + cond_dim, hidden=hidden, out_dim=2)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        gate: Tensor,
        logdet: Tensor,
        reverse: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        if self.swap:
            x_change = x[:, :1]
            x_keep = x[:, 1:]
        else:
            x_keep = x[:, :1]
            x_change = x[:, 1:]

        h = self.nn(torch.cat([x_keep, cond], dim=-1))
        shift_raw, log_scale_raw = h[:, :1], h[:, 1:]
        shift = gate * shift_raw
        log_scale = gate * self.scale_clip * torch.tanh(log_scale_raw)

        if reverse:
            y_change = (x_change - shift) * torch.exp(-log_scale)
            logdet = logdet - log_scale
        else:
            y_change = x_change * torch.exp(log_scale) + shift
            logdet = logdet + log_scale

        if self.swap:
            y = torch.cat([y_change, x_keep], dim=-1)
        else:
            y = torch.cat([x_keep, y_change], dim=-1)
        return y, logdet


class TemporalActNorm(nn.Module):
    """Time-gated global affine map that is exactly identity at t=0."""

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
        logdet_delta = log_scale.sum(dim=-1, keepdim=True)
        if reverse:
            y = (x - shift) * torch.exp(-log_scale)
            logdet = logdet - logdet_delta
        else:
            y = x * torch.exp(log_scale) + shift
            logdet = logdet + logdet_delta
        return y, logdet


class MCTNF(nn.Module):
    """Temporal normalizing flow for p(x, t).

    Forward direction maps x -> z and returns log |det dz/dx|:
        log p_theta(x, t) = log p0(z) + logdet.

    Reverse direction maps z -> x and is used for sampling.
    """

    def __init__(
        self,
        base_mean: Sequence[float],
        base_std: Sequence[float],
        t_max: float,
        layers: int,
        hidden: int,
        scale_clip: float,
        time_fourier_modes: int = 0,
    ):
        super().__init__()
        if layers % 2 != 0:
            raise ValueError("layers should be even for alternating 2D couplings")
        self.register_buffer("base_mean", torch.tensor(base_mean, dtype=torch.float32).reshape(1, 2))
        self.register_buffer("base_std", torch.tensor(base_std, dtype=torch.float32).reshape(1, 2))
        self.t_max = float(t_max)
        self.time_fourier_modes = int(time_fourier_modes)
        if self.time_fourier_modes < 0:
            raise ValueError("time_fourier_modes must be non-negative")
        self.cond_dim = 1 + 2 * self.time_fourier_modes
        self.actnorms = nn.ModuleList([TemporalActNorm(dim=2) for _ in range(layers)])
        self.layers = nn.ModuleList(
            [
                TemporalAffineCoupling(
                    swap=bool(i % 2),
                    cond_dim=self.cond_dim,
                    hidden=hidden,
                    scale_clip=scale_clip,
                )
                for i in range(layers)
            ]
        )

    def time_features(self, t: Tensor) -> Tuple[Tensor, Tensor]:
        tau = t / max(self.t_max, 1.0e-8)
        # The paper's MCTNF feeds time directly to each conditioner and
        # multiplies the transformation by time. Optional Fourier features are
        # retained only for experiments and are disabled by default.
        features = [tau]
        for mode in range(1, self.time_fourier_modes + 1):
            features.append(torch.sin(mode * math.pi * tau))
            features.append(torch.cos(mode * math.pi * tau) - 1.0)
        cond = torch.cat(features, dim=-1)
        gate = tau
        return cond, gate

    def base_log_prob(self, z: Tensor) -> Tensor:
        q = (z - self.base_mean) / self.base_std
        return (-0.5 * q.pow(2) - torch.log(self.base_std) - 0.5 * LOG_2PI).sum(dim=-1, keepdim=True)

    def base_sample(self, n: int, device: Optional[torch.device] = None) -> Tensor:
        if device is None:
            device = self.base_mean.device
        eps = torch.randn(n, 2, device=device)
        return self.base_mean.to(device) + self.base_std.to(device) * eps

    def transform(self, x: Tensor, t: Tensor, reverse: bool = False) -> Tuple[Tensor, Tensor]:
        t = ensure_t(t, x.shape[0], x.device)
        cond, gate = self.time_features(t)
        logdet = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        z = x
        if reverse:
            for actnorm, layer in zip(reversed(self.actnorms), reversed(self.layers)):
                z, logdet = layer(z, cond, gate, logdet, reverse=True)
                z, logdet = actnorm(z, gate, logdet, reverse=True)
        else:
            for actnorm, layer in zip(self.actnorms, self.layers):
                z, logdet = actnorm(z, gate, logdet, reverse=False)
                z, logdet = layer(z, cond, gate, logdet, reverse=False)
        return z, logdet

    def log_prob(self, x: Tensor, t: Tensor | float) -> Tensor:
        t = ensure_t(t, x.shape[0], x.device)
        z, logdet = self.transform(x, t, reverse=False)
        return self.base_log_prob(z) + logdet

    @torch.no_grad()
    def sample(self, n: int, t: Tensor | float, device: Optional[torch.device] = None) -> Tensor:
        if device is None:
            device = self.base_mean.device
        z = self.base_sample(n, device=device)
        t = ensure_t(t, n, device)
        x, _ = self.transform(z, t, reverse=True)
        return x


class InverseABAlphaSigma(nn.Module):
    """Projected physical parameters for the isotropic inverse problem.

    The parameters themselves are optimized directly. Projection is applied
    after every optimizer step. This avoids the vanishing gradients produced
    by sigmoid parameterizations when an iterate approaches a bound.
    """

    def __init__(
        self,
        init_a: float,
        init_b: float,
        init_alpha: float,
        init_sigma: float,
        a_bounds: Tuple[float, float] = (1.0e-3, 3.0),
        b_bounds: Tuple[float, float] = (1.0e-3, 3.0),
        alpha_bounds: Tuple[float, float] = (0.5, 1.95),
        sigma_bounds: Tuple[float, float] = (1.0e-3, 1.5),
    ):
        super().__init__()
        self.a_bounds = tuple(float(v) for v in a_bounds)
        self.b_bounds = tuple(float(v) for v in b_bounds)
        self.alpha_bounds = tuple(float(v) for v in alpha_bounds)
        self.sigma_bounds = tuple(float(v) for v in sigma_bounds)
        self.raw_a = nn.Parameter(torch.tensor(float(init_a), dtype=torch.float32))
        self.raw_b = nn.Parameter(torch.tensor(float(init_b), dtype=torch.float32))
        self.raw_alpha = nn.Parameter(torch.tensor(float(init_alpha), dtype=torch.float32))
        self.raw_sigma = nn.Parameter(torch.tensor(float(init_sigma), dtype=torch.float32))
        self.project_()

    def values(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.raw_a, self.raw_b, self.raw_alpha, self.raw_sigma

    @torch.no_grad()
    def project_(self) -> None:
        self.raw_a.clamp_(*self.a_bounds)
        self.raw_b.clamp_(*self.b_bounds)
        self.raw_alpha.clamp_(*self.alpha_bounds)
        self.raw_sigma.clamp_(*self.sigma_bounds)

    @torch.no_grad()
    def set_values(self, a: float, b: float, alpha: float, sigma: float) -> None:
        self.raw_a.fill_(float(a))
        self.raw_b.fill_(float(b))
        self.raw_alpha.fill_(float(alpha))
        self.raw_sigma.fill_(float(sigma))
        self.project_()

    def drift(self, x: Tensor) -> Tensor:
        a, b, _, _ = self.values()
        return a * x - b * x.pow(3)

    def forward(self, x: Tensor) -> Tensor:
        return self.drift(x)


def true_drift(x: Tensor, a: float, b: float) -> Tensor:
    return torch.cat(
        [
            a * x[:, :1] - b * x[:, :1].pow(3),
            a * x[:, 1:] - b * x[:, 1:].pow(3),
        ],
        dim=-1,
    )
