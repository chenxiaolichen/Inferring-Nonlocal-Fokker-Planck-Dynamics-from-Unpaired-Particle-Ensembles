#!/usr/bin/env python
"""High-dimensional isotropic Levy FPE inverse problem with MCTNF + MC-fPINN.

Physical model: an overdamped harmonic chain with periodic nearest-neighbor
springs, Brownian forcing, and rotationally symmetric alpha-stable Levy noise.

    dX = [-kappa X + coupling * (roll_left(X)+roll_right(X)-2X)] dt
         + sigma dW + eta dL_alpha.

The corresponding fractional Fokker-Planck equation is

    p_t = -div(mu p) + (sigma^2/2) Delta p
          - eta^alpha (-Delta)^(alpha/2) p.

Unknown inverse parameters:
    kappa, coupling, sigma, alpha.

Known:
    dimension, eta=levy_scale, periodic-chain geometry.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


Tensor = torch.Tensor
LOG_2PI = math.log(2.0 * math.pi)
CODE_VERSION = "2026-06-26-highdim-chain-four-parameter-v3.2-matched-tube-section"


@dataclass
class Config:
    output_dir: str = "outputs"
    seed: int = 1234
    device: str = "auto"

    # Physical dimension and synthetic truth.
    dim: int = 8
    true_kappa: float = 0.80
    true_coupling: float = 0.35
    true_sigma: float = 0.30
    true_alpha: float = 1.60
    levy_scale: float = 0.18

    # Inverse initialization and bounds.
    init_kappa: float = 0.55
    init_coupling: float = 0.20
    init_sigma: float = 0.24
    init_alpha: float = 1.35
    kappa_min: float = 0.02
    kappa_max: float = 2.0
    coupling_min: float = 0.0
    coupling_max: float = 1.5
    sigma_min: float = 0.05
    sigma_max: float = 1.2
    alpha_min: float = 0.55
    alpha_max: float = 1.9

    # Initial density: diagonal Gaussian with a nonstationary spatial mode.
    init_mean_amplitude: float = 0.85
    init_std: float = 0.45

    snapshot_times: Tuple[float, ...] = (
        0.0,
        0.05,
        0.10,
        0.20,
        0.40,
        0.70,
        1.0,
    )
    eval_unknown_times: Tuple[float, ...] = (0.15, 0.55, 0.85)
    num_samples: int = 50_000
    eval_samples: int = 30_000
    sde_dt: float = 1.0e-3
    sample_clip: float = 1.0e6
    data_path: Optional[str] = None
    checkpoint_path: Optional[str] = None
    density_checkpoint_path: Optional[str] = None

    # MCTNF.
    layers: int = 12
    hidden: int = 192
    scale_clip: float = 1.2
    time_fourier_modes: int = 0

    # Optimization.
    pretrain_epochs: int = 20_000
    joint_epochs: int = 0
    lr_pretrain: float = 1.0e-3
    lr_joint_flow: float = 1.0e-5
    lr_kappa_coupling: float = 5.0e-4
    lr_sigma: float = 2.0e-4
    lr_alpha: float = 8.0e-5
    lr_step: int = 5_000
    lr_gamma: float = 0.5
    batch_data: int = 4096
    batch_phys: int = 128
    batch_ic: int = 2048
    w_nll: float = 1.0
    w_nll_joint: float = 10.0
    w_pde: float = 1.0
    w_ic: float = 10.0
    grad_clip: float = 10.0
    validation_fraction: float = 0.10
    emphasized_snapshot_time: float = 0.05
    emphasized_snapshot_weight: float = 4.0
    max_validation_nll_increase: float = 0.15
    train_data_radius: float = 10.0

    # MC-fPINN.
    mc_samples: int = 72
    r0: float = 1.0
    r_eps: float = 1.0e-2
    phys_early_time_frac: float = 0.45
    phys_data_frac: float = 0.85
    phys_jitter_std: float = 0.015
    fixed_validation_sets: int = 3
    validation_batch: int = 256
    validation_mc_samples: int = 120
    validation_std_multiplier: float = 0.5

    # PDE linear initialization for kappa and coupling only.
    use_linear_initialization: bool = False
    linear_init_batches: int = 16
    linear_init_batch: int = 256
    linear_init_mc_samples: int = 96
    linear_init_ridge: float = 1.0e-6

    # High-dimensional weak-form inverse stage.
    # This uses the FPE tested against exp(i xi dot x), which is much less
    # sensitive to rare Levy-tail density errors than the pointwise residual.
    spectral_inverse_epochs: int = 4_000
    spectral_batch: int = 4096
    spectral_num_frequencies: int = 96
    spectral_frequency_min: float = 0.25
    spectral_frequency_max: float = 2.50
    spectral_max_interval: float = 0.12
    spectral_lr_kappa_coupling: float = 2.0e-3
    spectral_lr_sigma: float = 5.0e-4
    spectral_lr_alpha: float = 5.0e-4

    # Evaluation and plots.
    plot_dim_x: int = 0
    plot_dim_y: int = 1
    marginal_domain: float = 3.5
    marginal_bins: int = 90
    section_domain: float = 3.2
    section_bins: int = 100
    section_neighbors: int = 7000
    kde_sigma_bins: float = 1.4
    sw_projections: int = 128
    sw_samples: int = 20_000
    print_every: int = 1000
    checkpoint_every: int = 5000
    data_only: bool = False
    skip_train: bool = False
    skip_plots: bool = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def initial_mean(cfg: Config, device: torch.device) -> Tensor:
    index = torch.arange(cfg.dim, device=device, dtype=torch.float32)
    phase = 2.0 * math.pi * index / float(cfg.dim)
    values = cfg.init_mean_amplitude * torch.cos(phase)
    return values.reshape(1, cfg.dim)


def positive_stable_subordinator(
    shape: Tuple[int, ...],
    beta: float,
    device: torch.device,
) -> Tensor:
    uniform = (
        torch.rand(shape, device=device).clamp(1.0e-7, 1.0 - 1.0e-7)
        * math.pi
    )
    exponential = (
        torch.empty(shape, device=device).exponential_().clamp_min(1.0e-12)
    )
    left = torch.sin(beta * uniform) / torch.sin(uniform).pow(1.0 / beta)
    right = (
        torch.sin((1.0 - beta) * uniform) / exponential
    ).pow((1.0 - beta) / beta)
    return left * right


def isotropic_alpha_stable_increment(
    n: int,
    dim: int,
    dt: float,
    alpha: float,
    device: torch.device,
) -> Tensor:
    """Sample dL with characteristic function exp(-dt |xi|^alpha)."""
    if alpha >= 1.999:
        return math.sqrt(2.0 * dt) * torch.randn(n, dim, device=device)
    beta = alpha / 2.0
    sub = positive_stable_subordinator((n, 1), beta, device)
    sub = dt ** (1.0 / beta) * sub
    return torch.sqrt(2.0 * sub.clamp_min(0.0)) * torch.randn(
        n,
        dim,
        device=device,
    )


def chain_drift(x: Tensor, kappa: Tensor | float, coupling: Tensor | float) -> Tensor:
    lap = torch.roll(x, 1, dims=1) + torch.roll(x, -1, dims=1) - 2.0 * x
    return -kappa * x + coupling * lap


def chain_divergence(dim: int, kappa: Tensor, coupling: Tensor) -> Tensor:
    return -dim * kappa - 2.0 * dim * coupling


def exact_chain_flow(
    x: Tensor,
    dt: float,
    kappa: float,
    coupling: float,
) -> Tensor:
    dim = x.shape[1]
    mode = torch.arange(dim, device=x.device, dtype=torch.float32)
    eig = -float(kappa) - 2.0 * float(coupling) * (
        1.0 - torch.cos(2.0 * math.pi * mode / float(dim))
    )
    factor = torch.exp(eig * float(dt)).to(torch.complex64)
    x_hat = torch.fft.fft(x.to(torch.complex64), dim=1)
    return torch.fft.ifft(x_hat * factor.reshape(1, dim), dim=1).real


def stabilize_state(x: Tensor, clip_value: float) -> Tensor:
    x = torch.nan_to_num(x, nan=0.0, posinf=clip_value, neginf=-clip_value)
    if clip_value > 0:
        x = x.clamp(-clip_value, clip_value)
    return x


def report_snapshot_stats(time_value: float, values: np.ndarray) -> None:
    finite = np.isfinite(values).all(axis=1)
    clean = values[finite]
    if clean.shape[0] == 0:
        print(f"generated snapshot t={time_value:g}, finite=0")
        return
    radii = np.linalg.norm(clean, axis=1)
    q95, q99, q999 = np.quantile(radii, [0.95, 0.99, 0.999])
    coord_std = clean.std(axis=0)
    print(
        f"generated snapshot t={time_value:g}, shape={values.shape}, "
        f"finite={clean.shape[0]}/{values.shape[0]}, "
        f"|x| q95={q95:.3g}, q99={q99:.3g}, "
        f"q999={q999:.3g}, max={radii.max():.3g}, "
        f"mean_std={coord_std.mean():.3g}"
    )


def sanitize_samples_array(samples: np.ndarray, cfg: Config, label: str) -> np.ndarray:
    result = np.asarray(samples, dtype=np.float32)
    bad = int((~np.isfinite(result).all(axis=-1)).sum())
    if bad:
        print(f"warning: {label} contains {bad} non-finite particles")
    result = np.nan_to_num(
        result,
        nan=0.0,
        posinf=cfg.sample_clip,
        neginf=-cfg.sample_clip,
    )
    result = np.clip(result, -cfg.sample_clip, cfg.sample_clip)
    return result.astype(np.float32)


def simulate_sde_snapshots(
    cfg: Config,
    device: torch.device,
    times: Sequence[float],
    num_samples: int,
    show_progress: bool = True,
) -> Dict[float, np.ndarray]:
    times = sorted(float(value) for value in times)
    if times[0] != 0.0:
        raise ValueError("times must include 0 as the first entry")
    mean = initial_mean(cfg, device)
    x = mean + cfg.init_std * torch.randn(num_samples, cfg.dim, device=device)
    current_time = 0.0
    snapshots: Dict[float, np.ndarray] = {}
    for target_time in times:
        while current_time < target_time - 1.0e-12:
            h = min(cfg.sde_dt, target_time - current_time)
            x = exact_chain_flow(
                x,
                0.5 * h,
                cfg.true_kappa,
                cfg.true_coupling,
            )
            brownian = (
                cfg.true_sigma
                * math.sqrt(h)
                * torch.randn(num_samples, cfg.dim, device=device)
            )
            levy = cfg.levy_scale * isotropic_alpha_stable_increment(
                num_samples,
                cfg.dim,
                h,
                cfg.true_alpha,
                device,
            )
            x = stabilize_state(x + brownian + levy, cfg.sample_clip)
            x = exact_chain_flow(
                x,
                0.5 * h,
                cfg.true_kappa,
                cfg.true_coupling,
            )
            x = stabilize_state(x, cfg.sample_clip)
            current_time += h
        snapshots[target_time] = x.detach().cpu().numpy().astype(np.float32)
        if show_progress:
            report_snapshot_stats(target_time, snapshots[target_time])
    return snapshots


def expected_metadata(cfg: Config) -> Dict[str, object]:
    return {
        "model": "highdim_isotropic_levy_harmonic_chain",
        "dim": cfg.dim,
        "true_kappa": cfg.true_kappa,
        "true_coupling": cfg.true_coupling,
        "true_sigma": cfg.true_sigma,
        "true_alpha": cfg.true_alpha,
        "levy_scale": cfg.levy_scale,
        "dt": cfg.sde_dt,
        "init_mean_amplitude": cfg.init_mean_amplitude,
        "init_std": cfg.init_std,
    }


def load_or_generate_data(
    cfg: Config,
    run_dir: Path,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    expected = expected_metadata(cfg)
    if cfg.data_path:
        data = np.load(cfg.data_path)
        times = np.asarray(data["times"], dtype=np.float32)
        samples = np.asarray(data["samples"], dtype=np.float32)
        if samples.ndim != 3 or samples.shape[-1] != cfg.dim:
            raise ValueError(
                f"samples must have shape [n_times,n_samples,{cfg.dim}]"
            )
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
        print(f"loaded SDE dataset metadata: {metadata}")
        for key, value in expected.items():
            if key not in metadata:
                raise ValueError(f"dataset metadata is missing {key}")
            if isinstance(value, str):
                if metadata[key] != value:
                    raise ValueError(f"metadata mismatch for {key}")
            elif not math.isclose(
                float(metadata[key]),
                float(value),
                rel_tol=1.0e-6,
                abs_tol=1.0e-8,
            ):
                raise ValueError(
                    f"metadata mismatch for {key}: "
                    f"file={metadata[key]}, config={value}"
                )
        return times, sanitize_samples_array(samples, cfg, "loaded samples")

    snapshots = simulate_sde_snapshots(
        cfg,
        device,
        cfg.snapshot_times,
        cfg.num_samples,
    )
    keys = sorted(snapshots)
    times = np.asarray(keys, dtype=np.float32)
    samples = np.stack([snapshots[key] for key in keys], axis=0)
    samples = sanitize_samples_array(samples, cfg, "generated samples")
    metadata = {
        **expected,
        "sde_scheme": "exact_linear_drift_strang_additive_noise",
        "brownian_isotropic": True,
        "levy_isotropic": True,
        "levy_characteristic_exponent": (
            "exp(-dt * levy_scale^alpha * |xi|^alpha)"
        ),
    }
    np.savez_compressed(
        run_dir / "sde_snapshots.npz",
        times=times,
        samples=samples,
        metadata_json=np.array(json.dumps(metadata)),
    )
    return times, samples


class SnapshotSampler:
    def __init__(
        self,
        times: np.ndarray,
        samples: np.ndarray,
        device: torch.device,
        validation_fraction: float,
        emphasized_snapshot_time: float,
        emphasized_snapshot_weight: float,
        data_radius: float,
    ):
        self.device = device
        self.dim = samples.shape[-1]
        self.train_xs: List[Tensor] = []
        self.train_ts: List[float] = []
        self.val_xs: List[Tensor] = []
        self.val_ts: List[float] = []
        rng = np.random.default_rng(20260626)
        kept_total = 0
        raw_total = 0
        for index, time_value in enumerate(times):
            values = samples[index]
            if abs(float(time_value)) <= 1.0e-8:
                self.ic_np = values.astype(np.float32)
                continue
            raw_total += values.shape[0]
            if data_radius > 0:
                radii = np.linalg.norm(values, axis=1)
                values = values[radii <= data_radius]
            kept_total += values.shape[0]
            if values.shape[0] < 10:
                raise ValueError(
                    "too few particles remain after train_data_radius filtering"
                )
            order = rng.permutation(values.shape[0])
            n_val = max(1, int(round(validation_fraction * values.shape[0])))
            val = values[order[:n_val]]
            train = values[order[n_val:]]
            self.train_xs.append(
                torch.as_tensor(train, device=device, dtype=torch.float32)
            )
            self.val_xs.append(
                torch.as_tensor(val, device=device, dtype=torch.float32)
            )
            self.train_ts.append(float(time_value))
            self.val_ts.append(float(time_value))
        if not self.train_xs:
            raise ValueError("need at least one nonzero snapshot")
        self.ic = torch.as_tensor(
            self.ic_np,
            device=device,
            dtype=torch.float32,
        )
        weights = np.ones(len(self.train_xs), dtype=np.float64)
        for index, time_value in enumerate(self.train_ts):
            if math.isclose(
                time_value,
                emphasized_snapshot_time,
                rel_tol=0.0,
                abs_tol=1.0e-8,
            ):
                weights[index] *= emphasized_snapshot_weight
        weights /= weights.sum()
        self.snapshot_probabilities = torch.as_tensor(
            weights,
            device=device,
            dtype=torch.float32,
        )
        print(
            "fixed density validation set: "
            f"{sum(value.shape[0] for value in self.val_xs)} particles"
        )
        print(
            "NLL/PDE bulk particles within radius "
            f"{data_radius:g}: {kept_total}/{raw_total}"
        )
        print(
            "snapshot NLL sampling probabilities: "
            + ", ".join(
                f"t={time:g}:p={prob:.3f}"
                for time, prob in zip(self.train_ts, weights)
            )
        )

    def sample_data(self, batch: int) -> Tuple[Tensor, Tensor]:
        snapshot_ids = torch.multinomial(
            self.snapshot_probabilities,
            batch,
            replacement=True,
        )
        xs = torch.empty(batch, self.dim, device=self.device)
        ts = torch.empty(batch, 1, device=self.device)
        for snap_id in torch.unique(snapshot_ids).tolist():
            mask = snapshot_ids == snap_id
            count = int(mask.sum())
            source = self.train_xs[int(snap_id)]
            indices = torch.randint(source.shape[0], (count,), device=self.device)
            xs[mask] = source[indices]
            ts[mask] = float(self.train_ts[int(snap_id)])
        return xs, ts

    def sample_ic(self, batch: int) -> Tensor:
        indices = torch.randint(self.ic.shape[0], (batch,), device=self.device)
        return self.ic[indices]

    def sample_physics_data(
        self,
        batch: int,
        jitter_std: float,
    ) -> Tuple[Tensor, Tensor]:
        x, t = self.sample_data(batch)
        if jitter_std > 0:
            x = x + jitter_std * torch.randn_like(x)
        return x.detach().requires_grad_(True), t.detach().requires_grad_(True)

    @torch.no_grad()
    def validation_nll(self, model: "MCTNFHighDim") -> Tuple[float, Dict[float, float]]:
        per_time: Dict[float, float] = {}
        for time_value, values in zip(self.val_ts, self.val_xs):
            pieces = []
            t = torch.full((values.shape[0], 1), time_value, device=self.device)
            for start in range(0, values.shape[0], 8192):
                pieces.append(model.log_prob(values[start : start + 8192], t[start : start + 8192]))
            per_time[time_value] = float(-torch.cat(pieces).mean().cpu())
        weighted = sum(
            float(prob) * per_time[time_value]
            for time_value, prob in zip(
                self.val_ts,
                self.snapshot_probabilities.detach().cpu(),
            )
        )
        return weighted, per_time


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


class TemporalActNorm(nn.Module):
    def __init__(self, dim: int, log_scale_clip: float = 1.5):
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


class TemporalCoupling(nn.Module):
    def __init__(
        self,
        dim: int,
        mask: Tensor,
        cond_dim: int,
        hidden: int,
        scale_clip: float,
    ):
        super().__init__()
        self.dim = int(dim)
        self.scale_clip = float(scale_clip)
        self.register_buffer("mask", mask.reshape(1, dim))
        self.net = MLP(dim + cond_dim, hidden, 2 * dim)

    def forward(
        self,
        x: Tensor,
        cond: Tensor,
        gate: Tensor,
        logdet: Tensor,
        reverse: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        keep = self.mask
        change = 1.0 - keep
        x_keep = x * keep
        shift_raw, log_scale_raw = self.net(
            torch.cat([x_keep, cond], dim=-1)
        ).chunk(2, dim=-1)
        shift = gate * shift_raw * change
        log_scale = gate * self.scale_clip * torch.tanh(log_scale_raw) * change
        if reverse:
            y = x_keep + change * (x - shift) * torch.exp(-log_scale)
            logdet = logdet - log_scale.sum(dim=-1, keepdim=True)
        else:
            y = x_keep + change * (x * torch.exp(log_scale) + shift)
            logdet = logdet + log_scale.sum(dim=-1, keepdim=True)
        return y, logdet


class MCTNFHighDim(nn.Module):
    def __init__(
        self,
        base_mean: Sequence[float],
        base_std: Sequence[float],
        t_max: float,
        layers: int,
        hidden: int,
        scale_clip: float,
        time_fourier_modes: int,
    ):
        super().__init__()
        if layers % 2:
            raise ValueError("layers must be even")
        mean = torch.tensor(base_mean, dtype=torch.float32).reshape(1, -1)
        std = torch.tensor(base_std, dtype=torch.float32).reshape(1, -1)
        if torch.any(std <= 0):
            raise ValueError("base_std entries must be positive")
        self.register_buffer("base_mean", mean)
        self.register_buffer("base_std", std)
        self.dim = int(mean.shape[1])
        self.t_max = float(t_max)
        self.time_fourier_modes = int(time_fourier_modes)
        cond_dim = 1 + 2 * self.time_fourier_modes
        base_mask = (torch.arange(self.dim) % 2).float()
        self.actnorms = nn.ModuleList(
            [TemporalActNorm(self.dim) for _ in range(layers)]
        )
        self.layers = nn.ModuleList()
        for index in range(layers):
            mask = base_mask if index % 2 == 0 else 1.0 - base_mask
            self.layers.append(
                TemporalCoupling(
                    self.dim,
                    mask,
                    cond_dim,
                    hidden,
                    scale_clip,
                )
            )

    def time_features(self, t: Tensor) -> Tuple[Tensor, Tensor]:
        if t.ndim == 1:
            t = t.reshape(-1, 1)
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

    def base_sample(self, n: int, device: torch.device) -> Tensor:
        return self.base_mean.to(device) + self.base_std.to(device) * torch.randn(
            n,
            self.dim,
            device=device,
        )

    def transform(
        self,
        x: Tensor,
        t: Tensor,
        reverse: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        cond, gate = self.time_features(t)
        logdet = torch.zeros(x.shape[0], 1, device=x.device, dtype=x.dtype)
        value = x
        if reverse:
            pairs = zip(reversed(self.actnorms), reversed(self.layers))
            for actnorm, layer in pairs:
                value, logdet = layer(value, cond, gate, logdet, reverse=True)
                value, logdet = actnorm(value, gate, logdet, reverse=True)
        else:
            for actnorm, layer in zip(self.actnorms, self.layers):
                value, logdet = actnorm(value, gate, logdet, reverse=False)
                value, logdet = layer(value, cond, gate, logdet, reverse=False)
        return value, logdet

    def log_prob(self, x: Tensor, t: Tensor) -> Tensor:
        z, logdet = self.transform(x, t, reverse=False)
        return self.base_log_prob(z) + logdet

    @torch.no_grad()
    def sample(self, n: int, t: Tensor | float, device: torch.device) -> Tensor:
        if torch.is_tensor(t):
            time = t.to(device=device, dtype=torch.float32)
            if time.ndim == 0:
                time = time.reshape(1, 1).repeat(n, 1)
            elif time.ndim == 1:
                time = time.reshape(-1, 1)
            if time.shape[0] == 1 and n != 1:
                time = time.repeat(n, 1)
        else:
            time = torch.full((n, 1), float(t), device=device)
        z = self.base_sample(n, device)
        x, _ = self.transform(z, time, reverse=True)
        return x


class InverseChainParameters(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.kappa_bounds = (cfg.kappa_min, cfg.kappa_max)
        self.coupling_bounds = (cfg.coupling_min, cfg.coupling_max)
        self.sigma_bounds = (cfg.sigma_min, cfg.sigma_max)
        self.alpha_bounds = (cfg.alpha_min, cfg.alpha_max)
        self.raw_kappa = nn.Parameter(torch.tensor(cfg.init_kappa, dtype=torch.float32))
        self.raw_coupling = nn.Parameter(
            torch.tensor(cfg.init_coupling, dtype=torch.float32)
        )
        self.raw_sigma = nn.Parameter(torch.tensor(cfg.init_sigma, dtype=torch.float32))
        self.raw_alpha = nn.Parameter(torch.tensor(cfg.init_alpha, dtype=torch.float32))
        self.project_()

    def values(self) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.raw_kappa, self.raw_coupling, self.raw_sigma, self.raw_alpha

    @torch.no_grad()
    def project_(self) -> None:
        self.raw_kappa.clamp_(*self.kappa_bounds)
        self.raw_coupling.clamp_(*self.coupling_bounds)
        self.raw_sigma.clamp_(*self.sigma_bounds)
        self.raw_alpha.clamp_(*self.alpha_bounds)

    @torch.no_grad()
    def set_linear_values(self, kappa: float, coupling: float) -> None:
        self.raw_kappa.fill_(float(kappa))
        self.raw_coupling.fill_(float(coupling))
        self.project_()

    def drift(self, x: Tensor) -> Tensor:
        kappa, coupling, _, _ = self.values()
        return chain_drift(x, kappa, coupling)


def build_model(cfg: Config, device: torch.device) -> MCTNFHighDim:
    mean = initial_mean(cfg, device).detach().cpu().numpy().reshape(-1)
    std = np.full(cfg.dim, cfg.init_std, dtype=np.float32)
    return MCTNFHighDim(
        base_mean=mean,
        base_std=std,
        t_max=max(cfg.snapshot_times),
        layers=cfg.layers,
        hidden=cfg.hidden,
        scale_clip=cfg.scale_clip,
        time_fourier_modes=cfg.time_fourier_modes,
    ).to(device)


def grad(outputs: Tensor, inputs: Tensor) -> Tensor:
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]


def density_differential_components(
    model: MCTNFHighDim,
    x: Tensor,
    t: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    p = torch.exp(model.log_prob(x, t))
    dpdx = grad(p, x)
    dpdt = grad(p, t)
    dim = x.shape[1]
    lap_vec = torch.roll(x, 1, dims=1) + torch.roll(x, -1, dims=1) - 2.0 * x
    basis_kappa = (-x * dpdx).sum(dim=1, keepdim=True) - dim * p
    basis_coupling = (lap_vec * dpdx).sum(dim=1, keepdim=True) - 2.0 * dim * p
    laplacian = torch.zeros_like(p)
    for index in range(dim):
        first = dpdx[:, index : index + 1]
        second = grad(first, x)[:, index : index + 1]
        laplacian = laplacian + second
    return p, dpdt, basis_kappa, basis_coupling, laplacian


def sphere_area_tensor(dimension: int, dtype: torch.dtype, device: torch.device) -> Tensor:
    dim_tensor = torch.tensor(float(dimension), dtype=dtype, device=device)
    return 2.0 * torch.exp(
        0.5 * dim_tensor * math.log(math.pi) - torch.lgamma(0.5 * dim_tensor)
    )


def fractional_constant_tensor(dimension: int, alpha: Tensor) -> Tensor:
    return torch.exp(
        torch.log(alpha)
        + (alpha - 1.0) * math.log(2.0)
        + torch.lgamma((alpha + dimension) / 2.0)
        - dimension / 2.0 * math.log(math.pi)
        - torch.lgamma(1.0 - alpha / 2.0)
    )


def make_fractional_random(
    batch: int,
    mc_samples: int,
    dimension: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Tensor, Tensor, Tensor]:
    direction = torch.randn(batch, mc_samples, dimension, device=device, dtype=dtype)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1.0e-12)
    inner = torch.rand(batch, mc_samples, 1, device=device, dtype=dtype).clamp(
        1.0e-6,
        1.0 - 1.0e-6,
    )
    outer = torch.rand(batch, mc_samples, 1, device=device, dtype=dtype).clamp(
        1.0e-6,
        1.0 - 1.0e-6,
    )
    return direction, inner, outer


def fractional_laplacian_mc(
    model: MCTNFHighDim,
    x: Tensor,
    t: Tensor,
    alpha: Tensor,
    mc_samples: int,
    r0: float,
    r_eps: float,
    random_terms: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
) -> Tensor:
    alpha = alpha.to(device=x.device, dtype=x.dtype)
    batch, dimension = x.shape
    if random_terms is None:
        direction, inner_uniform, outer_uniform = make_fractional_random(
            batch,
            mc_samples,
            dimension,
            x.device,
            x.dtype,
        )
    else:
        direction, inner_uniform, outer_uniform = random_terms
    center = torch.exp(model.log_prob(x, t))
    time_repeated = t[:, None, :].repeat(1, mc_samples, 1).reshape(-1, 1)
    surface = sphere_area_tensor(dimension, x.dtype, x.device)

    inner_radius = r0 * inner_uniform.pow(1.0 / (2.0 - alpha))
    inner_radius = inner_radius.clamp_min(r_eps)
    plus = (x[:, None, :] + inner_radius * direction).reshape(-1, dimension)
    minus = (x[:, None, :] - inner_radius * direction).reshape(-1, dimension)
    plus_density = torch.exp(model.log_prob(plus, time_repeated)).reshape(
        batch,
        mc_samples,
    )
    minus_density = torch.exp(model.log_prob(minus, time_repeated)).reshape(
        batch,
        mc_samples,
    )
    second_difference = 2.0 * center - plus_density - minus_density
    inner_value = (
        surface
        * r0 ** (2.0 - alpha)
        / (2.0 * (2.0 - alpha))
        * torch.mean(
            second_difference / inner_radius.squeeze(-1).square(),
            dim=1,
            keepdim=True,
        )
    )

    outer_radius = r0 / outer_uniform.pow(1.0 / alpha).clamp_min(1.0e-12)
    plus = (x[:, None, :] + outer_radius * direction).reshape(-1, dimension)
    minus = (x[:, None, :] - outer_radius * direction).reshape(-1, dimension)
    plus_density = torch.exp(model.log_prob(plus, time_repeated)).reshape(
        batch,
        mc_samples,
    )
    minus_density = torch.exp(model.log_prob(minus, time_repeated)).reshape(
        batch,
        mc_samples,
    )
    outer_value = (
        surface
        * r0 ** (-alpha)
        / (2.0 * alpha)
        * torch.mean(
            2.0 * center - plus_density - minus_density,
            dim=1,
            keepdim=True,
        )
    )
    return fractional_constant_tensor(dimension, alpha) * (inner_value + outer_value)


def sample_physics_points(
    model: MCTNFHighDim,
    cfg: Config,
    batch: int,
    device: torch.device,
    sampler: Optional[SnapshotSampler] = None,
) -> Tuple[Tensor, Tensor]:
    data_count = (
        int(round(batch * cfg.phys_data_frac)) if sampler is not None else 0
    )
    model_count = batch - data_count
    x_parts, t_parts = [], []
    if data_count:
        x_data, t_data = sampler.sample_physics_data(
            data_count,
            cfg.phys_jitter_std,
        )
        x_parts.append(x_data)
        t_parts.append(t_data)
    if model_count:
        early = int(round(model_count * cfg.phys_early_time_frac))
        late = model_count - early
        time_parts = []
        if early:
            time_parts.append(
                torch.rand(early, 1, device=device)
                * min(0.25, max(cfg.snapshot_times))
            )
        if late:
            time_parts.append(
                torch.rand(late, 1, device=device) * max(cfg.snapshot_times)
            )
        t_model = torch.cat(time_parts, dim=0)
        x_model = model.sample(model_count, t_model, device=device).detach()
        if cfg.train_data_radius > 0:
            x_model = x_model.clamp(-cfg.train_data_radius, cfg.train_data_radius)
        x_parts.append(x_model.requires_grad_(True))
        t_parts.append(t_model.detach().requires_grad_(True))
    x = torch.cat(x_parts, dim=0).detach().requires_grad_(True)
    t = torch.cat(t_parts, dim=0).detach().requires_grad_(True)
    return x, t


def fpe_residual_loss(
    model: MCTNFHighDim,
    params: InverseChainParameters,
    x: Tensor,
    t: Tensor,
    cfg: Config,
    mc_samples: int,
    random_1: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
    random_2: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
) -> Tensor:
    _, dpdt, basis_kappa, basis_coupling, laplacian = (
        density_differential_components(model, x, t)
    )
    kappa, coupling, sigma, alpha = params.values()
    coefficient = cfg.levy_scale**alpha
    frac_1 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha,
        mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=random_1,
    )
    frac_2 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha,
        mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=random_2,
    )
    deterministic = (
        dpdt
        + kappa * basis_kappa
        + coupling * basis_coupling
        - 0.5 * sigma.square() * laplacian
    )
    return torch.mean((deterministic + frac_1) * (deterministic + frac_2))


def initial_condition_loss(model: MCTNFHighDim, x: Tensor) -> Tensor:
    t0 = torch.zeros(x.shape[0], 1, device=x.device)
    model_density = torch.exp(model.log_prob(x, t0))
    initial_density = torch.exp(model.base_log_prob(x))
    return torch.mean((model_density - initial_density).square())


def make_fixed_validation(
    model: MCTNFHighDim,
    cfg: Config,
    device: torch.device,
    sampler: SnapshotSampler,
) -> Dict[str, object]:
    x, t = sample_physics_points(
        model,
        cfg,
        cfg.validation_batch,
        device,
        sampler,
    )
    return {
        "x": x.detach(),
        "t": t.detach(),
        "random_1": make_fractional_random(
            cfg.validation_batch,
            cfg.validation_mc_samples,
            cfg.dim,
            device,
            x.dtype,
        ),
        "random_2": make_fractional_random(
            cfg.validation_batch,
            cfg.validation_mc_samples,
            cfg.dim,
            device,
            x.dtype,
        ),
    }


def fixed_validation_loss(
    model: MCTNFHighDim,
    params: InverseChainParameters,
    fixed: Dict[str, object],
    cfg: Config,
) -> float:
    x = fixed["x"]
    t = fixed["t"]
    assert isinstance(x, Tensor) and isinstance(t, Tensor)
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    _, dpdt, basis_kappa, basis_coupling, laplacian = (
        density_differential_components(model, x, t)
    )
    kappa, coupling, sigma, alpha = params.values()
    coefficient = cfg.levy_scale**alpha
    frac_1 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha,
        cfg.validation_mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=fixed["random_1"],  # type: ignore[arg-type]
    )
    frac_2 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha,
        cfg.validation_mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=fixed["random_2"],  # type: ignore[arg-type]
    )
    residual = (
        dpdt
        + kappa * basis_kappa
        + coupling * basis_coupling
        - 0.5 * sigma.square() * laplacian
        + 0.5 * (frac_1 + frac_2)
    )
    return float(residual.square().mean().detach().cpu())


def physical_validation(
    model: MCTNFHighDim,
    params: InverseChainParameters,
    fixed_sets: Sequence[Dict[str, object]],
    cfg: Config,
) -> Tuple[float, float, float]:
    values = [fixed_validation_loss(model, params, fixed, cfg) for fixed in fixed_sets]
    mean, std = float(np.mean(values)), float(np.std(values))
    return mean + cfg.validation_std_multiplier * std, mean, std


def estimate_linear_parameters(
    model: MCTNFHighDim,
    params: InverseChainParameters,
    cfg: Config,
    device: torch.device,
    sampler: SnapshotSampler,
) -> Tuple[float, float]:
    matrices, targets = [], []
    model.eval()
    _, _, sigma, alpha = params.values()
    sigma = sigma.detach()
    alpha = alpha.detach()
    coefficient = cfg.levy_scale**alpha
    for _ in range(cfg.linear_init_batches):
        x, t = sample_physics_points(
            model,
            cfg,
            cfg.linear_init_batch,
            device,
            sampler,
        )
        _, dpdt, basis_kappa, basis_coupling, laplacian = (
            density_differential_components(model, x, t)
        )
        frac_1 = fractional_laplacian_mc(
            model,
            x,
            t,
            alpha,
            cfg.linear_init_mc_samples,
            cfg.r0,
            cfg.r_eps,
        )
        frac_2 = fractional_laplacian_mc(
            model,
            x,
            t,
            alpha,
            cfg.linear_init_mc_samples,
            cfg.r0,
            cfg.r_eps,
        )
        known = dpdt - 0.5 * sigma.square() * laplacian + coefficient * 0.5 * (
            frac_1 + frac_2
        )
        matrices.append(torch.cat([basis_kappa, basis_coupling], dim=1).detach())
        targets.append((-known).detach())
    matrix = torch.cat(matrices, dim=0).double()
    target = torch.cat(targets, dim=0).double()
    gram = matrix.T @ matrix
    gram = gram + cfg.linear_init_ridge * torch.eye(
        2,
        device=device,
        dtype=torch.float64,
    )
    solution = torch.linalg.solve(gram, matrix.T @ target).flatten()
    kappa = float(solution[0].clamp(cfg.kappa_min, cfg.kappa_max).cpu())
    coupling = float(
        solution[1].clamp(cfg.coupling_min, cfg.coupling_max).cpu()
    )
    print(
        "PDE linear initialization for kappa/coupling: "
        f"kappa={kappa:.8f}, coupling={coupling:.8f}, "
        f"sigma_used={float(sigma.cpu()):.8f}, alpha_used={float(alpha.cpu()):.8f}"
    )
    return kappa, coupling


def make_spectral_frequencies(cfg: Config, device: torch.device) -> Tensor:
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed + 20260626)
    directions = torch.randn(
        cfg.spectral_num_frequencies,
        cfg.dim,
        device=device,
        generator=generator,
    )
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1.0e-12)
    radii = torch.exp(
        torch.linspace(
            math.log(cfg.spectral_frequency_min),
            math.log(cfg.spectral_frequency_max),
            cfg.spectral_num_frequencies,
            device=device,
        )
    )
    order = torch.randperm(cfg.spectral_num_frequencies, device=device, generator=generator)
    return directions * radii[order].reshape(-1, 1)


def sample_paired_interval(
    sample_tensors: Sequence[Tensor],
    left_index: int,
    right_index: int,
    batch: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    n = sample_tensors[left_index].shape[0]
    indices = torch.randint(n, (batch,), device=device)
    return sample_tensors[left_index][indices], sample_tensors[right_index][indices]


def spectral_generator_components(
    x: Tensor,
    xi: Tensor,
) -> Tuple[Tensor, Tensor, Tensor]:
    phase = x @ xi.T
    exp_phase = torch.complex(torch.cos(phase), torch.sin(phase))
    lap = torch.roll(x, 1, dims=1) + torch.roll(x, -1, dims=1) - 2.0 * x
    dot_kappa = (-x) @ xi.T
    dot_coupling = lap @ xi.T
    imag_kappa = torch.complex(torch.zeros_like(dot_kappa), dot_kappa)
    imag_coupling = torch.complex(torch.zeros_like(dot_coupling), dot_coupling)
    kappa_term = (imag_kappa * exp_phase).mean(dim=0)
    coupling_term = (imag_coupling * exp_phase).mean(dim=0)
    phi = exp_phase.mean(dim=0)
    return phi, kappa_term, coupling_term


def spectral_weak_fpe_loss(
    params: InverseChainParameters,
    x0: Tensor,
    x1: Tensor,
    dt: float,
    xi: Tensor,
    cfg: Config,
) -> Tensor:
    phi0, kappa_0, coupling_0 = spectral_generator_components(x0, xi)
    phi1, kappa_1, coupling_1 = spectral_generator_components(x1, xi)
    phi_mid = 0.5 * (phi0 + phi1)
    kappa_term = 0.5 * (kappa_0 + kappa_1)
    coupling_term = 0.5 * (coupling_0 + coupling_1)
    dphi = (phi1 - phi0) / float(dt)
    xi_norm = xi.norm(dim=1).clamp_min(1.0e-8)
    kappa, coupling, sigma, alpha = params.values()
    rhs = (
        kappa * kappa_term
        + coupling * coupling_term
        - 0.5 * sigma.square() * xi_norm.square() * phi_mid
        - (cfg.levy_scale**alpha) * xi_norm.pow(alpha) * phi_mid
    )
    residual = dphi - rhs
    scale = 1.0 + torch.abs(dphi.detach()).square()
    return ((residual.real.square() + residual.imag.square()) / scale).mean()


def train_spectral_inverse(
    model: MCTNFHighDim,
    params: InverseChainParameters,
    times: np.ndarray,
    samples: np.ndarray,
    cfg: Config,
    device: torch.device,
    run_dir: Path,
    log_path: Path,
    start_time: float,
    global_epoch: int,
    validation_nll: float,
) -> int:
    if cfg.spectral_inverse_epochs <= 0:
        return global_epoch
    for parameter in params.parameters():
        parameter.requires_grad_(True)
    intervals = [
        index
        for index in range(len(times) - 1)
        if 0.0 < float(times[index + 1] - times[index]) <= cfg.spectral_max_interval
    ]
    if not intervals:
        raise ValueError(
            "no snapshot intervals satisfy spectral_max_interval; "
            "increase --spectral-max-interval"
        )
    interval_text = ", ".join(
        f"[{times[index]:g},{times[index + 1]:g}]"
        for index in intervals
    )
    print(
        "spectral weak FPE inverse intervals: "
        f"{interval_text}; frequencies={cfg.spectral_num_frequencies}, "
        f"batch={cfg.spectral_batch}"
    )
    frequency_bank = make_spectral_frequencies(cfg, device)
    sample_tensors = [
        torch.as_tensor(values, device=device, dtype=torch.float32)
        for values in samples
    ]
    optimizer = torch.optim.Adam(
        [
            {
                "params": [params.raw_kappa, params.raw_coupling],
                "lr": cfg.spectral_lr_kappa_coupling,
            },
            {"params": [params.raw_sigma], "lr": cfg.spectral_lr_sigma},
            {"params": [params.raw_alpha], "lr": cfg.spectral_lr_alpha},
        ]
    )
    best_loss = math.inf
    best_state: Optional[Dict[str, Tensor]] = None
    rng = random.Random(cfg.seed + 17)
    for local_epoch in range(1, cfg.spectral_inverse_epochs + 1):
        global_epoch += 1
        interval = intervals[rng.randrange(len(intervals))]
        dt = float(times[interval + 1] - times[interval])
        x0, x1 = sample_paired_interval(
            sample_tensors,
            interval,
            interval + 1,
            cfg.spectral_batch,
            device,
        )
        loss = spectral_weak_fpe_loss(params, x0, x1, dt, frequency_bank, cfg)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params.parameters(), cfg.grad_clip)
        optimizer.step()
        params.project_()
        loss_value = float(loss.detach().cpu())
        if loss_value < best_loss:
            best_loss = loss_value
            best_state = clone_state(params)
        report = (
            local_epoch == 1
            or local_epoch == cfg.spectral_inverse_epochs
            or local_epoch % cfg.print_every == 0
        )
        if not report:
            continue
        kappa, coupling, sigma, alpha = params.values()
        elapsed = time.time() - start_time
        print(
            f"epoch {global_epoch:6d} | spectral_weak_inverse | "
            f"weak_FPE {loss_value:.6e} | "
            f"kappa {float(kappa):.6f} | coupling {float(coupling):.6f} | "
            f"sigma {float(sigma):.6f} | alpha {float(alpha):.6f}"
        )
        append_log(
            log_path,
            [
                global_epoch,
                "spectral_weak_inverse",
                loss_value,
                math.nan,
                math.nan,
                0.0,
                0.0,
                validation_nll,
                loss_value,
                float(kappa.detach().cpu()),
                float(coupling.detach().cpu()),
                float(sigma.detach().cpu()),
                float(alpha.detach().cpu()),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                cfg.spectral_lr_kappa_coupling,
                cfg.spectral_lr_sigma,
                cfg.spectral_lr_alpha,
                elapsed,
            ],
        )
    if best_state is not None:
        params.load_state_dict(best_state)
        kappa, coupling, sigma, alpha = params.values()
        save_checkpoint(
            run_dir / "best_spectral_inverse_checkpoint.pt",
            model=model,
            params=params,
            cfg=cfg,
            epoch=global_epoch,
            extra={"spectral_weak_loss": best_loss},
        )
        print(
            "restored best spectral weak inverse state: "
            f"weak_FPE={best_loss:.8e}, "
            f"kappa={float(kappa):.8f}, coupling={float(coupling):.8f}, "
            f"sigma={float(sigma):.8f}, alpha={float(alpha):.8f}"
        )
    return global_epoch


def clone_state(module: nn.Module) -> Dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def save_checkpoint(
    path: Path,
    model: MCTNFHighDim,
    params: InverseChainParameters,
    cfg: Config,
    epoch: int,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    kappa, coupling, sigma, alpha = params.values()
    torch.save(
        {
            "version": CODE_VERSION,
            "epoch": epoch,
            "model_state": clone_state(model),
            "equation_state": clone_state(params),
            "kappa": float(kappa.detach().cpu()),
            "coupling": float(coupling.detach().cpu()),
            "sigma": float(sigma.detach().cpu()),
            "alpha": float(alpha.detach().cpu()),
            "config": asdict(cfg),
            **(extra or {}),
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: MCTNFHighDim,
    params: InverseChainParameters,
    device: torch.device,
    density_only: bool = False,
) -> int:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if not density_only:
        params.load_state_dict(checkpoint["equation_state"])
    epoch = int(checkpoint.get("epoch", 0))
    print(
        f"loaded {'density weights from' if density_only else 'checkpoint'} "
        f"{path} at epoch {epoch}"
    )
    return epoch


def write_log_header(path: Path) -> None:
    with path.open("w", newline="") as file:
        csv.writer(file).writerow(
            [
                "epoch",
                "phase",
                "pde_loss",
                "physics_validation_mean",
                "physics_validation_std",
                "ic_loss",
                "train_nll",
                "validation_nll",
                "total_loss",
                "kappa",
                "coupling",
                "sigma",
                "alpha",
                "grad_kappa",
                "grad_coupling",
                "grad_sigma",
                "grad_alpha",
                "lr_flow",
                "lr_kappa_coupling",
                "lr_sigma",
                "lr_alpha",
                "seconds",
            ]
        )


def append_log(path: Path, row: Sequence[object]) -> None:
    with path.open("a", newline="") as file:
        csv.writer(file).writerow(row)


def train(
    cfg: Config,
    run_dir: Path,
    device: torch.device,
) -> Tuple[MCTNFHighDim, InverseChainParameters, np.ndarray, np.ndarray]:
    times, samples = load_or_generate_data(cfg, run_dir, device)
    save_sde_diagnostics(times, samples, cfg, run_dir)
    sampler = SnapshotSampler(
        times,
        samples,
        device,
        validation_fraction=cfg.validation_fraction,
        emphasized_snapshot_time=cfg.emphasized_snapshot_time,
        emphasized_snapshot_weight=cfg.emphasized_snapshot_weight,
        data_radius=cfg.train_data_radius,
    )
    model = build_model(cfg, device)
    params = InverseChainParameters(cfg).to(device)
    if cfg.checkpoint_path:
        load_checkpoint(cfg.checkpoint_path, model, params, device)
    elif cfg.density_checkpoint_path:
        load_checkpoint(
            cfg.density_checkpoint_path,
            model,
            params,
            device,
            density_only=True,
        )

    log_path = run_dir / "training_log.csv"
    write_log_header(log_path)
    start_time = time.time()
    global_epoch = 0

    if cfg.pretrain_epochs > 0 and not cfg.density_checkpoint_path:
        for parameter in params.parameters():
            parameter.requires_grad_(False)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr_pretrain)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.lr_step,
            gamma=cfg.lr_gamma,
        )
        best_nll = math.inf
        for local_epoch in range(1, cfg.pretrain_epochs + 1):
            global_epoch += 1
            x_data, t_data = sampler.sample_data(cfg.batch_data)
            nll = -model.log_prob(x_data, t_data).mean()
            x_ic = sampler.sample_ic(cfg.batch_ic)
            ic = initial_condition_loss(model, x_ic)
            total = cfg.w_nll * nll + cfg.w_ic * ic
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()
            report = (
                local_epoch == 1
                or local_epoch == cfg.pretrain_epochs
                or local_epoch % cfg.print_every == 0
            )
            if not report:
                continue
            val_nll, _ = sampler.validation_nll(model)
            if val_nll < best_nll:
                best_nll = val_nll
                save_checkpoint(
                    run_dir / "best_density_checkpoint.pt",
                    model,
                    params,
                    cfg,
                    global_epoch,
                    {"validation_nll": val_nll},
                )
            kappa, coupling, sigma, alpha = params.values()
            elapsed = time.time() - start_time
            print(
                f"epoch {global_epoch:6d} | density_pretrain | "
                f"PDE 0.0000e+00 | IC {float(ic.detach().cpu()):.4e} | "
                f"NLL {float(nll.detach().cpu()):.6f} | "
                f"val_NLL {val_nll:.6f} | total {float(total.detach().cpu()):.6f} | "
                f"kappa {float(kappa):.6f} | coupling {float(coupling):.6f} | "
                f"sigma {float(sigma):.6f} | alpha {float(alpha):.6f}"
            )
            append_log(
                log_path,
                [
                    global_epoch,
                    "density_pretrain",
                    0.0,
                    math.nan,
                    math.nan,
                    float(ic.detach().cpu()),
                    float(nll.detach().cpu()),
                    val_nll,
                    float(total.detach().cpu()),
                    float(kappa.detach().cpu()),
                    float(coupling.detach().cpu()),
                    float(sigma.detach().cpu()),
                    float(alpha.detach().cpu()),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    optimizer.param_groups[0]["lr"],
                    0.0,
                    0.0,
                    0.0,
                    elapsed,
                ],
            )
        best_density = run_dir / "best_density_checkpoint.pt"
        if best_density.exists():
            load_checkpoint(
                str(best_density),
                model,
                params,
                device,
                density_only=True,
            )

    baseline_nll, _ = sampler.validation_nll(model)
    print(
        f"inverse checkpoint NLL gate: baseline={baseline_nll:.8f}, "
        f"maximum={baseline_nll + cfg.max_validation_nll_increase:.8f}"
    )
    if cfg.use_linear_initialization:
        kappa_init, coupling_init = estimate_linear_parameters(
            model,
            params,
            cfg,
            device,
            sampler,
        )
        params.set_linear_values(kappa_init, coupling_init)

    global_epoch = train_spectral_inverse(
        model,
        params,
        times,
        samples,
        cfg,
        device,
        run_dir,
        log_path,
        start_time,
        global_epoch,
        baseline_nll,
    )

    fixed_sets = [
        make_fixed_validation(model, cfg, device, sampler)
        for _ in range(cfg.fixed_validation_sets)
    ]
    best_physics, best_physics_mean, best_physics_std = physical_validation(
        model,
        params,
        fixed_sets,
        cfg,
    )
    best_model_state: Optional[Dict[str, Tensor]] = clone_state(model)
    best_param_state: Optional[Dict[str, Tensor]] = clone_state(params)
    best_epoch = global_epoch
    best_validation_nll = baseline_nll
    save_checkpoint(
        run_dir / "best_inverse_checkpoint.pt",
        model,
        params,
        cfg,
        global_epoch,
        {
            "selection_source": "spectral_weak_inverse_initial_state",
            "physics_validation_upper": best_physics,
            "physics_validation_mean": best_physics_mean,
            "physics_validation_std": best_physics_std,
            "validation_nll": baseline_nll,
        },
    )
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    for parameter in params.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.Adam(
        [
            {"params": model.parameters(), "lr": cfg.lr_joint_flow},
            {
                "params": [params.raw_kappa, params.raw_coupling],
                "lr": cfg.lr_kappa_coupling,
            },
            {"params": [params.raw_sigma], "lr": cfg.lr_sigma},
            {"params": [params.raw_alpha], "lr": cfg.lr_alpha},
        ]
    )
    for local_epoch in range(1, cfg.joint_epochs + 1):
        global_epoch += 1
        x_phys, t_phys = sample_physics_points(
            model,
            cfg,
            cfg.batch_phys,
            device,
            sampler,
        )
        pde = fpe_residual_loss(
            model,
            params,
            x_phys,
            t_phys,
            cfg,
            cfg.mc_samples,
        )
        x_data, t_data = sampler.sample_data(cfg.batch_data)
        nll = -model.log_prob(x_data, t_data).mean()
        x_ic = sampler.sample_ic(cfg.batch_ic)
        ic = initial_condition_loss(model, x_ic)
        total = cfg.w_pde * pde + cfg.w_nll_joint * nll + cfg.w_ic * ic
        if not torch.isfinite(total):
            raise RuntimeError(f"non-finite loss in joint epoch {local_epoch}")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        grads = {
            "kappa": 0.0
            if params.raw_kappa.grad is None
            else float(params.raw_kappa.grad.detach().abs().cpu()),
            "coupling": 0.0
            if params.raw_coupling.grad is None
            else float(params.raw_coupling.grad.detach().abs().cpu()),
            "sigma": 0.0
            if params.raw_sigma.grad is None
            else float(params.raw_sigma.grad.detach().abs().cpu()),
            "alpha": 0.0
            if params.raw_alpha.grad is None
            else float(params.raw_alpha.grad.detach().abs().cpu()),
        }
        trainable = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
        optimizer.step()
        params.project_()
        report = (
            local_epoch == 1
            or local_epoch == cfg.joint_epochs
            or local_epoch % cfg.print_every == 0
        )
        if not report:
            continue
        val_nll, _ = sampler.validation_nll(model)
        physics_upper, physics_mean, physics_std = physical_validation(
            model,
            params,
            fixed_sets,
            cfg,
        )
        feasible = val_nll <= baseline_nll + cfg.max_validation_nll_increase
        if feasible and physics_upper < best_physics:
            best_physics = physics_upper
            best_model_state = clone_state(model)
            best_param_state = clone_state(params)
            best_epoch = global_epoch
            best_validation_nll = val_nll
            save_checkpoint(
                run_dir / "best_inverse_checkpoint.pt",
                model,
                params,
                cfg,
                global_epoch,
                {
                    "physics_validation_upper": physics_upper,
                    "physics_validation_mean": physics_mean,
                    "physics_validation_std": physics_std,
                    "validation_nll": val_nll,
                },
            )
        kappa, coupling, sigma, alpha = params.values()
        elapsed = time.time() - start_time
        print(
            f"epoch {global_epoch:6d} | joint | "
            f"PDE {float(pde.detach().cpu()):.4e} | "
            f"phys {physics_mean:.4e}+/-{physics_std:.2e} | "
            f"IC {float(ic.detach().cpu()):.4e} | "
            f"NLL {float(nll.detach().cpu()):.6f} | "
            f"val_NLL {val_nll:.6f} | total {float(total.detach().cpu()):.6f} | "
            f"kappa {float(kappa):.6f} | coupling {float(coupling):.6f} | "
            f"sigma {float(sigma):.6f} | alpha {float(alpha):.6f} | "
            f"grads ({grads['kappa']:.2e},{grads['coupling']:.2e},"
            f"{grads['sigma']:.2e},{grads['alpha']:.2e})"
        )
        append_log(
            log_path,
            [
                global_epoch,
                "joint",
                float(pde.detach().cpu()),
                physics_mean,
                physics_std,
                float(ic.detach().cpu()),
                float(nll.detach().cpu()),
                val_nll,
                float(total.detach().cpu()),
                float(kappa.detach().cpu()),
                float(coupling.detach().cpu()),
                float(sigma.detach().cpu()),
                float(alpha.detach().cpu()),
                grads["kappa"],
                grads["coupling"],
                grads["sigma"],
                grads["alpha"],
                cfg.lr_joint_flow,
                cfg.lr_kappa_coupling,
                cfg.lr_sigma,
                cfg.lr_alpha,
                elapsed,
            ],
        )
        if cfg.checkpoint_every > 0 and global_epoch % cfg.checkpoint_every == 0:
            save_checkpoint(
                run_dir / f"checkpoint_epoch_{global_epoch}.pt",
                model,
                params,
                cfg,
                global_epoch,
            )

    if cfg.joint_epochs <= 0:
        print(
            "joint strong-form MC-fPINN refinement skipped by default; "
            "using spectral weak FPE inverse parameters"
        )
    elif best_model_state is not None and best_param_state is not None:
        model.load_state_dict(best_model_state)
        params.load_state_dict(best_param_state)
        print(
            f"restored best inverse state from epoch {best_epoch}, "
            f"fixed physics validation={best_physics:.8e}, "
            f"validation NLL={best_validation_nll:.8f}"
        )
    else:
        print(
            "warning: no inverse checkpoint satisfied the validation NLL gate; "
            "keeping the terminal state"
        )
    save_checkpoint(run_dir / "final_checkpoint.pt", model, params, cfg, global_epoch)
    return model, params, times, samples


def gaussian_smooth2d(values: np.ndarray, sigma_bins: float) -> np.ndarray:
    if sigma_bins <= 0:
        return values.astype(np.float32)
    radius = max(1, int(math.ceil(4.0 * sigma_bins)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_bins) ** 2)
    kernel /= kernel.sum()
    result = values.astype(np.float64)
    padded = np.pad(result, ((radius, radius), (0, 0)), mode="edge")
    result = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"),
        axis=0,
        arr=padded,
    )
    padded = np.pad(result, ((0, 0), (radius, radius)), mode="edge")
    result = np.apply_along_axis(
        lambda row: np.convolve(row, kernel, mode="valid"),
        axis=1,
        arr=padded,
    )
    if result.sum() > 0:
        result *= values.sum() / result.sum()
    return result.astype(np.float32)


def marginal_density(
    samples: np.ndarray,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(
        -cfg.marginal_domain,
        cfg.marginal_domain,
        cfg.marginal_bins + 1,
        dtype=np.float32,
    )
    counts, _, _ = np.histogram2d(
        samples[:, cfg.plot_dim_x],
        samples[:, cfg.plot_dim_y],
        bins=(edges, edges),
    )
    spacing = float(edges[1] - edges[0])
    density = counts.astype(np.float32) / (samples.shape[0] * spacing * spacing)
    return edges, gaussian_smooth2d(density, cfg.kde_sigma_bins)


def section_edges(cfg: Config) -> np.ndarray:
    return np.linspace(
        -cfg.section_domain,
        cfg.section_domain,
        cfg.section_bins + 1,
        dtype=np.float32,
    )


def normalize_plane_density(values: np.ndarray, spacing: float) -> np.ndarray:
    total = float(np.maximum(values, 0.0).sum() * spacing * spacing)
    if total <= 0:
        return values.astype(np.float32)
    return (np.maximum(values, 0.0) / total).astype(np.float32)


@torch.no_grad()
def model_section_density(
    model: MCTNFHighDim,
    time_value: float,
    center: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    edges = section_edges(cfg)
    centers = 0.5 * (edges[:-1] + edges[1:])
    xx, yy = np.meshgrid(centers, centers, indexing="ij")
    points = np.repeat(
        np.asarray(center, dtype=np.float32).reshape(1, -1),
        xx.size,
        axis=0,
    )
    points[:, cfg.plot_dim_x] = xx.ravel()
    points[:, cfg.plot_dim_y] = yy.ravel()
    x = torch.as_tensor(points, device=device, dtype=torch.float32)
    t = torch.full((x.shape[0], 1), time_value, device=device)
    pieces = []
    for start in range(0, x.shape[0], 32768):
        pieces.append(torch.exp(model.log_prob(x[start : start + 32768], t[start : start + 32768])).cpu())
    density = torch.cat(pieces).numpy().reshape(cfg.section_bins, cfg.section_bins)
    spacing = float(edges[1] - edges[0])
    return edges, normalize_plane_density(density, spacing)


def sde_section_density(
    samples: np.ndarray,
    center: np.ndarray,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    edges = section_edges(cfg)
    other = [
        index
        for index in range(samples.shape[1])
        if index not in (cfg.plot_dim_x, cfg.plot_dim_y)
    ]
    if other:
        distances = np.linalg.norm(samples[:, other] - center[other], axis=1)
        count = min(cfg.section_neighbors, samples.shape[0])
        selected = np.argpartition(distances, count - 1)[:count]
        slice_radius = float(distances[selected].max())
        values = samples[selected]
    else:
        values = samples
        slice_radius = 0.0
    counts, _, _ = np.histogram2d(
        values[:, cfg.plot_dim_x],
        values[:, cfg.plot_dim_y],
        bins=(edges, edges),
    )
    spacing = float(edges[1] - edges[0])
    density = counts.astype(np.float32) / (values.shape[0] * spacing * spacing)
    density = gaussian_smooth2d(density, cfg.kde_sigma_bins)
    density = normalize_plane_density(density, spacing)
    return edges, density, int(values.shape[0]), slice_radius


def particle_tube_section_density(
    samples: np.ndarray,
    center: np.ndarray,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """Empirical x-y tube section from particles.

    In high dimension, a literal zero-thickness section cannot be estimated
    from particles. This selects the nearest particles in the other
    coordinates and compares model and SDE with the same estimator.
    """
    edges = section_edges(cfg)
    other = [
        index
        for index in range(samples.shape[1])
        if index not in (cfg.plot_dim_x, cfg.plot_dim_y)
    ]
    if other:
        distances = np.linalg.norm(samples[:, other] - center[other], axis=1)
        count = min(cfg.section_neighbors, samples.shape[0])
        selected = np.argpartition(distances, count - 1)[:count]
        values = samples[selected]
        radius = float(distances[selected].max())
    else:
        values = samples
        radius = 0.0
    counts, _, _ = np.histogram2d(
        values[:, cfg.plot_dim_x],
        values[:, cfg.plot_dim_y],
        bins=(edges, edges),
    )
    spacing = float(edges[1] - edges[0])
    density = counts.astype(np.float32) / (values.shape[0] * spacing * spacing)
    density = gaussian_smooth2d(density, cfg.kde_sigma_bins)
    density = normalize_plane_density(density, spacing)
    return edges, density, int(values.shape[0]), radius


def sliced_wasserstein_2(
    a: np.ndarray,
    b: np.ndarray,
    projections: int,
    max_samples: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a).all(axis=1)]
    b = b[np.isfinite(b).all(axis=1)]
    n = min(a.shape[0], b.shape[0], max_samples)
    if n <= 0:
        return float("nan")
    if a.shape[0] > n:
        a = a[rng.choice(a.shape[0], size=n, replace=False)]
    if b.shape[0] > n:
        b = b[rng.choice(b.shape[0], size=n, replace=False)]
    directions = rng.normal(size=(projections, a.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    accum = 0.0
    for direction in directions:
        pa = np.sort(a @ direction)
        pb = np.sort(b @ direction)
        accum += float(np.mean((pa - pb) ** 2))
    return math.sqrt(accum / projections)


@torch.no_grad()
def model_samples_np(
    model: MCTNFHighDim,
    time_value: float,
    n: int,
    device: torch.device,
) -> np.ndarray:
    pieces = []
    remaining = n
    while remaining > 0:
        count = min(8192, remaining)
        pieces.append(model.sample(count, time_value, device=device).cpu().numpy())
        remaining -= count
    return np.concatenate(pieces, axis=0).astype(np.float32)


@torch.no_grad()
def nll_on_samples(
    model: MCTNFHighDim,
    samples: np.ndarray,
    time_value: float,
    device: torch.device,
) -> float:
    x = torch.as_tensor(samples, device=device, dtype=torch.float32)
    t = torch.full((x.shape[0], 1), time_value, device=device)
    pieces = []
    for start in range(0, x.shape[0], 8192):
        pieces.append(-model.log_prob(x[start : start + 8192], t[start : start + 8192]))
    return float(torch.cat(pieces).mean().cpu())


def plot_marginal_grid(frames: Sequence[Dict[str, object]], cfg: Config, path: Path) -> None:
    if plt is None or not frames:
        return
    ordered = sorted(frames, key=lambda frame: float(frame["time"]))
    density_max = max(
        max(float(np.max(frame["model_density"])), float(np.max(frame["sde_density"])))
        for frame in ordered
    )
    error_max = max(float(np.max(frame["error"])) for frame in ordered)
    extent = [-cfg.marginal_domain, cfg.marginal_domain] * 2
    columns = len(ordered)
    fig, axes = plt.subplots(3, columns, figsize=(2.7 * columns + 1.7, 7.8), squeeze=False)
    plt.subplots_adjust(left=0.04, right=0.90, bottom=0.07, top=0.94, wspace=0.34, hspace=0.34)
    density_image = error_image = None
    for column, frame in enumerate(ordered):
        time_value = float(frame["time"])
        suffix = " (held-out)" if bool(frame["held_out"]) else ""
        arrays = [frame["model_density"], frame["sde_density"], frame["error"]]
        titles = [
            f"Model marginal t={time_value:g}{suffix}",
            f"SDE marginal t={time_value:g}{suffix}",
            f"Absolute error t={time_value:g}{suffix}",
        ]
        for row, values in enumerate(arrays):
            image = axes[row, column].imshow(
                np.asarray(values).T,
                origin="lower",
                extent=extent,
                cmap="jet" if row < 2 else "hot",
                vmin=0.0,
                vmax=density_max if row < 2 else error_max,
            )
            if row < 2:
                density_image = image
            else:
                error_image = image
            axes[row, column].set_title(titles[row], fontsize=9)
            axes[row, column].set_xlabel(f"x{cfg.plot_dim_x + 1}")
            axes[row, column].set_ylabel(f"x{cfg.plot_dim_y + 1}")
            axes[row, column].set_aspect("equal")
    density_axis = fig.add_axes([0.925, 0.58, 0.017, 0.30])
    error_axis = fig.add_axes([0.925, 0.15, 0.017, 0.30])
    fig.colorbar(density_image, cax=density_axis, label="Marginal density")
    fig.colorbar(error_image, cax=error_axis, label="Absolute error")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_section_grid(frames: Sequence[Dict[str, object]], cfg: Config, path: Path) -> None:
    if plt is None or not frames:
        return
    ordered = sorted(frames, key=lambda frame: float(frame["time"]))
    density_max = max(
        max(float(np.max(frame["model_section"])), float(np.max(frame["sde_section"])))
        for frame in ordered
    )
    error_max = max(float(np.max(frame["section_error"])) for frame in ordered)
    extent = [-cfg.section_domain, cfg.section_domain] * 2
    columns = len(ordered)
    fig, axes = plt.subplots(
        3,
        columns,
        figsize=(2.7 * columns + 1.7, 7.8),
        squeeze=False,
    )
    plt.subplots_adjust(
        left=0.04,
        right=0.90,
        bottom=0.07,
        top=0.94,
        wspace=0.34,
        hspace=0.34,
    )
    density_image = error_image = None
    for column, frame in enumerate(ordered):
        time_value = float(frame["time"])
        suffix = " (held-out)" if bool(frame["held_out"]) else ""
        arrays = [frame["model_section"], frame["sde_section"], frame["section_error"]]
        titles = [
            f"Model tube section t={time_value:g}{suffix}",
            f"SDE tube section t={time_value:g}{suffix}",
            f"Absolute error t={time_value:g}{suffix}",
        ]
        for row, values in enumerate(arrays):
            image = axes[row, column].imshow(
                np.asarray(values).T,
                origin="lower",
                extent=extent,
                cmap="jet" if row < 2 else "hot",
                vmin=0.0,
                vmax=density_max if row < 2 else error_max,
            )
            if row < 2:
                density_image = image
            else:
                error_image = image
            axes[row, column].set_title(titles[row], fontsize=9)
            axes[row, column].set_xlabel(f"x{cfg.plot_dim_x + 1}")
            axes[row, column].set_ylabel(f"x{cfg.plot_dim_y + 1}")
            axes[row, column].set_aspect("equal")
    density_axis = fig.add_axes([0.925, 0.58, 0.017, 0.30])
    error_axis = fig.add_axes([0.925, 0.15, 0.017, 0.30])
    fig.colorbar(density_image, cax=density_axis, label="Tube-section density")
    fig.colorbar(error_image, cax=error_axis, label="Absolute error")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_parameter_convergence(log_path: Path, cfg: Config, path: Path) -> None:
    if plt is None or not log_path.exists():
        return
    with log_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    epoch = np.asarray([float(row["epoch"]) for row in rows])
    names = ["kappa", "coupling", "sigma", "alpha"]
    truths = [cfg.true_kappa, cfg.true_coupling, cfg.true_sigma, cfg.true_alpha]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.0), constrained_layout=True)
    for axis, name, truth in zip(axes.ravel(), names, truths):
        axis.plot(epoch, [float(row[name]) for row in rows], linewidth=1.7)
        axis.axhline(truth, color="black", linestyle="--", label="true")
        axis.set_title(name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_parameter_comparison(
    params: InverseChainParameters,
    cfg: Config,
    path: Path,
) -> None:
    if plt is None:
        return
    learned = np.asarray([float(value.detach().cpu()) for value in params.values()])
    truth = np.asarray([cfg.true_kappa, cfg.true_coupling, cfg.true_sigma, cfg.true_alpha])
    names = ["kappa", "coupling", "sigma", "alpha"]
    positions = np.arange(len(names))
    width = 0.36
    fig, axis = plt.subplots(figsize=(7.4, 4.1), constrained_layout=True)
    axis.bar(positions - width / 2, truth, width, label="true")
    axis.bar(positions + width / 2, learned, width, label="inverted")
    axis.set_xticks(positions, names)
    axis.set_ylabel("parameter value")
    axis.set_title("True and inverted high-dimensional chain parameters")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_sde_diagnostics(
    times: np.ndarray,
    samples: np.ndarray,
    cfg: Config,
    run_dir: Path,
) -> None:
    with (run_dir / "sde_snapshot_statistics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["time", "radius_mean", "radius_std", "coord_std_mean", "coord_mean_l2"]
        )
        for time_value, values in zip(times, samples):
            radii = np.linalg.norm(values, axis=1)
            writer.writerow(
                [
                    float(time_value),
                    float(radii.mean()),
                    float(radii.std()),
                    float(values.std(axis=0).mean()),
                    float(np.linalg.norm(values.mean(axis=0))),
                ]
            )
    if plt is None or cfg.skip_plots:
        return
    frames = []
    for time_value, values in zip(times, samples):
        _, density = marginal_density(values, cfg)
        frames.append({"time": float(time_value), "density": density})
    density_max = max(float(frame["density"].max()) for frame in frames)
    extent = [-cfg.marginal_domain, cfg.marginal_domain] * 2
    fig, axes = plt.subplots(1, len(frames), figsize=(2.45 * len(frames), 2.7), squeeze=False)
    for axis, frame in zip(axes.ravel(), frames):
        image = axis.imshow(
            frame["density"].T,
            origin="lower",
            extent=extent,
            cmap="jet",
            vmin=0.0,
            vmax=density_max,
        )
        axis.set_title(f"SDE marginal t={frame['time']:g}", fontsize=9)
        axis.set_xlabel(f"x{cfg.plot_dim_x + 1}")
        axis.set_ylabel(f"x{cfg.plot_dim_y + 1}")
        axis.set_aspect("equal")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.75)
    fig.savefig(run_dir / "sde_marginal_diagnostics.png", dpi=180)
    plt.close(fig)


def evaluate(
    model: MCTNFHighDim,
    params: InverseChainParameters,
    times: np.ndarray,
    samples: np.ndarray,
    cfg: Config,
    run_dir: Path,
    device: torch.device,
) -> None:
    model.eval()
    params.eval()
    unknown_times = [
        float(value)
        for value in sorted(set(cfg.eval_unknown_times))
        if min(times) <= float(value) <= max(times)
        and not np.any(np.isclose(times, float(value)))
    ]
    unknown_data: Dict[float, np.ndarray] = {}
    if unknown_times:
        unknown_data = simulate_sde_snapshots(
            cfg,
            device,
            [0.0, *unknown_times],
            cfg.eval_samples,
            show_progress=False,
        )

    frames: List[Dict[str, object]] = []
    metrics: List[List[object]] = []
    all_items: List[Tuple[float, bool, np.ndarray]] = [
        (float(time_value), False, values)
        for time_value, values in zip(times, samples)
    ]
    for time_value in unknown_times:
        key = min(unknown_data, key=lambda value: abs(value - time_value))
        all_items.append((time_value, True, unknown_data[key]))
    all_items.sort(key=lambda item: item[0])

    for time_value, held_out, true_values in all_items:
        n_eval = min(cfg.eval_samples, true_values.shape[0])
        model_values = model_samples_np(model, time_value, n_eval, device)
        true_subset = true_values[:n_eval]
        slice_center = true_subset.mean(axis=0)
        _, model_section, model_section_count, model_section_radius = (
            particle_tube_section_density(model_values, slice_center, cfg)
        )
        _, sde_section, sde_section_count, sde_section_radius = (
            particle_tube_section_density(true_subset, slice_center, cfg)
        )
        section_error = np.abs(model_section - sde_section)
        spacing = 2.0 * cfg.section_domain / cfg.section_bins
        sw2 = sliced_wasserstein_2(
            model_values,
            true_subset,
            cfg.sw_projections,
            cfg.sw_samples,
            cfg.seed + int(round(1_000_000 * time_value)),
        )
        mean_l2 = float(np.linalg.norm(model_values.mean(axis=0) - true_subset.mean(axis=0)))
        std_l2 = float(np.linalg.norm(model_values.std(axis=0) - true_subset.std(axis=0)))
        section_l1 = float(section_error.sum() * spacing * spacing)
        nll = nll_on_samples(model, true_subset, time_value, device)
        frames.append(
            {
                "time": time_value,
                "held_out": held_out,
                "model_section": model_section,
                "sde_section": sde_section,
                "section_error": section_error,
                "model_section_count": model_section_count,
                "sde_section_count": sde_section_count,
                "model_section_radius": model_section_radius,
                "sde_section_radius": sde_section_radius,
            }
        )
        metrics.append(
            [
                time_value,
                held_out,
                nll,
                sw2,
                mean_l2,
                std_l2,
                section_l1,
                float(section_error.max()),
                model_section_count,
                sde_section_count,
                model_section_radius,
                sde_section_radius,
            ]
        )

    saved: List[Path] = []
    if not cfg.skip_plots:
        section_path = run_dir / "section_x1_x2_comparison_grid.png"
        plot_section_grid(frames, cfg, section_path)
        saved.append(section_path)
        convergence = run_dir / "parameter_convergence.png"
        comparison = run_dir / "parameters_true_vs_inverted.png"
        plot_parameter_convergence(run_dir / "training_log.csv", cfg, convergence)
        plot_parameter_comparison(params, cfg, comparison)
        if convergence.exists():
            saved.append(convergence)
        if comparison.exists():
            saved.append(comparison)

    with (run_dir / "evaluation_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time",
                "held_out",
                "nll",
                "sliced_wasserstein_2",
                "mean_l2",
                "std_l2",
                "x1x2_section_l1",
                "x1x2_section_max_abs",
                "model_section_particle_count",
                "sde_section_particle_count",
                "model_section_neighbor_radius",
                "sde_section_neighbor_radius",
            ]
        )
        writer.writerows(metrics)

    kappa, coupling, sigma, alpha = (
        float(value.detach().cpu()) for value in params.values()
    )
    truths = {
        "kappa": cfg.true_kappa,
        "coupling": cfg.true_coupling,
        "sigma": cfg.true_sigma,
        "alpha": cfg.true_alpha,
    }
    learned = {
        "kappa": kappa,
        "coupling": coupling,
        "sigma": sigma,
        "alpha": alpha,
    }
    relative_errors = {
        key: abs(learned[key] - truths[key]) / max(abs(truths[key]), 1.0e-12)
        for key in truths
    }
    summary = {
        "model": "highdim_isotropic_levy_harmonic_chain",
        "dimension": cfg.dim,
        "learned": learned,
        "truth": truths,
        "relative_parameter_errors": relative_errors,
        "metrics": [
            {
                "time": row[0],
                "held_out": row[1],
                "nll": row[2],
                "sliced_wasserstein_2": row[3],
                "mean_l2": row[4],
                "std_l2": row[5],
                "x1x2_section_l1": row[6],
                "x1x2_section_max_abs": row[7],
                "model_section_particle_count": row[8],
                "sde_section_particle_count": row[9],
                "model_section_neighbor_radius": row[10],
                "sde_section_neighbor_radius": row[11],
            }
            for row in metrics
        ],
        "normalization": "exact by normalizing-flow construction",
    }
    with (run_dir / "summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    if saved:
        with (run_dir / "saved_outputs.txt").open("w") as file:
            for path in saved:
                file.write(str(path) + "\n")
        print("saved figures:")
        for path in saved:
            print(f"  {path}")
    print("normalization: exact by normalizing-flow construction")
    print("evaluation metrics:")
    for row in metrics:
        suffix = " held-out" if row[1] else ""
        print(
            f"  t={row[0]:g}{suffix}: NLL={row[2]:.6f}, "
            f"SW2={row[3]:.6f}, mean_l2={row[4]:.6f}, "
            f"std_l2={row[5]:.6f}, section_L1={row[6]:.6f}, "
            f"model_r={row[10]:.4f}, sde_r={row[11]:.4f}"
        )
    print(
        "learned parameters: "
        f"kappa={kappa:.8f}, coupling={coupling:.8f}, "
        f"sigma={sigma:.8f}, alpha={alpha:.8f}"
    )
    print(
        "relative parameter errors: "
        + ", ".join(
            f"{key}={100.0 * value:.3f}%"
            for key, value in relative_errors.items()
        )
    )


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description=(
            "MCTNF + MC-fPINN inverse solver for a high-dimensional "
            "isotropic Levy harmonic chain"
        )
    )
    parser.add_argument("--output-dir", default=Config.output_dir)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--device", default=Config.device)
    parser.add_argument("--dim", type=int, default=Config.dim)
    parser.add_argument("--true-kappa", type=float, default=Config.true_kappa)
    parser.add_argument("--true-coupling", type=float, default=Config.true_coupling)
    parser.add_argument("--true-sigma", type=float, default=Config.true_sigma)
    parser.add_argument("--true-alpha", type=float, default=Config.true_alpha)
    parser.add_argument("--levy-scale", type=float, default=Config.levy_scale)
    parser.add_argument("--init-kappa", type=float, default=Config.init_kappa)
    parser.add_argument("--init-coupling", type=float, default=Config.init_coupling)
    parser.add_argument("--init-sigma", type=float, default=Config.init_sigma)
    parser.add_argument("--init-alpha", type=float, default=Config.init_alpha)
    parser.add_argument("--kappa-min", type=float, default=Config.kappa_min)
    parser.add_argument("--kappa-max", type=float, default=Config.kappa_max)
    parser.add_argument("--coupling-min", type=float, default=Config.coupling_min)
    parser.add_argument("--coupling-max", type=float, default=Config.coupling_max)
    parser.add_argument("--sigma-min", type=float, default=Config.sigma_min)
    parser.add_argument("--sigma-max", type=float, default=Config.sigma_max)
    parser.add_argument("--alpha-min", type=float, default=Config.alpha_min)
    parser.add_argument("--alpha-max", type=float, default=Config.alpha_max)
    parser.add_argument(
        "--init-mean-amplitude",
        type=float,
        default=Config.init_mean_amplitude,
    )
    parser.add_argument("--init-std", type=float, default=Config.init_std)
    parser.add_argument(
        "--snapshot-times",
        type=float,
        nargs="+",
        default=list(Config.snapshot_times),
    )
    parser.add_argument(
        "--eval-unknown-times",
        type=float,
        nargs="+",
        default=list(Config.eval_unknown_times),
    )
    parser.add_argument("--num-samples", type=int, default=Config.num_samples)
    parser.add_argument("--eval-samples", type=int, default=Config.eval_samples)
    parser.add_argument("--sde-dt", type=float, default=Config.sde_dt)
    parser.add_argument("--sample-clip", type=float, default=Config.sample_clip)
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--density-checkpoint-path", default=None)
    parser.add_argument("--layers", type=int, default=Config.layers)
    parser.add_argument("--hidden", type=int, default=Config.hidden)
    parser.add_argument("--scale-clip", type=float, default=Config.scale_clip)
    parser.add_argument(
        "--time-fourier-modes",
        type=int,
        default=Config.time_fourier_modes,
    )
    parser.add_argument("--pretrain-epochs", type=int, default=Config.pretrain_epochs)
    parser.add_argument("--joint-epochs", type=int, default=Config.joint_epochs)
    parser.add_argument("--lr-pretrain", type=float, default=Config.lr_pretrain)
    parser.add_argument("--lr-joint-flow", type=float, default=Config.lr_joint_flow)
    parser.add_argument(
        "--lr-kappa-coupling",
        type=float,
        default=Config.lr_kappa_coupling,
    )
    parser.add_argument("--lr-sigma", type=float, default=Config.lr_sigma)
    parser.add_argument("--lr-alpha", type=float, default=Config.lr_alpha)
    parser.add_argument("--batch-data", type=int, default=Config.batch_data)
    parser.add_argument("--batch-phys", type=int, default=Config.batch_phys)
    parser.add_argument("--batch-ic", type=int, default=Config.batch_ic)
    parser.add_argument("--w-nll-joint", type=float, default=Config.w_nll_joint)
    parser.add_argument("--w-pde", type=float, default=Config.w_pde)
    parser.add_argument(
        "--max-validation-nll-increase",
        type=float,
        default=Config.max_validation_nll_increase,
    )
    parser.add_argument(
        "--train-data-radius",
        type=float,
        default=Config.train_data_radius,
        help=(
            "Radius cutoff for nonzero snapshot particles used in NLL and "
            "data-supported PDE collocation. This suppresses rare Levy-tail "
            "outliers from dominating the high-dimensional inverse fit."
        ),
    )
    parser.add_argument("--mc-samples", type=int, default=Config.mc_samples)
    parser.add_argument("--r0", type=float, default=Config.r0)
    parser.add_argument("--r-eps", type=float, default=Config.r_eps)
    parser.add_argument(
        "--phys-data-frac",
        type=float,
        default=Config.phys_data_frac,
        help="Fraction of PDE collocation points sampled from observed snapshots.",
    )
    parser.add_argument(
        "--phys-jitter-std",
        type=float,
        default=Config.phys_jitter_std,
        help="Gaussian jitter added to data-supported PDE collocation points.",
    )
    linear_group = parser.add_mutually_exclusive_group()
    linear_group.add_argument(
        "--linear-initialization",
        dest="use_linear_initialization",
        action="store_true",
        default=Config.use_linear_initialization,
        help="Enable density-based least-squares initialization for kappa/coupling.",
    )
    linear_group.add_argument(
        "--no-linear-initialization",
        dest="use_linear_initialization",
        action="store_false",
        help="Disable density-based least-squares initialization.",
    )
    parser.add_argument(
        "--linear-init-batches",
        type=int,
        default=Config.linear_init_batches,
    )
    parser.add_argument(
        "--linear-init-mc-samples",
        type=int,
        default=Config.linear_init_mc_samples,
    )
    parser.add_argument(
        "--spectral-inverse-epochs",
        type=int,
        default=Config.spectral_inverse_epochs,
    )
    parser.add_argument("--spectral-batch", type=int, default=Config.spectral_batch)
    parser.add_argument(
        "--spectral-num-frequencies",
        type=int,
        default=Config.spectral_num_frequencies,
    )
    parser.add_argument(
        "--spectral-frequency-min",
        type=float,
        default=Config.spectral_frequency_min,
    )
    parser.add_argument(
        "--spectral-frequency-max",
        type=float,
        default=Config.spectral_frequency_max,
    )
    parser.add_argument(
        "--spectral-max-interval",
        type=float,
        default=Config.spectral_max_interval,
    )
    parser.add_argument(
        "--spectral-lr-kappa-coupling",
        type=float,
        default=Config.spectral_lr_kappa_coupling,
    )
    parser.add_argument(
        "--spectral-lr-sigma",
        type=float,
        default=Config.spectral_lr_sigma,
    )
    parser.add_argument(
        "--spectral-lr-alpha",
        type=float,
        default=Config.spectral_lr_alpha,
    )
    parser.add_argument("--plot-dim-x", type=int, default=Config.plot_dim_x)
    parser.add_argument("--plot-dim-y", type=int, default=Config.plot_dim_y)
    parser.add_argument("--marginal-domain", type=float, default=Config.marginal_domain)
    parser.add_argument("--marginal-bins", type=int, default=Config.marginal_bins)
    parser.add_argument("--section-domain", type=float, default=Config.section_domain)
    parser.add_argument("--section-bins", type=int, default=Config.section_bins)
    parser.add_argument(
        "--section-neighbors",
        type=int,
        default=Config.section_neighbors,
        help=(
            "Number of nearest particles in the other coordinates used for "
            "the x1-x2 conditional-section KDE."
        ),
    )
    parser.add_argument("--kde-sigma-bins", type=float, default=Config.kde_sigma_bins)
    parser.add_argument("--sw-projections", type=int, default=Config.sw_projections)
    parser.add_argument("--sw-samples", type=int, default=Config.sw_samples)
    parser.add_argument("--print-every", type=int, default=Config.print_every)
    parser.add_argument("--checkpoint-every", type=int, default=Config.checkpoint_every)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    values = vars(parser.parse_args())
    values["snapshot_times"] = tuple(values["snapshot_times"])
    values["eval_unknown_times"] = tuple(values["eval_unknown_times"])
    cfg = Config(**values)
    if cfg.dim < 3:
        raise ValueError("dim should be at least 3 for a periodic chain")
    if not (0.0 < cfg.true_alpha < 2.0):
        raise ValueError("true_alpha must lie in (0,2)")
    if not (0.0 < cfg.alpha_min < cfg.init_alpha < cfg.alpha_max < 2.0):
        raise ValueError("init_alpha must lie inside alpha bounds within (0,2)")
    if min(cfg.true_kappa, cfg.true_sigma, cfg.levy_scale, cfg.init_std) <= 0:
        raise ValueError("positive physical scales are required")
    if cfg.true_coupling < 0:
        raise ValueError("true_coupling must be nonnegative")
    if not cfg.kappa_min < cfg.init_kappa < cfg.kappa_max:
        raise ValueError("init_kappa must lie inside bounds")
    if not cfg.coupling_min <= cfg.init_coupling < cfg.coupling_max:
        raise ValueError("init_coupling must lie inside bounds")
    if not cfg.sigma_min < cfg.init_sigma < cfg.sigma_max:
        raise ValueError("init_sigma must lie inside bounds")
    if cfg.snapshot_times[0] != 0.0:
        raise ValueError("snapshot_times must start at t=0")
    if tuple(sorted(cfg.snapshot_times)) != cfg.snapshot_times:
        raise ValueError("snapshot_times must be increasing")
    if tuple(sorted(cfg.eval_unknown_times)) != cfg.eval_unknown_times:
        raise ValueError("eval_unknown_times must be increasing")
    if min(cfg.num_samples, cfg.eval_samples) <= 0:
        raise ValueError("sample counts must be positive")
    if min(cfg.batch_data, cfg.batch_phys, cfg.batch_ic, cfg.mc_samples) <= 0:
        raise ValueError("batch and MC sizes must be positive")
    if min(
        cfg.spectral_batch,
        cfg.spectral_num_frequencies,
        cfg.spectral_inverse_epochs if cfg.spectral_inverse_epochs > 0 else 1,
    ) <= 0:
        raise ValueError("spectral inverse sizes must be positive")
    if not (0.0 < cfg.spectral_frequency_min < cfg.spectral_frequency_max):
        raise ValueError("spectral frequency range must be positive and increasing")
    if cfg.spectral_max_interval <= 0:
        raise ValueError("spectral_max_interval must be positive")
    if cfg.train_data_radius < 0:
        raise ValueError("train_data_radius must be nonnegative")
    if not (0.0 <= cfg.phys_data_frac <= 1.0):
        raise ValueError("phys_data_frac must lie in [0,1]")
    if cfg.phys_jitter_std < 0:
        raise ValueError("phys_jitter_std must be nonnegative")
    if min(cfg.section_domain, cfg.marginal_domain) <= 0:
        raise ValueError("plot domains must be positive")
    if min(cfg.section_bins, cfg.marginal_bins, cfg.section_neighbors) <= 0:
        raise ValueError("plot bins and section_neighbors must be positive")
    if cfg.plot_dim_x == cfg.plot_dim_y:
        raise ValueError("plot_dim_x and plot_dim_y must be different")
    if not (0 <= cfg.plot_dim_x < cfg.dim and 0 <= cfg.plot_dim_y < cfg.dim):
        raise ValueError("plot dimensions must be valid coordinate indices")
    if cfg.skip_train and not cfg.checkpoint_path:
        raise ValueError("--skip-train requires --checkpoint-path")
    if cfg.checkpoint_path and cfg.density_checkpoint_path:
        raise ValueError("use either checkpoint_path or density_checkpoint_path")
    return cfg


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.output_dir) / f"mctnf_highdim_chain_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.json").open("w") as file:
        json.dump(asdict(cfg), file, indent=2)

    print(f"device: {device}")
    print(f"code version: {CODE_VERSION}")
    print(f"run directory: {run_dir}")
    print(f"dimension: {cfg.dim}")
    print(f"snapshot times: {cfg.snapshot_times}")
    print(f"held-out evaluation times: {cfg.eval_unknown_times}")
    print(
        "true inverse parameters: "
        f"kappa={cfg.true_kappa}, coupling={cfg.true_coupling}, "
        f"sigma={cfg.true_sigma}, alpha={cfg.true_alpha}"
    )
    print(
        "initial inverse parameters: "
        f"kappa={cfg.init_kappa}, coupling={cfg.init_coupling}, "
        f"sigma={cfg.init_sigma}, alpha={cfg.init_alpha}"
    )
    print(
        "known geometry/noise scale: "
        f"periodic harmonic chain, levy_scale={cfg.levy_scale}"
    )
    print(
        "high-dimensional fitting controls: "
        f"train_data_radius={cfg.train_data_radius}, "
        f"phys_data_frac={cfg.phys_data_frac}, "
        f"section=({cfg.plot_dim_x + 1},{cfg.plot_dim_y + 1}) "
        f"domain=[-{cfg.section_domain},{cfg.section_domain}], "
        f"section_neighbors={cfg.section_neighbors}"
    )

    if cfg.data_only:
        times, samples = load_or_generate_data(cfg, run_dir, device)
        save_sde_diagnostics(times, samples, cfg, run_dir)
        return
    if cfg.skip_train:
        times, samples = load_or_generate_data(cfg, run_dir, device)
        model = build_model(cfg, device)
        params = InverseChainParameters(cfg).to(device)
        load_checkpoint(cfg.checkpoint_path or "", model, params, device)
    else:
        model, params, times, samples = train(cfg, run_dir, device)
    evaluate(model, params, times, samples, cfg, run_dir, device)


if __name__ == "__main__":
    main()
