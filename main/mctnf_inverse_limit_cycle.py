#!/usr/bin/env python
"""Inverse Levy-driven stochastic limit cycle with MCTNF + MC-fPINN.

The two-dimensional SDE is

    dX = [kappa (R^2 - |X|^2) X + omega J X] dt
         + sigma dW + eta dL_alpha,

where J(x1,x2)=(-x2,x1). Brownian and alpha-stable Levy noises are both
isotropic. The MCTNF learns p(x,t) from unpaired density snapshots, while
kappa, omega and alpha are inferred from the fractional Fokker-Planck residual.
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

from mctnf_limit_cycle_utils import (
    SnapshotSampler,
    fractional_laplacian_mc,
    isotropic_alpha_stable_increment,
    make_density_frame,
    make_fractional_random,
    plot_density_overview,
    plot_density_triplet,
    report_snapshot_stats,
    sanitize_samples_array,
    save_sde_diagnostics,
)
from model_mctnf_limit_cycle import InverseKappaOmega, MCTNF


Tensor = torch.Tensor
CODE_VERSION = "2026-06-26-limit-cycle-kappa-omega-alpha-v4"


@dataclass
class Config:
    output_dir: str = "outputs"
    seed: int = 1234
    device: str = "auto"

    # Physical system and isotropic noises.
    true_kappa: float = 1.2
    true_omega: float = 2.0
    radius: float = 1.5
    alpha: float = 1.5
    sigma: float = 0.30
    levy_scale: float = 0.35

    # Unknown parameter initialization and projection bounds.
    init_kappa: float = 0.55
    init_omega: float = 1.0
    init_alpha: float = 1.2
    kappa_min: float = 0.05
    kappa_max: float = 3.0
    omega_min: float = 0.05
    omega_max: float = 4.0
    alpha_min: float = 0.5
    alpha_max: float = 1.9

    # Isotropic covariance with an off-center mean preserves omega identifiability.
    init_mean_x: float = 0.70
    init_mean_y: float = 0.0
    init_std_x: float = 0.20
    init_std_y: float = 0.20

    snapshot_times: Tuple[float, ...] = (
        0.0,
        0.02,
        0.05,
        0.10,
        0.20,
        0.40,
        0.70,
        1.0,
    )
    num_samples: int = 50_000
    sde_dt: float = 1.0e-3
    sample_clip: float = 1.0e6
    validate_sde_noise: bool = True
    sde_validation_samples: int = 200_000
    data_path: Optional[str] = None
    checkpoint_path: Optional[str] = None
    density_checkpoint_path: Optional[str] = None

    # MCTNF.
    layers: int = 12
    hidden: int = 128
    scale_clip: float = 1.5
    time_fourier_modes: int = 0

    # Three-stage optimization.
    pretrain_epochs: int = 20_000
    joint_epochs: int = 5_000
    refine_epochs: int = 0
    lr_pretrain: float = 1.0e-3
    lr_joint_flow: float = 1.0e-5
    lr_joint_parameters: float = 5.0e-4
    lr_refine_parameters: float = 5.0e-5
    lr_step: int = 5_000
    lr_gamma: float = 0.5
    batch_data: int = 4096
    batch_phys: int = 256
    batch_ic: int = 2048
    w_nll: float = 1.0
    w_nll_joint: float = 10.0
    w_pde: float = 1.0
    w_ic: float = 10.0
    grad_clip: float = 10.0
    train_data_radius: float = 12.0
    validation_fraction: float = 0.10
    emphasized_snapshot_time: float = 0.02
    emphasized_snapshot_weight: float = 5.0
    max_validation_nll_increase: float = 0.02

    # MC-fPINN.
    mc_samples: int = 96
    mc_samples_refine: int = 160
    r0: float = 1.0
    r_eps: float = 1.0e-2
    phys_uniform_frac: float = 0.25
    phys_early_time_frac: float = 0.50
    fixed_validation_sets: int = 3
    validation_batch: int = 512
    validation_mc_samples: int = 192
    validation_std_multiplier: float = 0.5

    # PDE-based linear initialization after density pretraining.
    use_linear_initialization: bool = True
    linear_init_batches: int = 20
    linear_init_batch: int = 384
    linear_init_mc_samples: int = 128
    linear_init_ridge: float = 1.0e-6

    # Evaluation.
    domain_min: float = -4.0
    domain_max: float = 4.0
    plot_grid: int = 150
    kde_sigma_bins: float = 2.5
    drift_grid: int = 27
    eval_unknown_times: Tuple[float, ...] = (0.15, 0.30, 0.55, 0.85)
    eval_unknown_time: Optional[float] = None
    eval_samples: int = 50_000
    sw_projections: int = 64
    sw_samples: int = 12_000
    sw_seed: int = 12345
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


def true_drift(
    x: Tensor,
    kappa: float | Tensor,
    omega: float | Tensor,
    radius: float,
) -> Tensor:
    radius_sq = x.square().sum(dim=-1, keepdim=True)
    radial = (radius * radius - radius_sq) * x
    rotational = torch.stack((-x[:, 1], x[:, 0]), dim=-1)
    return kappa * radial + omega * rotational


def deterministic_limit_cycle_flow(
    x: Tensor,
    h: float,
    kappa: float,
    omega: float,
    radius: float,
) -> Tensor:
    """Exact deterministic flow of the Hopf normal form over time h."""
    if h <= 0:
        return x
    radius_sq = x.square().sum(dim=-1, keepdim=True)
    growth = math.exp(kappa * radius * radius * h)
    denominator = torch.sqrt(
        1.0
        + math.expm1(2.0 * kappa * radius * radius * h)
        * radius_sq
        / (radius * radius)
    ).clamp_min(1.0e-12)
    radial_flow = growth * x / denominator
    angle = omega * h
    cosine, sine = math.cos(angle), math.sin(angle)
    x1, x2 = radial_flow[:, :1], radial_flow[:, 1:]
    return torch.cat(
        [cosine * x1 - sine * x2, sine * x1 + cosine * x2],
        dim=-1,
    )


def stabilize_state(x: Tensor, clip_value: float) -> Tensor:
    if clip_value <= 0:
        return x
    return torch.nan_to_num(
        x,
        nan=0.0,
        posinf=clip_value,
        neginf=-clip_value,
    ).clamp(-clip_value, clip_value)


@torch.no_grad()
def validate_isotropic_noises(
    cfg: Config,
    device: torch.device,
) -> Dict[str, object]:
    base_increment = isotropic_alpha_stable_increment(
        cfg.sde_validation_samples,
        2,
        cfg.sde_dt,
        cfg.alpha,
        device,
    )
    levy_increment = cfg.levy_scale * base_increment
    checks = []
    for name, xi in (
        ("axis", torch.tensor([1.0, 0.0], device=device)),
        ("diagonal", torch.tensor([1.0, 1.0], device=device)),
    ):
        empirical = float(torch.cos(levy_increment @ xi).mean().cpu())
        norm = float(torch.linalg.vector_norm(xi).cpu())
        target = math.exp(
            -cfg.sde_dt * cfg.levy_scale**cfg.alpha * norm**cfg.alpha
        )
        checks.append(
            {
                "direction": name,
                "empirical_characteristic_real": empirical,
                "target_characteristic_real": target,
                "absolute_error": abs(empirical - target),
            }
        )
    max_error = max(item["absolute_error"] for item in checks)
    print(
        "isotropic Levy validation | "
        + " | ".join(
            f"{item['direction']} empirical="
            f"{item['empirical_characteristic_real']:.8f}, "
            f"target={item['target_characteristic_real']:.8f}"
            for item in checks
        )
    )
    if max_error > 2.0e-3:
        raise RuntimeError(
            "isotropic Levy increment validation failed: "
            f"max characteristic-function error={max_error:.3e}"
        )
    return {
        "definition": (
            "E[exp(i xi dot eta*dL)] = "
            "exp(-dt * eta^alpha * |xi|^alpha)"
        ),
        "alpha": cfg.alpha,
        "levy_scale": cfg.levy_scale,
        "sigma_brownian_x": cfg.sigma,
        "sigma_brownian_y": cfg.sigma,
        "dt": cfg.sde_dt,
        "samples": cfg.sde_validation_samples,
        "checks": checks,
        "passed": True,
    }


@torch.no_grad()
def simulate_sde_snapshots(
    cfg: Config,
    device: torch.device,
    times: Sequence[float],
    num_samples: int,
    show_progress: bool = True,
) -> Dict[float, np.ndarray]:
    sorted_times = sorted(float(value) for value in times)
    mean = torch.tensor(
        [cfg.init_mean_x, cfg.init_mean_y],
        device=device,
    )
    std = torch.tensor(
        [cfg.init_std_x, cfg.init_std_y],
        device=device,
    )
    x = mean + std * torch.randn(num_samples, 2, device=device)
    snapshots: Dict[float, np.ndarray] = {}
    current_time = 0.0
    for target_time in sorted_times:
        while current_time + 1.0e-12 < target_time:
            h = min(cfg.sde_dt, target_time - current_time)
            x = deterministic_limit_cycle_flow(
                x,
                0.5 * h,
                cfg.true_kappa,
                cfg.true_omega,
                cfg.radius,
            )
            brownian = (
                cfg.sigma * math.sqrt(h) * torch.randn_like(x)
            )
            levy = cfg.levy_scale * isotropic_alpha_stable_increment(
                num_samples,
                2,
                h,
                cfg.alpha,
                device,
            )
            x = stabilize_state(x + brownian + levy, cfg.sample_clip)
            x = deterministic_limit_cycle_flow(
                x,
                0.5 * h,
                cfg.true_kappa,
                cfg.true_omega,
                cfg.radius,
            )
            x = stabilize_state(x, cfg.sample_clip)
            current_time += h
        snapshots[target_time] = (
            x.detach().cpu().numpy().astype(np.float32)
        )
        if show_progress:
            report_snapshot_stats(target_time, snapshots[target_time])
    return snapshots


def load_or_generate_data(
    cfg: Config,
    run_dir: Path,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    expected = {
        "model": "isotropic_levy_limit_cycle",
        "true_kappa": cfg.true_kappa,
        "true_omega": cfg.true_omega,
        "radius": cfg.radius,
        "alpha": cfg.alpha,
        "sigma": cfg.sigma,
        "levy_scale": cfg.levy_scale,
        "dt": cfg.sde_dt,
        "initial_mean": [cfg.init_mean_x, cfg.init_mean_y],
        "initial_std": [cfg.init_std_x, cfg.init_std_y],
    }
    if cfg.data_path:
        data = np.load(cfg.data_path)
        times = np.asarray(data["times"], dtype=np.float32)
        samples = np.asarray(data["samples"], dtype=np.float32)
        if samples.ndim != 3 or samples.shape[-1] != 2:
            raise ValueError("samples must have shape [n_times,n_samples,2]")
        if "metadata_json" not in data:
            raise ValueError(
                "the limit-cycle dataset must contain metadata_json"
            )
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
        print(f"loaded SDE dataset metadata: {metadata}")
        for key, value in expected.items():
            if key not in metadata:
                raise ValueError(f"dataset metadata is missing {key}")
            if isinstance(value, list):
                if not np.allclose(metadata[key], value, rtol=1e-6, atol=1e-8):
                    raise ValueError(f"dataset metadata mismatch for {key}")
            elif isinstance(value, str):
                if metadata[key] != value:
                    raise ValueError(f"dataset metadata mismatch for {key}")
            elif not math.isclose(
                float(metadata[key]),
                float(value),
                rel_tol=1e-6,
                abs_tol=1e-8,
            ):
                raise ValueError(
                    f"dataset metadata mismatch for {key}: "
                    f"file={metadata[key]}, config={value}"
                )
        return times, sanitize_samples_array(samples, cfg, "loaded samples")

    if cfg.validate_sde_noise:
        cpu_state = torch.random.get_rng_state()
        cuda_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        validation = validate_isotropic_noises(cfg, device)
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        with (run_dir / "sde_noise_validation.json").open("w") as file:
            json.dump(validation, file, indent=2)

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
        "sde_scheme": "exact_deterministic_strang_noise",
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


def build_model(cfg: Config, device: torch.device) -> MCTNF:
    return MCTNF(
        base_mean=[cfg.init_mean_x, cfg.init_mean_y],
        base_std=[cfg.init_std_x, cfg.init_std_y],
        t_max=max(cfg.snapshot_times),
        layers=cfg.layers,
        hidden=cfg.hidden,
        scale_clip=cfg.scale_clip,
        time_fourier_modes=cfg.time_fourier_modes,
    ).to(device)


def build_equation(cfg: Config, device: torch.device) -> InverseKappaOmega:
    return InverseKappaOmega(
        cfg.init_kappa,
        cfg.init_omega,
        cfg.init_alpha,
        (cfg.kappa_min, cfg.kappa_max),
        (cfg.omega_min, cfg.omega_max),
        (cfg.alpha_min, cfg.alpha_max),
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
    model: MCTNF,
    x: Tensor,
    t: Tensor,
    radius: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return p, p_t, kappa basis, omega basis, and Delta p."""
    p = torch.exp(model.log_prob(x, t))
    dpdx = grad(p, x)
    dpdt = grad(p, t)
    radius_sq = x.square().sum(dim=-1, keepdim=True)
    radial = (radius * radius - radius_sq) * x
    div_radial = 2.0 * radius * radius - 4.0 * radius_sq
    basis_kappa = (radial * dpdx).sum(dim=-1, keepdim=True) + div_radial * p
    rotational = torch.stack((-x[:, 1], x[:, 0]), dim=-1)
    basis_omega = (rotational * dpdx).sum(dim=-1, keepdim=True)
    d2p_dx1 = grad(dpdx[:, :1], x)[:, :1]
    d2p_dx2 = grad(dpdx[:, 1:], x)[:, 1:]
    return p, dpdt, basis_kappa, basis_omega, d2p_dx1 + d2p_dx2


def sample_physics_points(
    model: MCTNF,
    cfg: Config,
    batch: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor]:
    t_max = max(cfg.snapshot_times)
    early_count = int(round(batch * cfg.phys_early_time_frac))
    regular_count = batch - early_count
    times = []
    if early_count:
        times.append(t_max * torch.rand(early_count, 1, device=device).square())
    if regular_count:
        times.append(t_max * torch.rand(regular_count, 1, device=device))
    t = torch.cat(times, dim=0)
    permutation = torch.randperm(batch, device=device)
    t = t[permutation]

    uniform_count = int(round(batch * cfg.phys_uniform_frac))
    model_count = batch - uniform_count
    x_pieces, t_pieces = [], []
    if model_count:
        t_model = t[:model_count]
        x_pieces.append(
            model.sample(model_count, t_model, device=device).detach()
        )
        t_pieces.append(t_model)
    if uniform_count:
        t_uniform = t[model_count:]
        x_pieces.append(
            torch.empty(uniform_count, 2, device=device).uniform_(
                cfg.domain_min,
                cfg.domain_max,
            )
        )
        t_pieces.append(t_uniform)
    return (
        torch.cat(x_pieces).requires_grad_(True),
        torch.cat(t_pieces).requires_grad_(True),
    )


def fpe_residual_loss(
    model: MCTNF,
    equation: InverseKappaOmega,
    x: Tensor,
    t: Tensor,
    cfg: Config,
    mc_samples: int,
    random_1: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
    random_2: Optional[Tuple[Tensor, Tensor, Tensor]] = None,
) -> Tensor:
    _, dpdt, basis_kappa, basis_omega, laplacian = (
        density_differential_components(model, x, t, cfg.radius)
    )
    kappa, omega, alpha_hat = equation.values()
    coefficient = cfg.levy_scale**alpha_hat
    frac_1 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha_hat,
        mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=random_1,
    )
    frac_2 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha_hat,
        mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=random_2,
    )
    deterministic = (
        dpdt
        + kappa * basis_kappa
        + omega * basis_omega
        - 0.5 * cfg.sigma**2 * laplacian
    )
    return torch.mean((deterministic + frac_1) * (deterministic + frac_2))


def initial_condition_loss(model: MCTNF, x: Tensor) -> Tensor:
    t0 = torch.zeros(x.shape[0], 1, device=x.device)
    model_density = torch.exp(model.log_prob(x, t0))
    initial_density = torch.exp(model.base_log_prob(x))
    return torch.mean((model_density - initial_density).square())


def make_fixed_validation(
    model: MCTNF,
    cfg: Config,
    device: torch.device,
) -> Dict[str, object]:
    x, t = sample_physics_points(model, cfg, cfg.validation_batch, device)
    return {
        "x": x.detach(),
        "t": t.detach(),
        "random_1": make_fractional_random(
            cfg.validation_batch,
            cfg.validation_mc_samples,
            2,
            device,
            x.dtype,
        ),
        "random_2": make_fractional_random(
            cfg.validation_batch,
            cfg.validation_mc_samples,
            2,
            device,
            x.dtype,
        ),
    }


def fixed_validation_loss(
    model: MCTNF,
    equation: InverseKappaOmega,
    fixed: Dict[str, object],
    cfg: Config,
) -> float:
    x = fixed["x"]
    t = fixed["t"]
    assert isinstance(x, Tensor) and isinstance(t, Tensor)
    x = x.detach().clone().requires_grad_(True)
    t = t.detach().clone().requires_grad_(True)
    _, dpdt, basis_kappa, basis_omega, laplacian = (
        density_differential_components(model, x, t, cfg.radius)
    )
    kappa, omega, alpha_hat = equation.values()
    coefficient = cfg.levy_scale**alpha_hat
    frac_1 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha_hat,
        cfg.validation_mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=fixed["random_1"],  # type: ignore[arg-type]
    )
    frac_2 = coefficient * fractional_laplacian_mc(
        model,
        x,
        t,
        alpha_hat,
        cfg.validation_mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=fixed["random_2"],  # type: ignore[arg-type]
    )
    residual = (
        dpdt
        + kappa * basis_kappa
        + omega * basis_omega
        - 0.5 * cfg.sigma**2 * laplacian
        + 0.5 * (frac_1 + frac_2)
    )
    return float(residual.square().mean().detach().cpu())


def physical_validation(
    model: MCTNF,
    equation: InverseKappaOmega,
    fixed_sets: Sequence[Dict[str, object]],
    cfg: Config,
) -> Tuple[float, float, float]:
    values = [
        fixed_validation_loss(model, equation, fixed, cfg)
        for fixed in fixed_sets
    ]
    mean, std = float(np.mean(values)), float(np.std(values))
    return mean + cfg.validation_std_multiplier * std, mean, std


def estimate_linear_parameters(
    model: MCTNF,
    equation: InverseKappaOmega,
    cfg: Config,
    device: torch.device,
) -> Tuple[float, float]:
    """PDE least-squares initialization; no true parameter is used."""
    matrices, targets = [], []
    model.eval()
    alpha_hat = equation.values()[2].detach()
    levy_coefficient = cfg.levy_scale**alpha_hat
    for _ in range(cfg.linear_init_batches):
        x, t = sample_physics_points(
            model,
            cfg,
            cfg.linear_init_batch,
            device,
        )
        _, dpdt, basis_kappa, basis_omega, laplacian = (
            density_differential_components(model, x, t, cfg.radius)
        )
        frac_1 = fractional_laplacian_mc(
            model,
            x,
            t,
            alpha_hat,
            cfg.linear_init_mc_samples,
            cfg.r0,
            cfg.r_eps,
        )
        frac_2 = fractional_laplacian_mc(
            model,
            x,
            t,
            alpha_hat,
            cfg.linear_init_mc_samples,
            cfg.r0,
            cfg.r_eps,
        )
        known = (
            dpdt
            - 0.5 * cfg.sigma**2 * laplacian
            + levy_coefficient * 0.5 * (frac_1 + frac_2)
        )
        matrices.append(torch.cat([basis_kappa, basis_omega], dim=1).detach())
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
    kappa = float(
        solution[0].clamp(cfg.kappa_min, cfg.kappa_max).cpu()
    )
    omega = float(
        solution[1].clamp(cfg.omega_min, cfg.omega_max).cpu()
    )
    print(
        "PDE linear initialization (uses density and equation only): "
        f"kappa={kappa:.8f}, omega={omega:.8f}, "
        f"alpha_used={float(alpha_hat.detach().cpu()):.8f}"
    )
    return kappa, omega


def clone_state(module: nn.Module) -> Dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def save_checkpoint(
    path: Path,
    model: MCTNF,
    equation: InverseKappaOmega,
    cfg: Config,
    epoch: int,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    kappa, omega, alpha_hat = equation.values()
    torch.save(
        {
            "version": CODE_VERSION,
            "epoch": epoch,
            "model_state": clone_state(model),
            "equation_state": clone_state(equation),
            "kappa": float(kappa.detach().cpu()),
            "omega": float(omega.detach().cpu()),
            "alpha": float(alpha_hat.detach().cpu()),
            "config": asdict(cfg),
            **(extra or {}),
        },
        path,
    )


def load_checkpoint(
    path: str,
    model: MCTNF,
    equation: InverseKappaOmega,
    device: torch.device,
    density_only: bool = False,
) -> int:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    if not density_only:
        missing, unexpected = equation.load_state_dict(
            checkpoint["equation_state"],
            strict=False,
        )
        if missing or unexpected:
            print(
                "checkpoint equation-state compatibility note: "
                f"missing={missing}, unexpected={unexpected}"
            )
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
                "omega",
                "alpha",
                "grad_kappa",
                "grad_omega",
                "grad_alpha",
                "lr_flow",
                "lr_parameters",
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
) -> Tuple[MCTNF, InverseKappaOmega, np.ndarray, np.ndarray]:
    times, samples = load_or_generate_data(cfg, run_dir, device)
    save_sde_diagnostics(times, samples, cfg, run_dir)
    sampler = SnapshotSampler(
        times,
        samples,
        device,
        data_radius=cfg.train_data_radius,
        exclude_initial_from_nll=True,
        validation_fraction=cfg.validation_fraction,
        emphasized_snapshot_time=cfg.emphasized_snapshot_time,
        emphasized_snapshot_weight=cfg.emphasized_snapshot_weight,
    )
    model = build_model(cfg, device)
    equation = build_equation(cfg, device)
    if cfg.checkpoint_path:
        load_checkpoint(cfg.checkpoint_path, model, equation, device)
    elif cfg.density_checkpoint_path:
        load_checkpoint(
            cfg.density_checkpoint_path,
            model,
            equation,
            device,
            density_only=True,
        )

    log_path = run_dir / "training_log.csv"
    write_log_header(log_path)
    start_time = time.time()
    global_epoch = 0

    if cfg.pretrain_epochs > 0 and not cfg.density_checkpoint_path:
        for parameter in equation.parameters():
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
                    equation,
                    cfg,
                    global_epoch,
                    {"validation_nll": val_nll},
                )
            kappa, omega, alpha_hat = equation.values()
            elapsed = time.time() - start_time
            print(
                f"epoch {global_epoch:6d} | density_pretrain | "
                f"PDE 0.0000e+00 | IC {float(ic.detach().cpu()):.4e} | "
                f"NLL {float(nll.detach().cpu()):.6f} | "
                f"val_NLL {val_nll:.6f} | total {float(total.detach().cpu()):.6f} | "
                f"kappa {float(kappa):.6f} | omega {float(omega):.6f} | "
                f"alpha {float(alpha_hat):.6f}"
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
                    float(omega.detach().cpu()),
                    float(alpha_hat.detach().cpu()),
                    0.0,
                    0.0,
                    0.0,
                    optimizer.param_groups[0]["lr"],
                    0.0,
                    elapsed,
                ],
            )
        best_density = run_dir / "best_density_checkpoint.pt"
        if best_density.exists():
            load_checkpoint(
                str(best_density),
                model,
                equation,
                device,
                density_only=True,
            )

    baseline_nll, _ = sampler.validation_nll(model)
    print(
        f"inverse checkpoint NLL gate: baseline={baseline_nll:.8f}, "
        f"maximum={baseline_nll + cfg.max_validation_nll_increase:.8f}"
    )
    if cfg.use_linear_initialization:
        kappa_init, omega_init = estimate_linear_parameters(
            model,
            equation,
            cfg,
            device,
        )
        equation.set_values(kappa_init, omega_init)

    fixed_sets = [
        make_fixed_validation(model, cfg, device)
        for _ in range(cfg.fixed_validation_sets)
    ]
    best_physics = math.inf
    best_model_state: Optional[Dict[str, Tensor]] = None
    best_equation_state: Optional[Dict[str, Tensor]] = None
    best_epoch = global_epoch
    best_phase = ""
    best_validation_nll = math.inf

    phases = (
        (
            "joint",
            cfg.joint_epochs,
            True,
            cfg.lr_joint_flow,
            cfg.lr_joint_parameters,
        ),
        (
            "parameter_refine",
            cfg.refine_epochs,
            False,
            0.0,
            cfg.lr_refine_parameters,
        ),
    )
    for phase, epochs, train_flow, lr_flow, lr_parameters in phases:
        for parameter in model.parameters():
            parameter.requires_grad_(train_flow)
        for parameter in equation.parameters():
            parameter.requires_grad_(True)
        groups = [{"params": equation.parameters(), "lr": lr_parameters}]
        if train_flow:
            groups.insert(0, {"params": model.parameters(), "lr": lr_flow})
        optimizer = torch.optim.Adam(groups)
        for local_epoch in range(1, epochs + 1):
            global_epoch += 1
            x_phys, t_phys = sample_physics_points(
                model,
                cfg,
                cfg.batch_phys,
                device,
            )
            samples_count = (
                cfg.mc_samples if train_flow else cfg.mc_samples_refine
            )
            pde = fpe_residual_loss(
                model,
                equation,
                x_phys,
                t_phys,
                cfg,
                samples_count,
            )
            if train_flow:
                x_data, t_data = sampler.sample_data(cfg.batch_data)
                nll = -model.log_prob(x_data, t_data).mean()
                x_ic = sampler.sample_ic(cfg.batch_ic)
                ic = initial_condition_loss(model, x_ic)
                total = (
                    cfg.w_pde * pde
                    + cfg.w_nll_joint * nll
                    + cfg.w_ic * ic
                )
            else:
                nll = torch.zeros((), device=device)
                ic = torch.zeros((), device=device)
                total = cfg.w_pde * pde
            if not torch.isfinite(total):
                raise RuntimeError(
                    f"non-finite loss in {phase} epoch {local_epoch}"
                )
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            grad_kappa = (
                0.0
                if equation.raw_kappa.grad is None
                else float(equation.raw_kappa.grad.detach().abs().cpu())
            )
            grad_omega = (
                0.0
                if equation.raw_omega.grad is None
                else float(equation.raw_omega.grad.detach().abs().cpu())
            )
            grad_alpha = (
                0.0
                if equation.raw_alpha.grad is None
                else float(equation.raw_alpha.grad.detach().abs().cpu())
            )
            trainable = [
                parameter
                for group in optimizer.param_groups
                for parameter in group["params"]
            ]
            nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
            optimizer.step()
            equation.project_()

            report = (
                local_epoch == 1
                or local_epoch == epochs
                or local_epoch % cfg.print_every == 0
            )
            if not report:
                continue
            val_nll, _ = sampler.validation_nll(model)
            physics_upper, physics_mean, physics_std = physical_validation(
                model,
                equation,
                fixed_sets,
                cfg,
            )
            feasible = val_nll <= baseline_nll + cfg.max_validation_nll_increase
            if feasible and physics_upper < best_physics:
                best_physics = physics_upper
                best_model_state = clone_state(model)
                best_equation_state = clone_state(equation)
                best_epoch = global_epoch
                best_phase = phase
                best_validation_nll = val_nll
                save_checkpoint(
                    run_dir / "best_inverse_checkpoint.pt",
                    model,
                    equation,
                    cfg,
                    global_epoch,
                    {
                        "physics_validation_upper": physics_upper,
                        "physics_validation_mean": physics_mean,
                        "physics_validation_std": physics_std,
                        "validation_nll": val_nll,
                        "selected_phase": phase,
                    },
                )
            kappa, omega, alpha_hat = equation.values()
            elapsed = time.time() - start_time
            flow_lr = lr_flow if train_flow else 0.0
            print(
                f"epoch {global_epoch:6d} | {phase} | "
                f"PDE {float(pde.detach().cpu()):.4e} | "
                f"phys {physics_mean:.4e}+/-{physics_std:.2e} | "
                f"IC {float(ic.detach().cpu()):.4e} | "
                f"NLL {float(nll.detach().cpu()):.6f} | "
                f"val_NLL {val_nll:.6f} | total {float(total.detach().cpu()):.6f} | "
                f"kappa {float(kappa):.6f} | omega {float(omega):.6f} | "
                f"alpha {float(alpha_hat):.6f} | "
                f"grads ({grad_kappa:.2e},{grad_omega:.2e},{grad_alpha:.2e})"
            )
            append_log(
                log_path,
                [
                    global_epoch,
                    phase,
                    float(pde.detach().cpu()),
                    physics_mean,
                    physics_std,
                    float(ic.detach().cpu()),
                    float(nll.detach().cpu()),
                    val_nll,
                    float(total.detach().cpu()),
                    float(kappa.detach().cpu()),
                    float(omega.detach().cpu()),
                    float(alpha_hat.detach().cpu()),
                    grad_kappa,
                    grad_omega,
                    grad_alpha,
                    flow_lr,
                    lr_parameters,
                    elapsed,
                ],
            )
            if (
                cfg.checkpoint_every > 0
                and global_epoch % cfg.checkpoint_every == 0
            ):
                save_checkpoint(
                    run_dir / f"checkpoint_epoch_{global_epoch}.pt",
                    model,
                    equation,
                    cfg,
                    global_epoch,
                )

    if best_model_state is not None and best_equation_state is not None:
        model.load_state_dict(best_model_state)
        equation.load_state_dict(best_equation_state)
        print(
            f"restored best inverse state from epoch {best_epoch} "
            f"({best_phase}), fixed physics validation={best_physics:.8e}, "
            f"validation NLL={best_validation_nll:.8f}"
        )
    else:
        print(
            "warning: no inverse checkpoint satisfied the validation NLL gate; "
            "keeping the terminal state and saving it only as final_checkpoint.pt"
        )
    save_checkpoint(
        run_dir / "final_checkpoint.pt",
        model,
        equation,
        cfg,
        global_epoch,
    )
    return model, equation, times, samples


def plot_drift_field(
    equation: InverseKappaOmega,
    cfg: Config,
    device: torch.device,
    path: Path,
) -> None:
    if plt is None:
        return
    axis = np.linspace(-2.4, 2.4, cfg.drift_grid, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis, indexing="xy")
    points = torch.as_tensor(
        np.stack([xx.ravel(), yy.ravel()], axis=-1),
        device=device,
    )
    with torch.no_grad():
        truth = true_drift(
            points,
            cfg.true_kappa,
            cfg.true_omega,
            cfg.radius,
        ).cpu().numpy()
        learned = equation.drift(points, cfg.radius).cpu().numpy()
    difference = learned - truth
    fields = [truth, learned, difference]
    titles = ["True drift", "Inverted drift", "Inverted - true"]
    vmax = max(
        float(np.linalg.norm(truth, axis=1).max()),
        float(np.linalg.norm(learned, axis=1).max()),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    for index, (axis_plot, field, title) in enumerate(
        zip(axes, fields, titles)
    ):
        u = field[:, 0].reshape(xx.shape)
        v = field[:, 1].reshape(xx.shape)
        speed = np.sqrt(u * u + v * v)
        image = axis_plot.quiver(
            xx,
            yy,
            u,
            v,
            speed,
            cmap="viridis" if index < 2 else "magma",
            angles="xy",
            scale_units="xy",
            scale=max(vmax * 5.5, 1.0e-8),
            width=0.004,
        )
        circle = plt.Circle(
            (0.0, 0.0),
            cfg.radius,
            fill=False,
            color="black",
            linestyle="--",
            linewidth=1.0,
        )
        axis_plot.add_patch(circle)
        axis_plot.set_title(title)
        axis_plot.set_xlabel("x1")
        axis_plot.set_ylabel("x2")
        axis_plot.set_aspect("equal")
        fig.colorbar(image, ax=axis_plot, shrink=0.82, label="speed")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_physical_profiles(
    equation: InverseKappaOmega,
    cfg: Config,
    path: Path,
) -> None:
    if plt is None:
        return
    kappa, omega, _ = (
        float(value.detach().cpu()) for value in equation.values()
    )
    radius = np.linspace(0.0, 2.7, 300)
    radial_true = cfg.true_kappa * (cfg.radius**2 - radius**2) * radius
    radial_learned = kappa * (cfg.radius**2 - radius**2) * radius
    tangential_true = cfg.true_omega * radius
    tangential_learned = omega * radius
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), constrained_layout=True)
    axes[0].plot(radius, radial_true, label="true", linewidth=2)
    axes[0].plot(radius, radial_learned, "--", label="inverted", linewidth=2)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].axvline(cfg.radius, color="gray", linestyle=":")
    axes[0].set_title("Radial velocity")
    axes[0].set_xlabel("radius r")
    axes[0].set_ylabel("dr/dt")
    axes[0].legend()
    axes[1].plot(radius, tangential_true, label="true", linewidth=2)
    axes[1].plot(
        radius,
        tangential_learned,
        "--",
        label="inverted",
        linewidth=2,
    )
    axes[1].set_title("Tangential speed")
    axes[1].set_xlabel("radius r")
    axes[1].set_ylabel("r dtheta/dt")
    axes[1].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_parameter_convergence(
    log_path: Path,
    cfg: Config,
    path: Path,
) -> None:
    if plt is None or not log_path.exists():
        return
    with log_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    epoch = np.asarray([float(row["epoch"]) for row in rows])
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7), constrained_layout=True)
    for axis, name, truth in (
        (axes[0], "kappa", cfg.true_kappa),
        (axes[1], "omega", cfg.true_omega),
        (axes[2], "alpha", cfg.alpha),
    ):
        axis.plot(epoch, [float(row[name]) for row in rows], linewidth=1.7)
        axis.axhline(truth, color="black", linestyle="--", label="true")
        axis.set_title(name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_parameter_comparison(
    equation: InverseKappaOmega,
    cfg: Config,
    path: Path,
) -> None:
    if plt is None:
        return
    learned = np.asarray(
        [float(value.detach().cpu()) for value in equation.values()]
    )
    truth = np.asarray([cfg.true_kappa, cfg.true_omega, cfg.alpha])
    positions = np.arange(3)
    width = 0.36
    fig, axis = plt.subplots(figsize=(7.2, 4.1), constrained_layout=True)
    axis.bar(positions - width / 2, truth, width, label="true")
    axis.bar(positions + width / 2, learned, width, label="inverted")
    axis.set_xticks(positions, ["kappa", "omega", "alpha"])
    axis.set_ylabel("parameter value")
    axis.set_title("True and inverted limit-cycle parameters")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def evaluate(
    model: MCTNF,
    equation: InverseKappaOmega,
    times: np.ndarray,
    samples: np.ndarray,
    cfg: Config,
    run_dir: Path,
    device: torch.device,
) -> None:
    model.eval()
    equation.eval()
    frames: List[Dict[str, object]] = []
    norms: List[Tuple[float, float]] = []
    metrics: List[Tuple[float, bool, float, float, float, float, float]] = []
    saved: List[Path] = []

    for index, time_value in enumerate(times):
        frame = make_density_frame(
            model,
            float(time_value),
            samples[index],
            cfg,
            device,
            analytic_initial=abs(float(time_value)) <= 1.0e-8,
        )
        frames.append(frame)
        norms.append((float(time_value), float(frame["model_integral"])))
        metrics.append(
            (
                float(time_value),
                False,
                float(frame["relative_l2"]),
                float(frame["l1_error"]),
                float(frame["max_error"]),
                float(frame["kde_split_relative_l2"]),
                float(frame["sliced_wasserstein_2"]),
            )
        )
        if not cfg.skip_plots:
            path = run_dir / f"density_compare_t_{float(time_value):.3f}.png"
            plot_density_triplet(frame, cfg, path)
            saved.append(path)

    unknown_times = [
        float(value)
        for value in sorted(set(cfg.eval_unknown_times))
        if min(times) <= float(value) <= max(times)
        and not np.any(np.isclose(times, float(value)))
    ]
    if unknown_times:
        unknown_data = simulate_sde_snapshots(
            cfg,
            device,
            [0.0, *unknown_times],
            cfg.eval_samples,
            show_progress=False,
        )
        for unknown_time in unknown_times:
            key = min(unknown_data, key=lambda value: abs(value - unknown_time))
            frame = make_density_frame(
                model,
                unknown_time,
                unknown_data[key],
                cfg,
                device,
                analytic_initial=False,
                held_out=True,
            )
            frames.append(frame)
            norms.append((unknown_time, float(frame["model_integral"])))
            metrics.append(
                (
                    unknown_time,
                    True,
                    float(frame["relative_l2"]),
                    float(frame["l1_error"]),
                    float(frame["max_error"]),
                    float(frame["kde_split_relative_l2"]),
                    float(frame["sliced_wasserstein_2"]),
                )
            )
            if not cfg.skip_plots:
                path = run_dir / f"density_compare_unknown_t_{unknown_time:.3f}.png"
                plot_density_triplet(frame, cfg, path)
                saved.append(path)

    if not cfg.skip_plots:
        overview = run_dir / "density_comparison_grid.png"
        overview_dynamic = run_dir / "density_comparison_grid_nonzero_scale.png"
        drift = run_dir / "drift_field_true_vs_inverted.png"
        profiles = run_dir / "radial_tangential_profiles.png"
        convergence = run_dir / "parameter_convergence.png"
        parameters = run_dir / "parameters_true_vs_inverted.png"
        plot_density_overview(frames, cfg, overview)
        plot_density_overview(
            frames,
            cfg,
            overview_dynamic,
            exclude_initial_from_scale=True,
        )
        plot_drift_field(equation, cfg, device, drift)
        plot_physical_profiles(equation, cfg, profiles)
        plot_parameter_comparison(equation, cfg, parameters)
        plot_parameter_convergence(
            run_dir / "training_log.csv",
            cfg,
            convergence,
        )
        saved.extend(
            [overview, overview_dynamic, drift, profiles, parameters]
        )
        if convergence.exists():
            saved.append(convergence)

    with (run_dir / "normalization.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "grid_integral"])
        writer.writerows(norms)
    with (run_dir / "density_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "time",
                "held_out",
                "relative_l2",
                "l1_error",
                "max_absolute_error",
                "kde_split_relative_l2",
                "sliced_wasserstein_2",
            ]
        )
        writer.writerows(metrics)

    kappa, omega, alpha_hat = (
        float(value.detach().cpu()) for value in equation.values()
    )
    summary = {
        "model": "isotropic_levy_limit_cycle",
        "learned_kappa": kappa,
        "learned_omega": omega,
        "learned_alpha": alpha_hat,
        "true_kappa": cfg.true_kappa,
        "true_omega": cfg.true_omega,
        "true_alpha": cfg.alpha,
        "relative_parameter_errors": {
            "kappa": abs(kappa - cfg.true_kappa) / abs(cfg.true_kappa),
            "omega": abs(omega - cfg.true_omega) / abs(cfg.true_omega),
            "alpha": abs(alpha_hat - cfg.alpha) / abs(cfg.alpha),
        },
        "fixed_physical_parameters": {
            "radius": cfg.radius,
            "sigma": cfg.sigma,
            "levy_scale": cfg.levy_scale,
            "brownian_isotropic": True,
            "levy_isotropic": True,
        },
        "normalization": [
            {"time": time_value, "grid_integral": integral}
            for time_value, integral in norms
        ],
        "density_metrics": [
            {
                "time": row[0],
                "held_out": row[1],
                "relative_l2": row[2],
                "l1_error": row[3],
                "max_absolute_error": row[4],
                "kde_split_relative_l2": row[5],
                "sliced_wasserstein_2": row[6],
            }
            for row in metrics
        ],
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

    print("normalization check on finite grid:")
    for time_value, integral in norms:
        print(f"  t={time_value:g}: integral={integral:.6f}")
    print("density error metrics:")
    for row in metrics:
        suffix = " held-out" if row[1] else ""
        print(
            f"  t={row[0]:g}{suffix}: relative_L2={row[2]:.6f}, "
            f"L1={row[3]:.6f}, max_abs={row[4]:.6f}, "
            f"KDE_split_L2={row[5]:.6f}, SW2={row[6]:.6f}"
        )
    print(
        "learned parameters: "
        f"kappa={kappa:.8f}, omega={omega:.8f}, alpha={alpha_hat:.8f}"
    )
    print(
        "relative parameter errors: "
        f"kappa={100.0 * summary['relative_parameter_errors']['kappa']:.3f}%, "
        f"omega={100.0 * summary['relative_parameter_errors']['omega']:.3f}%, "
        f"alpha={100.0 * summary['relative_parameter_errors']['alpha']:.3f}%"
    )


def parse_args() -> Config:
    parser = argparse.ArgumentParser(
        description=(
            "MCTNF + MC-fPINN inverse solver for an isotropic "
            "Levy-driven stochastic limit cycle"
        )
    )
    parser.add_argument("--output-dir", default=Config.output_dir)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--device", default=Config.device)
    parser.add_argument("--true-kappa", type=float, default=Config.true_kappa)
    parser.add_argument("--true-omega", type=float, default=Config.true_omega)
    parser.add_argument("--radius", type=float, default=Config.radius)
    parser.add_argument("--alpha", type=float, default=Config.alpha)
    parser.add_argument("--sigma", type=float, default=Config.sigma)
    parser.add_argument("--levy-scale", type=float, default=Config.levy_scale)
    parser.add_argument("--init-kappa", type=float, default=Config.init_kappa)
    parser.add_argument("--init-omega", type=float, default=Config.init_omega)
    parser.add_argument("--init-alpha", type=float, default=Config.init_alpha)
    parser.add_argument("--kappa-min", type=float, default=Config.kappa_min)
    parser.add_argument("--kappa-max", type=float, default=Config.kappa_max)
    parser.add_argument("--omega-min", type=float, default=Config.omega_min)
    parser.add_argument("--omega-max", type=float, default=Config.omega_max)
    parser.add_argument("--alpha-min", type=float, default=Config.alpha_min)
    parser.add_argument("--alpha-max", type=float, default=Config.alpha_max)
    parser.add_argument("--init-mean-x", type=float, default=Config.init_mean_x)
    parser.add_argument("--init-mean-y", type=float, default=Config.init_mean_y)
    parser.add_argument("--init-std-x", type=float, default=Config.init_std_x)
    parser.add_argument("--init-std-y", type=float, default=Config.init_std_y)
    parser.add_argument(
        "--snapshot-times",
        type=float,
        nargs="+",
        default=list(Config.snapshot_times),
    )
    parser.add_argument("--num-samples", type=int, default=Config.num_samples)
    parser.add_argument("--sde-dt", type=float, default=Config.sde_dt)
    parser.add_argument("--sample-clip", type=float, default=Config.sample_clip)
    parser.add_argument(
        "--sde-validation-samples",
        type=int,
        default=Config.sde_validation_samples,
    )
    parser.add_argument("--no-sde-noise-validation", action="store_true")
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
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=Config.pretrain_epochs,
    )
    parser.add_argument("--joint-epochs", type=int, default=Config.joint_epochs)
    parser.add_argument("--refine-epochs", type=int, default=Config.refine_epochs)
    parser.add_argument("--lr-pretrain", type=float, default=Config.lr_pretrain)
    parser.add_argument(
        "--lr-joint-flow",
        type=float,
        default=Config.lr_joint_flow,
    )
    parser.add_argument(
        "--lr-joint-parameters",
        type=float,
        default=Config.lr_joint_parameters,
    )
    parser.add_argument(
        "--lr-refine-parameters",
        type=float,
        default=Config.lr_refine_parameters,
    )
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
    parser.add_argument("--mc-samples", type=int, default=Config.mc_samples)
    parser.add_argument(
        "--mc-samples-refine",
        type=int,
        default=Config.mc_samples_refine,
    )
    parser.add_argument("--r0", type=float, default=Config.r0)
    parser.add_argument("--r-eps", type=float, default=Config.r_eps)
    parser.add_argument(
        "--no-linear-initialization",
        action="store_true",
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
    parser.add_argument("--domain-min", type=float, default=Config.domain_min)
    parser.add_argument("--domain-max", type=float, default=Config.domain_max)
    parser.add_argument("--plot-grid", type=int, default=Config.plot_grid)
    parser.add_argument(
        "--kde-sigma-bins",
        type=float,
        default=Config.kde_sigma_bins,
    )
    parser.add_argument(
        "--eval-unknown-time",
        type=float,
        default=Config.eval_unknown_time,
        help=(
            "deprecated single held-out time; if set, it overrides "
            "--eval-unknown-times"
        ),
    )
    parser.add_argument(
        "--eval-unknown-times",
        type=float,
        nargs="+",
        default=list(Config.eval_unknown_times),
    )
    parser.add_argument("--eval-samples", type=int, default=Config.eval_samples)
    parser.add_argument(
        "--sw-projections",
        type=int,
        default=Config.sw_projections,
    )
    parser.add_argument("--sw-samples", type=int, default=Config.sw_samples)
    parser.add_argument("--sw-seed", type=int, default=Config.sw_seed)
    parser.add_argument("--print-every", type=int, default=Config.print_every)
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=Config.checkpoint_every,
    )
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    values = vars(parser.parse_args())
    values["snapshot_times"] = tuple(values["snapshot_times"])
    if values["eval_unknown_time"] is not None:
        values["eval_unknown_times"] = (values["eval_unknown_time"],)
    else:
        values["eval_unknown_times"] = tuple(values["eval_unknown_times"])
    values["validate_sde_noise"] = not values.pop(
        "no_sde_noise_validation"
    )
    values["use_linear_initialization"] = not values.pop(
        "no_linear_initialization"
    )
    cfg = Config(**values)
    if cfg.checkpoint_path and cfg.density_checkpoint_path:
        raise ValueError(
            "use checkpoint_path or density_checkpoint_path, not both"
        )
    if cfg.skip_train and not cfg.checkpoint_path:
        raise ValueError("--skip-train requires --checkpoint-path")
    if not (0.0 < cfg.alpha < 2.0):
        raise ValueError("alpha must be in (0,2)")
    if min(cfg.radius, cfg.sigma, cfg.levy_scale) <= 0:
        raise ValueError("radius, sigma and levy_scale must be positive")
    if min(cfg.init_std_x, cfg.init_std_y) <= 0:
        raise ValueError("initial standard deviations must be positive")
    if not cfg.kappa_min < cfg.init_kappa < cfg.kappa_max:
        raise ValueError("init_kappa must lie inside its bounds")
    if not cfg.omega_min < cfg.init_omega < cfg.omega_max:
        raise ValueError("init_omega must lie inside its bounds")
    if not (0.0 < cfg.alpha_min < cfg.init_alpha < cfg.alpha_max < 2.0):
        raise ValueError("init_alpha must lie inside bounds within (0,2)")
    if cfg.snapshot_times[0] != 0.0:
        raise ValueError("snapshot_times must start at t=0")
    if tuple(sorted(cfg.snapshot_times)) != cfg.snapshot_times:
        raise ValueError("snapshot_times must be increasing")
    if tuple(sorted(cfg.eval_unknown_times)) != cfg.eval_unknown_times:
        raise ValueError("eval_unknown_times must be increasing")
    if any(
        value < cfg.snapshot_times[0] or value > cfg.snapshot_times[-1]
        for value in cfg.eval_unknown_times
    ):
        raise ValueError("eval_unknown_times must lie inside snapshot_times")
    if not any(
        math.isclose(
            cfg.emphasized_snapshot_time,
            value,
            rel_tol=0.0,
            abs_tol=1.0e-8,
        )
        for value in cfg.snapshot_times
    ):
        raise ValueError(
            "emphasized_snapshot_time must be in snapshot_times"
        )
    if min(
        cfg.pretrain_epochs,
        cfg.joint_epochs,
        cfg.refine_epochs,
    ) < 0:
        raise ValueError("training epoch counts must be non-negative")
    if min(
        cfg.batch_data,
        cfg.batch_phys,
        cfg.mc_samples,
        cfg.mc_samples_refine,
    ) <= 0:
        raise ValueError("batch and MC sample counts must be positive")
    if cfg.max_validation_nll_increase < 0:
        raise ValueError("max_validation_nll_increase must be non-negative")
    if cfg.sde_validation_samples <= 0:
        raise ValueError("sde_validation_samples must be positive")
    if cfg.eval_samples <= 0:
        raise ValueError("eval_samples must be positive")
    if cfg.sw_projections <= 0 or cfg.sw_samples <= 0:
        raise ValueError("SW projection/sample counts must be positive")
    if cfg.fixed_validation_sets <= 0:
        raise ValueError("fixed_validation_sets must be positive")
    if cfg.validation_batch <= 0 or cfg.validation_mc_samples <= 0:
        raise ValueError("physical validation sizes must be positive")
    if cfg.use_linear_initialization and (
        cfg.linear_init_batches <= 0
        or cfg.linear_init_batch <= 0
        or cfg.linear_init_mc_samples <= 0
    ):
        raise ValueError("linear initialization sizes must be positive")
    return cfg


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg.output_dir) / f"mctnf_limit_cycle_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.json").open("w") as file:
        json.dump(asdict(cfg), file, indent=2)

    print(f"device: {device}")
    print(f"code version: {CODE_VERSION}")
    print(f"run directory: {run_dir}")
    print(f"snapshot times: {cfg.snapshot_times}")
    print(
        "true inverse parameters: "
        f"kappa={cfg.true_kappa}, omega={cfg.true_omega}, alpha={cfg.alpha}"
    )
    print(
        "fixed physical parameters: "
        f"R={cfg.radius}, sigma={cfg.sigma}, levy_scale={cfg.levy_scale}"
    )
    print(
        "inverse initialization: "
        f"kappa={cfg.init_kappa}, omega={cfg.init_omega}, "
        f"alpha={cfg.init_alpha}"
    )
    print(
        "initial distribution: "
        f"mean=({cfg.init_mean_x}, {cfg.init_mean_y}), "
        f"std=({cfg.init_std_x}, {cfg.init_std_y})"
    )
    print(f"held-out evaluation times: {cfg.eval_unknown_times}")
    print(
        "noise geometry: isotropic Brownian covariance=sigma^2 I; "
        "isotropic Levy exponent="
        "exp(-dt*levy_scale^alpha*|xi|^alpha)"
    )

    if cfg.data_only:
        times, samples = load_or_generate_data(cfg, run_dir, device)
        save_sde_diagnostics(times, samples, cfg, run_dir)
        return

    if cfg.skip_train:
        times, samples = load_or_generate_data(cfg, run_dir, device)
        model = build_model(cfg, device)
        equation = build_equation(cfg, device)
        load_checkpoint(cfg.checkpoint_path or "", model, equation, device)
    else:
        model, equation, times, samples = train(cfg, run_dir, device)
    evaluate(model, equation, times, samples, cfg, run_dir, device)


if __name__ == "__main__":
    main()
