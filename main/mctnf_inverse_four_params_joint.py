#!/usr/bin/env python
"""True joint inversion of a, b, alpha and sigma with MCTNF + MC-fPINN.

Unlike the profile-search diagnostic, every physical parameter is a
continuously trainable tensor in every inverse phase. The default alpha and
sigma initial values deliberately avoid the synthetic truth.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None

from mctnf_inverse_four_params import (
    RunConfig,
    SnapshotSampler,
    density_differential_components,
    evaluate,
    fixed_parameter_validation_loss,
    fpe_residual_loss,
    fractional_laplacian_mc,
    load_density_checkpoint,
    load_or_generate_data,
    make_fixed_parameter_validation,
    pick_device,
    sample_physics_points,
    set_seed,
)
from model_mctnf_four_params import InverseABAlphaSigma, MCTNF


Tensor = torch.Tensor
CODE_VERSION = "2026-06-25-four-parameter-joint-v1"


@dataclass
class JointConfig:
    output_dir: str = "outputs"
    data_path: str = ""
    density_checkpoint_path: str = ""
    device: str = "auto"
    seed: int = 1234

    # None of these default alpha/sigma starts equals the synthetic truth.
    alpha_starts: Tuple[float, ...] = (1.0, 1.35, 1.75)
    sigma_starts: Tuple[float, ...] = (0.25, 0.70)
    init_a: float = 0.65
    init_b: float = 0.75
    a_min: float = 0.05
    a_max: float = 2.0
    b_min: float = 0.05
    b_max: float = 2.0
    alpha_min: float = 0.7
    alpha_max: float = 1.9
    sigma_min: float = 0.05
    sigma_max: float = 1.0

    parameter_epochs: int = 1_500
    joint_epochs: int = 2_500
    refine_epochs: int = 1_500
    print_every: int = 250

    lr_flow: float = 5.0e-6
    lr_ab: float = 2.0e-4
    lr_alpha: float = 5.0e-5
    lr_sigma: float = 5.0e-5
    lr_ab_refine: float = 7.5e-5
    lr_alpha_refine: float = 2.0e-5
    lr_sigma_refine: float = 2.0e-5

    batch_data: int = 4096
    batch_phys: int = 256
    mc_samples: int = 128
    fixed_train_sets: int = 2
    fixed_train_batch: int = 384
    fixed_train_mc_samples: int = 192
    w_nll: float = 10.0
    w_pde: float = 1.0
    early_snapshot_weight: float = 6.0
    grad_clip: float = 10.0

    validation_replicates: int = 3
    parameter_val_batch: int = 512
    parameter_val_mc_samples: int = 256
    physics_std_multiplier: float = 0.5
    max_validation_nll_increase: float = 0.01
    max_validation_physics: float = 0.03

    layers: int = 12
    hidden: int = 128
    scale_clip: float = 1.5
    time_fourier_modes: int = 0
    skip_plots: bool = False


def make_run_config(config: JointConfig) -> RunConfig:
    cfg = RunConfig()
    cfg.output_dir = config.output_dir
    cfg.data_path = config.data_path
    cfg.device = config.device
    cfg.seed = config.seed
    cfg.layers = config.layers
    cfg.hidden = config.hidden
    cfg.scale_clip = config.scale_clip
    cfg.time_fourier_modes = config.time_fourier_modes
    cfg.batch_data = config.batch_data
    cfg.batch_phys = config.batch_phys
    cfg.mc_samples = config.mc_samples
    cfg.mc_samples_refine = config.mc_samples
    cfg.parameter_val_batch = config.parameter_val_batch
    cfg.parameter_val_mc_samples = config.parameter_val_mc_samples
    cfg.emphasized_snapshot_weight = config.early_snapshot_weight
    cfg.pde_relative_floor_ratio = 0.0
    cfg.phys_uniform_frac = 0.25
    cfg.a_min = config.a_min
    cfg.a_max = config.a_max
    cfg.b_min = config.b_min
    cfg.b_max = config.b_max
    cfg.alpha_min = config.alpha_min
    cfg.alpha_max = config.alpha_max
    cfg.sigma_min = config.sigma_min
    cfg.sigma_max = config.sigma_max
    cfg.skip_plots = config.skip_plots
    return cfg


def build_model(cfg: RunConfig, t_max: float, device: torch.device) -> MCTNF:
    return MCTNF(
        base_mean=(cfg.init_mean_x, cfg.init_mean_y),
        base_std=(cfg.init_std_x, cfg.init_std_y),
        t_max=t_max,
        layers=cfg.layers,
        hidden=cfg.hidden,
        scale_clip=cfg.scale_clip,
        time_fourier_modes=cfg.time_fourier_modes,
    ).to(device)


def build_equation(
    config: JointConfig,
    alpha_start: float,
    sigma_start: float,
    device: torch.device,
) -> InverseABAlphaSigma:
    return InverseABAlphaSigma(
        config.init_a,
        config.init_b,
        alpha_start,
        sigma_start,
        a_bounds=(config.a_min, config.a_max),
        b_bounds=(config.b_min, config.b_max),
        alpha_bounds=(config.alpha_min, config.alpha_max),
        sigma_bounds=(config.sigma_min, config.sigma_max),
    ).to(device)


def clone_state(module: nn.Module) -> Dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in module.state_dict().items()
    }


def set_trainable(
    model: MCTNF,
    equation: InverseABAlphaSigma,
    train_flow: bool,
) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(train_flow)
    for parameter in equation.parameters():
        parameter.requires_grad_(True)


def make_optimizer(
    model: MCTNF,
    equation: InverseABAlphaSigma,
    config: JointConfig,
    refine: bool,
) -> torch.optim.Optimizer:
    groups: List[Dict[str, object]] = []
    flow = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if flow:
        groups.append({"params": flow, "lr": config.lr_flow, "name": "flow"})
    groups.extend(
        [
            {
                "params": [equation.raw_a, equation.raw_b],
                "lr": config.lr_ab_refine if refine else config.lr_ab,
                "name": "a_b",
            },
            {
                "params": [equation.raw_alpha],
                "lr": config.lr_alpha_refine if refine else config.lr_alpha,
                "name": "alpha",
            },
            {
                "params": [equation.raw_sigma],
                "lr": config.lr_sigma_refine if refine else config.lr_sigma,
                "name": "sigma",
            },
        ]
    )
    return torch.optim.Adam(groups)


def fixed_physics_loss_tensor(
    model: MCTNF,
    equation: InverseABAlphaSigma,
    fixed: Dict[str, object],
    cfg: RunConfig,
    mc_samples: int,
) -> Tensor:
    x0 = fixed["x"]
    t0 = fixed["t"]
    assert isinstance(x0, Tensor) and isinstance(t0, Tensor)
    x = x0.detach().clone().requires_grad_(True)
    t = t0.detach().clone().requires_grad_(True)
    p, dpdt, basis_a, basis_b, laplacian = density_differential_components(
        model,
        x,
        t,
    )
    a, b, alpha, sigma = equation.values()
    frac_1 = fractional_laplacian_mc(
        model,
        x,
        t,
        alpha,
        mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=fixed["random_1"],  # type: ignore[arg-type]
    )
    frac_2 = fractional_laplacian_mc(
        model,
        x,
        t,
        alpha,
        mc_samples,
        cfg.r0,
        cfg.r_eps,
        random_terms=fixed["random_2"],  # type: ignore[arg-type]
    )
    deterministic = (
        dpdt
        + a * basis_a
        + b * basis_b
        - 0.5 * sigma.square() * laplacian
    )
    return torch.mean((deterministic + frac_1) * (deterministic + frac_2))


def validation_nll(
    sampler: SnapshotSampler,
    model: MCTNF,
) -> Tuple[float, Dict[float, float]]:
    was_training = model.training
    model.eval()
    result = sampler.validation_nll(model)
    model.train(was_training)
    return result


def physical_validation(
    model: MCTNF,
    equation: InverseABAlphaSigma,
    validation_sets: Sequence[Dict[str, object]],
    cfg: RunConfig,
    std_multiplier: float,
) -> Tuple[float, float, float]:
    values = [
        fixed_parameter_validation_loss(
            model,
            fixed,  # type: ignore[arg-type]
            cfg,
            equation.values(),
        )
        for fixed in validation_sets
    ]
    mean = float(np.mean(values))
    std = float(np.std(values))
    return mean + std_multiplier * std, mean, std


def parameter_gradients(
    equation: InverseABAlphaSigma,
) -> Tuple[float, float, float, float]:
    values = []
    for parameter in (
        equation.raw_a,
        equation.raw_b,
        equation.raw_alpha,
        equation.raw_sigma,
    ):
        if parameter.grad is None:
            values.append(0.0)
        else:
            values.append(float(parameter.grad.detach().abs().cpu()))
    return tuple(values)  # type: ignore[return-value]


def save_checkpoint(
    path: Path,
    model: MCTNF,
    equation: InverseABAlphaSigma,
    metadata: Dict[str, object],
) -> None:
    a, b, alpha, sigma = equation.values()
    torch.save(
        {
            "inverse_problem": "joint_a_b_alpha_sigma",
            "version": CODE_VERSION,
            "model_state": clone_state(model),
            "equation_state": clone_state(equation),
            "a": float(a.detach().cpu()),
            "b": float(b.detach().cpu()),
            "alpha": float(alpha.detach().cpu()),
            "sigma": float(sigma.detach().cpu()),
            **metadata,
        },
        path,
    )


def run_phase(
    *,
    phase: str,
    epochs: int,
    model: MCTNF,
    equation: InverseABAlphaSigma,
    sampler: SnapshotSampler,
    cfg: RunConfig,
    config: JointConfig,
    optimizer: torch.optim.Optimizer,
    fixed_train_sets: Sequence[Dict[str, object]],
    validation_sets: Sequence[Dict[str, object]],
    baseline_nll: float,
    train_flow: bool,
    writer: csv.writer,
    epoch_offset: int,
    start_time: float,
) -> Tuple[int, Dict[str, object] | None]:
    set_trainable(model, equation, train_flow)
    best: Dict[str, object] | None = None
    global_epoch = epoch_offset
    for local_epoch in range(1, epochs + 1):
        global_epoch += 1
        model.train()
        equation.train()
        if train_flow:
            x_data, t_data = sampler.sample_data(config.batch_data)
            nll = -model.log_prob(x_data, t_data).mean()
            x_phys, t_phys = sample_physics_points(
                model,
                cfg,
                config.batch_phys,
                next(model.parameters()).device,
            )
            pde = fpe_residual_loss(
                model,
                equation,
                x_phys,
                t_phys,
                cfg,
                mc_samples=config.mc_samples,
            )
            loss = config.w_nll * nll + config.w_pde * pde
        else:
            nll = torch.zeros((), device=next(model.parameters()).device)
            losses = [
                fixed_physics_loss_tensor(
                    model,
                    equation,
                    fixed,
                    cfg,
                    config.fixed_train_mc_samples,
                )
                for fixed in fixed_train_sets
            ]
            pde = torch.stack(losses).mean()
            loss = pde

        if not torch.isfinite(loss):
            raise RuntimeError(f"{phase} epoch {local_epoch}: non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_a, grad_b, grad_alpha, grad_sigma = parameter_gradients(equation)
        trainable = [
            parameter
            for parameter in list(model.parameters()) + list(equation.parameters())
            if parameter.requires_grad
        ]
        if config.grad_clip > 0:
            nn.utils.clip_grad_norm_(trainable, config.grad_clip)
        optimizer.step()
        equation.project_()

        report = (
            local_epoch == 1
            or local_epoch == epochs
            or local_epoch % config.print_every == 0
        )
        if not report:
            continue
        val_nll, _ = validation_nll(sampler, model)
        physics_upper, physics_mean, physics_std = physical_validation(
            model,
            equation,
            validation_sets,
            cfg,
            config.physics_std_multiplier,
        )
        nll_increase = val_nll - baseline_nll
        feasible = (
            nll_increase <= config.max_validation_nll_increase
            and physics_upper <= config.max_validation_physics
        )
        a, b, alpha, sigma = equation.values()
        elapsed = time.time() - start_time
        print(
            f"{phase} {local_epoch:4d}/{epochs} | PDE {float(pde.detach().cpu()):.4e} "
            f"| phys {physics_mean:.4e}+/-{physics_std:.2e} "
            f"| val_NLL {val_nll:.6f} | a {float(a.detach().cpu()):.6f} "
            f"| b {float(b.detach().cpu()):.6f} "
            f"| alpha {float(alpha.detach().cpu()):.6f} "
            f"| sigma {float(sigma.detach().cpu()):.6f} "
            f"| grads ({grad_a:.2e},{grad_b:.2e},{grad_alpha:.2e},{grad_sigma:.2e})"
        )
        writer.writerow(
            [
                global_epoch,
                phase,
                local_epoch,
                float(pde.detach().cpu()),
                physics_mean,
                physics_std,
                physics_upper,
                float(nll.detach().cpu()),
                val_nll,
                nll_increase,
                feasible,
                float(a.detach().cpu()),
                float(b.detach().cpu()),
                float(alpha.detach().cpu()),
                float(sigma.detach().cpu()),
                grad_a,
                grad_b,
                grad_alpha,
                grad_sigma,
                elapsed,
            ]
        )
        candidate = {
            "physics_upper": physics_upper,
            "physics_mean": physics_mean,
            "physics_std": physics_std,
            "validation_nll": val_nll,
            "validation_nll_increase": nll_increase,
            "feasible": feasible,
            "global_epoch": global_epoch,
            "phase": phase,
            "model_state": clone_state(model),
            "equation_state": clone_state(equation),
        }
        if feasible and (
            best is None
            or physics_upper < float(best["physics_upper"])
        ):
            best = candidate
    return global_epoch, best


def run_branch(
    *,
    branch_index: int,
    alpha_start: float,
    sigma_start: float,
    base_model_state: Dict[str, Tensor],
    t_max: float,
    sampler: SnapshotSampler,
    cfg: RunConfig,
    config: JointConfig,
    fixed_train_sets: Sequence[Dict[str, object]],
    validation_sets: Sequence[Dict[str, object]],
    baseline_nll: float,
    run_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    branch_id = (
        f"joint_{branch_index:02d}_alpha{alpha_start:.3f}_sigma{sigma_start:.3f}"
    )
    branch_dir = run_dir / branch_id
    branch_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.seed + branch_index * 1009)
    model = build_model(cfg, t_max, device)
    model.load_state_dict(base_model_state)
    equation = build_equation(config, alpha_start, sigma_start, device)
    start_time = time.time()
    epoch = 0
    best_states: List[Dict[str, object]] = []
    log_path = branch_dir / "training_log.csv"
    with log_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "global_epoch",
                "phase",
                "phase_epoch",
                "train_pde",
                "physics_mean",
                "physics_std",
                "physics_upper",
                "train_nll",
                "validation_nll",
                "validation_nll_increase",
                "feasible",
                "a",
                "b",
                "alpha",
                "sigma",
                "grad_a",
                "grad_b",
                "grad_alpha",
                "grad_sigma",
                "seconds",
            ]
        )

        set_trainable(model, equation, train_flow=False)
        optimizer = make_optimizer(model, equation, config, refine=False)
        epoch, best = run_phase(
            phase="parameter_joint",
            epochs=config.parameter_epochs,
            model=model,
            equation=equation,
            sampler=sampler,
            cfg=cfg,
            config=config,
            optimizer=optimizer,
            fixed_train_sets=fixed_train_sets,
            validation_sets=validation_sets,
            baseline_nll=baseline_nll,
            train_flow=False,
            writer=writer,
            epoch_offset=epoch,
            start_time=start_time,
        )
        if best is not None:
            best_states.append(best)

        set_trainable(model, equation, train_flow=True)
        optimizer = make_optimizer(model, equation, config, refine=False)
        epoch, best = run_phase(
            phase="flow_and_four_parameters",
            epochs=config.joint_epochs,
            model=model,
            equation=equation,
            sampler=sampler,
            cfg=cfg,
            config=config,
            optimizer=optimizer,
            fixed_train_sets=fixed_train_sets,
            validation_sets=validation_sets,
            baseline_nll=baseline_nll,
            train_flow=True,
            writer=writer,
            epoch_offset=epoch,
            start_time=start_time,
        )
        if best is not None:
            best_states.append(best)

        set_trainable(model, equation, train_flow=False)
        optimizer = make_optimizer(model, equation, config, refine=True)
        epoch, best = run_phase(
            phase="four_parameter_refine",
            epochs=config.refine_epochs,
            model=model,
            equation=equation,
            sampler=sampler,
            cfg=cfg,
            config=config,
            optimizer=optimizer,
            fixed_train_sets=fixed_train_sets,
            validation_sets=validation_sets,
            baseline_nll=baseline_nll,
            train_flow=False,
            writer=writer,
            epoch_offset=epoch,
            start_time=start_time,
        )
        if best is not None:
            best_states.append(best)

    if best_states:
        best_state = min(
            best_states,
            key=lambda row: float(row["physics_upper"]),
        )
        model.load_state_dict(best_state["model_state"])  # type: ignore[arg-type]
        equation.load_state_dict(best_state["equation_state"])  # type: ignore[arg-type]
    else:
        val_nll, _ = validation_nll(sampler, model)
        physics_upper, physics_mean, physics_std = physical_validation(
            model,
            equation,
            validation_sets,
            cfg,
            config.physics_std_multiplier,
        )
        best_state = {
            "physics_upper": physics_upper,
            "physics_mean": physics_mean,
            "physics_std": physics_std,
            "validation_nll": val_nll,
            "validation_nll_increase": val_nll - baseline_nll,
            "feasible": False,
            "global_epoch": epoch,
            "phase": "fallback",
        }

    a, b, alpha, sigma = equation.values()
    alpha_update = float(alpha.detach().cpu()) - alpha_start
    sigma_update = float(sigma.detach().cpu()) - sigma_start
    if abs(alpha_update) < 1.0e-8 or abs(sigma_update) < 1.0e-8:
        raise RuntimeError(
            f"{branch_id}: alpha or sigma did not update; "
            "this is not a valid four-parameter inverse branch"
        )
    checkpoint_path = branch_dir / "best_joint_checkpoint.pt"
    save_checkpoint(
        checkpoint_path,
        model,
        equation,
        {
            "branch_id": branch_id,
            "alpha_start": alpha_start,
            "sigma_start": sigma_start,
            "physics_upper": float(best_state["physics_upper"]),
            "physics_mean": float(best_state["physics_mean"]),
            "physics_std": float(best_state["physics_std"]),
            "validation_nll": float(best_state["validation_nll"]),
            "validation_nll_increase": float(
                best_state["validation_nll_increase"]
            ),
            "best_phase": str(best_state["phase"]),
            "best_global_epoch": int(best_state["global_epoch"]),
        },
    )
    summary = {
        "branch_id": branch_id,
        "alpha_start": alpha_start,
        "sigma_start": sigma_start,
        "a": float(a.detach().cpu()),
        "b": float(b.detach().cpu()),
        "alpha": float(alpha.detach().cpu()),
        "sigma": float(sigma.detach().cpu()),
        "alpha_update": alpha_update,
        "sigma_update": sigma_update,
        "physics_upper": float(best_state["physics_upper"]),
        "physics_mean": float(best_state["physics_mean"]),
        "physics_std": float(best_state["physics_std"]),
        "validation_nll": float(best_state["validation_nll"]),
        "validation_nll_increase": float(best_state["validation_nll_increase"]),
        "feasible": bool(best_state["feasible"]),
        "best_phase": str(best_state["phase"]),
        "best_global_epoch": int(best_state["global_epoch"]),
        "checkpoint_path": str(checkpoint_path),
    }
    with (branch_dir / "summary.json").open("w") as file:
        json.dump(summary, file, indent=2)
    del model, equation
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def load_branch(
    summary: Dict[str, object],
    cfg: RunConfig,
    config: JointConfig,
    t_max: float,
    device: torch.device,
) -> Tuple[MCTNF, InverseABAlphaSigma]:
    checkpoint = torch.load(
        str(summary["checkpoint_path"]),
        map_location=device,
        weights_only=False,
    )
    model = build_model(cfg, t_max, device)
    model.load_state_dict(checkpoint["model_state"])
    equation = build_equation(
        config,
        float(checkpoint["alpha"]),
        float(checkpoint["sigma"]),
        device,
    )
    equation.load_state_dict(checkpoint["equation_state"])
    return model, equation


def plot_parameter_convergence(
    summary: Dict[str, object],
    run_dir: Path,
) -> None:
    if plt is None:
        return
    log_path = run_dir / str(summary["branch_id"]) / "training_log.csv"
    if not log_path.exists():
        return
    with log_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return
    epoch = np.array([float(row["global_epoch"]) for row in rows])
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.4), constrained_layout=True)
    for axis, name in zip(axes.ravel(), ("a", "b", "alpha", "sigma")):
        axis.plot(epoch, [float(row[name]) for row in rows], linewidth=1.5)
        axis.set_title(name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
    fig.savefig(run_dir / "parameter_convergence.png", dpi=180)
    plt.close(fig)


def parse_args() -> JointConfig:
    parser = argparse.ArgumentParser(
        description="True joint MCTNF + MC-fPINN inversion of a,b,alpha,sigma"
    )
    parser.add_argument("--output-dir", default=JointConfig.output_dir)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--density-checkpoint-path", required=True)
    parser.add_argument("--device", default=JointConfig.device)
    parser.add_argument("--seed", type=int, default=JointConfig.seed)
    parser.add_argument(
        "--alpha-starts",
        type=float,
        nargs="+",
        default=list(JointConfig.alpha_starts),
    )
    parser.add_argument(
        "--sigma-starts",
        type=float,
        nargs="+",
        default=list(JointConfig.sigma_starts),
    )
    parser.add_argument("--init-a", type=float, default=JointConfig.init_a)
    parser.add_argument("--init-b", type=float, default=JointConfig.init_b)
    parser.add_argument(
        "--parameter-epochs",
        type=int,
        default=JointConfig.parameter_epochs,
    )
    parser.add_argument("--joint-epochs", type=int, default=JointConfig.joint_epochs)
    parser.add_argument("--refine-epochs", type=int, default=JointConfig.refine_epochs)
    parser.add_argument("--print-every", type=int, default=JointConfig.print_every)
    parser.add_argument("--batch-data", type=int, default=JointConfig.batch_data)
    parser.add_argument("--batch-phys", type=int, default=JointConfig.batch_phys)
    parser.add_argument("--mc-samples", type=int, default=JointConfig.mc_samples)
    parser.add_argument("--skip-plots", action="store_true")
    args = vars(parser.parse_args())
    args["alpha_starts"] = tuple(args["alpha_starts"])
    args["sigma_starts"] = tuple(args["sigma_starts"])
    config = JointConfig(**args)
    if not config.alpha_starts or not config.sigma_starts:
        raise ValueError("alpha_starts and sigma_starts cannot be empty")
    if min(config.parameter_epochs, config.joint_epochs, config.refine_epochs) < 0:
        raise ValueError("epoch counts must be non-negative")
    return config


def main() -> None:
    config = parse_args()
    cfg = make_run_config(config)
    set_seed(config.seed)
    device = pick_device(config.device)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(config.output_dir) / f"mctnf_four_parameter_joint_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config.json").open("w") as file:
        json.dump(asdict(config), file, indent=2)

    print(f"device: {device}")
    print(f"code version: {CODE_VERSION}")
    print(f"run directory: {run_dir}")
    print(f"alpha initial values: {config.alpha_starts}")
    print(f"sigma initial values: {config.sigma_starts}")
    print(
        "all four physical parameters are trainable; synthetic true values are "
        "used only by the final evaluation report"
    )

    times, samples = load_or_generate_data(cfg, run_dir, device)
    sampler = SnapshotSampler(
        times,
        samples,
        device,
        data_radius=cfg.train_data_radius,
        exclude_initial_from_nll=cfg.exclude_initial_from_nll,
        validation_fraction=cfg.validation_fraction,
        emphasized_snapshot_time=cfg.emphasized_snapshot_time,
        emphasized_snapshot_weight=cfg.emphasized_snapshot_weight,
    )
    t_max = float(times.max())
    base_model = build_model(cfg, t_max, device)
    load_density_checkpoint(config.density_checkpoint_path, base_model, device)
    baseline_nll, _ = validation_nll(sampler, base_model)
    base_model_state = clone_state(base_model)

    original_val_batch = cfg.parameter_val_batch
    original_val_mc = cfg.parameter_val_mc_samples
    cfg.parameter_val_batch = config.fixed_train_batch
    cfg.parameter_val_mc_samples = config.fixed_train_mc_samples
    fixed_train_sets = [
        make_fixed_parameter_validation(base_model, cfg, device)
        for _ in range(config.fixed_train_sets)
    ]
    cfg.parameter_val_batch = original_val_batch
    cfg.parameter_val_mc_samples = original_val_mc
    validation_sets = [
        make_fixed_parameter_validation(base_model, cfg, device)
        for _ in range(config.validation_replicates)
    ]
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summaries = []
    branch_index = 0
    for alpha_start in config.alpha_starts:
        for sigma_start in config.sigma_starts:
            branch_index += 1
            summaries.append(
                run_branch(
                    branch_index=branch_index,
                    alpha_start=alpha_start,
                    sigma_start=sigma_start,
                    base_model_state=base_model_state,
                    t_max=t_max,
                    sampler=sampler,
                    cfg=cfg,
                    config=config,
                    fixed_train_sets=fixed_train_sets,
                    validation_sets=validation_sets,
                    baseline_nll=baseline_nll,
                    run_dir=run_dir,
                    device=device,
                )
            )

    feasible = [row for row in summaries if bool(row["feasible"])]
    candidates = feasible if feasible else summaries
    candidates.sort(
        key=lambda row: (
            float(row["validation_nll"]),
            float(row["physics_upper"]),
        )
    )
    winner = candidates[0]
    with (run_dir / "branch_ranking.csv").open("w", newline="") as file:
        fields = [
            "rank",
            "branch_id",
            "alpha_start",
            "sigma_start",
            "a",
            "b",
            "alpha",
            "sigma",
            "alpha_update",
            "sigma_update",
            "physics_upper",
            "validation_nll",
            "feasible",
            "best_phase",
            "checkpoint_path",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rank, row in enumerate(candidates, start=1):
            writer.writerow(
                {
                    field: rank if field == "rank" else row.get(field)
                    for field in fields
                }
            )

    model, equation = load_branch(winner, cfg, config, t_max, device)
    selected_path = run_dir / "selected_joint_four_parameter_checkpoint.pt"
    shutil.copy2(str(winner["checkpoint_path"]), selected_path)
    winner = {**winner, "selected_checkpoint": str(selected_path)}
    with (run_dir / "selected_summary.json").open("w") as file:
        json.dump(winner, file, indent=2)
    plot_parameter_convergence(winner, run_dir)
    print("selected jointly trained branch:")
    print(
        f"  a={winner['a']:.8f}, b={winner['b']:.8f}, "
        f"alpha={winner['alpha']:.8f}, sigma={winner['sigma']:.8f}"
    )
    print(
        f"  starts: alpha={winner['alpha_start']:.6f}, "
        f"sigma={winner['sigma_start']:.6f}; "
        f"updates: delta_alpha={winner['alpha_update']:+.6f}, "
        f"delta_sigma={winner['sigma_update']:+.6f}"
    )
    evaluate(model, equation, times, samples, cfg, run_dir, device)


if __name__ == "__main__":
    main()
