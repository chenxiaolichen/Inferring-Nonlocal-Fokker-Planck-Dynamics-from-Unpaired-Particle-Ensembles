# 作者：悦
# 日期：2026/10/30 23:36
import argparse
import copy
import csv
import json
import random
from dataclasses import asdict, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mctnf_inverse_highdim_chain as m


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_fig(fig, stem):
    for ext in ("png", "pdf"):
        path = Path(str(stem) + "." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("已保存：", path, flush=True)
    plt.close(fig)


def density(samples, edges, sigma):
    counts = np.histogram2d(
        samples[:, 0], samples[:, 1], bins=(edges, edges)
    )[0]
    dx = float(edges[1] - edges[0])
    values = counts / (len(samples) * dx * dx)

    if sigma > 0:
        radius = max(1, int(np.ceil(4 * sigma)))
        z = torch.arange(-radius, radius + 1, dtype=torch.float64)
        kernel = torch.exp(-0.5 * (z / sigma) ** 2)
        kernel /= kernel.sum()
        kernel2d = kernel[:, None] * kernel[None, :]
        values = F.conv2d(
            torch.tensor(values, dtype=torch.float64)[None, None],
            kernel2d[None, None],
            padding=radius,
        )[0, 0].numpy()
    return values


def draw_densities(frames, extent, labels, output):
    for t, rec, ref in frames:
        error = np.abs(rec - ref)
        fig, axes = plt.subplots(
            1, 3, figsize=(13, 4), constrained_layout=True
        )
        vmax = float(max(rec.max(), ref.max()))
        images = []
        for j, (values, title) in enumerate([
            (rec, f"Reconstructed t={t:g}"),
            (ref, f"Reference t={t:g}"),
            (error, f"t={t:g}"),
        ]):
            image = axes[j].imshow(
                values.T, origin="lower", extent=extent,
                cmap="jet" if j < 2 else "hot",
                vmin=0,
                vmax=vmax if j < 2 else max(float(error.max()), 1e-15),
                aspect="equal",
            )
            images.append(image)
            axes[j].set_title(title)
            axes[j].set_xlabel(labels[0])
            axes[j].set_ylabel(labels[1])
        fig.colorbar(
            images[0], ax=axes[:2].tolist(), label="Density"
        )
        fig.colorbar(
            images[2], ax=axes[2], label="Absolute Error"
        )
        save_fig(
            fig, output / f"density_compare_unknown_t_{t:.3f}"
        )

    fig, axes = plt.subplots(
        3, len(frames), figsize=(8, 9),
        squeeze=False, constrained_layout=True,
    )
    vmax = max(float(a.max()) for _, r, p in frames for a in (r, p))
    emax = max(
        max(float(np.abs(r - p).max()) for _, r, p in frames),
        1e-15,
    )
    for col, (t, rec, ref) in enumerate(frames):
        for row, (values, title) in enumerate([
            (rec, f"Reconstructed t={t:g}"),
            (ref, f"Reference t={t:g}"),
            (np.abs(rec - ref), f"t={t:g}"),
        ]):
            ax = axes[row, col]
            image = ax.imshow(
                values.T, origin="lower", extent=extent,
                cmap="jet" if row < 2 else "hot",
                vmin=0, vmax=vmax if row < 2 else emax,
                aspect="equal",
            )
            ax.set_title(title)
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
            if row < 2:
                density_image = image
            else:
                error_image = image
    fig.colorbar(
        density_image, ax=axes[:2, :].ravel().tolist(),
        label="Density",
    )
    fig.colorbar(
        error_image, ax=axes[2, :].ravel().tolist(),
        label="Absolute Error",
    )
    save_fig(fig, output / "density_comparison_unknown_times_grid")


def draw_loss(rows, output):
    for key, filename in [
        ("pde_loss", "pde_loss_vs_time"),
        ("total_loss", "total_loss_vs_time"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(
            [r["time"] for r in rows],
            [r[key] for r in rows],
            "o-", linewidth=1.8, markersize=5,
        )
        ax.set_xlabel("Physical time t")
        ax.set_ylabel("loss")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        save_fig(fig, output / filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default=(
            "/home/yliu/outputs/mctnf_highdim_chain_20260907_161010/"
            "best_inverse_checkpoint.pt"
        ),
    )
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--nll-samples", type=int, default=20000)
    parser.add_argument("--phys-batch", type=int, default=64)
    parser.add_argument("--mc", type=int, default=192)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--output", default="/home/yliu/outputs")
    args = parser.parse_args()

    if min(
        args.samples, args.nll_samples,
        args.phys_batch, args.mc, args.repeats
    ) < 1:
        raise ValueError("样本数和重复次数必须为正数。")

    device = torch.device(args.device)
    ck = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    expected = "2026-09-07-highdim-chain-strong-mctnf-mcfpinn-v2"
    if ck.get("version") != expected:
        raise ValueError(
            f"checkpoint 版本不匹配：{ck.get('version')}"
        )

    saved = ck["config"]
    if not isinstance(saved, dict):
        saved = vars(saved)
    allowed = {f.name for f in fields(m.Config)}
    cfg = m.Config(**{
        k: v for k, v in saved.items() if k in allowed
    })

    # 保留训练时的时间归一化，不把 snapshot_times 改成 1.5。
    model = m.build_model(cfg, device)
    equation = m.InverseChainParameters(cfg).to(device)
    model.load_state_dict(ck["model_state"], strict=True)
    equation.load_state_dict(ck["equation_state"], strict=True)
    model.eval()
    equation.eval()

    for p in model.parameters():
        p.requires_grad_(False)
    for p in equation.parameters():
        p.requires_grad_(False)

    learned = {
        key: float(ck[key])
        for key in ("kappa", "coupling", "sigma", "alpha")
    }
    if not all(np.isfinite(list(learned.values()))):
        raise ValueError("识别参数含有非有限值。")

    forecast_cfg = copy.deepcopy(cfg)
    forecast_cfg.true_kappa = learned["kappa"]
    forecast_cfg.true_coupling = learned["coupling"]
    forecast_cfg.true_sigma = learned["sigma"]
    forecast_cfg.true_alpha = learned["alpha"]

    output = Path(args.output) / (
        "highdim_chain_sde_all_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output.mkdir(parents=True, exist_ok=False)
    print("输出目录：", output, flush=True)
    print("识别参数：", learned, flush=True)

    times = sorted(set(
        float(t) for t in (
            list(cfg.snapshot_times)
            + list(cfg.eval_unknown_times)
            + [0.0, 1.2, 1.5]
        )
    ))
    ref_seed = int(cfg.seed) + 701
    rec_seed = int(cfg.seed) + 1701

    seed_all(ref_seed)
    with torch.no_grad():
        reference = m.simulate_sde_snapshots(
            cfg, device, times, args.samples, show_progress=True
        )

    seed_all(rec_seed)
    with torch.no_grad():
        reconstructed = m.simulate_sde_snapshots(
            forecast_cfg, device, [0.0, 1.2, 1.5],
            args.samples, show_progress=True,
        )

    dims = [int(cfg.plot_dim_x), int(cfg.plot_dim_y)]
    if len(set(dims)) != 2 or not all(
        0 <= d < cfg.dim for d in dims
    ):
        raise ValueError("绘图维度设置有误。")

    domain = float(cfg.section_domain)
    edges = np.linspace(
        -domain, domain, int(cfg.section_bins) + 1
    )
    extent = [-domain, domain, -domain, domain]
    labels = [f"x{d + 1}" for d in dims]
    frames = []
    density_rows = []
    cell_area = float(edges[1] - edges[0]) ** 2

    for t in (1.2, 1.5):
        # 对其余维度积分后的二维边缘密度，不是条件截面。
        rec = density(
            reconstructed[t][:, dims], edges, cfg.kde_sigma_bins
        )
        ref = density(
            reference[t][:, dims], edges, cfg.kde_sigma_bins
        )
        frames.append((t, rec, ref))
        density_rows.append({
            "time": t,
            "relative_l2": float(
                np.linalg.norm(rec - ref)
                / max(np.linalg.norm(ref), 1e-15)
            ),
            "l1_error": float(np.abs(rec - ref).sum() * cell_area),
            "max_absolute_error": float(np.abs(rec - ref).max()),
        })

    draw_densities(frames, extent, labels, output)
    np.savez_compressed(
        output / "forecast_particles.npz",
        times=np.array([1.2, 1.5]),
        reference=np.stack([reference[t] for t in (1.2, 1.5)]),
        reconstructed=np.stack([
            reconstructed[t] for t in (1.2, 1.5)
        ]),
    )

    rows = []
    for index, t in enumerate(times):
        seed_all(int(cfg.seed) + 5000 + index)
        samples = reference[t]
        radius = float(cfg.train_data_radius)
        mask = (
            np.linalg.norm(samples, axis=1) <= radius
            if radius > 0 else np.ones(len(samples), dtype=bool)
        )
        eligible = samples[mask]
        if len(eligible) == 0:
            raise ValueError(f"t={t} 没有可用于 NLL 的样本。")

        chosen = np.random.choice(
            len(eligible), min(args.nll_samples, len(eligible)),
            replace=False,
        )
        nll_sum = 0.0
        nll_count = 0
        with torch.no_grad():
            for start in range(0, len(chosen), 2048):
                x = torch.as_tensor(
                    eligible[chosen[start:start + 2048]],
                    device=device, dtype=torch.float32,
                )
                tt = torch.full(
                    (len(x), 1), t, device=device, dtype=x.dtype
                )
                logp = model.log_prob(x, tt).reshape(-1)
                if not torch.isfinite(logp).all():
                    raise ValueError(f"t={t} 的 log_prob 非有限。")
                nll_sum -= logp.sum().item()
                nll_count += len(x)
        nll = nll_sum / nll_count

        pde_values = []
        for _ in range(args.repeats):
            # 完整维度：参考粒子加扰动 + 模型采样。
            data_n = int(round(
                args.phys_batch * cfg.phys_data_frac
            ))
            model_n = args.phys_batch - data_n

            with torch.no_grad():
                pieces = []
                if data_n:
                    ids = np.random.choice(
                        len(eligible), data_n,
                        replace=len(eligible) < data_n,
                    )
                    x_data = torch.as_tensor(
                        eligible[ids],
                        device=device, dtype=torch.float32,
                    )
                    x_data = x_data + (
                        cfg.phys_jitter_std
                        * torch.randn_like(x_data)
                    )
                    pieces.append(x_data)
                if model_n:
                    pieces.append(
                        model.sample(model_n, t, device).detach()
                    )
                x = torch.cat(pieces, dim=0)

            tt = torch.full(
                (len(x), 1), t, device=device, dtype=x.dtype
            )
            with torch.enable_grad():
                loss = m.fpe_residual_loss(
                    model, equation, x, tt, cfg,
                    mc_samples=args.mc,
                )
            value = float(loss.detach().cpu())
            if not np.isfinite(value):
                raise ValueError(f"t={t} 的 PDE loss 非有限。")
            pde_values.append(value)
            del loss

        pde = float(np.mean(pde_values))
        total = cfg.w_pde * pde + cfg.w_nll_joint * nll
        rows.append({
            "time": t,
            "pde_loss": pde,
            "pde_repeat_std": float(np.std(pde_values)),
            "nll": nll,
            "total_loss": total,
            "nll_retained_fraction": float(mask.mean()),
        })
        print(
            f"t={t:.3f}  PDE={pde:.6g}  "
            f"NLL={nll:.6g}  total={total:.6g}",
            flush=True,
        )

    for name, data in [
        ("loss_vs_time.csv", rows),
        ("density_metrics.csv", density_rows),
    ]:
        with open(output / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    draw_loss(rows, output)
    protocol = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": asdict(cfg),
        "identified_parameters": learned,
        "density_method": "SDE simulation with identified parameters",
        "reference_method": "independent SDE simulation with true parameters",
        "density_plot_type": "two-dimensional marginal density",
        "plot_dimensions_zero_based": dims,
        "loss_dimension": int(cfg.dim),
        "loss_method": "saved neural density evaluated at each physical time",
        "total_loss_definition": "w_pde * PDE + w_nll_joint * NLL",
        "initial_condition_term_in_total": False,
        "nll_filter": "Euclidean norm <= train_data_radius",
        "pde_collocation": (
            "reference particles with jitter plus model samples"
        ),
        "pde_estimator": "original fpe_residual_loss; no clipping of its output",
        "reference_seed": ref_seed,
        "reconstructed_seed": rec_seed,
        "arguments": vars(args),
        "future_reference_used_for_training": False,
    }
    with open(
        output / "forecast_protocol.json", "w", encoding="utf-8"
    ) as f:
        json.dump(protocol, f, ensure_ascii=False, indent=2)

    print("\n全部完成，结果位于：", output, flush=True)


if __name__ == "__main__":
    main()