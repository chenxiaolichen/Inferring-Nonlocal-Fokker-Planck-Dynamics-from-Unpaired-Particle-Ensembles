# 作者：悦
# 日期：2026/10/30 23:14
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mctnf_inverse_four_params as m


def save_figure(fig, stem):
    """保留时间小数，避免 1.200 和 1.500 被覆盖。"""
    for ext in ("png", "pdf"):
        path = Path(str(stem) + "." + ext)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("已保存：", path)
    plt.close(fig)


def density_frames(folder, protocol):
    cfg = protocol["reference_config"]
    lo = float(cfg["domain_min"])
    hi = float(cfg["domain_max"])
    grid = int(protocol.get("grid", 140))
    smoothing = float(
        protocol.get("kde_sigma_bins", cfg.get("kde_sigma_bins", 2.5))
    )
    edges = np.linspace(lo, hi, grid + 1)

    frames = []
    with np.load(folder / "forecast_particles.npz") as data:
        times = np.asarray(data["times"], dtype=float)
        for target in (1.2, 1.5):
            ids = np.flatnonzero(np.isclose(times, target))
            if len(ids) != 1:
                raise ValueError(
                    f"找不到唯一的 t={target}，实际时间为 {times}"
                )
            i = int(ids[0])

            ref_samples = data["reference"][i]
            rec_samples = data["reconstructed"][i]

            if not (
                np.isfinite(ref_samples).all()
                and np.isfinite(rec_samples).all()
            ):
                raise ValueError(f"t={target} 的粒子含有非有限值。")

            reference = m.particle_kde_density(
                ref_samples, edges, smoothing
            )
            reconstructed = m.particle_kde_density(
                rec_samples, edges, smoothing
            )
            frames.append({
                "time": target,
                "reference": reference,
                "reconstructed": reconstructed,
                "error": np.abs(reconstructed - reference),
            })

    return frames, [lo, hi, lo, hi]


def draw_single(frame, extent, output):
    t = frame["time"]
    fig, axes = plt.subplots(
        1, 3, figsize=(13, 4), constrained_layout=True
    )
    density_max = float(max(
        frame["reconstructed"].max(),
        frame["reference"].max(),
    ))
    error_max = max(float(frame["error"].max()), 1e-15)

    items = [
        ("reconstructed", f"Reconstructed t={t:g}"),
        ("reference", f"Reference t={t:g}"),
        ("error", f"t={t:g}"),
    ]

    images = []
    for j, (key, title) in enumerate(items):
        image = axes[j].imshow(
            frame[key].T,
            origin="lower",
            extent=extent,
            aspect="equal",
            cmap="jet" if j < 2 else "hot",
            vmin=0,
            vmax=density_max if j < 2 else error_max,
        )
        images.append(image)
        axes[j].set_title(title)
        axes[j].set_xlabel("x1")
        axes[j].set_ylabel("x2")

    fig.colorbar(
        images[0], ax=axes[:2].tolist(),
        label="Density", shrink=0.95,
    )
    fig.colorbar(
        images[2], ax=axes[2],
        label="Absolute Error", shrink=0.95,
    )

    save_figure(
        fig, output / f"density_compare_unknown_t_{t:.3f}"
    )


def draw_grid(frames, extent, output):
    fig, axes = plt.subplots(
        3, len(frames), figsize=(8, 9),
        squeeze=False, constrained_layout=True,
    )

    density_max = max(
        float(frame[key].max())
        for frame in frames
        for key in ("reference", "reconstructed")
    )
    error_max = max(
        max(float(frame["error"].max()) for frame in frames),
        1e-15,
    )

    density_image = None
    error_image = None

    for column, frame in enumerate(frames):
        t = frame["time"]
        rows = [
            ("reconstructed", f"Reconstructed t={t:g}"),
            ("reference", f"Reference t={t:g}"),
            ("error", f"t={t:g}"),
        ]

        for row, (key, title) in enumerate(rows):
            ax = axes[row, column]
            image = ax.imshow(
                frame[key].T,
                origin="lower",
                extent=extent,
                aspect="equal",
                cmap="jet" if row < 2 else "hot",
                vmin=0,
                vmax=density_max if row < 2 else error_max,
            )
            ax.set_title(title)
            ax.set_xlabel("x1")
            ax.set_ylabel("x2")

            if row < 2:
                density_image = image
            else:
                error_image = image

    fig.colorbar(
        density_image, ax=axes[:2, :].ravel().tolist(),
        label="Density", shrink=0.95,
    )
    fig.colorbar(
        error_image, ax=axes[2, :].ravel().tolist(),
        label="Absolute Error", shrink=0.95,
    )
    save_figure(
        fig, output / "density_comparison_unknown_times_grid"
    )


def normalized_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_column(fieldnames, aliases):
    mapping = {normalized_name(name): name for name in fieldnames}
    for alias in aliases:
        match = mapping.get(normalized_name(alias))
        if match is not None:
            return match
    return None


def read_loss_csv(path, nll_weight):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []

        time_key = find_column(fields, [
            "time", "t", "physical_time", "eval_time", "snapshot_time",
        ])
        pde_key = find_column(fields, [
            "pde", "pde_loss", "loss_pde", "pde_mean",
            "pde_loss_mean", "pde_mean_loss", "pde_eval",
            "pde_evaluation_loss", "physics_loss", "physics_mean",
        ])
        total_key = find_column(fields, [
            "total", "total_loss", "loss_total", "total_mean",
            "total_loss_mean", "total_mean_loss",
            "total_evaluation_loss", "evaluation_loss",
        ])
        nll_key = find_column(fields, [
            "nll", "nll_loss", "loss_nll", "nll_mean",
            "nll_loss_mean", "nll_mean_loss",
        ])

        if time_key is None or pde_key is None:
            raise ValueError(
                "缺少时间列或 PDE loss 列；现有列：" + str(fields)
            )
        if total_key is None and nll_key is None:
            raise ValueError(
                "缺少 total loss 或 NLL 列；现有列：" + str(fields)
            )

        rows = []
        for row in reader:
            t = float(row[time_key])
            pde = float(row[pde_key])
            if total_key is not None:
                total = float(row[total_key])
            else:
                total = pde + nll_weight * float(row[nll_key])

            if not np.isfinite([t, pde, total]).all():
                raise ValueError("CSV 中包含非有限数值。")
            rows.append((t, pde, total))

    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("CSV 中有效时间点不足。")

    values = values[np.argsort(values[:, 0])]
    if len(np.unique(values[:, 0])) != len(values):
        raise ValueError("CSV 包含重复时间，请使用按时间汇总的评估 CSV。")

    for target in (1.2, 1.5):
        if not np.isclose(values[:, 0], target).any():
            raise ValueError(f"CSV 缺少 t={target} 的评估结果。")

    return values, {
        "time_column": time_key,
        "pde_column": pde_key,
        "total_column": total_key,
        "nll_column": nll_key,
        "total_recomputed": total_key is None,
    }


def locate_loss_csv(args, folder):
    if args.loss_csv:
        path = Path(args.loss_csv).expanduser()
        values, columns = read_loss_csv(path, args.nll_weight)
        return path, values, columns

    # 优先使用当前 SDE 输出目录中的评估 CSV。
    local_candidates = [
        p for p in folder.glob("*.csv")
        if p.name != "density_metrics.csv"
    ]

    # 再搜索此前的网络评估输出。
    root = folder.parent
    other_candidates = []
    for pattern in (
        "*loss*.csv",
        "*evaluation*.csv",
        "*metrics*.csv",
    ):
        other_candidates.extend(root.rglob(pattern))

    seen = set()
    candidates = []
    for group in (local_candidates, other_candidates):
        for path in sorted(
            group, key=lambda p: p.stat().st_mtime, reverse=True
        ):
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                candidates.append(path)

    for path in candidates:
        try:
            values, columns = read_loss_csv(path, args.nll_weight)
            return path, values, columns
        except (ValueError, TypeError, KeyError, OSError):
            continue

    return None, None, None


def draw_loss(times, losses, output, filename):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        times, losses,
        color="#1f77b4", marker="o",
        linewidth=1.8, markersize=5,
    )
    ax.set_xlabel("Physical time t")
    ax.set_ylabel("loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save_figure(fig, output / filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--folder",
        default=(
            "/home/yliu/outputs/"
            "double_well_sde_forecast_20261030_224458"
        ),
    )
    parser.add_argument(
        "--loss-csv",
        default=None,
        help="之前密度网络按物理时间计算的 loss CSV",
    )
    parser.add_argument("--nll-weight", type=float, default=10.0)
    args = parser.parse_args()

    folder = Path(args.folder).expanduser()
    with open(
        folder / "forecast_protocol.json", encoding="utf-8"
    ) as f:
        protocol = json.load(f)

    output = folder / "paper_figures"
    output.mkdir(parents=True, exist_ok=True)

    frames, extent = density_frames(folder, protocol)
    for frame in frames:
        draw_single(frame, extent, output)
    draw_grid(frames, extent, output)

    loss_path, values, columns = locate_loss_csv(args, folder)

    figure_protocol = {
        "density_source": (
            "SDE forecasts with identified parameters versus independent "
            "SDE reference simulations with true parameters"
        ),
        "density_protocol": str(folder / "forecast_protocol.json"),
        "loss_source": (
            str(loss_path.resolve()) if loss_path is not None else None
        ),
        "loss_description": (
            "Density-network evaluation losses; these are not training "
            "losses of the SDE particle forecasts."
        ),
        "loss_columns": columns,
        "nll_weight_if_total_recomputed": args.nll_weight,
    }

    if values is not None:
        print("\n使用的网络 loss 数据：", loss_path)

        draw_loss(
            values[:, 0], values[:, 1],
            output, "pde_loss_vs_time",
        )
        draw_loss(
            values[:, 0], values[:, 2],
            output, "total_loss_vs_time",
        )

        with open(
            output / "loss_vs_time.csv",
            "w", newline="", encoding="utf-8",
        ) as f:
            writer = csv.writer(f)
            writer.writerow(["time", "pde_loss", "total_loss"])
            writer.writerows(values.tolist())

    with open(
        output / "figure_protocol.json", "w", encoding="utf-8"
    ) as f:
        json.dump(figure_protocol, f, ensure_ascii=False, indent=2)

    print("\n图片输出目录：", output)

    if values is None:
        print(
            "\n密度图已全部生成，但没有找到含 1.2、1.5 时刻的"
            "网络评估 loss CSV，因此未生成 loss 曲线。"
        )
        print(
            "请指定之前评估时保存的 CSV：\n"
            "python -u plot_double_well_all_figures.py "
            "--loss-csv /完整路径/评估结果.csv"
        )
        raise SystemExit(2)

    print("全部完成。")


if __name__ == "__main__":
    main()