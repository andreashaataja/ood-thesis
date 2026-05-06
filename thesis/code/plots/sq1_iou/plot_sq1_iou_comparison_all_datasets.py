import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "results").is_dir() and (parent / "code").is_dir():
            return parent
    raise RuntimeError("Could not find thesis project root from this script location.")


MODEL_PRESETS = {
    "deeplabv3plus_r50": {
        "display_name": "DeepLabv3+ ResNet-50",
        "cityscapes_metrics": "results/statistics/DeepLabV3+/Cityscapes/sq1_cityscapes_simple_metrics.json",
        "bdd100k_metrics": "results/statistics/DeepLabV3+/BDD100K/sq1_bdd100k_simple_metrics.json",
        "idd_metrics": "results/statistics/DeepLabV3+/IDD/sq1_idd_simple_metrics.json",
        "output_name": "cityscapes_pretrained_deeplabv3plus_r50_iou_comparison_all_datasets.png",
    },
    "segformer_mit_b5": {
        "display_name": "SegFormer MiT-B5",
        "cityscapes_metrics": "results/statistics/SegFormer/Cityscapes/sq1_cityscapes_simple_metrics.json",
        "bdd100k_metrics": "results/statistics/SegFormer/BDD100K/sq1_bdd100k_simple_metrics.json",
        "idd_metrics": "results/statistics/SegFormer/IDD/sq1_idd_simple_metrics.json",
        "output_name": "cityscapes_pretrained_segformer_mit-b5_iou_comparison_all_datasets.png",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot per-class IoU and mIoU comparison for Cityscapes, BDD100K, and IDD."
    )
    parser.add_argument(
        "--model-preset",
        choices=sorted(MODEL_PRESETS.keys()),
        default="deeplabv3plus_r50",
        help="Model preset that defines the default metrics paths, titles, and output filename.",
    )
    parser.add_argument(
        "--cityscapes-metrics",
        default=None,
        help="Path to Cityscapes metrics JSON. Overrides the preset default when provided.",
    )
    parser.add_argument(
        "--bdd100k-metrics",
        default=None,
        help="Path to BDD100K metrics JSON. Overrides the preset default when provided.",
    )
    parser.add_argument(
        "--idd-metrics",
        default=None,
        help="Path to IDD metrics JSON. Overrides the preset default when provided.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/figures/sq1_iou_comparison",
        help="Directory to save the comparison figure",
    )
    parser.add_argument(
        "--output-name",
        default=None,
        help="Output figure filename. Overrides the preset default when provided.",
    )
    parser.add_argument(
        "--model-display-name",
        default=None,
        help="Display name shown in plot titles. Overrides the preset default when provided.",
    )
    parser.add_argument(
        "--sort-by-cityscapes",
        action="store_true",
        help="Sort classes by Cityscapes IoU descending instead of using the metrics file order",
    )
    return parser.parse_args()


def resolve_project_path(raw_path: str, project_root: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path

    if path.parts and path.parts[0].lower() == project_root.name.lower():
        path = Path(*path.parts[1:]) if len(path.parts) > 1 else Path(".")

    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate

    return project_root / path


def load_metrics(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_cli_config(args: argparse.Namespace) -> dict[str, str]:
    preset = MODEL_PRESETS[args.model_preset]
    return {
        "display_name": args.model_display_name or preset["display_name"],
        "cityscapes_metrics": args.cityscapes_metrics or preset["cityscapes_metrics"],
        "bdd100k_metrics": args.bdd100k_metrics or preset["bdd100k_metrics"],
        "idd_metrics": args.idd_metrics or preset["idd_metrics"],
        "output_name": args.output_name or preset["output_name"],
    }


def extract_per_class_iou(metrics: dict) -> dict[str, float]:
    per_class = {}
    for key, value in metrics.items():
        if key.startswith("IoU."):
            per_class[key.split("IoU.", 1)[1]] = float(value)
    return per_class


def main() -> None:
    args = parse_args()
    project_root = find_project_root()
    config = resolve_cli_config(args)

    city_path = resolve_project_path(config["cityscapes_metrics"], project_root)
    bdd_path = resolve_project_path(config["bdd100k_metrics"], project_root)
    idd_path = resolve_project_path(config["idd_metrics"], project_root)
    output_dir = resolve_project_path(args.output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    missing_paths = [path for path in (city_path, bdd_path, idd_path) if not path.exists()]
    if missing_paths:
        missing_text = "\n".join(f"- {path.as_posix()}" for path in missing_paths)
        raise FileNotFoundError(
            "One or more metrics files do not exist.\n"
            f"Model preset: {args.model_preset}\n"
            "Missing paths:\n"
            f"{missing_text}\n"
            "Pass explicit --cityscapes-metrics / --bdd100k-metrics / --idd-metrics values if your files use different names."
        )

    city_metrics = load_metrics(city_path)
    bdd_metrics = load_metrics(bdd_path)
    idd_metrics = load_metrics(idd_path)

    city_iou = extract_per_class_iou(city_metrics)
    bdd_iou = extract_per_class_iou(bdd_metrics)
    idd_iou = extract_per_class_iou(idd_metrics)

    classes = [
        class_name
        for class_name in city_iou.keys()
        if class_name in bdd_iou and class_name in idd_iou
    ]
    if args.sort_by_cityscapes:
        classes = sorted(classes, key=lambda class_name: city_iou[class_name], reverse=True)

    city_vals = [city_iou[class_name] for class_name in classes]
    bdd_vals = [bdd_iou[class_name] for class_name in classes]
    idd_vals = [idd_iou[class_name] for class_name in classes]

    x = np.arange(len(classes))
    width = 0.26

    fig, (ax_classes, ax_miou) = plt.subplots(
        2,
        1,
        figsize=(24, 13),
        gridspec_kw={"height_ratios": [5.0, 1.5]},
    )

    ax_classes.bar(x - width, city_vals, width, label="Cityscapes", color="#1f77b4")
    ax_classes.bar(x, bdd_vals, width, label="BDD100K", color="#ff7f0e")
    ax_classes.bar(x + width, idd_vals, width, label="IDD", color="#2ca02c")

    ax_classes.set_title(
        f"Pre-trained Cityscapes {config['display_name']}: Per-Class IoU Across Datasets"
    )
    ax_classes.set_ylabel("IoU")
    ax_classes.set_ylim(0.0, 1.0)
    ax_classes.set_xticks(x)
    ax_classes.set_xticklabels(classes, rotation=45, ha="right")
    ax_classes.grid(axis="y", alpha=0.25)
    ax_classes.legend()

    miou_labels = ["Cityscapes", "BDD100K", "IDD"]
    miou_values = [
        float(city_metrics["mIoU"]),
        float(bdd_metrics["mIoU"]),
        float(idd_metrics["mIoU"]),
    ]
    miou_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    miou_x = np.arange(len(miou_labels))
    bars = ax_miou.bar(miou_x, miou_values, color=miou_colors, width=0.6)

    ax_miou.set_title("mIoU Summary")
    ax_miou.set_ylabel("mIoU")
    ax_miou.set_ylim(0.0, 1.0)
    ax_miou.set_xticks(miou_x)
    ax_miou.set_xticklabels(miou_labels)
    ax_miou.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, miou_values):
        ax_miou.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    fig.suptitle(
        f"{config['display_name']} Pre-trained on Cityscapes: Transfer IoU Comparison",
        fontsize=18,
        y=0.98,
    )
    fig.tight_layout()

    output_path = output_dir / config["output_name"]
    fig.savefig(output_path, dpi=220)
    plt.close(fig)

    print(f"Saved comparison figure to: {output_path.as_posix()}")
    print(f"Model preset: {args.model_preset}")
    print(f"Display name: {config['display_name']}")
    print(f"Cityscapes metrics: {city_path.as_posix()}")
    print(f"BDD100K metrics: {bdd_path.as_posix()}")
    print(f"IDD metrics: {idd_path.as_posix()}")
    print(f"Cityscapes mIoU: {city_metrics['mIoU']:.6f}")
    print(f"BDD100K mIoU: {bdd_metrics['mIoU']:.6f}")
    print(f"IDD mIoU: {idd_metrics['mIoU']:.6f}")


if __name__ == "__main__":
    main()
