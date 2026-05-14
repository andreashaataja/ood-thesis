import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CITYSCAPES_19_TRAIN_ID_TO_NAME = {
    0: "road",
    1: "sidewalk",
    2: "building",
    3: "wall",
    4: "fence",
    5: "pole",
    6: "traffic light",
    7: "traffic sign",
    8: "vegetation",
    9: "terrain",
    10: "sky",
    11: "person",
    12: "rider",
    13: "car",
    14: "truck",
    15: "bus",
    16: "train",
    17: "motorcycle",
    18: "bicycle",
}

COMPARABLE_CLASS_IDS = {
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    11,
    12,
    13,
    14,
    15,
    17,
    18,
}


def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "results").is_dir() and (parent / "code").is_dir():
            return parent
    raise RuntimeError("Could not find thesis project root from this script location.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot train-set class occurrence ratios across Cityscapes, BDD100K, and IDD "
            "using a single grouped bar chart."
        )
    )
    parser.add_argument(
        "--cityscapes-csv",
        default="results/statistics/cityscapes_train_class_stats/cityscapes_class_stats.csv",
        help="Path to Cityscapes class stats CSV",
    )
    parser.add_argument(
        "--bdd100k-csv",
        default="results/statistics/bdd100k_train_class_stats/bdd100k_class_stats.csv",
        help="Path to BDD100K class stats CSV",
    )
    parser.add_argument(
        "--idd-csv",
        default="results/statistics/idd-polygons_train_class_stats/idd-polygons_class_stats.csv",
        help="Path to IDD class stats CSV",
    )
    parser.add_argument(
        "--output-dir",
        default="results/figures/class_occurrence_comparison",
        help="Directory to save output figure",
    )
    parser.add_argument(
        "--output-name",
        default="cityscapes_bdd100k_idd_train_class_occurrence_ratio.png",
        help="Output figure name",
    )
    parser.add_argument(
        "--sort-by",
        default="class-id",
        choices=["class-id", "alphabetical", "max-occurrence"],
        help="How to sort class labels on the x-axis",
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


def read_occurrence_ratios(csv_path: Path) -> dict[int, float]:
    ratios: dict[int, float] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_id = int(row["class_id"])
            if class_id in COMPARABLE_CLASS_IDS:
                ratios[class_id] = float(row["image_occurrence_ratio"])
    return ratios


def build_comparable_classes(
    city_ratios: dict[int, float],
    bdd_ratios: dict[int, float],
    idd_ratios: dict[int, float],
    sort_by: str,
) -> list[int]:
    classes = sorted(COMPARABLE_CLASS_IDS)
    if sort_by == "alphabetical":
        classes = sorted(classes, key=lambda c: CITYSCAPES_19_TRAIN_ID_TO_NAME[c])
    if sort_by == "max-occurrence":
        classes = sorted(
            classes,
            key=lambda c: max(
                city_ratios.get(c, 0.0),
                bdd_ratios.get(c, 0.0),
                idd_ratios.get(c, 0.0),
            ),
            reverse=True,
        )
    return classes


def main() -> None:
    args = parse_args()
    project_root = find_project_root()

    city_csv = resolve_project_path(args.cityscapes_csv, project_root)
    bdd_csv = resolve_project_path(args.bdd100k_csv, project_root)
    idd_csv = resolve_project_path(args.idd_csv, project_root)
    output_dir = resolve_project_path(args.output_dir, project_root)

    for path in [city_csv, bdd_csv, idd_csv]:
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path.as_posix()}")

    output_dir.mkdir(parents=True, exist_ok=True)

    city_ratios = read_occurrence_ratios(city_csv)
    bdd_ratios = read_occurrence_ratios(bdd_csv)
    idd_ratios = read_occurrence_ratios(idd_csv)

    class_ids = build_comparable_classes(city_ratios, bdd_ratios, idd_ratios, args.sort_by)
    class_labels = [CITYSCAPES_19_TRAIN_ID_TO_NAME[class_id] for class_id in class_ids]

    city_vals = [city_ratios.get(c, 0.0) for c in class_ids]
    bdd_vals = [bdd_ratios.get(c, 0.0) for c in class_ids]
    idd_vals = [idd_ratios.get(c, 0.0) for c in class_ids]

    x = np.arange(len(class_ids))
    width = 0.28

    fig_width = max(14, len(class_ids) * 0.65)
    plt.figure(figsize=(fig_width, 8))
    plt.bar(x - width, city_vals, width=width, color="blue", label="Cityscapes")
    plt.bar(x, bdd_vals, width=width, color="red", label="BDD100K")
    plt.bar(x + width, idd_vals, width=width, color="orange", label="IDD")

    plt.title("Train-Set Class Occurrence Ratio per Dataset (Comparable Classes)")
    plt.ylabel("Fraction of train images containing class")
    plt.xlabel("Class name")
    plt.xticks(x, class_labels, rotation=70, ha="right")
    plt.ylim(0, 1.05)
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()

    output_path = output_dir / args.output_name
    plt.savefig(output_path, dpi=220)
    plt.close()

    print(f"Total classes shown: {len(class_ids)}")
    print(f"Saved figure to: {output_path.as_posix()}")


if __name__ == "__main__":
    main()
