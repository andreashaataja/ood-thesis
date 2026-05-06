import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "results").is_dir() and (parent / "code").is_dir():
            return parent
    raise RuntimeError("Could not find thesis project root from this script location.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot class occurrence counts across Cityscapes, BDD100K, and IDD "
            "using a single grouped bar chart."
        )
    )
    parser.add_argument(
        "--cityscapes-csv",
        default="results/statistics/cityscapes_class_stats/cityscapes_class_stats.csv",
        help="Path to Cityscapes class stats CSV",
    )
    parser.add_argument(
        "--bdd100k-csv",
        default="results/statistics/bdd100k_class_stats/bdd100k_class_stats.csv",
        help="Path to BDD100K class stats CSV",
    )
    parser.add_argument(
        "--idd-csv",
        default="results/statistics/idd-polygons_class_stats/idd-polygons_class_stats.csv",
        help="Path to IDD class stats CSV",
    )
    parser.add_argument(
        "--output-dir",
        default="results/figures/class_occurrence_comparison",
        help="Directory to save output figure",
    )
    parser.add_argument(
        "--output-name",
        default="cityscapes_bdd100k_idd_class_occurrence_count.png",
        help="Output figure name",
    )
    parser.add_argument(
        "--sort-by",
        default="alphabetical",
        choices=["alphabetical", "max-occurrence"],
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


def read_occurrence_counts(csv_path: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            class_name = row["class_name"].strip()
            counts[class_name] = int(float(row["image_occurrence_count"]))
    return counts


def build_union_classes(
    city_counts: dict[str, int],
    bdd_counts: dict[str, int],
    idd_counts: dict[str, int],
    sort_by: str,
) -> list[str]:
    classes = sorted(set(city_counts) | set(bdd_counts) | set(idd_counts))
    if sort_by == "max-occurrence":
        classes = sorted(
            classes,
            key=lambda c: max(
                city_counts.get(c, 0),
                bdd_counts.get(c, 0),
                idd_counts.get(c, 0),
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

    city_counts = read_occurrence_counts(city_csv)
    bdd_counts = read_occurrence_counts(bdd_csv)
    idd_counts = read_occurrence_counts(idd_csv)

    classes = build_union_classes(city_counts, bdd_counts, idd_counts, args.sort_by)

    city_vals = [city_counts.get(c, 0) for c in classes]
    bdd_vals = [bdd_counts.get(c, 0) for c in classes]
    idd_vals = [idd_counts.get(c, 0) for c in classes]

    x = np.arange(len(classes))
    width = 0.28

    fig_width = max(20, len(classes) * 0.55)
    plt.figure(figsize=(fig_width, 8))
    plt.bar(x - width, city_vals, width=width, color="blue", label="Cityscapes")
    plt.bar(x, bdd_vals, width=width, color="red", label="BDD100K")
    plt.bar(x + width, idd_vals, width=width, color="orange", label="IDD")

    plt.title("Class Occurrence Count per Dataset (All Classes)")
    plt.ylabel("Image occurrence count")
    plt.xlabel("Class name")
    plt.xticks(x, classes, rotation=70, ha="right")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()

    output_path = output_dir / args.output_name
    plt.savefig(output_path, dpi=220)
    plt.close()

    print(f"Total classes shown: {len(classes)}")
    print(f"Saved figure to: {output_path.as_posix()}")


if __name__ == "__main__":
    main()
