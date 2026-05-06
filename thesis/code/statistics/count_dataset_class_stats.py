import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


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


def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir() and (parent / "code").is_dir():
            return parent
    raise RuntimeError("Could not find thesis project root from this script location.")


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count class occurrence and pixel coverage for segmentation datasets "
            "without modifying the dataset folders."
        )
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["cityscapes", "bdd100k", "idd-polygons"],
        help="Dataset mode",
    )
    parser.add_argument(
        "--input-root",
        default=None,
        help="Root directory of masks (cityscapes/bdd100k) or polygon JSON files (idd-polygons)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write output files",
    )
    parser.add_argument(
        "--ignore-id",
        type=int,
        default=255,
        help="Ignore label ID for mask datasets",
    )
    return parser.parse_args()


def default_input_root_for(dataset: str) -> str:
    if dataset == "cityscapes":
        return "data/cityscapes/gtFine_trainvaltest/gtFineTrainIds/val"
    if dataset == "bdd100k":
        return "data/bdd100k/bdd100k_seg_maps/labels/val"
    return "data/idd/idd-segmentation/IDD_Segmentation/gtFine/val"


def default_output_dir_for(dataset: str) -> str:
    return f"results/statistics/{dataset}_class_stats"


def collect_files(input_root: Path, dataset: str) -> list[Path]:
    if dataset == "cityscapes":
        files = sorted(input_root.rglob("*_labelTrainIds.png"))
    elif dataset == "bdd100k":
        files = sorted(input_root.rglob("*_train_id.png"))
    else:
        files = sorted(input_root.rglob("*_gtFine_polygons.json"))

    if not files:
        raise FileNotFoundError(f"No files found under: {input_root.as_posix()}")
    return files


def ensure_all_classes_present(rows: list[dict], class_id_to_name: dict[int, str]) -> list[dict]:
    row_by_id = {row["class_id"]: row for row in rows}
    for class_id, class_name in class_id_to_name.items():
        if class_id not in row_by_id:
            rows.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "image_occurrence_count": 0,
                    "image_occurrence_ratio": 0.0,
                    "pixel_count": 0,
                    "pixel_ratio_all_pixels": 0.0,
                    "pixel_ratio_non_ignored": 0.0,
                }
            )
    return sorted(rows, key=lambda r: r["class_id"])


def compute_stats_from_masks(
    files: list[Path],
    class_id_to_name: dict[int, str],
    ignore_id: int,
) -> dict:
    pixel_count_by_class = {class_id: 0 for class_id in class_id_to_name}
    images_with_class = {class_id: 0 for class_id in class_id_to_name}

    total_pixels_all_images = 0
    total_non_ignored_pixels = 0

    for mask_path in files:
        mask = np.array(Image.open(mask_path), dtype=np.uint8)
        total_pixels_all_images += int(mask.size)

        valid_pixels = mask[mask != ignore_id]
        total_non_ignored_pixels += int(valid_pixels.size)

        unique_ids, counts = np.unique(mask, return_counts=True)
        count_map = dict(zip(unique_ids.tolist(), counts.tolist()))

        for class_id in class_id_to_name:
            class_pixels = int(count_map.get(class_id, 0))
            pixel_count_by_class[class_id] += class_pixels
            if class_pixels > 0:
                images_with_class[class_id] += 1

    num_images = len(files)
    rows = []
    for class_id, class_name in class_id_to_name.items():
        class_pixels = pixel_count_by_class[class_id]
        class_images = images_with_class[class_id]

        rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "image_occurrence_count": class_images,
                "image_occurrence_ratio": class_images / num_images,
                "pixel_count": class_pixels,
                "pixel_ratio_all_pixels": class_pixels / total_pixels_all_images,
                "pixel_ratio_non_ignored": (
                    class_pixels / total_non_ignored_pixels
                    if total_non_ignored_pixels > 0
                    else 0.0
                ),
            }
        )

    rows = ensure_all_classes_present(rows, class_id_to_name)
    return {
        "num_images": num_images,
        "ignore_id": ignore_id,
        "total_pixels_all_images": total_pixels_all_images,
        "total_non_ignored_pixels": total_non_ignored_pixels,
        "classes": rows,
    }


def _normalize_label(label: str) -> str:
    return " ".join(label.strip().lower().split())


def build_idd_label_map(files: list[Path]) -> dict[str, int]:
    labels = set()
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        for obj in payload.get("objects", []):
            if obj.get("deleted", 0):
                continue
            label = obj.get("label", "")
            if label:
                labels.add(_normalize_label(label))

    sorted_labels = sorted(labels)
    return {label: idx for idx, label in enumerate(sorted_labels)}


def polygons_to_mask(
    polygon_json: dict,
    label_to_id: dict[str, int],
    ignore_id: int,
) -> np.ndarray:
    height = int(polygon_json["imgHeight"])
    width = int(polygon_json["imgWidth"])

    canvas = Image.new("L", (width, height), color=ignore_id)
    drawer = ImageDraw.Draw(canvas)

    # Draw polygons in file order to mimic annotation overlay precedence.
    for obj in polygon_json.get("objects", []):
        if obj.get("deleted", 0):
            continue

        label = _normalize_label(obj.get("label", ""))
        if label not in label_to_id:
            continue

        polygon = obj.get("polygon", [])
        if len(polygon) < 3:
            continue

        points = [(float(x), float(y)) for x, y in polygon]
        drawer.polygon(points, fill=int(label_to_id[label]))

    return np.array(canvas, dtype=np.uint8)


def compute_stats_from_idd_polygons(files: list[Path], ignore_id: int) -> dict:
    label_to_id = build_idd_label_map(files)
    class_id_to_name = {class_id: label for label, class_id in label_to_id.items()}

    pixel_count_by_class = {class_id: 0 for class_id in class_id_to_name}
    images_with_class = {class_id: 0 for class_id in class_id_to_name}

    total_pixels_all_images = 0
    total_non_ignored_pixels = 0

    for json_path in files:
        with json_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        mask = polygons_to_mask(payload, label_to_id, ignore_id)
        total_pixels_all_images += int(mask.size)

        valid_pixels = mask[mask != ignore_id]
        total_non_ignored_pixels += int(valid_pixels.size)

        unique_ids, counts = np.unique(mask, return_counts=True)
        count_map = dict(zip(unique_ids.tolist(), counts.tolist()))

        for class_id in class_id_to_name:
            class_pixels = int(count_map.get(class_id, 0))
            pixel_count_by_class[class_id] += class_pixels
            if class_pixels > 0:
                images_with_class[class_id] += 1

    num_images = len(files)
    rows = []
    for class_id in sorted(class_id_to_name):
        class_pixels = pixel_count_by_class[class_id]
        class_images = images_with_class[class_id]

        rows.append(
            {
                "class_id": class_id,
                "class_name": class_id_to_name[class_id],
                "image_occurrence_count": class_images,
                "image_occurrence_ratio": class_images / num_images,
                "pixel_count": class_pixels,
                "pixel_ratio_all_pixels": class_pixels / total_pixels_all_images,
                "pixel_ratio_non_ignored": (
                    class_pixels / total_non_ignored_pixels
                    if total_non_ignored_pixels > 0
                    else 0.0
                ),
            }
        )

    return {
        "num_images": num_images,
        "ignore_id": ignore_id,
        "total_pixels_all_images": total_pixels_all_images,
        "total_non_ignored_pixels": total_non_ignored_pixels,
        "classes": rows,
    }


def write_outputs(stats: dict, output_dir: Path, dataset: str, source_root: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / f"{dataset}_class_stats.json"
    csv_path = output_dir / f"{dataset}_class_stats.csv"

    payload = {
        "dataset": dataset,
        "source_root": source_root.as_posix(),
        **stats,
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "class_id",
                "class_name",
                "image_occurrence_count",
                "image_occurrence_ratio",
                "pixel_count",
                "pixel_ratio_all_pixels",
                "pixel_ratio_non_ignored",
            ],
        )
        writer.writeheader()
        writer.writerows(stats["classes"])


def main() -> None:
    args = parse_args()
    project_root = find_project_root()

    input_root_raw = args.input_root or default_input_root_for(args.dataset)
    output_dir_raw = args.output_dir or default_output_dir_for(args.dataset)

    input_root = resolve_project_path(input_root_raw, project_root)
    output_dir = resolve_project_path(output_dir_raw, project_root)

    files = collect_files(input_root, args.dataset)

    if args.dataset in {"cityscapes", "bdd100k"}:
        stats = compute_stats_from_masks(
            files=files,
            class_id_to_name=CITYSCAPES_19_TRAIN_ID_TO_NAME,
            ignore_id=args.ignore_id,
        )
    else:
        stats = compute_stats_from_idd_polygons(files=files, ignore_id=args.ignore_id)

    write_outputs(
        stats=stats,
        output_dir=output_dir,
        dataset=args.dataset,
        source_root=input_root,
    )

    print(f"Dataset: {args.dataset}")
    print(f"Processed files: {stats['num_images']}")
    print(f"Saved JSON: {(output_dir / f'{args.dataset}_class_stats.json').as_posix()}")
    print(f"Saved CSV: {(output_dir / f'{args.dataset}_class_stats.csv').as_posix()}")


if __name__ == "__main__":
    main()
