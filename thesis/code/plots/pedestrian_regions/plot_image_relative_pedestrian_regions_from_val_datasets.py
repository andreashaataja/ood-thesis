import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from PIL import Image


PERSON_LABEL_ID = 24
PERSON_GROUP_ID = 24
BDD_PERSON_TRAIN_ID = 11

LATERAL_BIN_LABELS = ["left", "center", "right"]
DEPTH_BIN_LABELS = ["far", "mid", "near"]

BRIGHT_RED_CMAP = LinearSegmentedColormap.from_list(
    "black_to_red",
    ["#000000", "#330000", "#990000", "#ff0000"],
)

DEFAULT_FAR_TO_MID_THRESHOLD = 0.38
DEFAULT_MID_TO_NEAR_THRESHOLD = 0.58


def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "data").is_dir() and (parent / "code").is_dir():
            return parent
    raise RuntimeError("Could not find thesis project root from this script location.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build image-relative pedestrian heatmaps and 3x3 region matrices for "
            "Cityscapes, BDD100K, and IDD validation sets."
        )
    )
    parser.add_argument("--cityscapes-root", default="data/cityscapes")
    parser.add_argument("--bdd100k-root", default="data/bdd100k")
    parser.add_argument("--idd-root", default="data/idd")
    parser.add_argument(
        "--output-dir",
        default="results/figures/image_relative_pedestrian_regions",
        help="Directory to save per-dataset figures and CSV outputs",
    )
    parser.add_argument("--heatmap-width", type=int, default=180)
    parser.add_argument("--heatmap-height", type=int, default=120)
    parser.add_argument("--gamma", type=float, default=0.55)
    parser.add_argument(
        "--far-to-mid-threshold",
        type=float,
        default=DEFAULT_FAR_TO_MID_THRESHOLD,
        help="Depth threshold where far ends and mid begins in normalized image y",
    )
    parser.add_argument(
        "--mid-to-near-threshold",
        type=float,
        default=DEFAULT_MID_TO_NEAR_THRESHOLD,
        help="Depth threshold where mid ends and near begins in normalized image y",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cityscapes", "bdd100k", "idd"],
        choices=["cityscapes", "bdd100k", "idd"],
        help="Datasets to process",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional per-dataset file limit for debugging",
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


def assign_lateral_region(image_x_norm: float) -> str:
    if image_x_norm < (1.0 / 3.0):
        return "left"
    if image_x_norm < (2.0 / 3.0):
        return "center"
    return "right"


def assign_depth_region(
    depth_norm: float,
    far_to_mid_threshold: float,
    mid_to_near_threshold: float,
) -> str:
    if depth_norm < far_to_mid_threshold:
        return "far"
    if depth_norm < mid_to_near_threshold:
        return "mid"
    return "near"


def splat_point_bilinear(grid: np.ndarray, x: float, y: float) -> None:
    x = float(np.clip(x, 0.0, grid.shape[1] - 1))
    y = float(np.clip(y, 0.0, grid.shape[0] - 1))

    x0 = int(np.floor(x))
    y0 = int(np.floor(y))
    x1 = min(x0 + 1, grid.shape[1] - 1)
    y1 = min(y0 + 1, grid.shape[0] - 1)

    dx = x - x0
    dy = y - y0

    grid[y0, x0] += (1.0 - dx) * (1.0 - dy)
    grid[y0, x1] += dx * (1.0 - dy)
    grid[y1, x0] += (1.0 - dx) * dy
    grid[y1, x1] += dx * dy


def normalize_unit_to_heatmap(value: float, size: int) -> float:
    clipped = np.clip(value, 0.0, 1.0)
    return float(clipped * (size - 1))


def extract_cityscapes_entries(cityscapes_root: Path, max_files: int | None) -> list[dict]:
    gt_root = cityscapes_root / "gtFine_trainvaltest" / "gtFine" / "val"
    polygon_files = sorted(gt_root.rglob("*_gtFine_polygons.json"))
    if max_files is not None:
        polygon_files = polygon_files[:max_files]

    rows = []
    for polygon_path in polygon_files:
        stem = polygon_path.name.replace("_gtFine_polygons.json", "")
        instance_path = polygon_path.with_name(f"{stem}_gtFine_instanceIds.png")
        if not instance_path.exists():
            continue

        payload = json.loads(polygon_path.read_text(encoding="utf-8"))
        image_width = int(payload["imgWidth"])
        image_height = int(payload["imgHeight"])
        instance_ids = np.array(Image.open(instance_path), dtype=np.int32)

        unique_ids = np.unique(instance_ids)
        for instance_id in unique_ids.tolist():
            class_id = int(instance_id // 1000) if instance_id >= 1000 else int(instance_id)
            if class_id != PERSON_LABEL_ID:
                continue

            mask = instance_ids == instance_id
            ys, xs = np.where(mask)
            if ys.size == 0:
                continue

            foot_y = int(np.max(ys))
            bottom_xs = xs[ys == foot_y]
            foot_x = float(np.mean(bottom_xs))

            rows.append(
                {
                    "scene": stem,
                    "source": "instance",
                    "instance_id": int(instance_id),
                    "is_group_region": int(instance_id) == PERSON_GROUP_ID,
                    "polygon_index": None,
                    "polygon_vertices": None,
                    "polygon_match_distance_px": None,
                    "bbox_x_min": int(np.min(xs)),
                    "bbox_y_min": int(np.min(ys)),
                    "bbox_x_max": int(np.max(xs)),
                    "bbox_y_max": int(np.max(ys)),
                    "mask_area_px": int(mask.sum()),
                    "foot_x_px": foot_x,
                    "foot_y_px": foot_y,
                    "image_width_px": image_width,
                    "image_height_px": image_height,
                }
            )

    return rows


def _extract_connected_components(binary_mask: np.ndarray) -> list[dict]:
    height, width = binary_mask.shape
    visited = np.zeros_like(binary_mask, dtype=bool)
    components = []

    for start_y, start_x in np.argwhere(binary_mask):
        if visited[start_y, start_x]:
            continue

        stack = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        coords_y = []
        coords_x = []

        while stack:
            y, x = stack.pop()
            coords_y.append(y)
            coords_x.append(x)

            y0 = max(y - 1, 0)
            y1 = min(y + 1, height - 1)
            x0 = max(x - 1, 0)
            x1 = min(x + 1, width - 1)

            for ny in range(y0, y1 + 1):
                for nx in range(x0, x1 + 1):
                    if visited[ny, nx] or not binary_mask[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    stack.append((ny, nx))

        ys = np.asarray(coords_y, dtype=np.int32)
        xs = np.asarray(coords_x, dtype=np.int32)
        foot_y = int(np.max(ys))
        foot_x = float(np.mean(xs[ys == foot_y]))
        components.append(
            {
                "bbox_x_min": int(np.min(xs)),
                "bbox_y_min": int(np.min(ys)),
                "bbox_x_max": int(np.max(xs)),
                "bbox_y_max": int(np.max(ys)),
                "mask_area_px": int(len(xs)),
                "foot_x_px": foot_x,
                "foot_y_px": foot_y,
            }
        )

    return components


def extract_bdd100k_entries(bdd_root: Path, max_files: int | None) -> list[dict]:
    mask_root = bdd_root / "bdd100k_seg_maps" / "labels" / "val"
    mask_files = sorted(mask_root.glob("*_train_id.png"))
    if max_files is not None:
        mask_files = mask_files[:max_files]

    rows = []
    for mask_path in mask_files:
        mask = np.array(Image.open(mask_path), dtype=np.uint8)
        image_height, image_width = mask.shape
        person_mask = mask == BDD_PERSON_TRAIN_ID
        if not np.any(person_mask):
            continue

        scene_name = mask_path.name.replace("_train_id.png", "")
        for component_idx, component in enumerate(_extract_connected_components(person_mask)):
            rows.append(
                {
                    "scene": scene_name,
                    "source": "connected_component",
                    "instance_id": component_idx,
                    "is_group_region": None,
                    "polygon_index": None,
                    "polygon_vertices": None,
                    "polygon_match_distance_px": None,
                    "bbox_x_min": component["bbox_x_min"],
                    "bbox_y_min": component["bbox_y_min"],
                    "bbox_x_max": component["bbox_x_max"],
                    "bbox_y_max": component["bbox_y_max"],
                    "mask_area_px": component["mask_area_px"],
                    "foot_x_px": component["foot_x_px"],
                    "foot_y_px": component["foot_y_px"],
                    "image_width_px": image_width,
                    "image_height_px": image_height,
                }
            )

    return rows


def _normalize_idd_label(label: str) -> str:
    return " ".join(label.strip().lower().split())


def is_idd_person_label(label: str) -> bool:
    norm = _normalize_idd_label(label)
    return norm == "person" or norm == "pedestrian" or "pedestrian" in norm


def extract_idd_entries(idd_root: Path, max_files: int | None) -> list[dict]:
    json_root = idd_root / "IDD_Segmentation" / "gtFine" / "val"
    json_files = sorted(json_root.rglob("*_gtFine_polygons.json"))
    if max_files is not None:
        json_files = json_files[:max_files]

    rows = []
    for json_path in json_files:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        image_width = int(payload["imgWidth"])
        image_height = int(payload["imgHeight"])
        scene_name = json_path.name.replace("_gtFine_polygons.json", "")

        for polygon_idx, obj in enumerate(payload.get("objects", [])):
            if obj.get("deleted", 0):
                continue
            if not is_idd_person_label(obj.get("label", "")):
                continue

            points = np.asarray(obj.get("polygon", []), dtype=np.float32)
            if points.ndim != 2 or len(points) < 3:
                continue

            foot_y = float(np.max(points[:, 1]))
            foot_x = float(np.mean(points[points[:, 1] == foot_y, 0]))

            rows.append(
                {
                    "scene": scene_name,
                    "source": "polygon",
                    "instance_id": None,
                    "is_group_region": None,
                    "polygon_index": polygon_idx,
                    "polygon_vertices": int(len(points)),
                    "polygon_match_distance_px": None,
                    "bbox_x_min": float(np.min(points[:, 0])),
                    "bbox_y_min": float(np.min(points[:, 1])),
                    "bbox_x_max": float(np.max(points[:, 0])),
                    "bbox_y_max": float(np.max(points[:, 1])),
                    "mask_area_px": None,
                    "foot_x_px": foot_x,
                    "foot_y_px": foot_y,
                    "image_width_px": image_width,
                    "image_height_px": image_height,
                }
            )

    return rows


def normalize_entries(
    entries: list[dict],
    heatmap_width: int,
    heatmap_height: int,
    far_to_mid_threshold: float,
    mid_to_near_threshold: float,
) -> tuple[list[dict], np.ndarray]:
    heatmap = np.zeros((heatmap_height, heatmap_width), dtype=np.float32)
    rows = []

    for entry in entries:
        width_denominator = max(float(entry["image_width_px"]) - 1.0, 1.0)
        height_denominator = max(float(entry["image_height_px"]) - 1.0, 1.0)
        foot_x = float(np.clip(entry["foot_x_px"], 0.0, width_denominator))
        foot_y = float(np.clip(entry["foot_y_px"], 0.0, height_denominator))

        image_x_norm = foot_x / width_denominator
        depth_norm = foot_y / height_denominator
        heatmap_x = normalize_unit_to_heatmap(image_x_norm, heatmap.shape[1])
        heatmap_y = normalize_unit_to_heatmap(depth_norm, heatmap.shape[0])
        splat_point_bilinear(heatmap, heatmap_x, heatmap_y)

        row = dict(entry)
        row.update(
            {
                "foot_x_px": foot_x,
                "foot_y_px": foot_y,
                "image_x_norm_left0_right1": image_x_norm,
                "depth_norm_far0_near1": depth_norm,
                "lateral_region": assign_lateral_region(image_x_norm),
                "depth_region": assign_depth_region(
                    depth_norm,
                    far_to_mid_threshold=far_to_mid_threshold,
                    mid_to_near_threshold=mid_to_near_threshold,
                ),
                "heatmap_x": heatmap_x,
                "heatmap_y": heatmap_y,
            }
        )
        rows.append(row)

    return rows, heatmap


def save_heatmap_figure(
    heatmap: np.ndarray,
    output_path: Path,
    title: str,
    gamma: float,
    far_to_mid_threshold: float,
    mid_to_near_threshold: float,
) -> None:
    plt.figure(figsize=(10, 6))

    vmax = float(np.max(heatmap))
    if vmax <= 0:
        image = plt.imshow(
            heatmap,
            cmap=BRIGHT_RED_CMAP,
            origin="lower",
            aspect="auto",
            extent=[0.0, 1.0, 0.0, 1.0],
            vmin=0.0,
            vmax=1.0,
        )
    else:
        image = plt.imshow(
            heatmap,
            cmap=BRIGHT_RED_CMAP,
            origin="lower",
            aspect="auto",
            extent=[0.0, 1.0, 0.0, 1.0],
            norm=PowerNorm(gamma=max(gamma, 1e-6), vmin=0.0, vmax=vmax),
        )

    plt.axvline(1.0 / 3.0, color="white", linestyle="--", linewidth=1.0, alpha=0.45)
    plt.axvline(2.0 / 3.0, color="white", linestyle="--", linewidth=1.0, alpha=0.45)
    plt.axhline(far_to_mid_threshold, color="white", linestyle="--", linewidth=1.0, alpha=0.35)
    plt.axhline(mid_to_near_threshold, color="white", linestyle="--", linewidth=1.0, alpha=0.35)
    plt.colorbar(image, label="Pedestrian instance density")
    plt.title(title)
    plt.xlabel("Horizontal image position (left=0, right=1)")
    plt.ylabel("Vertical image position (far/top=0, near/bottom=1)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_normalized_scatter_plot(
    rows: list[dict],
    output_path: Path,
    title: str,
    far_to_mid_threshold: float,
    mid_to_near_threshold: float,
) -> None:
    xs = np.array([float(row["image_x_norm_left0_right1"]) for row in rows], dtype=np.float32)
    ys = np.array([float(row["depth_norm_far0_near1"]) for row in rows], dtype=np.float32)

    plt.figure(figsize=(9, 6))
    if xs.size > 0:
        plt.scatter(xs, ys, s=10, alpha=0.25, c="#4cc9f0", linewidths=0)
    plt.axvline(1.0 / 3.0, color="white", linestyle="--", linewidth=1.0, alpha=0.45)
    plt.axvline(2.0 / 3.0, color="white", linestyle="--", linewidth=1.0, alpha=0.45)
    plt.axhline(far_to_mid_threshold, color="white", linestyle="--", linewidth=1.0, alpha=0.35)
    plt.axhline(mid_to_near_threshold, color="white", linestyle="--", linewidth=1.0, alpha=0.35)
    plt.xlim(0.0, 1.0)
    plt.ylim(0.0, 1.0)
    plt.xlabel("Horizontal image position (left=0, right=1)")
    plt.ylabel("Vertical image position (far/top=0, near/bottom=1)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_histogram_x(rows: list[dict], output_path: Path, title: str) -> None:
    xs = np.array([float(row["image_x_norm_left0_right1"]) for row in rows], dtype=np.float32)
    plt.figure(figsize=(9, 4.8))
    plt.hist(xs, bins=60, color="#ff7f0e", alpha=0.9, range=(0.0, 1.0))
    plt.axvline(1.0 / 3.0, color="black", linestyle="--", linewidth=1.0)
    plt.axvline(2.0 / 3.0, color="black", linestyle="--", linewidth=1.0)
    plt.xlabel("Horizontal image position (left=0, right=1)")
    plt.ylabel("Pedestrian instances")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_histogram_y(
    rows: list[dict],
    output_path: Path,
    title: str,
    far_to_mid_threshold: float,
    mid_to_near_threshold: float,
) -> None:
    ys = np.array([float(row["depth_norm_far0_near1"]) for row in rows], dtype=np.float32)
    plt.figure(figsize=(9, 4.8))
    plt.hist(ys, bins=60, color="#2ca02c", alpha=0.9, range=(0.0, 1.0))
    plt.axvline(far_to_mid_threshold, color="black", linestyle="--", linewidth=1.0)
    plt.axvline(mid_to_near_threshold, color="black", linestyle="--", linewidth=1.0)
    plt.xlabel("Vertical image position (far/top=0, near/bottom=1)")
    plt.ylabel("Pedestrian instances")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_region_bar_charts(rows: list[dict], output_path: Path, title: str) -> None:
    lateral_counts = {label: 0 for label in LATERAL_BIN_LABELS}
    depth_counts = {label: 0 for label in DEPTH_BIN_LABELS}

    for row in rows:
        lateral_counts[row["lateral_region"]] += 1
        depth_counts[row["depth_region"]] += 1

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].bar(
        LATERAL_BIN_LABELS,
        [lateral_counts[label] for label in LATERAL_BIN_LABELS],
        color=["#1f77b4", "#ff7f0e", "#2ca02c"],
    )
    axes[0].set_title("Left / Center / Right")
    axes[0].set_xlabel("Image-relative lateral bin")
    axes[0].set_ylabel("Pedestrian instances")

    axes[1].bar(
        DEPTH_BIN_LABELS,
        [depth_counts[label] for label in DEPTH_BIN_LABELS],
        color=["#9467bd", "#8c564b", "#d62728"],
    )
    axes[1].set_title("Far / Mid / Near")
    axes[1].set_xlabel("Image-relative depth bin")
    axes[1].set_ylabel("Pedestrian instances")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def save_joint_region_matrix(rows: list[dict], output_path: Path, title: str) -> np.ndarray:
    matrix = np.zeros((len(DEPTH_BIN_LABELS), len(LATERAL_BIN_LABELS)), dtype=np.float32)
    depth_index = {label: idx for idx, label in enumerate(DEPTH_BIN_LABELS)}
    lateral_index = {label: idx for idx, label in enumerate(LATERAL_BIN_LABELS)}

    for row in rows:
        matrix[depth_index[row["depth_region"]], lateral_index[row["lateral_region"]]] += 1.0

    plt.figure(figsize=(6.2, 4.8))
    image = plt.imshow(matrix, cmap="magma", aspect="auto")
    plt.colorbar(image, label="Pedestrian instances")
    plt.xticks(np.arange(len(LATERAL_BIN_LABELS)), LATERAL_BIN_LABELS)
    plt.yticks(np.arange(len(DEPTH_BIN_LABELS)), DEPTH_BIN_LABELS)
    plt.xlabel("Lateral bin")
    plt.ylabel("Depth bin")
    plt.title(title)

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            plt.text(
                col_idx,
                row_idx,
                int(matrix[row_idx, col_idx]),
                ha="center",
                va="center",
                color="white",
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()
    return matrix


def write_csv(rows: list[dict], output_path: Path) -> None:
    fieldnames = [
        "scene",
        "source",
        "instance_id",
        "is_group_region",
        "polygon_index",
        "polygon_vertices",
        "polygon_match_distance_px",
        "bbox_x_min",
        "bbox_y_min",
        "bbox_x_max",
        "bbox_y_max",
        "mask_area_px",
        "foot_x_px",
        "foot_y_px",
        "image_width_px",
        "image_height_px",
        "image_x_norm_left0_right1",
        "depth_norm_far0_near1",
        "lateral_region",
        "depth_region",
        "heatmap_x",
        "heatmap_y",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def process_dataset(
    dataset_name: str,
    entries: list[dict],
    output_dir: Path,
    gamma: float,
    heatmap_width: int,
    heatmap_height: int,
    far_to_mid_threshold: float,
    mid_to_near_threshold: float,
) -> None:
    if not entries:
        print(f"[{dataset_name}] no pedestrian entries found; skipping output generation")
        return

    rows, heatmap = normalize_entries(
        entries,
        heatmap_width=heatmap_width,
        heatmap_height=heatmap_height,
        far_to_mid_threshold=far_to_mid_threshold,
        mid_to_near_threshold=mid_to_near_threshold,
    )

    csv_path = output_dir / f"{dataset_name}_val_image_relative_pedestrian_positions.csv"
    heatmap_path = output_dir / f"{dataset_name}_val_image_relative_pedestrian_heatmap.png"
    bars_path = output_dir / f"{dataset_name}_val_image_relative_left_center_right_near_mid_far.png"
    joint_path = output_dir / f"{dataset_name}_val_image_relative_region_matrix.png"
    scatter_path = output_dir / f"{dataset_name}_val_image_relative_normalized_scatter.png"
    x_hist_path = output_dir / f"{dataset_name}_val_image_relative_histogram_x.png"
    y_hist_path = output_dir / f"{dataset_name}_val_image_relative_histogram_y.png"

    write_csv(rows, csv_path)
    save_heatmap_figure(
        heatmap,
        heatmap_path,
        f"{dataset_name.upper()}: Image-Relative Pedestrian Heatmap",
        gamma,
        far_to_mid_threshold=far_to_mid_threshold,
        mid_to_near_threshold=mid_to_near_threshold,
    )
    save_normalized_scatter_plot(
        rows,
        scatter_path,
        f"{dataset_name.upper()}: Image-Relative Pedestrian Scatter",
        far_to_mid_threshold=far_to_mid_threshold,
        mid_to_near_threshold=mid_to_near_threshold,
    )
    save_histogram_x(rows, x_hist_path, f"{dataset_name.upper()}: Horizontal Position Histogram")
    save_histogram_y(
        rows,
        y_hist_path,
        f"{dataset_name.upper()}: Vertical Position Histogram",
        far_to_mid_threshold=far_to_mid_threshold,
        mid_to_near_threshold=mid_to_near_threshold,
    )
    save_region_bar_charts(rows, bars_path, f"{dataset_name.upper()}: Pedestrian Distribution in Image Coordinates")
    matrix = save_joint_region_matrix(rows, joint_path, f"{dataset_name.upper()} Image-Relative Pedestrian Region Matrix")

    x_values = np.array([float(row["image_x_norm_left0_right1"]) for row in rows], dtype=np.float32)
    y_values = np.array([float(row["depth_norm_far0_near1"]) for row in rows], dtype=np.float32)

    print(f"[{dataset_name}] pedestrian rows: {len(rows)}")
    print(
        f"[{dataset_name}] horizontal min/max/mean: "
        f"{x_values.min():.6f} / {x_values.max():.6f} / {x_values.mean():.6f}"
    )
    print(
        f"[{dataset_name}] vertical min/max/mean: "
        f"{y_values.min():.6f} / {y_values.max():.6f} / {y_values.mean():.6f}"
    )
    print(
        f"[{dataset_name}] depth thresholds (far/mid, mid/near): "
        f"{far_to_mid_threshold:.2f}, {mid_to_near_threshold:.2f}"
    )
    print(f"[{dataset_name}] region matrix:")
    for depth_idx, depth_label in enumerate(DEPTH_BIN_LABELS):
        counts = [int(matrix[depth_idx, lat_idx]) for lat_idx in range(len(LATERAL_BIN_LABELS))]
        print(f"  {depth_label}: {counts}")
    print(f"[{dataset_name}] saved CSV: {csv_path.as_posix()}")
    print(f"[{dataset_name}] saved matrix: {joint_path.as_posix()}")


def main() -> None:
    args = parse_args()
    project_root = find_project_root()

    cityscapes_root = resolve_project_path(args.cityscapes_root, project_root)
    bdd_root = resolve_project_path(args.bdd100k_root, project_root)
    idd_root = resolve_project_path(args.idd_root, project_root)
    output_dir = resolve_project_path(args.output_dir, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not (0.0 <= args.far_to_mid_threshold < args.mid_to_near_threshold <= 1.0):
        raise ValueError("Depth thresholds must satisfy 0.0 <= far_to_mid < mid_to_near <= 1.0")

    if "cityscapes" in args.datasets:
        city_entries = extract_cityscapes_entries(cityscapes_root, args.max_files)
        process_dataset(
            "cityscapes",
            city_entries,
            output_dir,
            gamma=args.gamma,
            heatmap_width=args.heatmap_width,
            heatmap_height=args.heatmap_height,
            far_to_mid_threshold=args.far_to_mid_threshold,
            mid_to_near_threshold=args.mid_to_near_threshold,
        )

    if "bdd100k" in args.datasets:
        bdd_entries = extract_bdd100k_entries(bdd_root, args.max_files)
        process_dataset(
            "bdd100k",
            bdd_entries,
            output_dir,
            gamma=args.gamma,
            heatmap_width=args.heatmap_width,
            heatmap_height=args.heatmap_height,
            far_to_mid_threshold=args.far_to_mid_threshold,
            mid_to_near_threshold=args.mid_to_near_threshold,
        )

    if "idd" in args.datasets:
        idd_entries = extract_idd_entries(idd_root, args.max_files)
        process_dataset(
            "idd",
            idd_entries,
            output_dir,
            gamma=args.gamma,
            heatmap_width=args.heatmap_width,
            heatmap_height=args.heatmap_height,
            far_to_mid_threshold=args.far_to_mid_threshold,
            mid_to_near_threshold=args.mid_to_near_threshold,
        )


if __name__ == "__main__":
    main()
