from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.runner.checkpoint import load_checkpoint


def find_project_root() -> Path:
	for parent in Path(__file__).resolve().parents:
		if (parent / "configs").is_dir() and (parent / "code").is_dir():
			return parent
	raise RuntimeError("Could not find thesis project root from this script location.")


def resolve_project_path(raw_path: str | Path, project_root: Path) -> Path:
	path = Path(raw_path)
	if path.is_absolute():
		return path

	if path.parts and path.parts[0].lower() == project_root.name.lower():
		path = Path(*path.parts[1:]) if len(path.parts) > 1 else Path(".")

	cwd_candidate = Path.cwd() / path
	if cwd_candidate.exists():
		return cwd_candidate

	return project_root / path


CITYSCAPES_DATA_ROOT = Path("data/cityscapes")
BDD100K_DATA_ROOT = Path("data/bdd100k")
IDD_DATA_ROOT = Path("data/idd")
OUTPUT_DIR = Path("results/statistics")

MODEL_PRESETS = {
	# Each model points to dataset-specific config files plus one checkpoint.
	"deeplabv3plus": {
		"configs": {
			"cityscapes": Path("configs/DeepLabV3+/deeplabv3plus_r50-d8_4xb2-80k_cityscapes-512x1024.py"),
			"bdd100k": Path("configs/DeepLabV3+/deeplabv3plus_r50-d8_4xb2-80k_bdd100k-512x1024.py"),
			"idd": Path("configs/DeepLabV3+/deeplabv3plus_r50-d8_4xb2-80k_idd-512x1024.py"),
		},
		"checkpoint": Path("checkpoints/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth"),
	},
	"segformer": {
		"configs": {
			"cityscapes": Path("configs/SegFormer/segformer_mit-b5_8xb1-160k_cityscapes-1024x1024.py"),
			"bdd100k": Path("configs/SegFormer/segformer_mit-b5_8xb1-160k_bdd100k-1024x1024.py"),
			"idd": Path("configs/SegFormer/segformer_mit-b5_8xb1-160k_idd-1024x1024.py"),
		},
		"checkpoint": Path("checkpoints/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth"),
	},
}

# Shared 19-class Cityscapes label names used across the project.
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

# The comparison set excludes terrain and train so Cityscapes, BDD100K, and
# IDD can be compared on the same 17 classes.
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

# Cityscapes official labelId -> trainId mapping. Unlisted ids stay ignored (255).
CITYSCAPES_LABEL_ID_TO_TRAIN_ID = {
	7: 0,
	8: 1,
	11: 2,
	12: 3,
	13: 4,
	17: 5,
	19: 6,
	20: 7,
	21: 8,
	22: 9,
	23: 10,
	24: 11,
	25: 12,
	26: 13,
	27: 14,
	28: 15,
	31: 16,
	32: 17,
	33: 18,
}


def _normalize_class_name(name: str) -> str:
	# Normalize user input like `traffic_light` or `Traffic Light`.
	return name.strip().lower().replace("_", " ").replace("-", " ")


def resolve_selected_class_ids(class_tokens: list[str] | None) -> list[int]:
	# If no class subset is passed, use the full comparable class set.
	if not class_tokens:
		return sorted(COMPARABLE_CLASS_IDS)

	name_to_id = {_normalize_class_name(name): class_id for class_id, name in CITYSCAPES_19_TRAIN_ID_TO_NAME.items()}
	selected_ids: list[int] = []
	for token in class_tokens:
		t = token.strip()
		if not t:
			continue

		if t.isdigit():
			class_id = int(t)
			if class_id not in CITYSCAPES_19_TRAIN_ID_TO_NAME:
				raise ValueError(f"Invalid class id: {class_id}. Valid ids are 0-18.")
			selected_ids.append(class_id)
			continue

		norm = _normalize_class_name(t)
		if norm not in name_to_id:
			valid = ", ".join(CITYSCAPES_19_TRAIN_ID_TO_NAME.values())
			raise ValueError(f"Unknown class name: {t}. Valid names: {valid}")
		selected_ids.append(name_to_id[norm])

	# Keep order but remove duplicates.
	seen = set()
	ordered_unique = []
	for class_id in selected_ids:
		if class_id not in seen:
			seen.add(class_id)
			ordered_unique.append(class_id)
	return ordered_unique


def filter_classes_for_dataset(class_ids: list[int], dataset: str) -> list[int]:
	# The dataset argument is kept for readability and future extensions, but
	# right now the filter is the same for all datasets: terrain and train drop out.
	filtered = [class_id for class_id in class_ids if class_id in COMPARABLE_CLASS_IDS]
	if not filtered:
		raise ValueError(
			"No valid classes remain after removing terrain and train. "
			"This evaluation uses a 17-class comparable set across Cityscapes, BDD100K, and IDD."
		)
	return filtered


def parse_args() -> argparse.Namespace:
		# CLI options let you choose the model preset, dataset, split, and optional
		# overrides if you want to bypass the automatic config selection.
	parser = argparse.ArgumentParser(description="Simple Cityscapes evaluation")
	parser.add_argument(
		"--model",
		choices=sorted(MODEL_PRESETS.keys()),
		default="deeplabv3plus",
		help="Model preset to use when --config/--checkpoint are not provided",
	)
	parser.add_argument("--config", type=Path, default=None, help="Optional explicit MMSeg config path")
	parser.add_argument("--checkpoint", type=Path, default=None, help="Optional explicit checkpoint path")
	parser.add_argument("--dataset", choices=["cityscapes", "bdd100k", "idd"], default="cityscapes")
	parser.add_argument("--data-root", type=Path, default=None)
	parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
	parser.add_argument("--split", choices=["val", "train", "test"], default="val")
	parser.add_argument("--max-images", type=int, default=None)
	parser.add_argument(
		"--classes",
		nargs="*",
		default=None,
		help="Optional class subset by id or name, e.g. --classes 11 car person traffic_light",
	)
	return parser.parse_args()


def resolve_model_paths(model_name: str) -> tuple[Path, Path]:
	# Return the checkpoint plus the model's dataset->config map.
	if model_name not in MODEL_PRESETS:
		raise ValueError(f"Unknown model preset: {model_name}. Valid choices: {', '.join(sorted(MODEL_PRESETS))}")
	preset = MODEL_PRESETS[model_name]
	return preset["checkpoint"], preset["configs"]


def format_model_label(model_name: str) -> str:
	# Human-readable names are used in output folders.
	return {
		"deeplabv3plus": "DeepLabV3+",
		"segformer": "SegFormer",
	}.get(model_name, model_name)


def format_dataset_label(dataset_name: str) -> str:
	return {
		"cityscapes": "Cityscapes",
		"bdd100k": "BDD100K",
		"idd": "IDD",
	}.get(dataset_name, dataset_name)


def build_input_tensor(image_np: np.ndarray, cfg: Config) -> torch.Tensor:
	# Match the model's normalization before running inference.
	data_preprocessor = cfg.model.get("data_preprocessor", {})
	mean = np.array(data_preprocessor.get("mean", [123.675, 116.28, 103.53]), dtype=np.float32)
	std = np.array(data_preprocessor.get("std", [58.395, 57.12, 57.375]), dtype=np.float32)
	bgr_to_rgb = data_preprocessor.get("bgr_to_rgb", True)

	image = image_np.astype(np.float32)
	if bgr_to_rgb:
		image = image[..., ::-1].copy()
	image = (image - mean) / std
	image = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
	return image


def convert_label_ids_to_train_ids(label_ids: np.ndarray) -> np.ndarray:
	# Cityscapes raw labelIds are mapped to the 19 MMSeg train IDs.
	train_ids = np.full(label_ids.shape, 255, dtype=np.uint8)
	for label_id, train_id in CITYSCAPES_LABEL_ID_TO_TRAIN_ID.items():
		train_ids[label_ids == label_id] = train_id
	return train_ids


def load_cityscapes_target(lbl_root: Path, rel_path: Path) -> np.ndarray | None:
	# Cityscapes may already have trainId masks, but we also support raw labelIds.
	base = rel_path.name.replace("_leftImg8bit.png", "")
	label_train_ids_path = lbl_root / rel_path.parent / f"{base}_gtFine_labelTrainIds.png"
	if label_train_ids_path.exists():
		return np.array(Image.open(label_train_ids_path), dtype=np.uint8)

	label_ids_path = lbl_root / rel_path.parent / f"{base}_gtFine_labelIds.png"
	if label_ids_path.exists():
		label_ids = np.array(Image.open(label_ids_path), dtype=np.uint8)
		return convert_label_ids_to_train_ids(label_ids)

	return None


def load_bdd100k_target(lbl_root: Path, rel_path: Path) -> np.ndarray | None:
	# BDD100K masks are stored as train-id PNGs in this repo.
	if rel_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
		return None
	target_path = lbl_root / f"{rel_path.stem}_train_id.png"
	if not target_path.exists():
		return None
	return np.array(Image.open(target_path), dtype=np.uint8)


def normalize_label(label: str) -> str:
	# Normalize IDD polygon labels for consistent matching.
	return " ".join(label.strip().lower().split())


def idd_label_to_train_id(label: str) -> int | None:
	# IDD uses strings in polygon JSON files, so map names to train IDs here.
	norm = normalize_label(label)
	label_map = {
		"road": 0,
		"sidewalk": 1,
		"building": 2,
		"wall": 3,
		"fence": 4,
		"pole": 5,
		"traffic light": 6,
		"traffic sign": 7,
		"vegetation": 8,
		"terrain": 9,
		"sky": 10,
		"person": 11,
		"pedestrian": 11,
		"rider": 12,
		"car": 13,
		"truck": 14,
		"bus": 15,
		"train": 16,
		"motorcycle": 17,
		"bicycle": 18,
	}
	return label_map.get(norm)


def rasterize_idd_polygon_target(json_path: Path) -> np.ndarray:
	# Convert polygon annotations into a temporary mask so we can reuse the same
	# pixel-wise IoU code path as the PNG-based datasets.
	with json_path.open("r", encoding="utf-8") as f:
		payload = json.load(f)

	height = int(payload["imgHeight"])
	width = int(payload["imgWidth"])
	canvas = Image.new("L", (width, height), color=255)
	drawer = ImageDraw.Draw(canvas)

	for obj in payload.get("objects", []):
		if obj.get("deleted", 0):
			continue

		train_id = idd_label_to_train_id(obj.get("label", ""))
		if train_id is None:
			continue

		polygon = obj.get("polygon", [])
		if len(polygon) < 3:
			continue

		points = [(float(x), float(y)) for x, y in polygon]
		drawer.polygon(points, fill=int(train_id))

	return np.array(canvas, dtype=np.uint8)


def load_idd_target(lbl_root: Path, rel_path: Path) -> np.ndarray | None:
	# Build the matching polygon JSON path from the image filename.
	json_name = rel_path.name.replace("_leftImg8bit.png", "_gtFine_polygons.json").replace("_leftImg8bit.jpg", "_gtFine_polygons.json")
	json_path = lbl_root / rel_path.parent / json_name
	if not json_path.exists():
		return None
	return rasterize_idd_polygon_target(json_path)


def resolve_idd_dataset_root(data_root: Path) -> Path:
	# The workspace contains two IDD layout variants; use whichever exists.
	candidates = [
		data_root / "idd-segmentation" / "IDD_Segmentation",
		data_root / "idd-20k-II" / "idd20kII",
		data_root / "IDD_Segmentation",
		data_root / "idd20kII",
	]
	for candidate in candidates:
		if candidate.exists():
			return candidate
	raise FileNotFoundError(
		"Could not find an IDD dataset root under "
		f"{data_root.as_posix()}. Expected idd-segmentation/IDD_Segmentation or idd-20k-II/idd20kII."
	)


def resolve_dataset_paths(dataset: str, data_root: Path, split: str) -> tuple[list[Path], Path]:
	if dataset == "cityscapes":
		img_root = data_root / "leftImg8bit_trainvaltest" / "leftImg8bit" / split
		lbl_root = data_root / "gtFine_trainvaltest" / "gtFine" / split
		img_files = sorted(img_root.rglob("*_leftImg8bit.png"))
		return img_files, img_root

	if dataset == "idd":
		base_root = resolve_idd_dataset_root(data_root)
		img_root = base_root / "leftImg8bit" / split
		img_files = sorted(img_root.rglob("*_leftImg8bit.*"))
		return img_files, img_root

	img_root = data_root / "bdd100k_images_10k" / "10k" / split
	img_files = sorted(img_root.glob("*.jpg"))
	if not img_files:
		img_files = sorted(img_root.glob("*.png"))
	return img_files, img_root


def format_seconds(seconds: float) -> str:
	# Convert seconds into a readable ETA string.
	seconds = max(0, int(seconds))
	mins, secs = divmod(seconds, 60)
	hours, mins = divmod(mins, 60)
	if hours > 0:
		return f"{hours:02d}:{mins:02d}:{secs:02d}"
	return f"{mins:02d}:{secs:02d}"


def print_progress(current: int, total: int, start_time: float, bar_width: int = 30) -> None:
	# Small progress bar for long evaluations.
	if total <= 0:
		return
	progress = current / total
	filled = int(bar_width * progress)
	bar = "▰" * filled + "▱" * (bar_width - filled)
	percent = int(progress * 100)
	elapsed = max(0.001, time.time() - start_time)
	rate = current / elapsed
	remaining = (total - current) / rate if rate > 0 else 0.0
	print(
		f"\rProgress [ {bar} ] {percent:3d}%  {current:>4}/{total:<4}  {rate:5.2f} img/s  ETA {format_seconds(remaining)}",
		end="",
		flush=True,
	)


def evaluate_cityscapes(
	cfg: Config,
	checkpoint_path: Path,
	data_root: Path,
	dataset: str,
	split: str,
	selected_class_ids: list[int],
	max_images: int | None = None,
) -> dict:
	# Load the model once, then accumulate flattened predictions and targets so
	# we can compute per-class IoU after the full pass over the dataset.
	runner = Runner.from_cfg(cfg)
	load_checkpoint(runner.model, str(checkpoint_path), map_location="cpu")
	runner.model.eval()
	model_device = next(runner.model.parameters()).device

	if dataset == "cityscapes":
		lbl_root = data_root / "gtFine_trainvaltest" / "gtFine" / split
	elif dataset == "idd":
		base_root = resolve_idd_dataset_root(data_root)
		lbl_root = base_root / "gtFine" / split
	else:
		lbl_root = data_root / "bdd100k_seg_maps" / "labels" / split

	img_files, img_root = resolve_dataset_paths(dataset, data_root, split)
	if max_images is not None:
		img_files = img_files[:max_images]

	print(f"Image root: {img_root}")
	print(f"Label root: {lbl_root}")
	print(f"Found {len(img_files)} images")
	selected_names = [CITYSCAPES_19_TRAIN_ID_TO_NAME[class_id] for class_id in selected_class_ids]
	print(f"Evaluating classes: {selected_names}")

	all_preds = []
	all_targets = []
	missing_target_count = 0
	evaluated_image_count = 0
	start_time = time.time()
	print_progress(0, len(img_files), start_time)

	for idx, img_path in enumerate(img_files, start=1):

		# Load the matching ground truth for the current dataset.
		rel_path = img_path.relative_to(img_root)
		if dataset == "cityscapes":
			target_np = load_cityscapes_target(lbl_root, rel_path)
		elif dataset == "idd":
			target_np = load_idd_target(lbl_root, rel_path)
		else:
			target_np = load_bdd100k_target(lbl_root, rel_path)
		if target_np is None:
			missing_target_count += 1
			print_progress(idx, len(img_files), start_time)
			continue

		image_np = np.array(Image.open(img_path).convert("RGB"))

		input_tensor = build_input_tensor(image_np, cfg).to(model_device)
		with torch.no_grad():
			result = runner.model(input_tensor, mode="predict")

		pred_data = result[0].pred_sem_seg.data
		pred_np = pred_data.cpu().numpy() if hasattr(pred_data, "cpu") else np.array(pred_data)
		if pred_np.ndim == 3 and pred_np.shape[0] == 1:
			pred_np = pred_np[0]

		# Resize predictions if the model output shape differs from the target.
		if pred_np.shape != target_np.shape:
			pred_np = np.array(Image.fromarray(pred_np.astype(np.uint8)).resize(target_np.shape[::-1], Image.NEAREST))

		all_preds.append(pred_np.reshape(-1))
		all_targets.append(target_np.reshape(-1))
		evaluated_image_count += 1
		print_progress(idx, len(img_files), start_time)

	print()

	if not all_preds:
		raise RuntimeError("No valid image/label pairs were processed.")

	# Flatten the masks so IoU can be computed class by class over all pixels.
	all_preds = np.concatenate(all_preds)
	all_targets = np.concatenate(all_targets)

	valid = all_targets != 255
	all_preds = all_preds[valid]
	all_targets = all_targets[valid]

	per_class_iou = {}
	for class_id in selected_class_ids:
		pred_mask = all_preds == class_id
		target_mask = all_targets == class_id
		union = np.logical_or(pred_mask, target_mask).sum()
		inter = np.logical_and(pred_mask, target_mask).sum()
		per_class_iou[CITYSCAPES_19_TRAIN_ID_TO_NAME[class_id]] = float(inter / union) if union > 0 else 0.0

	miou = float(np.mean(list(per_class_iou.values())))
	aacc = float((all_preds == all_targets).sum() / len(all_targets))

	metrics = {"mIoU": miou, "aAcc": aacc}
	metrics["evaluated_classes"] = selected_names
	metrics["num_images_selected"] = int(len(img_files))
	metrics["num_images_evaluated"] = int(evaluated_image_count)
	metrics["num_images_skipped_missing_target"] = int(missing_target_count)
	metrics.update({f"IoU.{name}": value for name, value in per_class_iou.items()})
	return metrics


def write_outputs(metrics: dict, output_dir: Path) -> None:
	# Group outputs by model and dataset so runs do not overwrite each other.
	dataset_name = str(metrics.get("dataset", "dataset"))
	model_name = str(metrics.get("model", "model"))
	target_dir = output_dir / model_name / dataset_name
	target_dir.mkdir(parents=True, exist_ok=True)

	with (target_dir / f"sq1_{dataset_name}_simple_metrics.json").open("w", encoding="utf-8") as f:
		json.dump(metrics, f, indent=2)

	rows = [(key.split("IoU.", 1)[1], value) for key, value in metrics.items() if key.startswith("IoU.")]
	rows.sort(key=lambda item: item[0])

	with (target_dir / f"sq1_{dataset_name}_simple_per_class_iou.csv").open("w", newline="", encoding="utf-8") as f:
		writer = csv.writer(f)
		writer.writerow(["class", "iou"])
		writer.writerows(rows)

	with (target_dir / f"sq1_{dataset_name}_simple_summary.txt").open("w", encoding="utf-8") as f:
		f.write(f"mIoU: {metrics['mIoU']}\n")
		f.write(f"aAcc: {metrics['aAcc']}\n")
		f.write(f"num_classes: {len(rows)}\n")
		f.write(f"num_images_selected: {metrics.get('num_images_selected', 'N/A')}\n")
		f.write(f"num_images_evaluated: {metrics.get('num_images_evaluated', 'N/A')}\n")
		f.write(f"num_images_skipped_missing_target: {metrics.get('num_images_skipped_missing_target', 'N/A')}\n")


def main() -> None:
	# Resolve the correct config automatically from the selected model and
	# dataset unless the user explicitly overrides it.
	args = parse_args()
	project_root = find_project_root()
	default_checkpoint, config_map = resolve_model_paths(args.model)
	if args.dataset not in config_map:
		raise ValueError(
			f"No config preset found for model '{args.model}' and dataset '{args.dataset}'. "
			f"Available datasets: {', '.join(sorted(config_map))}"
		)
	config_path = resolve_project_path(args.config or config_map[args.dataset], project_root)
	checkpoint_path = resolve_project_path(args.checkpoint or default_checkpoint, project_root)
	output_dir = resolve_project_path(args.output_dir, project_root)
	cfg = Config.fromfile(str(config_path))
	cfg.launcher = "none"
	# Use readable folder names in the output tree.
	cfg.work_dir = str(output_dir / format_model_label(args.model) / format_dataset_label(args.dataset))
	selected_class_ids = resolve_selected_class_ids(args.classes)
	# Apply the shared 17-class filter so cross-dataset comparisons stay aligned.
	if args.data_root is None:
		if args.dataset == "cityscapes":
			data_root = resolve_project_path(CITYSCAPES_DATA_ROOT, project_root)
		elif args.dataset == "idd":
			data_root = resolve_project_path(IDD_DATA_ROOT, project_root)
		else:
			data_root = resolve_project_path(BDD100K_DATA_ROOT, project_root)
	else:
		data_root = resolve_project_path(args.data_root, project_root)

	selected_class_ids = filter_classes_for_dataset(
		resolve_selected_class_ids(args.classes),
		args.dataset,
	)

	metrics = evaluate_cityscapes(
		cfg=cfg,
		checkpoint_path=checkpoint_path,
		data_root=data_root,
		dataset=args.dataset,
		split=args.split,
		selected_class_ids=selected_class_ids,
		max_images=args.max_images,
	)
	metrics["dataset"] = args.dataset
	metrics["model"] = args.model
	write_outputs(metrics, output_dir)

	# Echo the resolved paths so you can see exactly what was used.
	print("Evaluation complete.")
	print(f"Model preset: {format_model_label(args.model)}")
	print(f"Dataset: {format_dataset_label(args.dataset)}")
	print(f"Config: {config_path}")
	print(f"Checkpoint: {checkpoint_path}")
	print(f"mIoU: {metrics['mIoU']}")
	print(
		"Images: "
		f"selected={metrics.get('num_images_selected', 'N/A')}, "
		f"evaluated={metrics.get('num_images_evaluated', 'N/A')}, "
		f"skipped_missing_target={metrics.get('num_images_skipped_missing_target', 'N/A')}"
	)
	output_root = output_dir / format_model_label(args.model) / format_dataset_label(args.dataset)
	print(f"Saved metrics JSON to: {output_root / f'sq1_{args.dataset}_simple_metrics.json'}")
	print(f"Saved per-class CSV to: {output_root / f'sq1_{args.dataset}_simple_per_class_iou.csv'}")


if __name__ == "__main__":
	main()
