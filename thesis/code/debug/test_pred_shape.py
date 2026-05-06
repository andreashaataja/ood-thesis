"""Debug script to understand pred_sem_seg format"""
import argparse
import torch
from pathlib import Path
from PIL import Image
import numpy as np
from mmengine.config import Config
from mmengine.runner import Runner


def find_project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "code").is_dir() and (parent / "data").is_dir():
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


def test_pred_format():
    # Parse args
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--image-dir",
        default="data/bdd100k/bdd100k_images_10k/10k/val",
        help="Directory containing images used for the prediction-shape check",
    )
    args = parser.parse_args()
    project_root = find_project_root()

    # Load config and build model
    config_path = resolve_project_path(args.config, project_root)
    checkpoint_path = resolve_project_path(args.checkpoint, project_root)
    cfg = Config.fromfile(str(config_path))
    cfg.work_dir = str(checkpoint_path.parent)
    runner = Runner.from_cfg(cfg)
    runner.model.eval()

    # Load one test image
    img_dir = resolve_project_path(args.image_dir, project_root)
    img_path = list(img_dir.glob("*.jpg"))[0]
    print(f"Testing with: {img_path.name}")

    # Load and preprocess
    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img)
    print(f"Image shape: {img_np.shape}")

    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float().unsqueeze(0)
    # Normalize
    img_tensor[0, 0] = (img_tensor[0, 0] - 123.675) / 58.395
    img_tensor[0, 1] = (img_tensor[0, 1] - 116.28) / 57.12
    img_tensor[0, 2] = (img_tensor[0, 2] - 103.53) / 57.375
    img_tensor = img_tensor.cuda()

    # Forward pass
    with torch.no_grad():
        result = runner.model(img_tensor, mode='predict')
    
    print(f"\nResult type: {type(result)}")
    print(f"Result length: {len(result)}")
    print(f"Result[0] type: {type(result[0])}")
    print(f"Result[0] attributes: {dir(result[0])}")
    
    pred_sem_seg = result[0].pred_sem_seg
    print(f"\npred_sem_seg type: {type(pred_sem_seg)}")
    print(f"pred_sem_seg shape: {pred_sem_seg.shape}")
    print(f"pred_sem_seg dtype: {pred_sem_seg.dtype}")
    print(f"pred_sem_seg min: {pred_sem_seg.min()}, max: {pred_sem_seg.max()}")
    print(f"Unique values (first 25): {torch.unique(pred_sem_seg)[:25]}")
    
    # Convert to numpy
    pred_np = pred_sem_seg.data.cpu().numpy()
    print(f"\nAs numpy - shape: {pred_np.shape}, dtype: {pred_np.dtype}")
    print(f"numpy unique values (first 25): {np.unique(pred_np)[:25]}")
    
    # If it's 3D, try argmax
    if len(pred_np.shape) == 3:
        print(f"Attempting argmax on dim 0...")
        pred_argmax = np.argmax(pred_np, axis=0)
        print(f"After argmax - shape: {pred_argmax.shape}")
        print(f"Unique classes: {np.unique(pred_argmax)}")
        print(f"Class distribution: {np.bincount(pred_argmax.flatten())}")


if __name__ == "__main__":
    test_pred_format()
