# ood-thesis

# ood-thesis

Repository and supporting code for experiments and analysis used in the thesis on out-of-distribution segmentation and robustness.

## Installation

Prerequisites: Python 3.8+ and sufficient disk space for datasets and checkpoints.

1. Create and activate a virtual environment (PowerShell example):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Or (bash / WSL):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Alternatively, using Conda (recommended if you use conda):

```bash
conda create -n ood python=3.8 pip -y
conda activate ood
pip install -r requirements.txt
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional, GPU) Install a matching PyTorch build with CUDA support if you plan to run models on GPU. Follow the official PyTorch install selector to pick the correct package for your CUDA version.

4. Place datasets under the `data/` directory. Expected layout (already present in repository):

- `data/cityscapes/` — Cityscapes images and gtFine
- `data/bdd100k/` — BDD100K images and labels
- `data/idd/` — IDD dataset

Check the `thesis/data/` folder for exact subfolders used by the scripts.

Checkpoints are stored under `thesis/checkpoints/`.

## How to run

Core scripts live in `thesis/code/run/`. Below are common usage examples — adjust paths and flags to your setup.

- Run evaluation (example using a DeepLabV3+ config and checkpoint):

```bash
python thesis/code/run/evaluate.py \
	--config thesis/configs/DeepLabV3+/deeplabv3plus_r50-d8_4xb2-80k_cityscapes-512x1024.py \
	--checkpoint thesis/checkpoints/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth \
	--work-dir output/eval_cityscapes
```

- Create degradation profiles:

```bash
python thesis/code/run/create_degradation_profiles.py --output thesis/data/degradation_profiles.json
```

- Compute cross-architecture correlation (example):

```bash
python thesis/code/run/compute_cross_architecture_correlation.py --experiment-dir output/experiments --output output/correlation.csv
```

- Plotting and analysis scripts are under `thesis/code/plots/` (examples: class occurrence, pedestrian regions, iou comparison). Run them directly, passing dataset or output paths as required, e.g.:

```bash
python thesis/code/plots/class_occurrence/plot_class_occurrence_all_datasets.py --data-root thesis/data --out plots/class_occurrence.png
```

## Notes and tips

- Relative paths in commands assume you run them from the repository root (the `thesis/` folder is a sibling to `requirements.txt`).
- If a script accepts a `--config` argument, point it to one of the `thesis/configs/` files.
- Use `--help` on scripts to see available options, e.g. `python thesis/code/run/evaluate.py --help`.

## Data & Checkpoints

This project does not include large datasets or third-party checkpoints. You must download and place them in the `thesis/data/` and `thesis/checkpoints/` directories before running experiments.

Checkpoints (place under `thesis/checkpoints/<model>/`):

- DeepLabV3+ (put at `thesis/checkpoints/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth`):

	https://download.openmmlab.com/mmsegmentation/v0.5/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth

- SegFormer (put at `thesis/checkpoints/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth`):

	https://download.openmmlab.com/mmsegmentation/v0.5/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes/segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth

Example commands (run from repository root) to download checkpoints with `curl` or `wget`:

```bash
mkdir -p thesis/checkpoints/deeplabv3plus
curl -L -o thesis/checkpoints/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth \
	"https://download.openmmlab.com/mmsegmentation/v0.5/deeplabv3plus/deeplabv3plus_r50-d8_512x1024_80k_cityscapes/deeplabv3plus_r50-d8_512x1024_80k_cityscapes_20200606_114049-f9fb496d.pth"

mkdir -p thesis/checkpoints/segformer
curl -L -o thesis/checkpoints/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth \
	"https://download.openmmlab.com/mmsegmentation/v0.5/segformer/segformer_mit-b5_8x1_1024x1024_160k_cityscapes/segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth"
```

Datasets (place under `thesis/data/`):

- Cityscapes — official downloads (login required): https://www.cityscapes-dataset.com/downloads/
- BDD100K — downloads: http://bdd-data.berkeley.edu/download.html
- IDD — official downloads (login required): https://idd.insaan.iiit.ac.in/dataset/download/

Notes:

- Cityscapes and IDD require registration/login; follow their license and usage terms when downloading and using the data.
- After downloading, follow the original dataset folder structure (the repository already contains the expected layout under `thesis/data/`).
- If you prefer, you can host checkpoints and datasets elsewhere and update the paths accordingly; the evaluation scripts read files from `thesis/checkpoints/` and `thesis/data/` by default.

Helper scripts

- `scripts/download_checkpoints.sh` — Download the DeepLabV3+ and SegFormer checkpoints into `thesis/checkpoints/`.
- `scripts/reproduce_smoke.sh` — Quick smoke test: verifies Python, looks for checkpoints and datasets, and runs `evaluate.py --max-images 1` if prerequisites are present.

Make the scripts executable and run them from the repository root:

```bash
chmod +x scripts/*.sh
./scripts/download_checkpoints.sh
./scripts/reproduce_smoke.sh
```

## Contact & Contributing

If you want changes or extra examples added to these instructions, open an issue or submit a merge request.

---

The original template text has been replaced with a concise, runnable Getting Started section focused on installation and running the analysis code. If you want any additional run examples or Docker/conda instructions, tell me which you'd prefer and I'll add them.
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
