# Characterizing Class-Level Vulnerability Under Geographic Domain Shift in Autonomous Vehicle Semantic Segmentation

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
conda create -n ood python=3.10 pip -y # maybe use 3.10
conda activate ood
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional, GPU) Install a matching PyTorch build with CUDA support if you plan to run models on GPU. Follow the official PyTorch install selector to pick the correct package for your CUDA version.

4. Place datasets under the `thesis/data/` directory. 

- `data/cityscapes/` — Cityscapes images and gtFine
- `data/bdd100k/` — BDD100K images and labels
- `data/idd/` — IDD dataset

Check the `thesis/data/` folder for exact subfolders used by the scripts.

Checkpoints are stored under `thesis/checkpoints/`.

## How to run

Core scripts live in `thesis/code/run/`. Below are common usage examples.
- Run smoke test:

```bash
python thesis/code/run/evaluate.py --model deeplabv3plus --dataset cityscapes --max-images 1
python thesis/code/run/evaluate.py --model segformer --dataset cityscapes --max-images 1

```

- Run evaluation:

Run evaluation (default behavior selects config and checkpoint from presets):

```bash
# Minimal: choose model preset and dataset (config/checkpoint auto-selected)
python thesis/code/run/evaluate.py --model deeplabv3plus --dataset cityscapes
python thesis/code/run/evaluate.py --model deeplabv3plus --dataset bdd100k
python thesis/code/run/evaluate.py --model deeplabv3plus --dataset idd

python thesis/code/run/evaluate.py --model segformer --dataset cityscapes
python thesis/code/run/evaluate.py --model segformer --dataset bdd100k
python thesis/code/run/evaluate.py --model segformer --dataset idd
```

- Create degradation profiles:

Before running the degradation profile and cross architecture correlation, make sure that the previous evaluation is complete.

```bash
python thesis/code/run/create_degradation_profiles.py
```

- Compute cross-architecture correlation (example):

```bash
python thesis/code/run/compute_cross_architecture_correlation.py
```

## Notes and tips

- Relative paths in commands assume you run them from the repository root (the `thesis/` folder is a sibling to `requirements.txt`).
- Use `--help` on scripts to see available options, e.g. `python thesis/code/run/evaluate.py --help`.

## Dockerized Run

Use the Docker image when you want a reproducible environment without installing the Python dependencies locally.

Build the image from the repository root:

```bash
docker compose build thesis
```

Run a one-off command inside the container:

```bash
docker compose run --rm thesis python thesis/code/run/evaluate.py --model deeplabv3plus --dataset cityscapes --max-images 1
```

Open an interactive shell if you want to run several commands manually:

```bash
docker compose run --rm thesis bash
```

Inside the container, run the same project commands as on the host. Outputs are written to `thesis/results/` on the host because that directory is mounted into the container.

Notes:

- The Docker setup does not download datasets into the image.
- Put datasets in `thesis/data/` on the host before running evaluations.
- Put checkpoints in `thesis/checkpoints/` on the host before running evaluations.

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

Make the script executable and run them from the repository root:

```bash
chmod +x scripts/*.sh
./scripts/download_checkpoints.sh
```

## Contact & Contributing

If you want changes or extra examples added to these instructions, open an issue or submit a merge request.

---

The original template text has been replaced with a concise, runnable Getting Started section focused on installation and running the analysis code. If you want any additional run examples or Docker/conda instructions, tell me which you'd prefer and I'll add them.
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.
