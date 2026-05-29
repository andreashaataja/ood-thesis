# Docker replication package

This repository can be run inside Docker without copying datasets into the image.

## What the image contains

- Python dependencies from `requirements.txt`
- The thesis code and configuration files
- No datasets
- No need to bake checkpoints or results into the image; those are mounted from the host

## What stays on the host

Keep these directories outside the container and mount them at runtime:

- `thesis/data/` for Cityscapes, BDD100K, and IDD
- `thesis/checkpoints/` for the pretrained model weights
- `thesis/results/` for generated outputs

## Build

Use Docker Compose:

```bash
docker compose build
```

Or plain Docker:

```bash
docker build -t ood-thesis:latest .
```

## Run

Open an interactive shell with the repository mounted:

```bash
docker compose run --rm thesis bash
```

Then run the project scripts from inside the container, for example:

```bash
python thesis/code/run/evaluate.py --model deeplabv3plus --dataset cityscapes
python thesis/code/run/create_degradation_profiles.py
python thesis/code/run/compute_cross_architecture_correlation.py
```

## Example volume layout

The compose file expects the same host paths as the repository layout:

- `./thesis/data` -> `/workspace/thesis/data`
- `./thesis/checkpoints` -> `/workspace/thesis/checkpoints`
- `./thesis/results` -> `/workspace/thesis/results`

## Notes

- This setup intentionally does not download datasets inside Docker.
- If you want a fully self-contained archive, ship the code, checkpoint files, and a dataset manifest separately, then mount the datasets when reproducing the experiments.