# OOD Thesis Replication Package

This repository contains the code and replication materials for the thesis on out-of-distribution semantic segmentation under geographic domain shift.

## Start Here

- Project details and normal run instructions: [ood-thesis/thesis/README.md](ood-thesis/thesis/README.md)
- Dockerized workflow and replication notes: [ood-thesis/docker/README.md](ood-thesis/docker/README.md)

## Quick Run

If you already have the datasets and checkpoints on the host machine, the Docker workflow is the easiest way to reproduce the main evaluation:

```bash
cd ood-thesis
docker compose build thesis
docker compose run --rm thesis python thesis/code/run/evaluate.py --model deeplabv3plus --dataset cityscapes --max-images 1
```

- See [ood-thesis/thesis/README.md](ood-thesis/thesis/README.md) for more info on full evaluation runs.

Outputs are written to `thesis/results/` on the host because that directory is mounted into the container.

## Data Layout

- `thesis/data/` for Cityscapes, BDD100K, and IDD
- `thesis/checkpoints/` for pretrained model weights
- `thesis/results/` for generated outputs

The Docker image does not download datasets. Keep the data on the host and mount it into the container at runtime.
