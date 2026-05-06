`run/evaluate.py` is the main evaluation entry point. Keep this file as the source of truth for SQ1 evaluation across Cityscapes, BDD100K, and IDD.

Typical output root:

```powershell
python thesis/code/run/evaluate.py --model deeplabv3plus --dataset cityscapes
```

Outputs are written under `results/statistics/<model>/<dataset>/`:

- `sq1_<dataset>_simple_metrics.json`
- `sq1_<dataset>_simple_per_class_iou.csv`
- `sq1_<dataset>_simple_summary.txt`

## Scripts

| File | Purpose | Main outputs |
| --- | --- | --- |
| `run/evaluate.py` | Main SQ1 evaluator for `deeplabv3plus` and `segformer` on `cityscapes`, `bdd100k`, and `idd`. Computes mIoU and per-class IoU on the shared comparable class set. | Metrics JSON, per-class IoU CSV, summary TXT under `results/statistics/<model>/<dataset>/`. |
| `statistics/count_dataset_class_stats.py` | General class statistics counter for Cityscapes-like train-id masks and IDD polygon annotations. | `<dataset>_class_stats.json` and `<dataset>_class_stats.csv`. |
| `plots/class_occurrence/plot_class_occurrence_all_datasets.py` | Reads class-stats CSVs and plots class occurrence counts for Cityscapes, BDD100K, and IDD together. | `class_occurrence_all_datasets.png` by default. |
| `plots/sq1_iou/plot_sq1_iou_comparison_all_datasets.py` | Reads metrics JSONs from `run/evaluate.py` and plots per-class IoU plus mIoU for Cityscapes, BDD100K, and IDD. Has presets for DeepLabV3+ and SegFormer. | `cityscapes_pretrained_*_iou_comparison_all_datasets.png`. |
| `plots/pedestrian_regions/plot_image_relative_pedestrian_regions_from_val_datasets.py` | Generates image-relative pedestrian position analysis for Cityscapes, BDD100K, and IDD validation sets. Bins pedestrians into left/center/right and far/mid/near regions. | Per-dataset pedestrian position CSVs, heatmaps, scatter plots, x/y histograms, region bar charts, and region matrices under `results/figures/image_relative_pedestrian_regions/`. |
| `debug/test_pred_shape.py` | Debug helper to inspect model prediction shape and class IDs for one image. | Console output only. |

## Layout

```text
code/
  run/
    evaluate.py
  statistics/
    count_dataset_class_stats.py
  plots/
    class_occurrence/
      plot_class_occurrence_all_datasets.py
    pedestrian_regions/
      plot_image_relative_pedestrian_regions_from_val_datasets.py
    sq1_iou/
      plot_sq1_iou_comparison_all_datasets.py
  debug/
    test_pred_shape.py
  utils/
```

## Notes

- `run/evaluate.py` is the evaluator to use for thesis SQ1 results.
- `__pycache__/` is generated Python cache data and can be deleted at any time.
