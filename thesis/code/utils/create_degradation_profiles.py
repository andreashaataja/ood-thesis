"""
Degradation Profile Generator for Domain Adaptation Analysis

This module computes per-class vulnerability profiles by measuring how semantic segmentation
performance degrades when a model trained on a source domain (Cityscapes) is evaluated on target
domains (BDD100K, IDD).

Key Concept:
    Degradation delta (Δc) = IoU_source - IoU_target
    High delta → class is vulnerable to domain shift
    Classes are flagged as "high-vulnerability" when Δc > (μ_Δ + σ_Δ)

Pipeline:
    1. Load per-class IoU metrics for source and target domains
    2. Compute degradation delta for each class
    3. Calculate mean and std dev of all deltas
    4. Identify high-vulnerability classes (outliers above threshold)
    5. Generate CSV, JSON, and visualization outputs
    6. Create summary across all architecture-target pairs

Output Artifacts:
    - CSV: Ranked class degradation with vulnerability flags
    - JSON: Full profile metadata for downstream analysis
    - PNG: Bar charts showing degradation severity and threshold
"""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# Color scheme for visualizations
COLOR_HIGH_VULN = "#c62828"  # Red: classes that are vulnerable to domain shift
COLOR_OTHER = "#4e79a7"      # Blue: resilient classes
COLOR_THRESHOLD = "#f28e2b"  # Orange: the μ+σ threshold line


def apply_publication_style() -> None:
    """
    Configure matplotlib to produce publication-quality figures.
    
    Sets font sizes, DPI, and other aesthetic parameters to match thesis style.
    This ensures consistent visual appearance across all generated plots.
    """
    plt.rcParams.update(
        {
            "font.size": 11,                # Base font size for most text
            "axes.titlesize": 13,           # Larger font for plot titles
            "axes.labelsize": 11,           # Font size for axis labels
            "xtick.labelsize": 9,           # Font size for x-axis tick labels
            "ytick.labelsize": 10,          # Font size for y-axis tick labels
            "legend.fontsize": 9,           # Font size for legend text
            "figure.dpi": 120,              # Screen viewing resolution
            "savefig.dpi": 300,             # High-resolution export for publication
        }
    )


def read_metrics(metrics_path: Path) -> Tuple[List[str], Dict[str, float]]:
    """
    Parse per-class IoU metrics from a JSON metrics file.
    
    The metrics file contains:
        - 'evaluated_classes': list of class names (for preserving order)
        - 'IoU.<class_name>': the IoU value for each class
    
    Args:
        metrics_path: Path to *_simple_metrics.json file
        
    Returns:
        Tuple of:
            - class_order: List of class names in original order
            - per_class_iou: Dict mapping class name → IoU value
            
    Raises:
        RuntimeError: If no per-class IoU entries found in file
    """
    with metrics_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    # Extract class ordering if provided; needed to ensure consistent ordering across domains
    class_order_raw = payload.get("evaluated_classes", [])
    class_order = [str(c) for c in class_order_raw] if isinstance(class_order_raw, list) else []

    # Parse all "IoU.<class>" entries into a dictionary
    per_class_iou: Dict[str, float] = {}
    for key, value in payload.items():
        if key.startswith("IoU."):
            class_name = key[len("IoU.") :]  # Remove "IoU." prefix to get class name
            per_class_iou[class_name] = float(value)

    if not per_class_iou:
        raise RuntimeError(f"No per-class IoU entries found in {metrics_path}")

    # If no class order was provided in the file, use alphabetical order as fallback
    if not class_order:
        class_order = sorted(per_class_iou.keys())

    return class_order, per_class_iou


def find_metrics_file(stats_root: Path, architecture: str, dataset: str) -> Path:
    """
    Locate the metrics JSON file for a specific architecture-dataset pair.
    
    Searches in: stats_root/<architecture>/<dataset>/*_simple_metrics.json
    
    Args:
        stats_root: Root directory containing results/statistics/
        architecture: e.g., "deeplabv3plus" or "segformer"
        dataset: e.g., "cityscapes", "bdd100k", or "idd"
        
    Returns:
        Path to the first matching *_simple_metrics.json file
        
    Raises:
        FileNotFoundError: If directory or metrics file not found
    """
    # Construct path to dataset directory: stats_root/architecture/dataset/
    dataset_dir = stats_root / architecture / dataset
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    # Find all *_simple_metrics.json files (usually just one per dataset)
    matches = sorted(dataset_dir.glob("*_simple_metrics.json"))
    if not matches:
        raise FileNotFoundError(f"No *_simple_metrics.json in {dataset_dir}")

    # Return the first (and usually only) match
    return matches[0]


def ordered_intersection(preferred_order: List[str], available: set[str]) -> List[str]:
    """
    Merge two class lists: keep preferred order, append missing classes alphabetically.
    
    Why? Source and target domains may have different class sets or orderings.
    This function preserves source domain ordering where possible, which helps
    with visual consistency across plots.
    
    Example:
        preferred_order = ["road", "car", "building"]
        available = {"road", "car", "tree"}  # "building" missing, "tree" extra
        result = ["road", "car", "tree"]     # Preserves order, adds missing alphabetically
    
    Args:
        preferred_order: Ordered list of class names (from source domain)
        available: Set of classes actually present in current data
        
    Returns:
        List of classes in preferred order, with missing ones appended alphabetically
    """
    # First: keep classes that appear in both, in preferred order
    ordered = [c for c in preferred_order if c in available]
    
    # Second: append remaining classes alphabetically (for consistency)
    remaining = sorted(c for c in available if c not in ordered)
    
    return ordered + remaining


def compute_profile(
    architecture: str,
    source_dataset: str,
    target_dataset: str,
    source_order: List[str],
    source_iou: Dict[str, float],
    target_iou: Dict[str, float],
) -> Dict:
    """
    Compute degradation profile: measure how performance drops from source to target domain.
    
    The profile identifies "high-vulnerability" classes: those whose performance drops
    significantly more than average when shifting domains. Uses statistical approach:
    classes are flagged as vulnerable if their degradation exceeds (mean + std dev).
    
    Algorithm:
        1. Find classes present in both source and target
        2. Compute delta = IoU_source - IoU_target for each class
        3. Calculate mean (μ_Δ) and std dev (σ_Δ) of all deltas
        4. Set threshold T = μ_Δ + σ_Δ  (identifies statistical outliers)
        5. Rank classes by degradation severity (highest delta first)
        6. Flag classes where delta > T as high-vulnerability
    
    Args:
        architecture: Model name (e.g., "deeplabv3plus")
        source_dataset: Domain used for training (e.g., "cityscapes")
        target_dataset: Domain used for evaluation (e.g., "bdd100k")
        source_order: Class ordering from source domain (for consistency)
        source_iou: Dict of source domain per-class IoU
        target_iou: Dict of target domain per-class IoU
        
    Returns:
        Dict containing:
            - architecture, source_dataset, target_dataset: Identifiers
            - mu_delta, sigma_delta, threshold_mu_plus_sigma: Statistical thresholds
            - high_vulnerability_classes: List of vulnerable class names
            - rows: List of dicts with per-class details, sorted by severity
            - num_classes_used: Total number of classes analyzed
            
    Raises:
        RuntimeError: If no shared classes between source and target
    """
    # Step 1: Find common classes (classes in both source and target domains)
    common_classes = set(source_iou).intersection(target_iou)
    if not common_classes:
        raise RuntimeError(
            f"No shared classes between source={source_dataset} and target={target_dataset} for {architecture}"
        )

    # Step 2: Order classes (preserve source order where possible)
    classes = ordered_intersection(source_order, common_classes)

    # Step 3: Compute delta (degradation) for each class
    rows = []
    deltas = []  # Collect all deltas to compute statistics
    for class_name in classes:
        src = source_iou[class_name]
        tgt = target_iou[class_name]
        delta = src - tgt  # Positive = performance drops, negative = improves (rare)
        rows.append(
            {
                "class": class_name,
                "source_iou": src,
                "target_iou": tgt,
                "delta": delta,
            }
        )
        deltas.append(delta)

    # Step 4: Calculate statistics for vulnerability threshold
    # μ_Δ: mean degradation (average drop across all classes)
    mu_delta = float(mean(deltas))
    # σ_Δ: standard deviation (how much individual classes vary from the mean)
    sigma_delta = float(pstdev(deltas)) if len(deltas) > 1 else 0.0
    # Threshold: classes with degradation > (μ + σ) are statistical outliers (high-vulnerability)
    threshold = mu_delta + sigma_delta

    # Step 5: Sort by degradation severity (most degraded first) and assign ranks
    rows_sorted = sorted(rows, key=lambda r: r["delta"], reverse=True)
    for rank, row in enumerate(rows_sorted, start=1):
        row["rank"] = rank
        # Flag as high-vulnerability if exceeds threshold
        row["is_high_vulnerability"] = row["delta"] > threshold

    # Step 6: Extract list of high-vulnerability classes for summary
    high_vulnerability = [r["class"] for r in rows_sorted if r["is_high_vulnerability"]]

    return {
        "architecture": architecture,
        "source_dataset": source_dataset,
        "target_dataset": target_dataset,
        "num_classes_used": len(rows_sorted),
        "mu_delta": mu_delta,
        "sigma_delta": sigma_delta,
        "threshold_mu_plus_sigma": threshold,
        "high_vulnerability_classes": high_vulnerability,
        "rows": rows_sorted,
    }


def write_profile_csv(profile: Dict, csv_path: Path) -> None:
    """
    Export degradation profile to CSV format.
    
    Useful for manual inspection in spreadsheet software and for downstream
    analysis scripts. One row per class, sorted by degradation severity.
    
    Args:
        profile: Profile dict (output from compute_profile)
        csv_path: Where to write the CSV file
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Write header row
        writer.writerow(
            [
                "rank",
                "class",
                "source_iou",
                "target_iou",
                "delta",
                "is_high_vulnerability",
            ]
        )
        # Write one row per class (sorted by severity)
        for row in profile["rows"]:
            writer.writerow(
                [
                    row["rank"],
                    row["class"],
                    row["source_iou"],
                    row["target_iou"],
                    row["delta"],
                    row["is_high_vulnerability"],
                ]
            )


def write_profile_json(profile: Dict, json_path: Path) -> None:
    """
    Export degradation profile to JSON format.
    
    Preserves all metadata and is used by downstream scripts (e.g., correlation
    analysis). JSON format supports structured access to nested data.
    
    Args:
        profile: Profile dict (output from compute_profile)
        json_path: Where to write the JSON file
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)


def plot_profile(profile: Dict, png_path: Path) -> None:
    """
    Create a bar chart visualization of class degradation.
    
    Layout:
        - X-axis: Class names
        - Y-axis: Delta (degradation severity)
        - Red bars: High-vulnerability classes (delta > threshold)
        - Blue bars: Resilient classes
        - Orange dashed line: Vulnerability threshold (μ_Δ + σ_Δ)
        - Each bar labeled with its delta value
    
    Args:
        profile: Profile dict (output from compute_profile)
        png_path: Where to save the PNG file
    """
    png_path.parent.mkdir(parents=True, exist_ok=True)

    # Extract data from profile and organize by vulnerability
    classes = [row["class"] for row in profile["rows"]]
    deltas = [row["delta"] for row in profile["rows"]]
    flags = [row["is_high_vulnerability"] for row in profile["rows"]]
    
    # Color each bar: red if high-vulnerability, blue otherwise
    colors = [COLOR_HIGH_VULN if is_high else COLOR_OTHER for is_high in flags]

    # Create figure and bar chart
    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(classes, deltas, color=colors, edgecolor="black")

    # Add threshold line to visualize the cutoff for high-vulnerability
    threshold = profile["threshold_mu_plus_sigma"]
    ax.axhline(
        threshold,
        color=COLOR_THRESHOLD,
        linestyle="--",
        linewidth=1.5,
        label=f"threshold (mu+sigma) = {threshold:.3f}",
    )
    
    # Add baseline at zero for reference (where delta = 0 means no degradation)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.grid(axis="y", linestyle=":", alpha=0.35)

    # Labels and title
    ax.set_title(
        f"{profile['architecture']}: {profile['source_dataset']} -> {profile['target_dataset']} degradation"
    )
    ax.set_ylabel("Delta (IoU_source - IoU_target)")
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    
    # Create legend to explain color scheme
    legend_handles = [
        Patch(facecolor=COLOR_HIGH_VULN, edgecolor="black", label="High-vulnerability class"),
        Patch(facecolor=COLOR_OTHER, edgecolor="black", label="Other class"),
    ]
    line_handles, line_labels = ax.get_legend_handles_labels()
    ax.legend(legend_handles + line_handles, [h.get_label() for h in legend_handles] + line_labels)

    # Add value labels on top of each bar (rotated 90° for readability)
    for bar, value in zip(bars, deltas):
        # Position label above or below bar depending on sign
        y = value + 0.01 if value >= 0 else value - 0.03
        va = "bottom" if value >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{value:.3f}",
            ha="center",
            va=va,
            fontsize=7,
            rotation=90,
        )

    plt.tight_layout()
    plt.savefig(png_path)
    plt.close(fig)


def plot_combined_profiles(profiles: List[Dict], png_path: Path) -> None:
    """
    Create a 2×2 overview figure showing all four degradation profiles.
    
    Grid layout:
        - Top-left: DeepLabV3+ → BDD100K
        - Top-right: DeepLabV3+ → IDD
        - Bottom-left: SegFormer → BDD100K
        - Bottom-right: SegFormer → IDD
    
    This summary figure makes it easy to compare vulnerability patterns across
    architectures and target domains at a glance. All subplots share the same
    color scheme and legend.
    
    Args:
        profiles: List of profile dicts (output from compute_profile)
        png_path: Where to save the PNG file
    """
    if not profiles:
        return

    png_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Calculate grid size (2 columns, variable rows)
    n = len(profiles)
    cols = 2
    rows = (n + cols - 1) // cols

    # Create subplot grid
    fig, axes = plt.subplots(rows, cols, figsize=(18, 5 * rows))
    # Handle case where there's only one subplot (axes is not an array)
    axes_list = axes.flatten() if hasattr(axes, "flatten") else [axes]

    # Plot each profile in its own subplot
    for ax, profile in zip(axes_list, profiles):
        classes = [row["class"] for row in profile["rows"]]
        deltas = [row["delta"] for row in profile["rows"]]
        flags = [row["is_high_vulnerability"] for row in profile["rows"]]
        # Use same color scheme as individual plots
        colors = [COLOR_HIGH_VULN if is_high else COLOR_OTHER for is_high in flags]

        # Create bar chart for this subplot
        ax.bar(classes, deltas, color=colors, edgecolor="black")
        
        # Add threshold line (specific to this profile)
        threshold = profile.get("threshold_mu_plus_sigma", profile.get("threshold", 0.0))
        ax.axhline(threshold, color=COLOR_THRESHOLD, linestyle="--", linewidth=1.2)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.grid(axis="y", linestyle=":", alpha=0.35)

        # Subplot title shows architecture and domain pair
        ax.set_title(f"{profile['architecture']}: {profile['source_dataset']}->{profile['target_dataset']}")
        ax.set_ylabel("Delta")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)

    # Hide any unused subplots (in case we have fewer than 4 profiles)
    for ax in axes_list[n:]:
        ax.axis("off")

    # Add shared legend at the top center
    legend_handles = [
        Patch(facecolor=COLOR_HIGH_VULN, edgecolor="black", label="High-vulnerability class"),
        Patch(facecolor=COLOR_OTHER, edgecolor="black", label="Other class"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(png_path)
    plt.close(fig)


def main() -> None:
    """
    Main orchestration function: generate degradation profiles for all architecture-domain pairs.
    
    Workflow:
        1. Parse command-line arguments (architectures, datasets, paths)
        2. For each architecture:
            a. Load source domain (Cityscapes) metrics
            b. For each target domain (BDD100K, IDD):
                i. Load target domain metrics
                ii. Compute degradation profile
                iii. Save profile as JSON, CSV, and PNG
                iv. Append to master summary
        3. Generate combined 2×2 overview figure
        4. Save comprehensive summary JSON
    """
    apply_publication_style()

    # Set up command-line argument parser
    parser = argparse.ArgumentParser(
        description=(
            "Build degradation profiles per architecture-target pair using delta = IoU(source) - IoU(target). "
            "High-vulnerability classes satisfy delta > (mu_delta + sigma_delta)."
        )
    )
    parser.add_argument(
        "--stats-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "statistics",
        help="Directory with <architecture>/<dataset>/*_simple_metrics.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "statistics" / "degradation_profiles",
        help="Where profile CSV/JSON outputs are written",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=["deeplabv3plus", "segformer"],
        help="Architectures to process",
    )
    parser.add_argument(
        "--source-dataset",
        type=str,
        default="cityscapes",
        help="Source dataset used as reference domain",
    )
    parser.add_argument(
        "--target-datasets",
        nargs="+",
        default=["bdd100k", "idd"],
        help="Target datasets for cross-domain degradation profiles",
    )
    args = parser.parse_args()

    # Initialize containers for collecting results
    all_profiles = []
    profile_plots_dir = args.output_dir / "figures"

    # Main loop: process all architecture-target pairs
    for architecture in args.architectures:
        # Load source domain (reference) metrics once per architecture
        source_metrics_file = find_metrics_file(args.stats_root, architecture, args.source_dataset)
        source_order, source_iou = read_metrics(source_metrics_file)

        # For each target domain, compute degradation profile
        for target_dataset in args.target_datasets:
            # Load target domain metrics
            target_metrics_file = find_metrics_file(args.stats_root, architecture, target_dataset)
            _, target_iou = read_metrics(target_metrics_file)

            # Compute the degradation profile for this architecture-target pair
            profile = compute_profile(
                architecture=architecture,
                source_dataset=args.source_dataset,
                target_dataset=target_dataset,
                source_order=source_order,
                source_iou=source_iou,
                target_iou=target_iou,
            )

            # Generate output filename stem (used for all output formats)
            stem = f"{architecture}_{args.source_dataset}_to_{target_dataset}_degradation_profile"
            
            # Write outputs in multiple formats
            write_profile_json(profile, args.output_dir / f"{stem}.json")
            write_profile_csv(profile, args.output_dir / f"{stem}.csv")
            plot_profile(profile, profile_plots_dir / f"{stem}.png")

            # Add to summary (simplified version for overview)
            all_profiles.append(
                {
                    "architecture": architecture,
                    "source_dataset": args.source_dataset,
                    "target_dataset": target_dataset,
                    "mu_delta": profile["mu_delta"],
                    "sigma_delta": profile["sigma_delta"],
                    "threshold": profile["threshold_mu_plus_sigma"],
                    "num_classes_used": profile["num_classes_used"],
                    "num_high_vulnerability": len(profile["high_vulnerability_classes"]),
                    "high_vulnerability_classes": profile["high_vulnerability_classes"],
                    "rows": profile["rows"],
                }
            )

            # Print status to console
            print(
                f"[{architecture}] {args.source_dataset} -> {target_dataset}: "
                f"{len(profile['high_vulnerability_classes'])} high-vulnerability classes"
            )

    # Generate master summary (aggregates all profiles with metadata)
    summary_path = args.output_dir / "degradation_profiles_summary.json"
    summary = {
        "delta_definition": "delta = IoU(source) - IoU(target)",
        "high_vulnerability_rule": "delta > mu_delta + sigma_delta",
        "profiles": all_profiles,
    }
    write_profile_json(summary, summary_path)

    # Generate 2×2 overview figure comparing all profiles
    combined_png_path = profile_plots_dir / "degradation_profiles_overview.png"
    plot_combined_profiles(all_profiles, combined_png_path)

    # Print completion messages
    print(f"Saved summary: {summary_path}")
    print(f"Saved combined figure: {combined_png_path}")


if __name__ == "__main__":
    main()
