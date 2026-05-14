import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from scipy.stats import spearmanr
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


def read_degradation_profile(json_path: Path) -> Tuple[List[str], List[float]]:
    """Read degradation profile JSON and return class rankings by delta."""
    with json_path.open("r", encoding="utf-8") as f:
        profile = json.load(f)
    
    classes = [row["class"] for row in profile["rows"]]
    ranks = list(range(1, len(classes) + 1))
    
    return classes, ranks


def align_rankings(
    classes_a: List[str],
    ranks_a: List[float],
    classes_b: List[str],
    ranks_b: List[float],
) -> Tuple[List[float], List[float]]:
    """Align two rankings to common classes and return aligned rank arrays."""
    common_classes = set(classes_a).intersection(classes_b)
    if not common_classes:
        raise RuntimeError("No shared classes between architectures")
    
    aligned_a = []
    aligned_b = []
    
    for class_name in sorted(common_classes):
        idx_a = classes_a.index(class_name)
        idx_b = classes_b.index(class_name)
        aligned_a.append(ranks_a[idx_a])
        aligned_b.append(ranks_b[idx_b])
    
    return aligned_a, aligned_b


def compute_correlation(profile_a_path: Path, profile_b_path: Path) -> Dict:
    """Compute Spearman correlation between two degradation profiles."""
    classes_a, ranks_a = read_degradation_profile(profile_a_path)
    classes_b, ranks_b = read_degradation_profile(profile_b_path)
    
    aligned_a, aligned_b = align_rankings(classes_a, ranks_a, classes_b, ranks_b)
    
    rs, p_value = spearmanr(aligned_a, aligned_b)
    
    return {
        "profile_a": str(profile_a_path.name),
        "profile_b": str(profile_b_path.name),
        "num_classes": len(aligned_a),
        "spearman_rs": float(rs),
        "p_value": float(p_value),
        "significant_at_0_05": bool(p_value < 0.05),
        "interpretation": (
            "High correlation: architecture-independent vulnerabilities (geographic shift effects)"
            if rs > 0.6
            else "Low correlation: architecture-specific vulnerabilities (model-dependent effects)"
        ),
    }


def find_profile(stats_root: Path, architecture: str, source: str, target: str) -> Path:
    """Find a degradation profile JSON by architecture and domain pair."""
    profile_path = (
        stats_root
        / "degradation_profiles"
        / f"{architecture}_{source}_to_{target}_degradation_profile.json"
    )
    if not profile_path.exists():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    return profile_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Spearman rank correlation of vulnerability rankings between architectures. "
            "High correlation suggests architecture-independent degradation patterns; "
            "low correlation suggests architecture-specific vulnerabilities."
        )
    )
    parser.add_argument(
        "--stats-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results" / "statistics",
        help="Directory containing degradation_profiles/",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for results (default: stats-root/degradation_profiles/cross_architecture)",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=["deeplabv3plus", "segformer"],
        help="Architectures to compare",
    )
    parser.add_argument(
        "--source-dataset",
        type=str,
        default="cityscapes",
        help="Source dataset",
    )
    parser.add_argument(
        "--target-datasets",
        nargs="+",
        default=["bdd100k", "idd"],
        help="Target datasets for comparison",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or (args.stats_root / "degradation_profiles" / "cross_architecture")
    output_dir.mkdir(parents=True, exist_ok=True)

    correlations_by_target = {}

    for target in args.target_datasets:
        target_correlations = []

        for i, arch_a in enumerate(args.architectures):
            for arch_b in args.architectures[i + 1 :]:
                profile_a = find_profile(args.stats_root, arch_a, args.source_dataset, target)
                profile_b = find_profile(args.stats_root, arch_b, args.source_dataset, target)

                result = compute_correlation(profile_a, profile_b)
                target_correlations.append(result)

                rs = result["spearman_rs"]
                p_val = result["p_value"]
                sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"

                print(
                    f"[{target}] {arch_a} vs {arch_b}: "
                    f"rs={rs:.3f} (p={p_val:.4f}) {sig} → {result['interpretation']}"
                )

        correlations_by_target[target] = target_correlations

    summary = {
        "source_dataset": args.source_dataset,
        "target_datasets": args.target_datasets,
        "architectures": args.architectures,
        "methodology": (
            "Spearman rank correlation between degradation rankings across architectures. "
            "Measures agreement on class vulnerability ordering independent of magnitude differences."
        ),
        "results_by_target": correlations_by_target,
    }

    summary_path = output_dir / "cross_architecture_correlation_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved summary: {summary_path}")

    plot_correlations(correlations_by_target, output_dir)
    plot_scatter_correlations(args.stats_root, args.source_dataset, args.target_datasets, output_dir)


def plot_correlations(correlations_by_target: Dict[str, List[Dict]], output_dir: Path) -> None:
    """Plot correlation values for each target domain."""
    for target, correlations in correlations_by_target.items():
        if not correlations:
            continue

        fig, ax = plt.subplots(figsize=(10, 4))

        rs_values = [c["spearman_rs"] for c in correlations]
        p_values = [c["p_value"] for c in correlations]
        
        colors = ["#2ca02c" if rs > 0.6 else "#d62728" for rs in rs_values]
        ax.scatter(range(len(rs_values)), rs_values, s=80, c=colors, edgecolors="black", linewidths=2, zorder=3)

        ax.set_ylim(-1.0, 1.0)
        ax.set_xlim(-0.5, 1.2)
        ax.set_ylabel("Spearman Correlation (rs)", fontsize=12)
        ax.set_title(f"Vulnerability Ranking Agreement: {target.upper()}", fontsize=13, fontweight="bold")
        ax.set_xticks([0])
        ax.set_xticklabels(["DeepLabV3+ ↔ SegFormer"])
        ax.grid(axis="y", linestyle=":", alpha=0.35)

        for i, (rs, p_val) in enumerate(zip(rs_values, p_values)):
            sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"
            label_text = f"{rs:.3f} {sig}"
            ax.text(
                i + 0.15,
                rs,
                label_text,
                ha="left",
                va="center",
                fontsize=10,
                fontweight="bold",
            )

        ax.axhline(0.6, color="#ff7f0e", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.text(0.5, 0.62, "High Agreement (rs > 0.6)", fontsize=9, ha="right", color="#ff7f0e")

        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.text(-0.35, -0.1, "No Correlation (rs = 0)", fontsize=8, color="gray")

        plt.tight_layout()
        png_path = output_dir / f"cross_architecture_correlation_{target}.png"
        plt.savefig(png_path, dpi=300)
        plt.close(fig)
        print(f"Saved correlation plot: {png_path}")


def plot_scatter_correlations(stats_root: Path, source: str, targets: List[str], output_dir: Path) -> None:
    """Plot traditional scatter plots of rank correlations (x=arch1 ranks, y=arch2 ranks)."""
    arch_a, arch_b = "deeplabv3plus", "segformer"
    
    for target in targets:
        profile_a_path = find_profile(stats_root, arch_a, source, target)
        profile_b_path = find_profile(stats_root, arch_b, source, target)
        
        classes_a, ranks_a = read_degradation_profile(profile_a_path)
        classes_b, ranks_b = read_degradation_profile(profile_b_path)
        
        aligned_a, aligned_b = align_rankings(classes_a, ranks_a, classes_b, ranks_b)
        
        # Get aligned class names
        common_classes = set(classes_a).intersection(classes_b)
        aligned_classes = sorted(common_classes)
        
        rs, p_val = spearmanr(aligned_a, aligned_b)
        
        fig, ax = plt.subplots(figsize=(10, 10))
        
        # Scatter plot
        ax.scatter(aligned_a, aligned_b, s=120, c="#4472C4", edgecolors="black", linewidths=1.5, alpha=0.7, zorder=3)
        
        # Add class name labels
        for i, (x, y, class_name) in enumerate(zip(aligned_a, aligned_b, aligned_classes)):
            ax.annotate(
                class_name,
                xy=(x, y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
                alpha=0.8,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.7)
            )
        
        # Perfect correlation diagonal line
        max_rank = len(aligned_a)
        ax.plot([1, max_rank], [1, max_rank], "r--", linewidth=2, alpha=0.6, label="Perfect correlation (y=x)")
        
        # Axes
        ax.set_xlabel(f"DeepLabV3+ Degradation Rank", fontsize=12, fontweight="bold")
        ax.set_ylabel(f"SegFormer Degradation Rank", fontsize=12, fontweight="bold")
        ax.set_title(
            f"Vulnerability Ranking Comparison: {target.upper()}\n"
            f"Spearman rs = {rs:.3f} (p={p_val:.4f})",
            fontsize=13,
            fontweight="bold"
        )
        
        ax.set_xlim(0.5, max_rank + 0.5)
        ax.set_ylim(0.5, max_rank + 0.5)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.3)
        ax.legend(fontsize=10)
        
        plt.tight_layout()
        png_path = output_dir / f"cross_architecture_correlation_scatter_{target}.png"
        plt.savefig(png_path, dpi=300)
        plt.close(fig)
        print(f"Saved scatter plot: {png_path}")


if __name__ == "__main__":
    main()
