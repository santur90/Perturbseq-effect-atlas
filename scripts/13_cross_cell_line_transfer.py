#!/usr/bin/env python3
"""Leakage-aware K562 <-> RPE1 perturbation-response transfer benchmark."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perturbseq_atlas.cross_cell import (
    align_matrices,
    bootstrap_summary,
    cross_validate_direction,
    load_effect_matrix,
    neighborhood_conservation,
    write_json,
)

METHOD_LABELS = {
    "training_mean": "Target training mean",
    "source_identity": "Source response (identity)",
    "gene_wise_calibration": "Gene-wise calibration",
    "source_knn_transfer": "Source-kNN transfer",
    "pca_ridge": "PCA + ridge",
    "pca_ridge_shuffled": "PCA + ridge (shuffled)",
}


def make_figure(per_gene: pd.DataFrame, summary: pd.DataFrame, neighborhood: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    metric = summary[summary.metric == "residual_cosine"].copy()
    directions = list(metric.direction.unique())
    methods = [m for m in METHOD_LABELS if m in set(metric.method)]
    width = 0.8 / max(len(directions), 1)
    x = np.arange(len(methods))
    for j, direction in enumerate(directions):
        q = metric.set_index(["direction", "method"])
        means = np.array([q.loc[(direction, m), "mean"] for m in methods])
        low = np.array([q.loc[(direction, m), "ci_low"] for m in methods])
        high = np.array([q.loc[(direction, m), "ci_high"] for m in methods])
        axes[0].bar(x + (j - (len(directions)-1)/2)*width, means, width, label=direction)
        axes[0].errorbar(x + (j - (len(directions)-1)/2)*width, means, [means-low, high-means], fmt="none", c="black", lw=1)
    axes[0].axhline(0, color="0.4", lw=0.8)
    axes[0].set_xticks(x, [METHOD_LABELS[m] for m in methods], rotation=45, ha="right")
    axes[0].set_ylabel("Residual cosine (gene-specific signal)")
    axes[0].set_title("A  Cross-cell response prediction")
    axes[0].legend(frameon=False, fontsize=8)

    observed = per_gene[per_gene.method == "source_identity"]
    by_direction = {
        d: observed.loc[observed.direction == d].set_index("gene")["pearson"].sort_index() for d in directions
    }
    first = by_direction[directions[0]]
    identical = all(
        v.index.equals(first.index) and np.allclose(v.to_numpy(), first.to_numpy(), equal_nan=True)
        for v in by_direction.values()
    )
    if identical:  # the per-gene correlation is symmetric, so draw it once
        axes[1].boxplot([first.to_numpy()], tick_labels=[f"K562 vs RPE1\n(n={len(first)} genes)"], showfliers=False)
    else:
        axes[1].boxplot([by_direction[d].to_numpy() for d in directions], tick_labels=directions, showfliers=False)
    axes[1].axhline(0, color="0.5", lw=0.8)
    axes[1].set_ylabel("Pearson across response genes")
    axes[1].set_title("B  Observed cross-line concordance")

    axes[2].scatter(neighborhood.cross_line_pearson, neighborhood.neighbor_jaccard, s=12, alpha=0.55, edgecolor="none")
    axes[2].set_xlabel("K562-RPE1 response Pearson")
    axes[2].set_ylabel("Top-k neighbor Jaccard")
    axes[2].set_title("C  Conserved functional neighborhoods")
    fig.suptitle("Cross-cell-line perturbation-response transfer on shared essential genes", y=1.02)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k562-matrix", type=Path, required=True)
    p.add_argument("--rpe1-matrix", type=Path, required=True)
    p.add_argument("--outdir", type=Path, default=Path("results"))
    p.add_argument("--direction", choices=["both", "k562-to-rpe1", "rpe1-to-k562"], default="both")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--components", type=int, default=50)
    p.add_argument("--ridge-alpha", type=float, default=10.0)
    p.add_argument("--neighbors", type=int, default=20)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--random-state", type=int, default=19)
    p.add_argument("--min-shared-targets", type=int, default=50)
    p.add_argument("--min-shared-features", type=int, default=500)
    args = p.parse_args()

    k562 = load_effect_matrix(args.k562_matrix, "K562")
    rpe1 = load_effect_matrix(args.rpe1_matrix, "RPE1")
    k562, rpe1, alignment = align_matrices(
        k562, rpe1, args.min_shared_targets, args.min_shared_features
    )
    print(f"Aligned: {alignment['shared_targets']} perturbed genes x {alignment['shared_features']} response genes")

    frames = []
    common = dict(
        n_splits=args.folds,
        n_components=args.components,
        ridge_alpha=args.ridge_alpha,
        neighbors=args.neighbors,
        top_k=args.top_k,
        random_state=args.random_state,
    )
    if args.direction in {"both", "k562-to-rpe1"}:
        frames.append(cross_validate_direction(k562, rpe1, "K562->RPE1", **common))
    if args.direction in {"both", "rpe1-to-k562"}:
        frames.append(cross_validate_direction(rpe1, k562, "RPE1->K562", **common))
    per_gene = pd.concat(frames, ignore_index=True)
    metrics = ["pearson", "cosine", "residual_cosine", f"top{args.top_k}_overlap", f"top{args.top_k}_sign_agreement"]
    summary = bootstrap_summary(per_gene, metrics, args.bootstrap, args.random_state)
    neighborhood, neighborhood_summary = neighborhood_conservation(
        k562, rpe1, args.neighbors, max(args.bootstrap, 100), args.random_state
    )

    tables = args.outdir / "tables"
    figures = args.outdir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    per_gene.to_csv(tables / "cross_cell_per_gene_metrics.csv", index=False)
    summary.to_csv(tables / "cross_cell_summary.csv", index=False)
    neighborhood.sort_values(["neighbor_jaccard", "cross_line_pearson"]).to_csv(
        tables / "cross_cell_neighborhood_conservation.csv", index=False
    )
    pd.DataFrame([alignment]).to_csv(tables / "cross_cell_alignment.csv", index=False)
    write_json(neighborhood_summary, tables / "cross_cell_neighborhood_summary.json")
    metadata = vars(args).copy()
    metadata.update({"k562_matrix": str(args.k562_matrix), "rpe1_matrix": str(args.rpe1_matrix), "alignment": alignment})
    metadata = {k: (str(v) if isinstance(v, Path) else v) for k, v in metadata.items()}
    write_json(metadata, tables / "cross_cell_run_metadata.json")
    make_figure(per_gene, summary, neighborhood, figures / "13_cross_cell_transfer.png")

    cols = ["direction", "method", "mean", "ci_low", "ci_high", "delta_vs_training_mean", "delta_ci_low", "delta_ci_high"]
    print("\nPrimary gene-specific metric (residual cosine):")
    print(summary[summary.metric == "residual_cosine"][cols].round(3).to_string(index=False))
    print("\nNeighborhood conservation:")
    print(json.dumps(neighborhood_summary, indent=2))


if __name__ == "__main__":
    main()
