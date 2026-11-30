#!/usr/bin/env python3
"""Prepare matched K562-essential and RPE1-essential pseudobulk effect matrices."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perturbseq_atlas.cross_cell import pseudobulk_effects, save_effect_matrix, write_json


def read_h5ad(path: Path, obs_key: str | None, feature_key: str | None, already_normalized: bool, min_cells: int, name: str):
    try:
        import anndata as ad
    except ImportError as exc:
        raise SystemExit('anndata is required; install the project environment with scanpy/anndata') from exc
    data = ad.read_h5ad(path)
    obs_candidates = [obs_key, "perturbation", "gene", "condition", "target", "gene_symbol"]
    obs = next((k for k in obs_candidates if k and k in data.obs.columns), None)
    if obs is None:
        raise ValueError(f"could not identify perturbation column; available obs columns: {list(data.obs.columns)}")
    if "nperts" in data.obs.columns:
        keep = data.obs["nperts"].astype(float).to_numpy() <= 1
        data = data[keep]
    if feature_key:
        if feature_key not in data.var.columns:
            raise ValueError(f"feature key {feature_key!r} not found in var")
        features = data.var[feature_key].astype(str).to_numpy()
    elif "gene_name" in data.var.columns:
        features = data.var["gene_name"].astype(str).to_numpy()
    else:
        features = data.var_names.astype(str).to_numpy()
    matrix, qc = pseudobulk_effects(
        data.X,
        data.obs[obs].astype(str).to_numpy(),
        features,
        min_cells=min_cells,
        normalize_log1p=not already_normalized,
        name=name,
    )
    return matrix, qc, obs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k562-h5ad", type=Path, required=True)
    p.add_argument("--rpe1-h5ad", type=Path, required=True)
    p.add_argument("--outdir", type=Path, default=Path("data/processed"))
    p.add_argument("--obs-key", default=None, help="Override perturbation column for both files")
    p.add_argument("--feature-key", default=None, help="Override response-gene column in var")
    p.add_argument("--min-cells", type=int, default=25)
    p.add_argument("--already-normalized", action="store_true", help="Skip normalize_total(1e4)+log1p")
    args = p.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    metadata = {"min_cells": args.min_cells, "already_normalized": args.already_normalized, "inputs": {}}
    for name, path in [("K562", args.k562_h5ad), ("RPE1", args.rpe1_h5ad)]:
        matrix, qc, obs = read_h5ad(path, args.obs_key, args.feature_key, args.already_normalized, args.min_cells, name)
        out = args.outdir / f"{name.lower()}_essential_effects.npz"
        save_effect_matrix(matrix, out)
        qc.to_csv(args.outdir / f"{name.lower()}_essential_pseudobulk_qc.csv", index=False)
        metadata["inputs"][name] = {
            "path": str(path), "obs_key": obs, "n_targets": len(matrix.targets), "n_features": len(matrix.features)
        }
        print(f"{name}: {len(matrix.targets)} retained perturbations x {len(matrix.features)} response genes -> {out}")
    write_json(metadata, args.outdir / "cross_cell_preparation_metadata.json")


if __name__ == "__main__":
    main()
