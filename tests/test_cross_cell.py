from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from perturbseq_atlas.cross_cell import (
    EffectMatrix,
    align_matrices,
    bootstrap_summary,
    canonical_gene_label,
    collapse_targets,
    cross_validate_direction,
    neighborhood_conservation,
    predict_gene_wise_calibration,
    pseudobulk_effects,
    save_effect_matrix,
)


def synthetic(seed=0, n=72, p=180):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n, 8))
    load = rng.normal(size=(8, p))
    shared = latent @ load
    x = shared + rng.normal(scale=0.35, size=(n, p))
    y = 0.75 * shared + 0.20 * np.tanh(shared) + rng.normal(scale=0.45, size=(n, p))
    targets = np.array([f"G{i}" for i in range(n)])
    features = np.array([f"R{i}" for i in range(p)])
    return EffectMatrix(x, targets, features, "K562"), EffectMatrix(y, targets, features, "RPE1")


def test_canonical_replogle_labels():
    assert canonical_gene_label("1301_CCDC86_P1P2") == "CCDC86"
    assert canonical_gene_label("ZNF236_P1") == "ZNF236"
    assert canonical_gene_label("non-targeting") == "NON-TARGETING"


def test_collapse_promoter_duplicates_by_median():
    m = EffectMatrix(np.array([[1, 4], [3, 2], [9, 9]]), ["A_P1", "A_P2", "B_P1"], ["X", "Y"])
    got = collapse_targets(m)
    assert got.targets.tolist() == ["A", "B"]
    np.testing.assert_allclose(got.values[0], [2, 3])


def test_alignment_uses_only_shared_labels_and_filters_nonfinite():
    a = EffectMatrix(np.array([[1, 2, 3], [2, 3, 4]]), ["A", "B"], ["X", "Y", "Z"])
    b = EffectMatrix(np.array([[4, 5, 6], [7, 8, 9]]), ["B", "A"], ["Y", "X", "W"])
    aa, bb, info = align_matrices(a, b, min_shared_targets=2, min_shared_features=2)
    assert aa.targets.tolist() == bb.targets.tolist() == ["A", "B"]
    assert aa.features.tolist() == bb.features.tolist() == ["X", "Y"]
    assert info["shared_targets"] == 2


def test_gene_wise_calibration_recovers_affine_mapping():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 20))
    slope = rng.uniform(0.4, 1.5, size=20)
    offset = rng.normal(size=20)
    y = offset + x * slope
    pred = predict_gene_wise_calibration(x[:40], y[:40], x[40:], shrinkage=0)
    np.testing.assert_allclose(pred, y[40:], atol=1e-6)


def test_cross_validation_is_gene_disjoint_and_signal_beats_mean():
    a, b = synthetic()
    out = cross_validate_direction(a, b, "K562->RPE1", n_splits=4, n_components=8, neighbors=8, top_k=30)
    assert out.groupby(["method", "gene"]).size().eq(1).all()
    mean = out.groupby("method").residual_cosine.mean()
    assert mean["pca_ridge"] > mean["training_mean"] + 0.45
    assert mean["source_knn_transfer"] > mean["training_mean"] + 0.30
    assert mean["pca_ridge_shuffled"] < mean["pca_ridge"] - 0.30
    for fold, frame in out.groupby("fold"):
        test_genes = set(frame.gene)
        assert len(test_genes) == frame.n_test.iloc[0]
        assert frame.n_train.iloc[0] + frame.n_test.iloc[0] == len(a.targets)


def test_bootstrap_is_deterministic_and_paired():
    a, b = synthetic(n=48, p=100)
    out = cross_validate_direction(a, b, "x", n_splits=3, n_components=6, neighbors=5, top_k=20)
    one = bootstrap_summary(out, ["residual_cosine"], 100, 3)
    two = bootstrap_summary(out, ["residual_cosine"], 100, 3)
    assert one.equals(two)
    pca = one[one.method == "pca_ridge"].iloc[0]
    assert pca.delta_vs_training_mean > 0.4


def test_neighborhood_conservation_detects_shared_geometry():
    a, b = synthetic(n=60, p=80)
    frame, summary = neighborhood_conservation(a, b, k=8, n_random=200, random_state=4)
    assert summary["mean_neighbor_jaccard"] > summary["random_mean_neighbor_jaccard"]
    assert len(frame) == 60
    assert frame.neighbor_overlap.max() <= 8


def test_pseudobulk_sparse_matches_dense_and_subtracts_controls():
    x = np.array([
        [10, 0], [8, 0], [0, 10], [0, 8], [2, 2], [2, 2]
    ], dtype=float)
    labels = ["A_P1", "A_P2", "B_P1", "B_P2", "non-targeting", "non-targeting"]
    dense, qc1 = pseudobulk_effects(x, labels, ["G1", "G2"], min_cells=2, normalize_log1p=False)
    sp, qc2 = pseudobulk_effects(sparse.csr_matrix(x), labels, ["G1", "G2"], min_cells=2, normalize_log1p=False)
    np.testing.assert_allclose(dense.values, sp.values)
    assert dense.targets.tolist() == ["A", "B"]
    np.testing.assert_allclose(dense.values[0], [7, -2])
    assert qc1.equals(qc2)


def test_cli_smoke_writes_all_outputs(tmp_path):
    a, b = synthetic(n=36, p=70)
    ap, bp = tmp_path / "a.npz", tmp_path / "b.npz"
    save_effect_matrix(a, ap); save_effect_matrix(b, bp)
    out = tmp_path / "results"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "13_cross_cell_line_transfer.py"),
        "--k562-matrix", str(ap), "--rpe1-matrix", str(bp), "--outdir", str(out),
        "--folds", "3", "--components", "5", "--neighbors", "5", "--top-k", "15",
        "--bootstrap", "30", "--min-shared-targets", "20", "--min-shared-features", "50",
    ]
    run = subprocess.run(cmd, check=True, text=True, capture_output=True)
    assert "Aligned: 36 perturbed genes x 70 response genes" in run.stdout
    expected = [
        out / "tables/cross_cell_per_gene_metrics.csv",
        out / "tables/cross_cell_summary.csv",
        out / "tables/cross_cell_neighborhood_conservation.csv",
        out / "tables/cross_cell_run_metadata.json",
        out / "figures/13_cross_cell_transfer.png",
    ]
    assert all(p.exists() and p.stat().st_size > 0 for p in expected)
