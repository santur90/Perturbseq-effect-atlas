"""Cross-cell-line perturbation-response transfer utilities.

The primary use case is Replogle et al. K562-essential <-> RPE1-essential
Perturb-seq.  All predictive splits are over perturbed genes: a gene is never
present in both the training and test portion of a fold.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import re
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

_CONTROL_RE = re.compile(r"NON[-_ ]?TARGET|\bNTC\b|NEGATIVE[-_ ]?CONTROL|^CONTROL$", re.I)
_PROMOTER_RE = re.compile(r"_(?:P\d+(?:P\d+)*|PROMOTER\d+|SG\d+)$", re.I)


@dataclass(frozen=True)
class EffectMatrix:
    """Dense perturbation-by-response-gene effect matrix."""

    values: np.ndarray
    targets: np.ndarray
    features: np.ndarray
    name: str = "matrix"

    def __post_init__(self) -> None:
        x = np.asarray(self.values)
        t = np.asarray(self.targets, dtype=str)
        f = np.asarray(self.features, dtype=str)
        if x.ndim != 2:
            raise ValueError("values must be two-dimensional")
        if x.shape != (len(t), len(f)):
            raise ValueError("matrix shape does not match target/feature labels")
        object.__setattr__(self, "values", x.astype(np.float32, copy=False))
        object.__setattr__(self, "targets", t)
        object.__setattr__(self, "features", f)


def canonical_gene_label(label: object) -> str:
    """Normalize Replogle/scPerturb perturbation labels to an uppercase symbol."""
    s = str(label).strip().upper().replace(" ", "_")
    if _CONTROL_RE.search(s):
        return "NON-TARGETING"
    parts = s.split("_")
    if len(parts) > 1 and parts[0].isdigit():
        s = "_".join(parts[1:])
    s = _PROMOTER_RE.sub("", s)
    return s


def canonical_feature_label(label: object) -> str:
    s = str(label).strip().upper()
    if s.startswith("ENSG") and "." in s:
        s = s.split(".", 1)[0]
    return s


def _collapse_duplicate_columns(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray([canonical_feature_label(v) for v in labels], dtype=str)
    unique = np.asarray(list(dict.fromkeys(labels.tolist())), dtype=str)
    if len(unique) == len(labels):
        return np.asarray(x), labels
    index = {g: i for i, g in enumerate(unique)}
    out = np.zeros((x.shape[0], len(unique)), dtype=np.float64)
    counts = np.zeros(len(unique), dtype=np.int64)
    for j, gene in enumerate(labels):
        out[:, index[gene]] += x[:, j]
        counts[index[gene]] += 1
    out /= counts[None, :]
    return out, unique


def collapse_targets(matrix: EffectMatrix) -> EffectMatrix:
    """Collapse promoter/guide variants of one target by coordinate-wise median."""
    labels = np.asarray([canonical_gene_label(v) for v in matrix.targets], dtype=str)
    x, features = _collapse_duplicate_columns(matrix.values, matrix.features)
    keep = labels != "NON-TARGETING"
    labels, x = labels[keep], x[keep]
    unique = np.asarray(sorted(set(labels.tolist())), dtype=str)
    out = np.vstack([np.nanmedian(x[labels == g], axis=0) for g in unique])
    return EffectMatrix(out, unique, features, matrix.name)


def save_effect_matrix(matrix: EffectMatrix, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=matrix.values, targets=matrix.targets, features=matrix.features, name=matrix.name)


def load_effect_matrix(path: str | Path, name: str | None = None) -> EffectMatrix:
    """Load NPZ (X/targets/features) or a target-by-feature CSV/TSV."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        z = np.load(path, allow_pickle=False)
        key = "X" if "X" in z else "matrix"
        inferred = str(z["name"]) if "name" in z else path.stem
        return EffectMatrix(z[key], z["targets"], z["features"], name or inferred)
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    frame = pd.read_csv(path, sep=sep)
    if frame.shape[1] < 3:
        raise ValueError(f"{path} must have a target column and at least two response-gene columns")
    return EffectMatrix(
        frame.iloc[:, 1:].to_numpy(dtype=np.float32),
        frame.iloc[:, 0].astype(str).to_numpy(),
        frame.columns[1:].astype(str).to_numpy(),
        name or path.stem,
    )


def align_matrices(
    a: EffectMatrix,
    b: EffectMatrix,
    min_shared_targets: int = 20,
    min_shared_features: int = 100,
) -> tuple[EffectMatrix, EffectMatrix, dict]:
    """Collapse duplicates and align two matrices without using response values."""
    a, b = collapse_targets(a), collapse_targets(b)
    shared_targets = sorted(set(a.targets) & set(b.targets))
    b_features = set(b.features)
    shared_features = [g for g in a.features if g in b_features]
    if len(shared_targets) < min_shared_targets:
        raise ValueError(f"only {len(shared_targets)} shared perturbations; expected >= {min_shared_targets}")
    if len(shared_features) < min_shared_features:
        raise ValueError(f"only {len(shared_features)} shared response genes; expected >= {min_shared_features}")

    a_row = {g: i for i, g in enumerate(a.targets)}
    b_row = {g: i for i, g in enumerate(b.targets)}
    a_col = {g: i for i, g in enumerate(a.features)}
    b_col = {g: i for i, g in enumerate(b.features)}
    xa = a.values[[a_row[g] for g in shared_targets]][:, [a_col[g] for g in shared_features]]
    xb = b.values[[b_row[g] for g in shared_targets]][:, [b_col[g] for g in shared_features]]

    finite_columns = np.isfinite(xa).all(axis=0) & np.isfinite(xb).all(axis=0)
    xa, xb = xa[:, finite_columns], xb[:, finite_columns]
    features = np.asarray(shared_features, dtype=str)[finite_columns]
    finite_rows = np.isfinite(xa).all(axis=1) & np.isfinite(xb).all(axis=1)
    targets = np.asarray(shared_targets, dtype=str)[finite_rows]
    xa, xb = xa[finite_rows], xb[finite_rows]
    if len(targets) < min_shared_targets or len(features) < min_shared_features:
        raise ValueError("non-finite filtering left too few aligned targets or response genes")

    info = {
        "shared_targets_before_finite_filter": len(shared_targets),
        "shared_features_before_finite_filter": len(shared_features),
        "shared_targets": len(targets),
        "shared_features": len(features),
        "dropped_nonfinite_targets": len(shared_targets) - len(targets),
        "dropped_nonfinite_features": len(shared_features) - len(features),
    }
    return EffectMatrix(xa, targets, features, a.name), EffectMatrix(xb, targets, features, b.name), info


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0


def top_k_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(k, len(a))
    if k <= 0:
        return 0.0
    ia = np.argpartition(np.abs(a), -k)[-k:]
    ib = np.argpartition(np.abs(b), -k)[-k:]
    return float(len(set(ia.tolist()) & set(ib.tolist())) / k)


def top_k_sign_agreement(pred: np.ndarray, truth: np.ndarray, k: int) -> float:
    k = min(k, len(truth))
    if k <= 0:
        return 0.0
    idx = np.argpartition(np.abs(truth), -k)[-k:]
    return float(np.mean(np.sign(pred[idx]) == np.sign(truth[idx])))


def predict_gene_wise_calibration(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    shrinkage: float = 0.05,
) -> np.ndarray:
    """Per-response-gene linear calibration, fitted on training perturbations only."""
    xm, ym = x_train.mean(axis=0), y_train.mean(axis=0)
    xc, yc = x_train - xm, y_train - ym
    den = np.sum(xc * xc, axis=0)
    positive = den[den > 0]
    ridge = shrinkage * (float(np.median(positive)) if len(positive) else 1.0)
    slope = np.sum(xc * yc, axis=0) / (den + ridge)
    return ym + (x_test - xm) * slope


def predict_knn_transfer(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    k: int = 20,
    temperature: float = 0.10,
) -> np.ndarray:
    """Map source-line neighbors to their observed target-line responses."""
    k = max(1, min(k, len(x_train)))
    xn = x_train / np.maximum(np.linalg.norm(x_train, axis=1, keepdims=True), 1e-12)
    qn = x_test / np.maximum(np.linalg.norm(x_test, axis=1, keepdims=True), 1e-12)
    sim = qn @ xn.T
    idx = np.argpartition(sim, -k, axis=1)[:, -k:]
    s = np.take_along_axis(sim, idx, axis=1)
    w = np.exp((s - s.max(axis=1, keepdims=True)) / max(temperature, 1e-6))
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("ij,ijk->ik", w, y_train[idx])


def predict_pca_ridge(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    n_components: int = 50,
    alpha: float = 10.0,
    random_state: int = 0,
) -> np.ndarray:
    """Train-only PCA in each line plus ridge mapping between latent spaces."""
    n = max(1, min(n_components, len(x_train) - 1, x_train.shape[1], y_train.shape[1]))
    px = PCA(n_components=n, svd_solver="randomized", random_state=random_state)
    py = PCA(n_components=n, svd_solver="randomized", random_state=random_state + 1)
    zx, zy = px.fit_transform(x_train), py.fit_transform(y_train)
    model = Ridge(alpha=alpha)
    model.fit(zx, zy)
    return py.inverse_transform(model.predict(px.transform(x_test)))


def _score_prediction(
    pred: np.ndarray,
    truth: np.ndarray,
    target_mean: np.ndarray,
    features: np.ndarray,
    target: str,
    top_k: int,
) -> dict[str, float]:
    mask = features != canonical_feature_label(target)
    p, y, m = pred[mask], truth[mask], target_mean[mask]
    pr, yr = p - m, y - m
    return {
        "pearson": safe_pearson(p, y),
        "cosine": safe_cosine(p, y),
        "residual_cosine": safe_cosine(pr, yr),
        f"top{top_k}_overlap": top_k_overlap(pr, yr, top_k),
        f"top{top_k}_sign_agreement": top_k_sign_agreement(pr, yr, top_k),
    }


def cross_validate_direction(
    source: EffectMatrix,
    target: EffectMatrix,
    direction: str,
    n_splits: int = 5,
    n_components: int = 50,
    ridge_alpha: float = 10.0,
    calibration_shrinkage: float = 0.05,
    neighbors: int = 20,
    top_k: int = 100,
    random_state: int = 0,
) -> pd.DataFrame:
    """Evaluate transfer with gene-disjoint K-fold splits."""
    if not np.array_equal(source.targets, target.targets) or not np.array_equal(source.features, target.features):
        raise ValueError("source and target must be aligned before cross-validation")
    n_splits = min(n_splits, len(source.targets))
    if n_splits < 2:
        raise ValueError("at least two folds are required")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict] = []
    for fold, (train, test) in enumerate(kf.split(source.targets)):
        xtr, xte = source.values[train], source.values[test]
        ytr, yte = target.values[train], target.values[test]
        mean = ytr.mean(axis=0)
        rng = np.random.default_rng(random_state + 1009 * (fold + 1))
        predictions = {
            "training_mean": np.repeat(mean[None, :], len(test), axis=0),
            "source_identity": xte,
            "gene_wise_calibration": predict_gene_wise_calibration(xtr, ytr, xte, calibration_shrinkage),
            "source_knn_transfer": predict_knn_transfer(xtr, ytr, xte, neighbors),
            "pca_ridge": predict_pca_ridge(xtr, ytr, xte, n_components, ridge_alpha, random_state + fold),
            "pca_ridge_shuffled": predict_pca_ridge(
                xtr,
                ytr[rng.permutation(len(ytr))],
                xte,
                n_components,
                ridge_alpha,
                random_state + fold,
            ),
        }
        for local, global_idx in enumerate(test):
            gene = source.targets[global_idx]
            for method, pred in predictions.items():
                row = {
                    "direction": direction,
                    "fold": fold,
                    "gene": gene,
                    "method": method,
                    "n_train": len(train),
                    "n_test": len(test),
                }
                row.update(_score_prediction(pred[local], yte[local], mean, source.features, gene, top_k))
                rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_summary(
    per_gene: pd.DataFrame,
    metrics: Iterable[str],
    n_bootstrap: int = 1000,
    random_state: int = 0,
) -> pd.DataFrame:
    """Gene-level bootstrap intervals and paired differences from training mean."""
    rng = np.random.default_rng(random_state)
    out: list[dict] = []
    for direction, d in per_gene.groupby("direction", sort=False):
        baseline = d[d.method == "training_mean"].set_index("gene")
        for method, m in d.groupby("method", sort=False):
            m = m.set_index("gene").loc[baseline.index]
            n = len(m)
            draws = rng.integers(0, n, size=(n_bootstrap, n)) if n_bootstrap else np.empty((0, n), int)
            for metric in metrics:
                values = m[metric].to_numpy(float)
                delta = values - baseline[metric].to_numpy(float)
                boot = values[draws].mean(axis=1) if n_bootstrap else np.array([])
                boot_delta = delta[draws].mean(axis=1) if n_bootstrap else np.array([])
                out.append(
                    {
                        "direction": direction,
                        "method": method,
                        "metric": metric,
                        "n_genes": n,
                        "mean": float(values.mean()),
                        "ci_low": float(np.quantile(boot, 0.025)) if n_bootstrap else np.nan,
                        "ci_high": float(np.quantile(boot, 0.975)) if n_bootstrap else np.nan,
                        "delta_vs_training_mean": float(delta.mean()),
                        "delta_ci_low": float(np.quantile(boot_delta, 0.025)) if n_bootstrap else np.nan,
                        "delta_ci_high": float(np.quantile(boot_delta, 0.975)) if n_bootstrap else np.nan,
                    }
                )
    return pd.DataFrame(out)


def _neighbor_sets(x: np.ndarray, k: int) -> list[set[int]]:
    k = min(k, len(x) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(x)
    ind = nn.kneighbors(x, return_distance=False)
    result = []
    for i, row in enumerate(ind):
        vals = [int(v) for v in row if int(v) != i][:k]
        result.append(set(vals))
    return result


def neighborhood_conservation(
    a: EffectMatrix,
    b: EffectMatrix,
    k: int = 20,
    n_random: int = 1000,
    random_state: int = 0,
) -> tuple[pd.DataFrame, dict]:
    """Compare within-line nearest-neighbor relationships for shared targets."""
    if not np.array_equal(a.targets, b.targets):
        raise ValueError("matrices must have aligned targets")
    k = min(k, len(a.targets) - 1)
    na, nb = _neighbor_sets(a.values, k), _neighbor_sets(b.values, k)
    rows = []
    for i, gene in enumerate(a.targets):
        inter = len(na[i] & nb[i])
        rows.append(
            {
                "gene": gene,
                "neighbor_overlap": inter,
                "neighbor_jaccard": inter / (2 * k - inter) if k else 0.0,
                "cross_line_pearson": safe_pearson(a.values[i], b.values[i]),
                "cross_line_cosine": safe_cosine(a.values[i], b.values[i]),
                "k": k,
            }
        )
    frame = pd.DataFrame(rows)
    rng = np.random.default_rng(random_state)
    if k and n_random:
        h = rng.hypergeometric(k, len(a.targets) - 1 - k, k, size=(n_random, len(a.targets)))
        null = np.mean(h / np.maximum(2 * k - h, 1), axis=1)
        p = (1 + np.sum(null >= frame.neighbor_jaccard.mean())) / (n_random + 1)
        lo, hi = np.quantile(null, [0.025, 0.975])
    else:
        null, p, lo, hi = np.array([0.0]), np.nan, np.nan, np.nan
    summary = {
        "n_shared_targets": len(a.targets),
        "k": k,
        "mean_neighbor_overlap": float(frame.neighbor_overlap.mean()),
        "mean_neighbor_jaccard": float(frame.neighbor_jaccard.mean()),
        "random_mean_neighbor_jaccard": float(null.mean()),
        "random_ci_low": float(lo),
        "random_ci_high": float(hi),
        "permutation_p": float(p),
        "mean_cross_line_pearson": float(frame.cross_line_pearson.mean()),
        "median_cross_line_pearson": float(frame.cross_line_pearson.median()),
    }
    return frame, summary


def pseudobulk_effects(
    x: np.ndarray | sparse.spmatrix,
    perturbations: Iterable[object],
    features: Iterable[object],
    min_cells: int = 25,
    normalize_log1p: bool = True,
    name: str = "matrix",
) -> tuple[EffectMatrix, pd.DataFrame]:
    """Create perturbation means minus the non-targeting mean from single cells."""
    labels = np.asarray([canonical_gene_label(v) for v in perturbations], dtype=str)
    genes = np.asarray([canonical_feature_label(v) for v in features], dtype=str)
    if sparse.issparse(x):
        x = x.tocsr().astype(np.float64)
        if normalize_log1p:
            totals = np.asarray(x.sum(axis=1)).ravel()
            scale = np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)
            x = sparse.diags(scale) @ x
            x.data = np.log1p(x.data)
    else:
        x = np.asarray(x, dtype=np.float64)
        if normalize_log1p:
            totals = x.sum(axis=1)
            x = x * np.divide(1e4, totals, out=np.zeros_like(totals), where=totals > 0)[:, None]
            x = np.log1p(x)

    unique_genes = np.asarray(list(dict.fromkeys(genes.tolist())), dtype=str)
    if len(unique_genes) != len(genes):
        index = {g: i for i, g in enumerate(unique_genes)}
        col_counts = np.zeros(len(unique_genes), dtype=float)
        rr, cc, dd = [], [], []
        for j, g in enumerate(genes):
            rr.append(j); cc.append(index[g]); col_counts[index[g]] += 1
        dd = [1.0 / col_counts[c] for c in cc]
        mapper = sparse.csr_matrix((dd, (rr, cc)), shape=(len(genes), len(unique_genes)))
        x = x @ mapper
        genes = unique_genes

    counts = pd.Series(labels).value_counts().sort_index()
    if "NON-TARGETING" not in counts:
        raise ValueError("no non-targeting control cells found")
    keep_groups = [g for g, n in counts.items() if g == "NON-TARGETING" or n >= min_cells]
    group_index = {g: i for i, g in enumerate(keep_groups)}
    cell_idx = np.flatnonzero(np.isin(labels, keep_groups))
    rows = np.asarray([group_index[labels[i]] for i in cell_idx])
    denom = counts[keep_groups].to_numpy(float)
    weights = 1.0 / denom[rows]
    aggregator = sparse.csr_matrix((weights, (rows, np.arange(len(cell_idx)))), shape=(len(keep_groups), len(cell_idx)))
    means = aggregator @ x[cell_idx]
    means = means.toarray() if sparse.issparse(means) else np.asarray(means)
    control = means[group_index["NON-TARGETING"]]
    targets = np.asarray([g for g in keep_groups if g != "NON-TARGETING"], dtype=str)
    effects = means[[group_index[g] for g in targets]] - control
    qc = pd.DataFrame({"target": counts.index, "n_cells": counts.values, "retained": counts.index.isin(keep_groups)})
    return EffectMatrix(effects, targets, genes, name), qc


def write_json(data: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
