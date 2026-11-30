"""Panel B of the cross-cell figure is drawn once when both directions are identical."""
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = ["K562->RPE1", "RPE1->K562"]


@pytest.fixture(scope="module")
def script():
    spec = importlib.util.spec_from_file_location(
        "transfer13", ROOT / "scripts" / "13_cross_cell_line_transfer.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frames(directions, n=60, symmetric=True, shift_genes=False, seed=0):
    rng = np.random.default_rng(seed)
    genes = [f"G{i}" for i in range(n)]
    base = rng.normal(0.19, 0.25, n)
    rows = []
    for k, d in enumerate(directions):
        values = base if (symmetric or k == 0) else base + rng.normal(0, 0.05, n)
        names = genes if not (shift_genes and k == 1) else [f"H{i}" for i in range(n)]
        rows += [dict(direction=d, fold=0, gene=g, method="source_identity", pearson=v)
                 for g, v in zip(names, values)]
    per_gene = pd.DataFrame(rows)
    summary = pd.DataFrame([
        dict(direction=d, method=m, metric="residual_cosine", mean=0.1, ci_low=0.05, ci_high=0.15)
        for d in directions for m in ["training_mean", "source_identity", "pca_ridge"]])
    neighborhood = pd.DataFrame(dict(cross_line_pearson=rng.normal(0.2, 0.2, n),
                                     neighbor_jaccard=np.clip(rng.normal(0.1, 0.1, n), 0, 1)))
    return per_gene, summary, neighborhood


def panel_b_labels(script, monkeypatch, tmp_path, data):
    real_close = script.plt.close
    captured = {}
    monkeypatch.setattr(script.plt, "close", lambda fig=None: captured.setdefault("fig", fig))
    script.make_figure(*data, tmp_path / "figure.png")
    monkeypatch.undo()
    fig = captured["fig"]
    labels = [t.get_text() for t in fig.axes[1].get_xticklabels()]
    real_close(fig)
    return labels


def test_identical_directions_give_one_box(script, monkeypatch, tmp_path):
    labels = panel_b_labels(script, monkeypatch, tmp_path, frames(DIRECTIONS, symmetric=True))
    assert len(labels) == 1 and "n=60" in labels[0]


def test_different_values_keep_one_box_per_direction(script, monkeypatch, tmp_path):
    labels = panel_b_labels(script, monkeypatch, tmp_path, frames(DIRECTIONS, symmetric=False))
    assert labels == DIRECTIONS


def test_different_gene_sets_keep_one_box_per_direction(script, monkeypatch, tmp_path):
    labels = panel_b_labels(script, monkeypatch, tmp_path, frames(DIRECTIONS, shift_genes=True))
    assert labels == DIRECTIONS


def test_single_direction_run_gives_one_box(script, monkeypatch, tmp_path):
    labels = panel_b_labels(script, monkeypatch, tmp_path, frames(DIRECTIONS[:1]))
    assert len(labels) == 1


def test_figure_file_is_written(script, tmp_path):
    out = tmp_path / "sub" / "figure.png"
    script.make_figure(*frames(DIRECTIONS), out)
    assert out.stat().st_size > 1000
