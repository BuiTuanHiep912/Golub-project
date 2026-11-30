"""Kiểm tra hình F7, F9 (src/viz_warehouse.py, TV3 2.3, ADR-042) trên kho dựng từ dữ liệu thật."""
from __future__ import annotations

import os
import sys

import matplotlib
import pytest

matplotlib.use("Agg")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import warehouse  # noqa: E402
from src.config import CURATED_DIR  # noqa: E402
from src.viz import FIG_STYLES  # noqa: E402
from src.viz_warehouse import (lineage_counts, marker_genes, plot_gene_by_source,  # noqa: E402
                               plot_lineage, stjude_diff)

pytestmark = pytest.mark.skipif(not (CURATED_DIR / "X_log10.parquet").exists(),
                                reason="Chưa có tầng curated — chạy `make data` trước")


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    import duckdb
    path = tmp_path_factory.mktemp("wh") / "golub.duckdb"
    warehouse.build_warehouse(path)
    with duckdb.connect(str(path), read_only=True) as c:
        yield c


def _min_font(fig) -> float:
    texts = [t for ax in fig.axes for t in ax.texts + ax.get_xticklabels() + ax.get_yticklabels()]
    return min(t.get_fontsize() for t in texts if t.get_text())


def test_lineage_counts_read_from_files(con):
    c = lineage_counts(con)
    assert (c["raw_train"], c["raw_test"], c["raw_probes"], c["raw_meta"]) == (38, 34, 7129, 72)
    assert c["std_expr"] == c["cl_expr"] == c["cur_log10"] == (72, 7129)
    assert c["cl_outliers"] == [21] and (c["cl_batches"], c["cl_passed"]) == (4, 4)
    assert c["warehouse"]["fact_expression"] == 72 * 7129


@pytest.mark.parametrize("mode", ["report", "slide"])
def test_f07_has_every_layer(con, mode):
    fig = plot_lineage(lineage_counts(con), mode=mode)
    texts = [t.get_text() for t in fig.axes[0].texts]
    for layer in ("raw", "standardized", "cleansed", "curated", "warehouse"):
        assert layer in texts
    assert any("513 288" in t for t in texts)
    assert _min_font(fig) >= FIG_STYLES[mode]["fontsize"]


def test_f09_marker_genes_and_stjude_contrast(con):
    probes = marker_genes()
    assert probes == ["M27891_at", "U22376_cds2_s_at"]          # gen AML, gen ALL hạng cao nhất
    tables = [warehouse.run_sql("05_gen_theo_lop_nguon", con, probe=p) for p in probes]
    assert stjude_diff(tables[0]) < 0 < stjude_diff(tables[1])   # đúng chiều trong cùng St-Jude
    fig = plot_gene_by_source(tables, mode="report")
    assert len(fig.axes) == 2
    ticks = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert ticks == ["DFCI\nn = 44", "St-Jude\nn = 3 + 5", "CALGB\nn = 15", "CCG\nn = 5"]
    assert "−0,92" in fig.axes[0].get_title()
    assert _min_font(fig) >= FIG_STYLES["report"]["fontsize"]
