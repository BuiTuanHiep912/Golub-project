"""Hình F7 (sơ đồ truy vết dữ liệu) và F9 (kết quả truy vấn OLAP) — vẽ từ dữ liệu thật.

Công việc: 2.3 — Phụ trách: TV3 (ADR-042). Theo ADR-014, hàm vẽ mới để trong file riêng
`src/viz_<chủ đề>.py`; kiểu dáng (cỡ chữ, dpi, màu, lưu 2 bản) lấy từ `src/viz.py`.

F7 — Một giá trị trong kho đi qua những tầng, file và bước xử lý nào?
     Mỗi tầng là một hộp, số dòng × cột đọc trực tiếp từ file (không ghi tay); mũi tên ghi module
     và lệnh make. Hộp kho là màu nhấn duy nhất.
F9 — Chênh lệch ALL/AML của gen dấu ấn có giữ được trong cùng một phòng lab không?
     Kết quả của sql/05 (drill-down gen → nguồn × lớp) cho gen AML và gen ALL có |SNR| cao nhất
     (xếp hạng trên 38 mẫu train, 1.6). DFCI chỉ có ALL, CALGB và CCG chỉ có AML, nên chỉ St-Jude
     so được hai lớp trong cùng nguồn: cột St-Jude được tô nền.

Chạy: python -m src.viz_warehouse   (sau `make warehouse`; ghi F07_truy_vet_du_lieu, F09_olap_gen_theo_nguon)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

try:
    from src.config import CLEANSED_DIR, CURATED_DIR, GENE_LISTS_DIR, KAGGLE_DIR, OPEN_INTRO_DIR, STD_DIR
    from src.gene_catalog import split_symbol
    from src.viz import (CLASS_COLORS, CLASS_MARKERS, FIG_STYLES, MODES, NEUTRAL, NEUTRAL_LIGHT, figsize,
                         save_figure, styled)
    from src.warehouse import TABLES, connect, run_sql
except ModuleNotFoundError:  # chạy trực tiếp `python src/viz_warehouse.py`
    from config import CLEANSED_DIR, CURATED_DIR, GENE_LISTS_DIR, KAGGLE_DIR, OPEN_INTRO_DIR, STD_DIR
    from gene_catalog import split_symbol
    from viz import (CLASS_COLORS, CLASS_MARKERS, FIG_STYLES, MODES, NEUTRAL, NEUTRAL_LIGHT, figsize,
                     save_figure, styled)
    from warehouse import TABLES, connect, run_sql

F7_STEM = "F07_truy_vet_du_lieu"
F9_STEM = "F09_olap_gen_theo_nguon"
ACCENT = "#0072B2"   # màu nhấn duy nhất của F7: hộp kho dữ liệu
SOURCE_ORDER = ["DFCI", "St-Jude", "CALGB", "CCG"]


def _fmt(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def _shape(path) -> tuple[int, int]:
    return pd.read_parquet(path).shape


def lineage_counts(con=None) -> dict:
    """Số dòng/cột của từng tầng, đọc từ file thật. `con`: kết nối kho (mặc định connect())."""
    train = pd.read_csv(KAGGLE_DIR / "data_set_ALL_AML_train.csv", nrows=0).columns
    test = pd.read_csv(KAGGLE_DIR / "data_set_ALL_AML_independent.csv", nrows=0).columns
    n_probe_raw = len(pd.read_csv(KAGGLE_DIR / "data_set_ALL_AML_train.csv", usecols=[1]))
    qc = pd.read_parquet(CLEANSED_DIR / "qc_samples.parquet")
    batches = pd.read_parquet(CLEANSED_DIR / "batches.parquet")
    own = con is None
    con = connect() if own else con
    try:
        wh = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in TABLES}
    finally:
        if own:
            con.close()
    return {
        "raw_train": sum(c.isdigit() for c in train), "raw_test": sum(c.isdigit() for c in test),
        "raw_probes": n_probe_raw,
        "raw_meta": len(pd.read_csv(OPEN_INTRO_DIR / "golub.csv")),
        "std_expr": _shape(STD_DIR / "expression.parquet"),
        "std_genes": len(pd.read_parquet(STD_DIR / "genes.parquet")),
        "cl_expr": _shape(CLEANSED_DIR / "expression.parquet"),
        "cl_outliers": sorted(qc.loc[qc["qc_outlier"], "sample_id"].astype(int)),
        "cl_batches": len(batches), "cl_passed": int((batches["status"] == "passed").sum()),
        "cur_log10": _shape(CURATED_DIR / "X_log10.parquet"),
        "warehouse": wh,
    }


def _layers(c: dict) -> list[tuple[str, str, list[str], str]]:
    """(tầng, đường dẫn, các dòng mô tả, nhãn mũi tên xuống tầng sau)."""
    w = c["warehouse"]
    n_s, n_p = c["std_expr"]
    out = ", ".join(f"mẫu {i}" for i in c["cl_outliers"]) or "không mẫu nào"
    return [
        ("raw", "data/raw/", [
            f"Kaggle: {c['raw_train']} mẫu train + {c['raw_test']} mẫu test × {_fmt(c['raw_probes'])} probe",
            f"OpenIntro: {c['raw_meta']} mẫu (nguồn, mô, giới); MD5 ghi ở SOURCES.md"],
         "src.load · make standardize — ghép theo mã mẫu"),
        ("standardized", "data/standardized/", [
            f"expression, calls: {n_s} × {_fmt(n_p)}; samples {n_s}; genes {_fmt(c['std_genes'])}",
            "cùng chỉ mục, cùng thứ tự; giá trị MAS4 gốc (có âm)"],
         "src.quality · make quality — kiểm tra, gắn cờ, không xóa mẫu"),
        ("cleansed", "data/cleansed/", [
            f"expression {c['cl_expr'][0]} × {_fmt(c['cl_expr'][1])}; cờ qc_outlier: {out}",
            f"src.ingest · make ingest: {c['cl_passed']}/{c['cl_batches']} lô đạt; batches, qc_samples, ingest_log"],
         "src.preprocess · make curate — threshold [100, 16000] rồi log10"),
        ("curated", "data/curated/", [
            f"X_log10 {c['cur_log10'][0]} × {_fmt(c['cur_log10'][1])}; tham số lọc trong preprocess_params.json",
            "lọc gen, chuẩn hóa: fit trong Pipeline, chỉ trên 38 mẫu train"],
         "src.warehouse · make warehouse — chỉ nạp mẫu của lô đạt"),
        ("warehouse", "data/warehouse/golub.duckdb", [
            f"fact_expression {_fmt(w['fact_expression'])} · dim_sample {w['dim_sample']} · "
            f"dim_gene {_fmt(w['dim_gene'])}",
            f"dim_batch {w['dim_batch']} · fact_qc {w['fact_qc']} · log_ingest; raw ← cleansed, log10 ← curated"],
         "connect(), run_sql() · sql/01–06"),
        ("sử dụng", "app/, src/", [
            "dashboard (TV6) · khám phá gen (TV4) · hồ sơ bệnh nhân (TV1)"], ""),
    ]


@styled
def plot_lineage(counts: dict, mode: str = "report") -> plt.Figure:
    """F07 — sơ đồ truy vết: các tầng từ raw tới kho, mỗi mũi tên một bước xử lý có module riêng."""
    st = FIG_STYLES[mode]
    fs = st["fontsize"]
    layers = _layers(counts)
    if mode == "slide":   # bản slide: mỗi tầng một dòng, bỏ chú thích phụ
        layers = [(n, p, lines[:1], a.split(" — ")[0]) for n, p, lines, a in layers]
    box_h = [0.42 + 0.30 * len(lines) for _, _, lines, _ in layers]
    gap = 0.62
    total = sum(box_h) + gap * (len(layers) - 1)
    fig, ax = plt.subplots(figsize=figsize(mode, total / 8.5 * (1.0 if mode == "report" else 0.8)))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, total)
    ax.axis("off")
    y = total
    for i, ((name, path, lines, arrow), h) in enumerate(zip(layers, box_h)):
        top, bottom = y, y - h
        is_wh = name == "warehouse"
        ax.add_patch(FancyBboxPatch((0.05, bottom), 9.9, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    facecolor=ACCENT if is_wh else "white",
                                    edgecolor=ACCENT if is_wh else NEUTRAL, lw=st["lw"] * 0.7))
        color = "white" if is_wh else "black"
        ax.text(0.25, top - 0.22, name, fontsize=fs, fontweight="bold", color=color, va="center")
        ax.text(9.75, top - 0.22, path, fontsize=fs, color=color, va="center", ha="right", family="monospace")
        for k, line in enumerate(lines):
            ax.text(0.25, top - 0.52 - 0.30 * k, line, fontsize=fs, color=color, va="center")
        y = bottom - gap
        if arrow:
            ax.annotate("", xy=(0.9, y + 0.02), xytext=(0.9, bottom - 0.02),
                        arrowprops=dict(arrowstyle="-|>", color=NEUTRAL, lw=st["lw"]))
            ax.text(1.15, bottom - gap / 2, arrow, fontsize=fs, color=NEUTRAL, va="center", style="italic")
    fig.suptitle("F7. Truy vết dữ liệu: từ file gốc tới kho DuckDB", fontsize=fs + 2)
    fig.tight_layout()
    return fig


def marker_genes(n_each: int = 1) -> list[str]:
    """Gen AML và gen ALL có |SNR| cao nhất theo gene_ranking.csv (tính trên 38 mẫu train)."""
    r = pd.read_csv(GENE_LISTS_DIR / "gene_ranking.csv").sort_values("rank")
    return list(r[r["snr"] < 0]["probe_id"][:n_each]) + list(r[r["snr"] > 0]["probe_id"][:n_each])


def _gene_label(row) -> str:
    sym, _ = split_symbol(row["description"])
    return f"{sym or row['description'].split()[0]} ({row['probe_id']})"


def stjude_diff(t: pd.DataFrame) -> float:
    """Chênh lệch trung bình log10 ALL − AML trong St-Jude (nguồn duy nhất có cả hai lớp)."""
    sj = t[t["source"] == "St-Jude"].set_index("class")["mean_log10"]
    return float(sj["ALL"] - sj["AML"])


@styled
def plot_gene_by_source(tables: list[pd.DataFrame], mode: str = "report") -> plt.Figure:
    """F09 — small multiples, mỗi panel một gen: trung bình ± SD log10 theo nguồn × lớp (kết quả sql/05)."""
    st = FIG_STYLES[mode]
    fig, axes = plt.subplots(1, len(tables), figsize=figsize(mode, 0.55), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, t in zip(axes, tables):
        order = [s for s in SOURCE_ORDER if s in set(t["source"])]
        ax.axvspan(order.index("St-Jude") - 0.45, order.index("St-Jude") + 0.45, color=NEUTRAL_LIGHT,
                   alpha=0.35, lw=0, zorder=0)
        for _, r in t.iterrows():
            x = order.index(r["source"]) + (-0.13 if r["class"] == "ALL" else 0.13) * (r["source"] == "St-Jude")
            ax.errorbar(x, r["mean_log10"], yerr=r["sd_log10"], fmt=CLASS_MARKERS[r["class"]],
                        color=CLASS_COLORS[r["class"]], ms=st["marker"] ** 0.5 * 1.1, mec="black", mew=0.5,
                        elinewidth=st["lw"] * 0.8, capsize=3, zorder=3)
        ax.set_xticks(range(len(order)))
        n = t.groupby("source")["n_samples"].apply(lambda v: " + ".join(map(str, v)))
        ax.set_xticklabels([f"{src}\nn = {n[src]}" for src in order])   # St-Jude: ALL + AML
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylim(1.5, 4.5)
        diff = f"{stjude_diff(t):+.2f}".replace(".", ",").replace("-", "−")
        ax.set_title(f"{_gene_label(t.iloc[0])}\nSt-Jude ALL − AML = {diff}")
    axes[0].set_ylabel("Biểu hiện (log10), trung bình ± SD")
    handles = [plt.Line2D([], [], ls="", marker=CLASS_MARKERS[c], color=CLASS_COLORS[c], mec="black",
                          ms=st["marker"] ** 0.5, label=c) for c in ("ALL", "AML")]
    axes[-1].legend(handles=handles, frameon=False, loc="upper right")
    fig.suptitle("F9. Biểu hiện gen dấu ấn theo phòng lab và lớp (truy vấn sql/05)")
    fig.tight_layout()
    return fig


def main() -> None:
    with connect() as con:
        counts = lineage_counts(con)
        tables = [run_sql("05_gen_theo_lop_nguon", con, probe=p) for p in marker_genes()]
    for mode in MODES:
        for fig, stem in ((plot_lineage(counts, mode=mode), F7_STEM),
                          (plot_gene_by_source(tables, mode=mode), F9_STEM)):
            print("Đã ghi", save_figure(fig, stem, mode))
            plt.close(fig)


if __name__ == "__main__":
    main()
