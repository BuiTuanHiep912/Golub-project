"""Điểm nối duy nhất giữa dashboard và dữ liệu (công việc 2.6, TV6).

Các trang KHÔNG đọc file, KHÔNG import thẳng src.ingest / src.patient / src.gene_explorer và KHÔNG tự tính
lại chỉ số; chúng chỉ gọi module này. Module này có hai việc:

1. Đọc kho `data/warehouse/golub.duckdb` của TV3 (2.3): mọi màn hình dùng chung một kho đã kiểm tra
   (kế hoạch mục C, sơ đồ luồng dữ liệu). Các truy vấn ở đây chỉ chọn và gộp cột đã có trong kho.
2. Chuyển tiếp hàm của các thành viên khác, đúng giao diện khóa ở tests/test_interfaces.py:
     TV1 (2.1)  patient_profile
     TV2 (2.4)  validate_new_sample, ingest_batches (kiểm tra lô mới)
     TV4 (2.2)  find_gene, gene_values, gene_stats, disease_or_source, ranking_table, annotate,
                gene_reliability, robustness, marker_consistency, batch_anomalies
     TV5 (2.5)  gene_annotations.csv (qua annotate của TV4)

Kho chưa dựng thì trang hiện hướng dẫn chạy `make data ingest warehouse` thay vì báo lỗi (ADR-071).
Dữ liệu giả của tuần 1 (mock_data.py, biến GOLUB_APP_DATA) đã bỏ ở tuần 3.
"""
from __future__ import annotations

import datetime as _dt
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src import viz
from src.gene_explorer import (annotate, batch_anomalies, disease_or_source,  # noqa: F401
                               find_gene, gene_reliability, gene_stats, gene_values,
                               marker_consistency, ranking_table, robustness)
from src.ingest import ingest_batches, validate_new_sample  # noqa: F401
from src.patient import patient_profile  # noqa: F401
from src.preprocess import threshold_log10
from src.warehouse import WAREHOUSE_PATH, connect

BATCH_SOURCES = ("DFCI", "CALGB", "St-Jude", "CCG")
PS_THRESHOLD = 0.3                    # ngưỡng "không chắc chắn" (kế hoạch D.3, ADR-020)
DEMO_DIR = Path(__file__).resolve().parents[2] / "data" / "demo"
REBUILD_HINT = ("Chạy `make data ingest warehouse` (Windows: `python run_all.py data ingest warehouse`) "
                "rồi mở lại trang.")


# ------------------------------------------------------------------------------------------------
# Đọc kho
# ------------------------------------------------------------------------------------------------
def _query(sql: str) -> pd.DataFrame:
    with connect(read_only=True) as con:          # mở rồi đóng ngay: không giữ khóa file trên Windows
        return con.sql(sql).df()


def require_warehouse() -> None:
    """Dừng trang với hướng dẫn rõ ràng khi chưa có kho (máy trình chiếu mới clone repo)."""
    if not WAREHOUSE_PATH.exists():
        st.error(f"Chưa có kho dữ liệu `{WAREHOUSE_PATH.relative_to(WAREHOUSE_PATH.parents[2])}`. {REBUILD_HINT}",
                 icon="⛔")
        st.stop()


def warehouse_info() -> str:
    """Dòng truy vết ở chân trang: dữ liệu lấy từ đâu, dựng lúc nào."""
    t = _dt.datetime.fromtimestamp(WAREHOUSE_PATH.stat().st_mtime).strftime("%d/%m/%Y %H:%M")
    return f"Nguồn: kho `data/warehouse/golub.duckdb` (TV3, dựng lúc {t}); lô và chất lượng từ `src/ingest.py` (TV2)."


@st.cache_resource(show_spinner="Đang đọc kho dữ liệu…")
def reference_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(X, samples) của 72 bệnh nhân, đọc từ kho. Chỉ ĐỌC, không sửa.

    X: `fact_expression.value_log10` (threshold + log10), 72 × 7129, cột theo thứ tự `dim_gene`.
    samples: `dim_sample` + `qc_reason`, `median_corr_other` của `fact_qc` (chuỗi rỗng khi không gắn cờ).
    """
    long = _query("SELECT sample_id, probe_id, value_log10 FROM fact_expression")
    probes = _query("SELECT probe_id FROM dim_gene")["probe_id"]
    X = long.pivot(index="sample_id", columns="probe_id", values="value_log10").reindex(columns=probes)
    X.columns.name = None
    samples = _query("""
        SELECT s.*, coalesce(q.qc_reason, '') AS qc_reason, q.median_corr_other
        FROM dim_sample s LEFT JOIN fact_qc q USING (sample_id, batch_id)
        ORDER BY s.sample_id""").set_index("sample_id")
    X = X.loc[samples.index]
    samples["qc_outlier"] = samples["qc_outlier"].astype(bool)
    return X, samples


@st.cache_data(show_spinner=False)
def batches() -> pd.DataFrame:
    """Một dòng mỗi lô (phòng lab): trạng thái và lý do (`dim_batch`), chỉ số chất lượng gộp từ `fact_qc`
    (trung vị theo mẫu, như sql/02_chat_luong_theo_lo.sql), tỷ lệ giá trị MAS4 âm từ `fact_expression`."""
    return _query("""
        WITH q AS (
            SELECT batch_id,
                   median(median_log10)      AS median_log10,
                   median(iqr_log10)         AS iqr_log10,
                   median(median_corr_other) AS median_corr_other,
                   sum(qc_outlier::INT)      AS n_flagged
            FROM fact_qc GROUP BY batch_id),
        neg AS (
            SELECT s.batch_id, avg((f.value_raw < 0)::INT) AS pct_negative
            FROM fact_expression f JOIN dim_sample s USING (sample_id) GROUP BY s.batch_id)
        SELECT b.batch_id, b.source, b.n_samples, b.status, b.reason, b.warnings, b.present_rate,
               q.median_log10, q.iqr_log10, q.median_corr_other, neg.pct_negative,
               coalesce(q.n_flagged, 0) AS n_flagged
        FROM dim_batch b LEFT JOIN q USING (batch_id) LEFT JOIN neg USING (batch_id)
        ORDER BY b.batch_id""")


@st.cache_data(show_spinner=False)
def sample_qc() -> pd.DataFrame:
    """Chỉ số chất lượng theo mẫu (`fact_qc`, đầu vào của F8)."""
    return _query("SELECT * FROM fact_qc ORDER BY batch_id, sample_id")


@st.cache_data(show_spinner=False)
def negative_share(sample_ids: tuple[int, ...]) -> float:
    """Tỷ lệ giá trị MAS4 âm trên các mẫu đã lọc (ô số liệu tổng quan)."""
    if not sample_ids:
        return float("nan")
    ids = ",".join(str(int(i)) for i in sample_ids)
    return float(_query(f"SELECT avg((value_raw < 0)::INT) AS p FROM fact_expression "
                        f"WHERE sample_id IN ({ids})")["p"].iloc[0])


@st.cache_data(show_spinner=False)
def warnings_table() -> pd.DataFrame:
    """Mẫu bị gắn cờ kèm lý do (ví dụ mẫu 21: tương quan thấp), từ `fact_qc`."""
    return _query("""SELECT sample_id, source, batch_id, qc_reason AS reason
                     FROM fact_qc WHERE qc_outlier ORDER BY sample_id""")


@st.cache_data(show_spinner=False)
def pca_all() -> tuple[pd.DataFrame, list]:
    """PCA 72 bệnh nhân (compute_pca của viz.py, cùng tọa độ với F04b, F04d)."""
    X, _ = reference_data()
    scores, ratio = viz.compute_pca(X, n_components=5)
    return scores, list(ratio)


# ------------------------------------------------------------------------------------------------
# Tải file mới (TV2) và mẫu mới cho hồ sơ bệnh nhân (TV1)
# ------------------------------------------------------------------------------------------------
def _with_temp_file(name: str, data: bytes, fn):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(name).name
        path.write_bytes(data)
        return fn(path)


def check_new_sample(name: str, data: bytes) -> dict:
    """validate_new_sample() của TV2 trên file vừa tải: {ok, errors, warnings, values (thang MAS4 gốc)}."""
    return _with_temp_file(name, data, validate_new_sample)


def check_new_batch(name: str, data: bytes) -> pd.DataFrame:
    """ingest_batches(extra_files=...) của TV2: chỉ trả các dòng của lô vừa tải (4 lô thật không đổi)."""
    out = _with_temp_file(name, data, lambda p: ingest_batches(extra_files=[p]))
    return out[out["origin"] != "standardized"].reset_index(drop=True)


def to_log10(values: pd.Series) -> pd.Series:
    """Mẫu mới ở thang MAS4 gốc → cùng thang với kho (threshold + log10 của TV3, src.preprocess)."""
    return threshold_log10(values.astype(float))


def demo_files(kind: str) -> list[Path]:
    """File demo của TV2 (`python -m src.ingest --demo`): kind = 'sample' hoặc 'batch'."""
    if not DEMO_DIR.exists():
        return []
    files = sorted(DEMO_DIR.glob("*.csv"))
    return [f for f in files if f.name.startswith("lo_") == (kind == "batch")]
