"""Kiểm tra dashboard (TV6, công việc 2.6) trên dữ liệu thật: 3 màn hình mở được, không lỗi, đúng số liệu của kho.

Cần đã chạy `make data ingest warehouse` (kho data/warehouse/golub.duckdb) và `python -m src.ingest --demo`
(file demo data/demo/). Kho và file demo là bước SAU `make data`, mà `make data` lại chạy toàn bộ tests/; vì vậy khi
chưa có chúng, các test này được BỎ QUA kèm lý do và lệnh cần chạy (xem bằng `pytest -rs`), không báo failed ở bước 3
của README. Đã có kho thì mọi lỗi đều báo bình thường.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

from src.warehouse import WAREHOUSE_PATH  # noqa: E402

DEMO_DIR = ROOT / "data" / "demo"
PAGES = {
    "chat_luong": "app/pages/1_Chat_luong_du_lieu.py",
    "kham_pha_gen": "app/pages/2_Kham_pha_gen.py",
    "ho_so": "app/pages/3_Ho_so_benh_nhan.py",
}


@pytest.fixture(scope="module", autouse=True)
def _need_data():
    if not WAREHOUSE_PATH.exists():
        pytest.skip("Chưa có kho (bước sau make data): chạy `python run_all.py ingest warehouse` rồi test lại.")
    if not (DEMO_DIR / "mau_hop_le_52.csv").exists():
        pytest.skip("Chưa có file demo: chạy `python -m src.ingest --demo` rồi test lại.")


def _run(rel: str) -> AppTest:
    return AppTest.from_file(str(ROOT / rel), default_timeout=240).run()


def _ok(at: AppTest) -> None:
    assert not at.exception, [e.message for e in at.exception]


def _texts(elements) -> list[str]:
    return [e.value for e in elements]


@pytest.fixture(scope="module")
def quality_page():
    return _run(PAGES["chat_luong"])


@pytest.fixture(scope="module")
def patient_page():
    return _run(PAGES["ho_so"])


# ---- Mở được, không lỗi ----
@pytest.mark.parametrize("name", PAGES)
def test_page_runs_without_error(name):
    _ok(_run(PAGES[name]))


def test_home_runs():
    _ok(_run("app/Home.py"))


# ---- Màn hình Chất lượng dữ liệu ----
def test_quality_page_kpis_match_warehouse(quality_page):
    kpi = {mt.label: mt.value for mt in quality_page.metric}
    assert kpi["Tổng số mẫu"] == "72"
    assert kpi["Lô đạt kiểm tra"] == "4/4"
    assert kpi["Mẫu bị gắn cờ"] == "1"
    assert kpi["Tỷ lệ giá trị âm"].endswith("%")


def test_quality_page_warns_sample_21_with_reason(quality_page):
    msgs = [w for w in _texts(quality_page.warning) if "Mẫu 21" in w]
    assert msgs and "tương quan" in msgs[0]          # lý do thật từ fact_qc, không phải chuỗi chung


def test_quality_page_filter_by_lab():
    at = _run(PAGES["chat_luong"])
    at.multiselect[0].set_value(["St-Jude"]).run()
    _ok(at)
    kpi = {mt.label: mt.value for mt in at.metric}
    assert kpi["Tổng số mẫu"] == "8" and kpi["Lô đạt kiểm tra"] == "1/1" and kpi["Mẫu bị gắn cờ"] == "0"


@pytest.mark.parametrize("fname, ok", [("mau_hop_le_52.csv", True), ("loi_thieu_gen.csv", False),
                                       ("loi_o_trong.csv", False), ("loi_da_log10.csv", False),
                                       ("canh_bao_chip_lech.csv", True)])
def test_upload_sample_demo_files(quality_page, fname, ok):
    at = quality_page
    at.selectbox(key="demo_sample").set_value(fname).run()
    _ok(at)
    if ok:
        assert any("hợp lệ" in s for s in _texts(at.success))
    else:
        assert any("bị chặn" in e for e in _texts(at.error))


@pytest.mark.parametrize("fname, blocked", [("lo_loi_XYZ.csv", True), ("lo_trung_ma.csv", True),
                                            ("lo_hop_le_StJude.csv", False)])
def test_check_new_batch_demo_files(quality_page, fname, blocked):
    at = quality_page
    at.selectbox(key="demo_sample").set_value("—").run()
    at.selectbox(key="demo_batch").set_value(fname).run()
    _ok(at)
    errs = [e for e in _texts(at.error) if "bị chặn" in e]
    assert bool(errs) == blocked


# ---- Màn hình Khám phá gen ----
def test_gene_page_default_cd33_with_notes():
    at = _run(PAGES["kham_pha_gen"])
    _ok(at)
    assert {mt.label: mt.value for mt in at.metric}["Probe"] == "M23197_at"
    infos = " ".join(_texts(at.info))
    assert "bật/tắt" in infos                           # gene_reliability của TV4
    assert "phép so sánh" in infos                      # robustness của TV4


def test_gene_page_not_found_message():
    at = _run(PAGES["kham_pha_gen"])
    at.text_input(key="gene_query").set_value("khong_co_gen_nay").run()
    _ok(at)
    assert any("Không tìm thấy" in w for w in _texts(at.warning))


def test_gene_page_unlabelled_batch_flags_sample_42():
    at = _run(PAGES["kham_pha_gen"])
    next(r for r in at.radio if r.label == "Lô đã có chẩn đoán?").set_value(
        "Chưa: mẫu nào lệch khoảng tham chiếu?").run()
    next(s for s in at.selectbox if s.label == "Lô (phòng lab)").set_value("DFCI").run()
    _ok(at)
    df = at.dataframe[-1].value
    assert list(df["sample_id"].unique()) == [42]       # ví dụ demo trong ghi chú bàn giao 2.2


# ---- Màn hình Hồ sơ bệnh nhân ----
def test_patient_page_hides_truth_until_button():
    at = _run(PAGES["ho_so"])
    assert not any("Chẩn đoán thật" in i for i in _texts(at.info))
    next(b for b in at.button if b.label == "Hiện chẩn đoán thật").click().run()
    assert any("Chẩn đoán thật" in i for i in _texts(at.info))


def test_patient_page_runs_for_every_test_patient(patient_page):
    at = patient_page
    ids = [int(i) for i in at.selectbox[0].options]
    assert len(ids) == 34
    for sid in ids:
        at.selectbox[0].set_value(sid).run()
        _ok(at)


def test_new_sample_file_matches_existing_patient():
    """File mẫu 52 (thang MAS4 gốc) cho cùng gợi ý và PS như bệnh nhân 52 có sẵn: chuyển thang đúng."""
    at = _run(PAGES["ho_so"])
    by_id = {mt.label: mt.value for mt in at.metric}["Độ tin cậy (PS)"]
    at.radio[0].set_value("Tải file mẫu mới").run()
    at.selectbox(key="demo_patient").set_value("mau_hop_le_52.csv").run()
    _ok(at)
    assert {mt.label: mt.value for mt in at.metric}["Độ tin cậy (PS)"] == by_id


def test_new_sample_invalid_file_is_blocked():
    at = _run(PAGES["ho_so"])
    at.radio[0].set_value("Tải file mẫu mới").run()
    at.selectbox(key="demo_patient").set_value("loi_khong_phai_so.csv").run()
    _ok(at)
    assert any("bị chặn" in e for e in _texts(at.error))
    assert not any(mt.label == "Độ tin cậy (PS)" for mt in at.metric)


# ---- backend: đọc kho đúng ----
def test_reference_data_matches_curated_layer():
    from app.components import backend
    from src.load import load_golub
    X, s = backend.reference_data()
    Xc, sc = load_golub("curated")
    assert X.shape == (72, 7129) and list(X.columns) == list(Xc.columns)
    assert (abs(X - Xc.loc[X.index]) < 1e-9).all().all()
    assert (s["split"] == "train").sum() == 38 and (s["split"] == "test").sum() == 34
