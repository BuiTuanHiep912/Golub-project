"""Kiểm tra src/figure_audit.py (TV6, 2.6 tuần 4) bằng ảnh PNG tổng hợp, không cần hình thật."""
from __future__ import annotations

import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.figure_audit import audit  # noqa: E402


def _png(path, width_in, height_in, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (int(width_in * dpi), int(height_in * dpi)), "white").save(path, dpi=(dpi, dpi))


def test_audit_flags_size_pairs_names_and_duplicate_codes(tmp_path):
    rep, sld = tmp_path / "report", tmp_path / "slides"
    _png(rep / "F01_dung_chuan_report.png", 6.4, 4, 300)
    _png(sld / "F01_dung_chuan_slide.png", 11.7, 6, 150)
    _png(rep / "F02_qua_rong_report.png", 13.0, 5, 300)            # chữ còn 5 pt khi in
    _png(sld / "F02_qua_rong_slide.png", 12.0, 6, 150)
    _png(rep / "F02_trung_ma_report.png", 6.4, 4, 300)            # cùng mã F02
    _png(sld / "F02_trung_ma_slide.png", 11.7, 6, 150)
    _png(rep / "hinh_khong_ma_report.png", 6.4, 4, 150)           # sai tên, thiếu bản slide, dpi thấp
    df = audit(rep, sld).set_index("stem")
    assert df.loc["F01_dung_chuan", "auto_pass"]
    assert df.loc["F02_qua_rong", "report_font_pt"] == 5.0 and not df.loc["F02_qua_rong", "size_ok"]
    assert not df.loc["F02_trung_ma", "code_unique"] and not df.loc["F02_qua_rong", "code_unique"]
    bad = df.loc["hinh_khong_ma"]
    assert not bad["name_ok"] and not bad["has_slide"] and not bad["auto_pass"]
