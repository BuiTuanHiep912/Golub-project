"""Đo tự động các mục checklist hình đo được từ file PNG (style guide mục 2, 4, 6).

Công việc: 2.6, tuần 4 (rà checklist hình) — Phụ trách: TV6.

Với mỗi hình trong results/figures/{report,slides}/ đo: có đủ hai bản không, độ phân giải, bề rộng in thật
(pixel / dpi) và cỡ chữ ước tính khi chèn vào trang (báo cáo rộng 6,5 in, slide rộng 12 in), tên file có
đúng quy ước `F<NN>[chữ]_<mô_tả>` không, và mã hình có bị dùng trùng không.

Cỡ chữ ước tính giả sử hình được vẽ bằng viz.py (chữ 10 pt bản báo cáo, 16 pt bản slide): hình rộng hơn trang
bị thu nhỏ khi chèn nên chữ nhỏ đi theo tỷ lệ. Các mục cần mắt người (một câu hỏi, màu đúng nghĩa, mã hóa dư
thừa, nhãn trực tiếp) ghi ở docs/figure_checklist.md.

Chạy: python -m src.figure_audit   → in bảng và ghi results/metrics/figure_audit.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from PIL import Image

try:
    from src.config import METRICS_DIR, REPORT_FIG_DIR, SLIDE_FIG_DIR
    from src.viz import FIG_STYLES
except ModuleNotFoundError:  # chạy trực tiếp `python src/figure_audit.py`
    from config import METRICS_DIR, REPORT_FIG_DIR, SLIDE_FIG_DIR
    from viz import FIG_STYLES

NAME_RE = re.compile(r"^F(\d{2})([a-z]?)_[a-z0-9_]+$")
MIN_DPI = {"report": 300, "slide": 150}
# bbox_inches="tight" làm ảnh rộng hơn figsize vài phần trăm: lệch dưới 3% coi như đúng kích thước
FONT_TOLERANCE = 0.97


def _measure(path: Path, mode: str) -> dict:
    with Image.open(path) as im:
        dpi = im.info.get("dpi", (72,))[0] or 72
        width_in = im.width / dpi
    page = FIG_STYLES[mode]["width"]
    base = FIG_STYLES[mode]["fontsize"]
    return {f"{mode}_dpi": round(dpi), f"{mode}_width_in": round(width_in, 2),
            f"{mode}_font_pt": round(base * min(1.0, page / width_in), 1)}


def audit(report_dir: Path = REPORT_FIG_DIR, slide_dir: Path = SLIDE_FIG_DIR) -> pd.DataFrame:
    """Một dòng mỗi hình (theo tên gốc, bỏ hậu tố _report/_slide)."""
    rep = {p.name[:-len("_report.png")]: p for p in Path(report_dir).glob("*_report.png")}
    sld = {p.name[:-len("_slide.png")]: p for p in Path(slide_dir).glob("*_slide.png")}
    rows = []
    for stem in sorted(set(rep) | set(sld)):
        m = NAME_RE.match(stem)
        row = {"stem": stem, "code": f"F{m.group(1)}{m.group(2)}" if m else "", "name_ok": bool(m),
               "has_report": stem in rep, "has_slide": stem in sld}
        if stem in rep:
            row.update(_measure(rep[stem], "report"))
        if stem in sld:
            row.update(_measure(sld[stem], "slide"))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["code_unique"] = ~df["code"].ne("") | ~df["code"].duplicated(keep=False)
    min_r, min_s = (FIG_STYLES[m]["fontsize"] * FONT_TOLERANCE for m in ("report", "slide"))
    df["size_ok"] = ((df.get("report_font_pt", 0).fillna(0) >= min_r)
                     & (df.get("slide_font_pt", 0).fillna(0) >= min_s)
                     & (df.get("report_dpi", 0).fillna(0) >= MIN_DPI["report"])
                     & (df.get("slide_dpi", 0).fillna(0) >= MIN_DPI["slide"]))
    df["auto_pass"] = df["name_ok"] & df["has_report"] & df["has_slide"] & df["code_unique"] & df["size_ok"]
    return df


def main() -> None:
    df = audit()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out = METRICS_DIR / "figure_audit.csv"
    df.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.to_string(index=False))
    print(f"\n{int(df['auto_pass'].sum())}/{len(df)} hình đạt các mục đo tự động. Đã ghi {out}")


if __name__ == "__main__":
    main()
