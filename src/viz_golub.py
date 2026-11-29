"""Hình của công việc 2.1 (TV1): F11, F12 — mô hình weighted voting của Golub.

F11 — Mô hình 50 gen dự đoán 34 mẫu kiểm tra ra sao?
      (A) bảng đếm lớp thật × dự đoán (có cột "uncertain"); (B) tổng phiếu V_ALL – V_AML từng mẫu.
F12 — Độ tin cậy PS của từng mẫu có khác nhau theo nguồn (phòng lab) không? Nguồn chưa có trong
      38 mẫu tham chiếu (train) được ghi "mới", đúng điều kiện cảnh báo của màn hình bác sĩ.

Đầu vào: results/metrics/golub_ps.csv (notebook 05) và mô hình học trên 38 mẫu train.
Màu, cỡ chữ, cách lưu: lấy từ src/viz.py (style guide), không tự đặt.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.viz import (CLASS_COLORS, CLASS_MARKERS, FIG_STYLES, NEUTRAL, NEUTRAL_LIGHT,
                     SOURCE_COLORS, _title, figsize, styled)

PS_THRESHOLD = 0.3
PRED_ORDER = ["ALL", "AML", "uncertain"]
SOURCE_ORDER = ["DFCI", "CALGB", "St-Jude", "CCG"]


def _check_ps_table(ps: pd.DataFrame) -> None:
    need = {"true", "pred", "ps", "set", "source"}
    missing = need - set(ps.columns)
    if missing:
        raise ValueError(f"Bảng PS thiếu cột {sorted(missing)}")


def confusion_counts(ps: pd.DataFrame) -> pd.DataFrame:
    """Bảng đếm 2×3: hàng = lớp thật (ALL, AML), cột = dự đoán (ALL, AML, uncertain)."""
    return (pd.crosstab(ps["true"], ps["pred"])
              .reindex(index=["ALL", "AML"], columns=PRED_ORDER, fill_value=0))


@styled
def plot_golub_test(ps: pd.DataFrame, totals: pd.DataFrame, mode: str = "report",
                    label_pos: dict | None = None):
    """F11 — kết quả mô hình Golub trên tập kiểm tra.

    ps     : các dòng set == 'test' của golub_ps.csv (index = sample_id)
    totals : clf.vote_totals(X_test), cột V_ALL, V_AML, cùng index với ps
    """
    _check_ps_table(ps)
    if not ps.index.equals(totals.index):
        raise ValueError("ps và totals phải cùng sample_id, cùng thứ tự")
    # mẫu cần chỉ ra -> (dịch x, dịch y theo point, căn lề) của chữ so với điểm
    label_pos = label_pos or {66: (0, 16, "center"), 67: (12, 4, "left")}
    fs = FIG_STYLES[mode]["fontsize"]
    ms = FIG_STYLES[mode]["marker"]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=figsize(mode, 0.5),
                                   gridspec_kw=dict(width_ratios=[0.85, 1.35]))

    # (A) Bảng đếm: ô đúng tô nhạt theo màu lớp, ô sai để trắng, ô uncertain tô xám nhạt
    cm = confusion_counts(ps)
    for i, t in enumerate(cm.index):
        for j, p in enumerate(cm.columns):
            n = cm.loc[t, p]
            face = (CLASS_COLORS[t] if p == t else NEUTRAL_LIGHT if p == "uncertain" else "white")
            axA.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face, alpha=0.35 if p == t else 0.5,
                                        edgecolor="black", linewidth=0.6))
            axA.text(j + 0.5, i + 0.5, str(n), ha="center", va="center",
                     fontsize=fs + 2, fontweight="bold" if p == t else "normal")
    axA.set_xlim(0, 3); axA.set_ylim(2, 0)
    axA.set_xticks([0.5, 1.5, 2.5], ["ALL", "AML", "uncertain"])
    axA.set_yticks([0.5, 1.5], ["ALL", "AML"])
    axA.set_xlabel("Dự đoán"); axA.set_ylabel("Lớp thật")
    axA.tick_params(length=0)
    for sp in axA.spines.values():
        sp.set_visible(False)
    sure = ps["pred"] != "uncertain"
    n_ok = int((ps.loc[sure, "pred"] == ps.loc[sure, "true"]).sum())
    axA.set_title(f"(A) {int(sure.sum())} chắc chắn, {n_ok} đúng", loc="left")

    # (B) Tổng phiếu: mỗi điểm một mẫu; vùng xám = PS < 0,3 (uncertain)
    lim = float(totals.to_numpy().max()) * 1.08
    k_hi, k_lo = (1 + PS_THRESHOLD) / (1 - PS_THRESHOLD), (1 - PS_THRESHOLD) / (1 + PS_THRESHOLD)
    xs = np.linspace(0, lim, 200)
    axB.fill_between(xs, xs * k_lo, np.minimum(xs * k_hi, lim), color=NEUTRAL_LIGHT, alpha=0.45,
                     linewidth=0, zorder=0)
    axB.plot(xs, xs, ls="--", color=NEUTRAL, lw=0.8, zorder=1)
    axB.text(lim * 0.98, lim * 0.66, f"PS < {PS_THRESHOLD:g}".replace(".", ","), ha="right", color=NEUTRAL)
    for cls in ["ALL", "AML"]:
        m = ps["true"] == cls
        axB.scatter(totals.loc[m, "V_AML"], totals.loc[m, "V_ALL"], s=ms, marker=CLASS_MARKERS[cls],
                    color=CLASS_COLORS[cls], edgecolor="black", linewidth=0.5, alpha=0.85, zorder=3)
    # nhãn trực tiếp thay chú giải (style guide mục 3)
    axB.text(lim * 0.26, lim * 0.99, "ALL thật", color=CLASS_COLORS["ALL"], fontweight="bold", va="top")
    axB.text(lim * 0.97, lim * 0.20, "AML thật", color=CLASS_COLORS["AML"], fontweight="bold", ha="right")
    # mẫu sai / uncertain: khoanh tròn đen + mã mẫu (style guide mục 3); số PS ghi trong chú thích hình
    for sid, (dx, dy, ha) in label_pos.items():
        if sid not in ps.index:
            continue
        x, y = totals.loc[sid, "V_AML"], totals.loc[sid, "V_ALL"]
        axB.scatter([x], [y], s=ms * 3.2, facecolor="none", edgecolor="black", linewidth=1.2, zorder=4)
        axB.annotate(f"mẫu {sid}", (x, y), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center")
    axB.set_xlim(0, lim); axB.set_ylim(0, lim); axB.set_aspect("equal")
    axB.set_xlabel("Tổng phiếu cho AML (V_AML)"); axB.set_ylabel("Tổng phiếu cho ALL (V_ALL)")
    axB.set_title("(B) Tổng phiếu từng mẫu", loc="left")

    _title(fig, f"F11. Kết quả mô hình Golub (50 gen) trên {len(ps)} mẫu kiểm tra", y=1.03)
    fig.tight_layout()
    return fig


@styled
def plot_ps_by_source(ps: pd.DataFrame, mode: str = "report", seed: int = 0):
    """F12 — PS của từng mẫu theo nguồn; trái: LOOCV 38 mẫu train, phải: 34 mẫu kiểm tra.

    Màu = nguồn; hình = lớp thật; vòng đen + mã mẫu = đoán sai hoặc uncertain; vạch ngang = trung vị.
    Ở panel kiểm tra, nguồn không có trong panel LOOCV (ngoài tham chiếu) được ghi thêm "mới", chữ xám.
    """
    _check_ps_table(ps)
    ms = FIG_STYLES[mode]["marker"]
    rng = np.random.default_rng(seed)
    panels = [("loocv", "LOOCV (38 mẫu train)"), ("test", "Tập kiểm tra (34 mẫu)")]
    widths = [ps.loc[ps["set"] == k, "source"].nunique() for k, _ in panels]
    ref_sources = set(ps.loc[ps["set"] == "loocv", "source"])
    fig, axes = plt.subplots(1, 2, figsize=figsize(mode, 0.5), sharey=True,
                             gridspec_kw=dict(width_ratios=widths))
    for ax, (key, label) in zip(axes, panels):
        d = ps[ps["set"] == key]
        srcs = [s for s in SOURCE_ORDER if s in set(d["source"])]
        for i, src in enumerate(srcs):
            g = d[d["source"] == src]
            jit = rng.uniform(-0.18, 0.18, len(g))
            for cls in ["ALL", "AML"]:
                m = (g["true"] == cls).to_numpy()
                ax.scatter(i + jit[m], g.loc[m, "ps"], s=ms, marker=CLASS_MARKERS[cls],
                           color=SOURCE_COLORS[src], edgecolor="black", linewidth=0.5, alpha=0.85, zorder=3)
            med = g["ps"].median()
            ax.hlines(med, i - 0.32, i + 0.32, color="black", lw=1.6, zorder=4)
            ax.text(i + 0.36, med, f"{med:.2f}".replace(".", ","), va="center", ha="left")
            bad = g[g["pred"] != g["true"]]
            last = key == "test" and i == len(srcs) - 1
            for sid, r in bad.iterrows():
                x = i + jit[g.index.get_loc(sid)]
                ax.scatter([x], [r["ps"]], s=ms * 3.2, facecolor="none", edgecolor="black", lw=1.2, zorder=5)
                # chữ bên phải điểm; cột cuối thì đặt bên dưới để không đè nhãn ngưỡng
                off, ha, va = ((0, -14), "center", "top") if last else ((12, 0), "left", "center")
                ax.annotate(f"mẫu {sid}", (x, r["ps"]), xytext=off, textcoords="offset points",
                            ha=ha, va=va)
        ax.axhline(PS_THRESHOLD, ls="--", color=NEUTRAL, lw=0.9, zorder=1)
        ticks = [f"{s}\n(n={int((d['source'] == s).sum())})" for s in srcs]
        if key == "test":   # nguồn chưa có trong tham chiếu -> điều kiện cảnh báo của màn hình bác sĩ
            ticks = [t + ("\nmới" if s not in ref_sources else "") for t, s in zip(ticks, srcs)]
        ax.set_xticks(range(len(srcs)), ticks)
        for lab, s in zip(ax.get_xticklabels(), srcs):
            if key == "test" and s not in ref_sources:
                lab.set_color(NEUTRAL)
        ax.set_xlim(-0.6, len(srcs) - 0.4)
        ax.tick_params(axis="x", length=0)
        ax.set_title(label, loc="left")
    axes[1].text(1.01, PS_THRESHOLD, "ngưỡng\n0,3", color=NEUTRAL, va="center", ha="left",
                 transform=axes[1].get_yaxis_transform())
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Độ tin cậy dự đoán (PS)")
    msz = 6 if mode == "report" else 11
    handles = [Line2D([], [], ls="", marker=CLASS_MARKERS[c], mfc="white", mec="black", ms=msz, label=f"{c} thật")
               for c in ["ALL", "AML"]]
    handles += [Line2D([], [], ls="", marker="o", mfc="none", mec="black", mew=1.2, ms=msz * 1.7,
                       label="sai / uncertain")]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.06))
    _title(fig, "F12. Độ tin cậy dự đoán (PS) của từng mẫu theo nguồn", y=1.03)
    fig.tight_layout()
    return fig
