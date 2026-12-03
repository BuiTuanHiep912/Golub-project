"""Màn hình Chất lượng dữ liệu (kỹ thuật viên phòng lab).

Giao diện: TV6 (2.6). Dữ liệu: kho DuckDB của TV3 (2.3: dim_batch, fact_qc, fact_expression);
nhập lô và kiểm tra file của TV2 (2.4: validate_new_sample, ingest_batches, hình F8) — qua backend.py.
Nội dung theo kế hoạch mục D.1: bộ lọc, ô số liệu tổng quan, boxplot từng mẫu (F3), chỉ số theo phòng lab
(F8), danh sách cảnh báo, tải mẫu mới; thêm kiểm tra lô mới để demo lô bị chặn.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from app.components import backend, charts, ui  # noqa: E402
from src import viz  # noqa: E402
from src.viz_ingest import plot_batch_quality  # noqa: E402

ui.page_header("Chất lượng dữ liệu", "Kỹ thuật viên phòng lab",
               "Lô nào lỗi? Phòng lab nào đo lệch? Mẫu nào bất thường? Mẫu mới có hợp lệ không?")

X, samples = backend.reference_data()
batches = backend.batches()
warns = backend.warnings_table()

# ---- Bộ lọc: xem riêng từng nguồn ----
f1, f2 = st.columns([3, 2])
labs = f1.multiselect("Phòng lab", list(backend.BATCH_SOURCES), default=list(backend.BATCH_SOURCES))
split_label = f2.radio("Tập dữ liệu", ["Tất cả", "Huấn luyện", "Kiểm tra"], horizontal=True)
split_val = {"Huấn luyện": "train", "Kiểm tra": "test"}.get(split_label)

mask = samples["source"].isin(labs)
if split_val:
    mask &= samples["split"] == split_val
sel = samples[mask]
sel_batches = batches[batches["source"].isin(labs)]

# ---- Ô số liệu tổng quan ----
k1, k2, k3, k4 = st.columns(4)
k1.metric("Tổng số mẫu", len(sel))
n_pass = int((sel_batches["status"] == "passed").sum())
k2.metric("Lô đạt kiểm tra", f"{n_pass}/{len(sel_batches)}")
k3.metric("Mẫu bị gắn cờ", int(sel["qc_outlier"].sum()))
neg = backend.negative_share(tuple(int(i) for i in sel.index))
k4.metric("Tỷ lệ giá trị âm", "—" if sel.empty else ui.fmt_pct(neg),
          help="Tỷ lệ giá trị MAS4 gốc nhỏ hơn 0 trên các mẫu đã lọc (chip đo nền âm; tiền xử lý cắt về 100).")
st.caption("Lô = mọi mẫu của một phòng lab. Số lô đạt tính trên toàn bộ lô của các phòng lab đã chọn; "
           "các ô còn lại tính theo cả bộ lọc tập dữ liệu.")



@st.cache_data(show_spinner="Đang vẽ…")
def _f3_png(ids: tuple[int, ...]) -> bytes:
    """F3 cho một tập mẫu; lưu PNG để các lần chạy lại trang (chọn file, đổi thẻ) không vẽ lại."""
    s = samples.loc[list(ids)]
    return charts.fig_png(viz.plot_box_per_sample(X.loc[s.index], s, mode="slide"))


@st.cache_data(show_spinner="Đang vẽ…")
def _f8_png(lab_list: tuple[str, ...], split: str | None) -> bytes | None:
    """F8 (TV2) cho các phòng lab và tập đã chọn."""
    qc = backend.sample_qc()
    qc = qc[qc["source"].isin(lab_list) & ((qc["split"] == split) if split else True)]
    if qc.empty:
        return None
    return charts.fig_png(plot_batch_quality(batches[batches["source"].isin(lab_list)], qc, mode="slide"))


n_warn = len(warns[warns["source"].isin(labs)]) + int((sel_batches["status"] == "blocked").sum())
tab_box, tab_lab, tab_warn, tab_up, tab_batch = st.tabs(
    ["Phân bố từng mẫu", "Chỉ số theo phòng lab", f"Cảnh báo ({n_warn})", "Tải mẫu mới", "Kiểm tra lô mới"])

# ---- Boxplot từng mẫu (F3, hàm của viz.py) ----
with tab_box:
    if sel.empty:
        st.info("Không có mẫu nào khớp bộ lọc.")
    else:
        st.image(_f3_png(tuple(int(i) for i in sel.index)), width="stretch")
        st.caption("Mỗi hộp là một chip (7129 gen, log10). Màu theo phòng lab, gạch chéo là AML. "
                   "Hộp lệch hẳn so với cùng nguồn là dấu hiệu chip hỏng hoặc phòng lab đo lệch.")

# ---- Chỉ số theo phòng lab ----
with tab_lab:
    if sel_batches.empty:
        st.info("Chọn ít nhất một phòng lab.")
    else:
        st.altair_chart(charts.batch_metric_dots(sel_batches), width="content")
        st.caption("Mỗi chấm là trung vị của các mẫu trong một phòng lab. Tương quan với mẫu các lô khác thấp "
                   "là dấu hiệu phòng lab đo lệch (batch effect).")
        show = sel_batches.assign(
            status=sel_batches["status"].map({"passed": "✅ Đạt", "blocked": "⛔ Bị chặn"}))[
            ["batch_id", "n_samples", "status", "median_log10", "iqr_log10", "median_corr_other",
             "pct_negative", "n_flagged", "warnings"]]
        st.dataframe(show, hide_index=True, width="stretch", column_config={
            "batch_id": "Lô", "n_samples": "Số mẫu", "status": "Trạng thái",
            "median_log10": st.column_config.NumberColumn("Trung vị (log10)", format="%.2f"),
            "iqr_log10": st.column_config.NumberColumn("Độ trải IQR", format="%.2f"),
            "median_corr_other": st.column_config.NumberColumn("Tương quan với lô khác", format="%.3f"),
            "pct_negative": st.column_config.NumberColumn("Giá trị âm", format="percent"),
            "n_flagged": "Mẫu gắn cờ", "warnings": "Ghi chú khi nhập lô"})
        f8 = _f8_png(tuple(labs), split_val)
        if f8 is not None:
            st.image(f8, width="stretch")
            st.caption("Hình F8 (TV2): mỗi điểm là một mẫu, vạch đen là trung vị của lô; mẫu gắn cờ được khoanh tròn.")

# ---- Danh sách cảnh báo ----
with tab_warn:
    blocked = sel_batches[sel_batches["status"] == "blocked"]
    flagged = warns[warns["source"].isin(labs) & warns["sample_id"].isin(sel.index)]
    if blocked.empty and flagged.empty:
        st.success("Không có cảnh báo nào cho bộ lọc đang chọn.")
    for _, r in blocked.iterrows():
        st.error(f"**Lô {r['batch_id']} bị chặn.** {r['reason']}", icon="⛔")
    for _, r in flagged.iterrows():
        st.warning(f"**Mẫu {r['sample_id']}** ({r['source']}): {r['reason']}. Nên kiểm tra lại chip này.", icon="⚠️")


# ---- Tải mẫu mới (validate_new_sample của TV2) ----
with tab_up:
    st.write("Tải file kết quả chip của **một mẫu** mới. Hệ thống kiểm tra định dạng (đủ 7129 gen, đúng mã gen, "
             "không trùng, không ô trống, giá trị là số, đúng thang MAS4) và so chất lượng với 38 mẫu tham chiếu.")
    name, data = ui.pick_file("sample", "File kết quả chip (CSV: cột probe_id, value)", "sample")
    if name is not None:
        result = backend.check_new_sample(name, data)
        if result["ok"]:
            st.success(f"**{name}** hợp lệ, đã đưa vào hệ thống.", icon="✅")
            for msg in result["warnings"]:
                st.warning(msg, icon="⚠️")
            st.session_state["new_sample"] = {"name": name, "values": result["values"],
                                              "warnings": result["warnings"]}
            ui.page_link("pages/3_Ho_so_benh_nhan.py", "Xem hồ sơ bệnh nhân của mẫu này", "🩺")
        else:
            st.error(f"**{name}** bị chặn, không đưa vào hệ thống. Lý do:", icon="⛔")
            for msg in result["errors"]:
                st.markdown(f"- {msg}")
            if st.session_state.get("new_sample", {}).get("name") == name:
                st.session_state.pop("new_sample")

# ---- Kiểm tra lô mới (ingest_batches của TV2) ----
with tab_batch:
    st.write("Tải file **một lô** (nhiều mẫu: cột `sample_id`, thông tin mẫu và 7129 cột probe). Lô vi phạm ràng buộc "
             "cấu trúc bị chặn cả lô kèm lý do; 4 lô đang có trong kho không bị ảnh hưởng.")
    name, data = ui.pick_file("batch", "File lô (CSV)", "batch")
    if name is not None:
        res = backend.check_new_batch(name, data)
        for _, r in res.iterrows():
            if r["status"] == "passed":
                st.success(f"**Lô {r['batch_id']}** ({r['n_samples']} mẫu) đạt kiểm tra.", icon="✅")
                if r["warnings"]:
                    st.warning(r["warnings"], icon="⚠️")
            else:
                st.error(f"**Lô {r['batch_id']} bị chặn.** {r['reason']}", icon="⛔")
        st.caption("Đây là bước kiểm tra trước khi nhập; muốn đưa lô đạt vào kho thì chạy `make ingest warehouse`.")

ui.page_footer("Hình F3: viz.py (TV6); F8: viz_ingest.py (TV2).")
