"""Màn hình Khám phá gen (nhà nghiên cứu).

Giao diện: TV6 (2.6). Logic và hình: src/gene_explorer.py, src/viz_gene.py của TV4 (2.2); chú giải gen của
TV5 (2.5, qua annotate) — gọi qua backend.py. Bố cục theo kế hoạch mục D.2 và mục 4.x báo cáo (TV4):
tra cứu gen (biểu hiện, độ tin cậy, độ vững, do bệnh hay do nguồn), xếp hạng gen (volcano + bảng), lô mới,
PCA tương tác, tương quan giữa các mẫu.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from app.components import backend, charts, ui  # noqa: E402
from src import viz, viz_gene  # noqa: E402

ui.page_header("Khám phá gen", "Nhà nghiên cứu",
               "Gen nào khác biệt giữa ALL và AML, và khác biệt đó do bệnh hay do phòng lab?")

X, samples = backend.reference_data()


def _note(df: pd.DataFrame) -> None:
    """Câu tóm tắt TV4 đặt sẵn trong attrs["note"] (đọc thay cho việc tự đọc số)."""
    if df.attrs.get("note"):
        st.info(df.attrs["note"], icon="ℹ️")


@st.cache_data(show_spinner="Đang vẽ…")
def _f4e_png() -> bytes:
    """F4e (72 × 72, phân cụm) không đổi theo thao tác trên trang: vẽ một lần, lưu PNG."""
    return charts.fig_png(viz.plot_sample_correlation(X, samples, mode="slide"))


tab_gene, tab_rank, tab_batch, tab_pca, tab_corr = st.tabs(
    ["Tra cứu gen", "Xếp hạng gen", "Lô mới", "PCA tương tác", "Tương quan giữa các mẫu"])

# ---- Tra cứu một gen ----
with tab_gene:
    query = st.text_input("Tên hoặc mã gen", value="CD33", key="gene_query",
                          placeholder="ví dụ CD33, M23197_at, zyxin")
    hits = backend.find_gene(query) if query.strip() else pd.DataFrame()
    probe = None
    if hits.empty:
        st.warning("Không tìm thấy gen nào khớp. Thử ký hiệu gen (CD33), mã probe (M23197_at) hoặc một phần tên gen.")
    else:
        def _fmt(pid: str) -> str:
            r = hits.set_index("probe_id").loc[pid]
            name = r["gene_symbol"] or str(r["description"])[:48]
            rank = f"hạng {int(r['rank'])}" if pd.notna(r["rank"]) else "không có trong xếp hạng"
            return f"{pid} · {name} · {rank}"

        probe = (hits["probe_id"].iloc[0] if len(hits) == 1 else
                 st.selectbox(f"Có {len(hits)} probe khớp, chọn một probe", hits["probe_id"], format_func=_fmt))
        st.session_state["gene_probe"] = probe
        row = hits.set_index("probe_id").loc[probe]
        ann = backend.annotate(hits.set_index("probe_id").loc[[probe]].reset_index())

        m1, m2, m3 = st.columns(3)
        m1.metric("Probe", probe)
        m2.metric("Hạng (38 mẫu huấn luyện)", int(row["rank"]) if pd.notna(row["rank"]) else "—")
        m3.metric("Số probe cùng mô tả", int(row["n_probes_same_description"]))
        st.markdown(f"**Mô tả:** {row['description']}")
        func = ann["function"].iloc[0] if "function" in ann else None
        if isinstance(func, str) and func:
            lineage = ann["cell_lineage"].iloc[0] if "cell_lineage" in ann else ""
            url = ann["source_url"].iloc[0] if "source_url" in ann else ""
            st.markdown(f"**Chức năng:** {func}  \n**Dòng tế bào:** {lineage or '—'}"
                        + (f" · [Nguồn]({url})" if isinstance(url, str) and url else ""))
        else:
            st.caption("Chưa có chú giải chức năng cho gen này trong gene_annotations.csv (TV5); hiện mô tả của chip.")

        facet_label = st.radio("Tách biểu hiện theo", ["Phòng lab", "Loại mô"], horizontal=True)
        facet = "source" if facet_label == "Phòng lab" else "tissue"
        st.altair_chart(viz_gene.gene_expression_chart(backend.gene_values(probe), facet=facet), width="stretch")
        st.caption("Chấm đặc: mẫu huấn luyện; chấm rỗng: mẫu kiểm tra; viền đen dày: mẫu gắn cờ chất lượng; "
                   "vạch đen: trung vị; nét đứt: mức sàn của chip.")
        _note(backend.gene_reliability(probe))

        c_dos, c_stats = st.columns(2)
        with c_dos:
            st.markdown("**Do bệnh hay do nguồn mẫu?**")
            dos = backend.disease_or_source(probe)
            comparable = dos.loc[dos["comparable"], "source"].tolist()
            show = dos.assign(comparable=dos["comparable"].map({True: "Có", False: "Không"}))
            st.dataframe(show[["source", "n_ALL", "n_AML", "diff", "comparable"]], hide_index=True, width="stretch",
                         column_config={"source": "Phòng lab", "n_ALL": "n ALL", "n_AML": "n AML",
                                        "diff": st.column_config.NumberColumn("ALL − AML", format="%.2f"),
                                        "comparable": "So sánh được"})
            if comparable == ["St-Jude"]:
                st.warning("Chỉ St-Jude có đủ cả ALL và AML. DFCI chỉ có ALL, CALGB và CCG chỉ có AML, nên ở các phòng "
                           "lab đó không tách được hiệu ứng bệnh với hiệu ứng phòng lab.", icon="⚠️")
            elif not comparable:
                st.warning("Không phòng lab nào đủ cả hai lớp (mỗi lớp từ 3 mẫu) để so sánh trong cùng nguồn.",
                           icon="⚠️")
        with c_stats:
            st.markdown("**Thống kê theo nhóm**")
            st.dataframe(backend.gene_stats(probe, by=("class", facet)), hide_index=True, width="stretch",
                         column_config={"class": "Lớp", "source": "Phòng lab", "tissue": "Loại mô", "n": "n",
                                        "mean": st.column_config.NumberColumn("Trung bình", format="%.2f"),
                                        "median": st.column_config.NumberColumn("Trung vị", format="%.2f"),
                                        "sd": st.column_config.NumberColumn("Độ lệch chuẩn", format="%.2f")})

        st.markdown("**Khác biệt có vững khi đổi cách so sánh?**")
        rob = backend.robustness(probe)
        _note(rob)
        st.dataframe(rob, hide_index=True, width="stretch", column_config={
            "check": "Phép so sánh", "n_ALL": "n ALL", "n_AML": "n AML",
            "mean_ALL": st.column_config.NumberColumn("TB ALL", format="%.2f"),
            "mean_AML": st.column_config.NumberColumn("TB AML", format="%.2f"),
            "diff": st.column_config.NumberColumn("ALL − AML", format="%.2f"),
            "fold_change": st.column_config.NumberColumn("Tỷ lệ ALL/AML", format="%.2f"),
            "comparable": st.column_config.CheckboxColumn("Đủ mẫu"),
            "same_direction": st.column_config.CheckboxColumn("Cùng chiều tập huấn luyện")})

# ---- Bảng xếp hạng gen ----
with tab_rank:
    full = backend.ranking_table(top_n=None)
    _note(full)
    st.altair_chart(viz_gene.volcano_chart(full, highlight=st.session_state.get("gene_probe")), width="stretch")
    st.caption("Mỗi chấm là một gen; vòng đen là gen đang tra cứu ở thẻ Tra cứu gen. Đường đứt: q = 0,05.")
    r1, r2 = st.columns([2, 3])
    dir_label = r1.selectbox("Hướng khác biệt", ["Cả hai", "Cao ở ALL", "Cao ở AML"])
    top_n = r2.slider("Số gen hiển thị", 10, 100, 50, step=10)
    direction = {"Cả hai": "both", "Cao ở ALL": "ALL", "Cao ở AML": "AML"}[dir_label]
    rk = backend.annotate(backend.ranking_table(top_n=top_n, direction=direction))
    cols = [c for c in ["rank", "probe_id", "gene_symbol", "description", "snr", "q_value", "direction",
                        "in_golub50", "function"] if c in rk]
    st.dataframe(rk[cols], hide_index=True, width="stretch", height=480, column_config={
        "rank": "Hạng", "probe_id": "Probe", "gene_symbol": "Gen", "description": "Mô tả",
        "snr": st.column_config.NumberColumn("SNR", format="%.2f", help="Dương: cao ở ALL. Âm: cao ở AML."),
        "q_value": st.column_config.NumberColumn("q (ý nghĩa)", format="%.2e",
                                                 help="p đã hiệu chỉnh đa kiểm định (Benjamini–Hochberg)."),
        "direction": "Cao ở", "in_golub50": st.column_config.CheckboxColumn("Trong 50 gen của Golub"),
        "function": "Chức năng"})
    st.caption("Bảng theo probe, xếp hạng tính trên 38 mẫu huấn luyện. Muốn xem một gen: chép mã probe vào ô tìm ở "
               "thẻ Tra cứu gen.")

# ---- Lô mới: gen dấu ấn có giữ chiều? mẫu nào lệch khoảng tham chiếu? ----
with tab_batch:
    st.write("Kiểm tra một lô mẫu (phòng lab) của tập kiểm tra bằng 50 gen dấu ấn (25 mỗi phía) chọn trên 38 mẫu "
             "huấn luyện.")
    b1, b2 = st.columns([2, 3])
    src = b1.selectbox("Lô (phòng lab)", list(backend.BATCH_SOURCES), index=2)
    labelled = b2.radio("Lô đã có chẩn đoán?", ["Có: gen dấu ấn có giữ chiều ALL/AML?",
                                               "Chưa: mẫu nào lệch khoảng tham chiếu?"], horizontal=False)
    if labelled.startswith("Có"):
        cons = backend.marker_consistency(source=src)
        _note(cons)
        if cons["batch_diff"].notna().any():
            st.altair_chart(viz_gene.consistency_chart(cons), width="stretch")
        else:
            st.warning(f"Lô {src} trong tập kiểm tra không có đủ cả hai lớp, nên không xét được chiều ALL/AML. "
                       "Chọn \"Chưa có chẩn đoán\" để kiểm tra theo khoảng tham chiếu.", icon="⚠️")
    else:
        anom = backend.batch_anomalies(source=src)
        _note(anom)
        only_notable = st.toggle("Chỉ hiện trường hợp đáng chú ý", value=True,
                                 help="Đáng chú ý: mức lệch vượt phân vị 95% của mẫu huấn luyện bình thường.")
        view = anom[anom["notable"]] if only_notable else anom
        if view.empty:
            st.success(f"Không có mẫu nào của lô {src} lệch đáng chú ý.", icon="✅")
        else:
            st.dataframe(view[["sample_id", "tissue", "probe_id", "gene_symbol", "value", "ref_min", "ref_max",
                               "side", "severity", "reason"]], hide_index=True, width="stretch", column_config={
                "sample_id": "Mẫu", "tissue": "Loại mô", "probe_id": "Probe", "gene_symbol": "Gen",
                "value": st.column_config.NumberColumn("Giá trị", format="%.2f"),
                "ref_min": st.column_config.NumberColumn("Tham chiếu thấp nhất", format="%.2f"),
                "ref_max": st.column_config.NumberColumn("Tham chiếu cao nhất", format="%.2f"),
                "side": "Lệch", "severity": st.column_config.NumberColumn("Mức lệch (SD)", format="%.2f"),
                "reason": "Mô tả"})
        st.caption("Đây là cảnh báo để xem lại mẫu, không phải kết luận mẫu sai.")

# ---- PCA tương tác ----
with tab_pca:
    scores, ratio = backend.pca_all()
    p1, p2, p3 = st.columns(3)
    color_label = p1.selectbox("Tô màu theo", [viz.LABELS[c] for c in ("class", "subtype", "source", "tissue")])
    color_by = {v: k for k, v in viz.LABELS.items()}[color_label]
    px = p2.selectbox("Trục ngang", [1, 2, 3, 4, 5], index=0, format_func=lambda i: f"PC{i}")
    py = p3.selectbox("Trục dọc", [1, 2, 3, 4, 5], index=1, format_func=lambda i: f"PC{i}")
    st.altair_chart(charts.pca_chart(scores, ratio, samples, color_by=color_by, pcs=(px, py)),
                    width="stretch")
    st.caption("Mỗi điểm là một bệnh nhân (72 người, 7129 gen, z-score); di chuột để xem thông tin mẫu, cuộn để "
               "phóng to. Hình dạng cho biết lớp (tròn: ALL, tam giác: AML). Vòng đen: mẫu gắn cờ qc_outlier.")

# ---- Tương quan giữa các mẫu (F04e, hàm của viz.py) ----
with tab_corr:
    st.image(_f4e_png(), width="content")
    st.caption("Ma trận tương quan Pearson giữa 72 mẫu (sau chuẩn hóa từng gen), sắp theo cây phân cụm. "
               "Thấy các nhóm bệnh nhân giống nhau.")

ui.page_footer("Logic và hình gen: gene_explorer.py, viz_gene.py (TV4); chú giải: gene_annotations.csv (TV5).")
