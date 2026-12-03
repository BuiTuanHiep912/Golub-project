# Bảng checklist hình (công việc 2.6, tuần 4)

Rà ngày 02/12/2026 · Người rà: TV6 · Tiêu chí: `docs/style_guide.md` mục 6 · Quyết định: ADR-072

Cột **Cỡ chữ** lấy từ `python -m src.figure_audit` (ghi `results/metrics/figure_audit.csv`): cỡ chữ ước tính khi
chèn hình vào trang báo cáo rộng 6,5 in / slide rộng 12 in, giả sử hình vẽ bằng `viz.py` (10 pt / 16 pt). Các cột
còn lại do người rà xem từng hình bản báo cáo.

Ký hiệu: ✅ đạt · ⚠️ lỗi nhỏ, nên sửa · ❌ không đạt, phải sửa trước khi đưa vào báo cáo.

Tiêu chí: **C1** một câu hỏi, tiêu đề đúng mẫu `F<số>. …` · **C2** chữ ≥ 10 pt / 16 pt ở kích thước in, ≥ 300 / 150 dpi ·
**C3** trục có tên, cột từ 0 · **C4** màu đúng bảng, một màu một nghĩa · **C5** mã hóa dư thừa (in đen trắng đọc được) ·
**C6** nhãn trực tiếp, chỉ một màu nhấn · **C7** đủ hai bản, tên file `F<NN>[chữ]_<mô_tả>`, mã không trùng.

## 1. Tổng hợp

| Kết quả | Số hình | Hình |
|---|---|---|
| Đạt | 17 | F01, F02, F02b, F03, F04a–e, F05b, F07, F09, F11, F12 và (đạt nhưng có lỗi nhỏ) F08, F10, F05c |
| Phải sửa trước khi nộp | 8 | F05, F02_neighborhood_redesign, F02_som_redesign, F03a, F04_error_analysis, F6, F6b, F6c |
| Chỉ cần đổi tên (và đưa chú giải vào trong 6,5 in) | 7 | `gene_volcano`, `gene_expression_CD33` / `_IGB` / `_CD3D`, `gene_consistency_StJude`, `gene_purity`, `gene_sex_check` |
| Không dùng trong báo cáo, đề nghị xóa | 4 | `boxplot_top_genes`, `pca_all_genes`, `stjude_check`, `volcano` (notebook 04, giai đoạn 1) |

## 2. Chi tiết

| Hình | Người vẽ | Dùng ở | C1 | C2 (báo cáo / slide) | C3 | C4 | C5 | C6 | C7 | Việc cần làm |
|---|---|---|---|---|---|---|---|---|---|---|
| F01 thiết kế mẫu | TV6 | 1.5 | ✅ | ✅ 10 / 16 | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| F02 hist trước/sau log | TV6 | 3.1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ⚠️ mã F02 bị hình 2.5 dùng trùng | đổi mã hình 2.5 (mục 3) |
| F02b độ biến thiên gen | TV6 | 3.1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| F03 boxplot từng mẫu | TV6 | 3.1, dashboard | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| F04a–F04e | TV6 | 3.1, dashboard | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| F05 clustermap | TV5 | 3.2 | ✅ | ✅ | ✅ | ❌ PNG còn màu loại mô cũ (PB cam, trùng St-Jude) | ✅ | ❌ không có chú giải cho 3 thanh màu Lớp / Nhóm con / Loại mô | ✅ | chạy lại notebook 03 (đã dùng `TISSUE_COLORS`), thêm chú giải thanh màu như F04e; sửa chú thích ở 3.2 |
| F05b cụm trên PCA | TV5 | 3.2 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| F05c SOM, ARI | TV5 | 3.2 | ✅ | ✅ | ✅ | ⚠️ đường "bài báo 0,61" dùng màu cam của AML | ✅ | ✅ | ✅ | đổi đường tham chiếu sang nét đứt xám `NEUTRAL` |
| F07 truy vết dữ liệu | TV3 | 2.x | ✅ | ✅ | — | ✅ (một màu nhấn: kho) | ✅ | ✅ | ✅ | — |
| F08 chất lượng theo lô | TV2 | 2.8, dashboard | ⚠️ tiêu đề thiếu "F8." | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | thêm "F8." vào tiêu đề |
| F09 OLAP gen theo nguồn | TV3 | 2.x | ✅ | ✅ | ✅ (ghi rõ ± SD) | ✅ | ✅ | ✅ | ✅ | — |
| F10 selection bias | TV2 | 3.5 | ⚠️ tiêu đề thiếu "F10." | ✅ | ✅ | ⚠️ "CV sai" dùng `#D55E00` (màu St-Jude ở hình khác) | ✅ (tròn / vuông) | ✅ | ✅ | thêm "F10."; có thể đổi màu nhấn sang đen |
| F11 Golub trên tập kiểm tra | TV1 | 5.1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | (nhỏ) tiêu đề lệch phải, có thể căn giữa |
| F12 PS theo nguồn | TV1 | 5.1 | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | — |
| F02_neighborhood_redesign | TV5 | 3.6 | ⚠️ tiêu đề "Fig. 2 · …" | ✅ 9,8 / 15,9 | ✅ | ✅ | ⚠️ đường ALL không có trong chú giải (chỉ có ở tên panel) | ✅ | ❌ mã F02 trùng | đổi tên theo mục 3; tiêu đề `F13a. …` |
| F02_som_redesign | TV5 | 3.6 | ⚠️ tiêu đề "Fig. 4 · …", tên file ghi F02 | ✅ | ⚠️ nhãn trục panel B chồng nhau ("Xáo nhãnXáo nhãn") | ⚠️ vạch trung vị dùng màu ALL; "3,384" dùng dấu phẩy ngăn nghìn | ✅ (gạch, chấm) | ✅ | ❌ mã F02 trùng | đổi tên; xuống dòng nhãn trục; vạch trung vị màu đen; viết "3 384" |
| F03a_prediction_strength | TV5 | 3.6 | ✅ | ❌ 5,2 / 13,4 (vẽ rộng 12,4 in) | ✅ | ⚠️ đỏ `#C0392B` ngoài bảng màu | ❌ lớp chỉ phân biệt bằng màu (hình dạng đang dùng cho loại mô) | ⚠️ khối số liệu dưới hình chữ rất nhỏ | ❌ mã gần trùng F03 | vẽ lại bằng `figsize(mode)` + `@styled`; AML tam giác, PB viền đen dày; màu nhấn đen; đổi tên |
| F04_error_analysis | TV5 | (chưa dẫn ở mục nào) | ⚠️ phân tích Logistic Regression, mô hình đã bỏ ở ADR-014 | ❌ 8,5 / 14,2 | ✅ | ❌ `#D55E00` vừa là "Sai phân loại" (panel A) vừa là St-Jude (panel B) | ✅ nhãn trục ghi lớp | ✅ | ❌ mã F04 trùng | TV1 và TV5 quyết định có giữ không (phân tích mẫu đoán sai nay là F11/F12 của TV1); nếu giữ: đổi màu sai phân loại sang đen, vẽ 6,5 in, đổi tên |
| F6 neighborhood | TV4 | 3.3 | ✅ | ❌ 4,1 / — (16 in, 150 dpi) | ✅ | ✅ | ✅ | ⚠️ có lưới nền | ❌ thiếu bản slide; tên `F6_` thiếu số 0 | vẽ lại bằng `viz.py` (2 bản), tên `F06_neighborhood` |
| F6b, F6c | TV4 | 3.3 | ✅ | ❌ 4,4 / — | ✅ | ✅ | ✅ | ⚠️ lưới | ❌ như F6 | như F6: `F06b_…`, `F06c_…` |
| `gene_volcano`, `gene_expression_IGB`, `gene_consistency_StJude`, `gene_purity` | TV4 | 3.3, 4.x | ✅ (tiêu đề là câu kết luận) | ⚠️ 9,3–10 / 16 (chú giải ngoài trục làm hình rộng 6,7–7 in) | ✅ | ✅ | ✅ | ✅ | ❌ chưa có mã F | đổi tên theo mục 3; đặt chú giải dưới trục để hình rộng 6,5 in |
| `gene_expression_CD33`, `_CD3D`, `gene_sex_check` | TV4 | 4.x | ✅ | ⚠️ 9,7 / 16 | ✅ | ✅ | ✅ | ✅ | ❌ chưa có mã F | như trên |
| `boxplot_top_genes`, `pca_all_genes`, `stjude_check`, `volcano` | TV4 | không dùng | — | ❌ 150 dpi, 9–16 in | — | — | — | — | ❌ | xóa khỏi `results/figures/` hoặc ghi rõ là hình nháp |

## 3. Mã hình đề xuất (ADR-072)

Mã trùng làm báo cáo dẫn sai hình ("xem F02" có ba file). Đề xuất đổi tên, giữ nguyên nội dung:

| Hiện tại | Mã mới | Lý do |
|---|---|---|
| `F02_neighborhood_redesign` | `F13a_fig2_neighborhood` | F13 = nhóm hình thiết kế lại của bài báo (2.5) |
| `F03a_prediction_strength` | `F13b_fig3a_prediction_strength` | như trên |
| `F02_som_redesign` | `F13c_fig4_som` | như trên; tiêu đề đang ghi Fig. 4 |
| `F04_error_analysis` | `F14_error_analysis` (nếu giữ) | không trùng F04 của EDA |
| `F6_neighborhood`, `F6b_…`, `F6c_…` | `F06_…`, `F06b_…`, `F06c_…` | đủ hai chữ số |
| `gene_volcano` | `F06d_volcano` | gen khác biệt, mục 3.3 |
| `gene_expression_CD33`, `_IGB`, `_CD3D` | `F06e_bieu_hien_CD33`, `F06f_…_IGB`, `F06g_…_CD3D` | |
| `gene_consistency_StJude` | `F06h_nhat_quan_StJude` | |
| `gene_purity`, `gene_sex_check` | `F06i_do_tinh_khiet`, `F06j_gioi_tinh` | |

Đổi tên file thì sửa luôn tên trong mã vẽ (`viz_redesign.py`, `viz_gene.py`, notebook 04) và mọi chỗ dẫn ở `docs/report/`.

## 4. Theo dõi sửa

| Người | Việc | Hạn | Xong |
|---|---|---|---|
| TV5 | F05 (chạy lại notebook 03, chú giải thanh màu), F05c (đường tham chiếu xám), F03a (vẽ lại), F02_som (nhãn trục, vạch trung vị), đổi tên F13a–c | T5 03/12 | ☐ |
| TV1 + TV5 | Quyết định giữ hay bỏ F04_error_analysis | T5 03/12 | ☐ |
| TV4 | F6, F6b, F6c vẽ lại bằng `viz.py`; đổi tên `gene_*` → F06d–j; xóa 4 hình nháp | T5 03/12 | ☐ |
| TV2 | Thêm "F8.", "F10." vào tiêu đề | T5 03/12 | ☐ |
| TV6 | Chạy lại `python -m src.figure_audit` sau khi các bạn sửa, cập nhật bảng này | T6 04/12 | ☐ |
