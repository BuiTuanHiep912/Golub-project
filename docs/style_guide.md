# Style guide hình vẽ

Phụ trách: TV6 (công việc 1.4) · Áp dụng cho mọi hình F1–F12 · Mã nguồn: `src/viz.py` (các hằng số `*_COLORS`, `FIG_STYLES`).
Nguyên tắc nguồn: kế hoạch mục 4.1 (Mackinlay; Cleveland & McGill; Wilke 2019).

**Quy tắc vàng:** mỗi hình trả lời đúng **một câu hỏi** (cột "Câu hỏi" ở kế hoạch Bảng 4.2); màu và hình dạng điểm luôn **nhất quán** giữa các hình; không ghi cứng màu trong notebook, lấy từ `src/viz.py`.

## 1. Màu

Bảng Okabe–Ito, an toàn với người mù màu.

| Đối tượng | Giá trị | Mã màu | Hình điểm | Ghi chú |
|---|---|---|---|---|
| Lớp | ALL | `#0072B2` (xanh dương) | tròn `o` | `src.config.PALETTE` |
| Lớp | AML | `#E69F00` (cam) | tam giác `^` | AML là lớp dương |
| Nhóm con | B-ALL | `#0072B2` | tròn `o` | cùng màu ALL |
| Nhóm con | T-ALL | `#332288` (chàm) | vuông `s` | |
| Nhóm con | AML | `#E69F00` | tam giác `^` | |
| Nguồn mẫu | DFCI | `#009E73` | — | khớp F4d (TV1) |
| Nguồn mẫu | CALGB | `#CC79A7` | — | |
| Nguồn mẫu | CCG | `#56B4E9` | — | |
| Nguồn mẫu | St-Jude | `#D55E00` | — | |
| Loại mô | BM / PB | `#BDBDBD` / `#000000` | — | PB là nhóm cần chú ý; không dùng `#D55E00` (đã là St-Jude), ADR-070 |
| Trung tính | cột, đường tham chiếu | `#4D4D4D` đậm, `#BDBDBD` nhạt | — | không mang nghĩa lớp |

- **Mã hóa dư thừa:** màu luôn đi kèm hình dạng (điểm) hoặc kiểu gạch (hộp, cột) để in đen trắng vẫn đọc được. Hộp/cột: ALL trơn, AML gạch chéo `////`.
- **Một màu nổi bật:** mỗi hình/slide chỉ có một màu nhấn cho thông điệp chính (mô hình tốt nhất, mẫu bất thường); phần còn lại xám.
- **Heatmap z-score:** thang phân kỳ `RdBu_r` (xanh–trắng–đỏ), tâm tại 0, `vmin = −vmax`. **Không** dùng rainbow/jet.
- **Thang tuần tự** (tương quan, mật độ): `cividis`. Khi thang không bắt đầu từ 0 phải ghi rõ trên thanh màu.
- Một màu chỉ mang **một nghĩa trong một hình**. Trong F4d màu là nguồn mẫu; trong F4b màu là lớp.

## 2. Chữ, kích thước, độ phân giải

| | Báo cáo (`_report`) | Slide (`_slide`) |
|---|---|---|
| Cỡ chữ tối thiểu (mọi chữ: trục, chú giải, nhãn) | **10 pt** | **16 pt** |
| Tiêu đề hình (`suptitle`) | 12 pt | 18 pt |
| Bề rộng hình | **6,5 in** (bằng bề rộng văn bản A4) | 12 in |
| Độ phân giải | 300 dpi | 150 dpi |
| Kích thước điểm (`s`) | 38 | 95 |
| Độ dày đường | 1,4 | 2,4 |

- Font: **DejaVu Sans** (đủ dấu tiếng Việt). Không dùng font không có dấu.
- **Vẽ ở kích thước in thật.** Hình vẽ rộng 11 in rồi thu về 6,5 in trong báo cáo làm chữ 10 pt thành ~6 pt, vi phạm quy tắc. `figsize(mode)` trong `viz.py` đã đặt sẵn đúng kích thước.
- Bản slide **đơn giản hóa** (bớt chú thích phụ), không chỉ phóng to bản báo cáo.
- Bỏ khung trên và phải (`axes.spines`), không dùng lưới nền, không 3D, không biểu đồ tròn.

## 3. Quy tắc theo loại biểu đồ

| Tình huống | Quy tắc |
|---|---|
| Cột (bar) | **Luôn bắt đầu từ 0** (proportional ink). Muốn phóng vùng 0,9–1,0 thì dùng dot plot |
| So sánh số chính xác | Ưu tiên dot plot / bar hơn diện tích hay màu (Cleveland & McGill) |
| Điểm chồng lấn | `alpha ≈ 0.85`, viền đen mảnh; strip plot thêm jitter nhẹ; nhiều điểm thì 2D density |
| So sánh nhiều phương pháp | **Small multiples** (các panel cùng trục), không chồng 6 đường |
| Nhãn | **Nhãn trực tiếp** thay chú giải khi được; chú giải riêng cho màu và cho hình khi hai đại lượng khác nhau |
| Mẫu bất thường | Khoanh tròn đen và ghi mã mẫu, ví dụ "mẫu 21 (qc_outlier)" |
| t-SNE/UMAP | Ẩn số trên trục; ghi chú "khoảng cách giữa các cụm không có ý nghĩa định lượng" |
| Độ bất định | Dải sai số hoặc khoảng tin cậy; nói rõ là SD hay CI 95% |
| Đường tham chiếu | Đường đứt xám (ví dụ 0,50 cho nhãn hoán vị) kèm giá trị |

## 4. Tên hình và tên file

- Tiêu đề hình: `F<số>. <câu hỏi hoặc mô tả trung tính>`. **Không đặt tiêu đề khẳng định kết quả trước khi có số liệu** (ví dụ dùng "Phân phối biểu hiện trước và sau log10", không dùng "Log10 làm hết lệch").
- File: `F<NN>[chữ]_<mô_tả_ngắn>_<report|slide>.png` trong `results/figures/report/` và `results/figures/slides/`.
- Mã hình đã dùng:

| Mã | Nội dung | Người vẽ | Nơi vẽ |
|---|---|---|---|
| F01 | Thiết kế mẫu | TV1, vẽ lại TV6 (2.6) | `src/viz.py` (`plot_sample_design`) |
| F02, F02b | Histogram trước/sau log10; độ biến thiên gen và lọc | TV6 | `src/viz.py` |
| F03 | Boxplot từng mẫu | TV6 | `src/viz.py` |
| F04a, F04b, F04c | Scree; PCA theo lớp và nhóm con; PCA/t-SNE/UMAP | TV6 | `src/viz.py` |
| F04d | PCA tô theo nguồn và loại mô (batch effect) | TV1, vẽ lại TV6 (2.6) | `src/viz.py` (`plot_pca_batch`) |
| F04e | Tương quan giữa các mẫu + phân cụm phân cấp | TV6 | `src/viz.py` |
| F05, F05b, F05c | Clustermap 50 gen; cụm trên PCA; SOM và ARI | TV5 | `notebooks/03_discovery.ipynb` |
| F06, F06b, F06c | Neighborhood analysis; SNR | TV4 | `notebooks/04_de_genes.ipynb` (đang tên `F6_…`, đổi theo ADR-072) |
| F06d–F06j | Volcano, biểu hiện gen, nhất quán St-Jude, độ tinh khiết, giới tính | TV4 | `src/viz_gene.py` (đang tên `gene_*`, đổi theo ADR-072) |
| F07, F09 | Truy vết dữ liệu; kết quả truy vấn OLAP | TV3 | `src/viz_warehouse.py` |
| F08 | Chất lượng theo lô | TV2 | `src/viz_ingest.py` |
| F10 | Selection bias | TV2 | `src/evaluate.py` |
| F11, F12 | Kết quả Golub 50 gen trên tập kiểm tra; PS theo nguồn | TV1 | `src/viz_golub.py` |
| F13a, F13b, F13c | Thiết kế lại Fig. 2, Fig. 3A, Fig. 4 của bài báo | TV5 | `src/viz_redesign.py` (đang tên `F02_…`, `F03a_…`, đổi theo ADR-072) |
| F14 | Phân tích lỗi (nếu giữ) | TV5 | `src/viz_redesign.py` (đang tên `F04_error_analysis`) |

Mỗi mã chỉ dùng cho một hình (ADR-072). Hình mới lấy mã tiếp theo (F15…) hoặc thêm chữ vào mã của nhóm cùng câu hỏi; `python -m src.figure_audit` báo mã trùng, tên sai quy ước, thiếu bản slide và cỡ chữ khi in.

Hình `F11_final_model_roc_cm_*` cũ (TV2, ROC + ma trận nhầm lẫn của pipeline minh họa) đã xóa ngày 29/11/2026 để không trùng mã F11; `plot_roc_cm()` vẫn còn trong `evaluate.py` nhưng chỉ vẽ để xem, không lưu file.

F04d giữ nguyên tên TV1 đã đặt (không trùng với F04a–c, F04e của 1.4).

## 5. Cách dùng `src/viz.py`

```python
from src.viz import pca_scatter, plot_hist_log, save_figure, compute_pca

fig = pca_scatter(Xf, samples, color="class", shape="class")             # bản báo cáo
fig = pca_scatter(Xf, samples, color="source", shape="class", mode="slide")
save_figure(fig, "F04x_ten_ngan", "report")                              # -> results/figures/report/F04x_ten_ngan_report.png
```
- Mọi hàm vẽ nhận `mode="report"|"slide"` và trả về `Figure`; truyền `ax=` để vẽ vào panel có sẵn (khi đó trả về `ax`).
- Vẽ hình mới: viết hàm mới trong `viz.py` có decorator `@styled` (tự áp cỡ chữ theo `mode`), lấy màu từ `COLOR_MAPS`, rồi thêm vào `render_eda` hoặc hàm vẽ riêng của giai đoạn 2. Thêm test vào `tests/test_viz.py`.
- `python -m src.viz` (hoặc `make figures`) vẽ lại các hình EDA từ dữ liệu tầng `curated`.

## 6. Checklist nghiệm thu một hình (TV1 đánh dấu)

- [ ] Hình trả lời đúng một câu hỏi; tiêu đề đúng mẫu mục 4
- [ ] Mọi chữ ≥ 10 pt (báo cáo) / 16 pt (slide) ở kích thước in thật; vẽ bằng `viz.py`
- [ ] Trục có tên và đơn vị; bar bắt đầu từ 0
- [ ] Màu đúng bảng mục 1; thang màu đúng loại (phân kỳ/tuần tự/định tính)
- [ ] Có mã hóa dư thừa (hình dạng hoặc gạch) và còn đọc được khi in đen trắng
- [ ] Nhãn trực tiếp ở nơi có thể; chỉ một màu nổi bật
- [ ] Có đủ hai bản `_report` và `_slide`, đúng quy ước tên file

## 7. Kết quả rà checklist (2.6, tuần 4)

Bảng đầy đủ: `docs/figure_checklist.md` (rà 02/12/2026, 36 file hình). Đo tự động: `python -m src.figure_audit`.

- ~~`F10` (TV2) dùng màu riêng~~: đã chuyển sang `viz.py` (ADR-031).
- ~~`F01`, `F04d` (TV1) vẽ rộng 10–11 in~~: đã vẽ lại bằng `viz.py` ở 2.6 tuần 2 (22/11), rộng 6,5 in; F04d đổi màu loại mô (ADR-070).
- Còn phải sửa: F05, F05c, F13a–c, F14 (TV5); F06–F06c và đổi tên `gene_*` (TV4); tiêu đề F8, F10 (TV2). Chi tiết và hạn ở mục 4 của bảng checklist.
