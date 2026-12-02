# Kịch bản demo dashboard (công việc 2.6, tuần 4)

Người chạy demo: TV6 · Người dẫn: TV1 · Chạy thử: T5 03/12 · Tập: T6 04/12 · Thời lượng demo: khoảng 5 phút

**Máy trình chiếu: máy của TV6.** Máy đã có đủ dữ liệu gốc, kho DuckDB và 13 file demo, nên lúc demo **không cần mạng**.
(Ngày 02/12 máy TV6 không vào được openintro.org, nên `make fetch` trên máy mới sẽ lỗi; xem mục 4.)

## 1. Chuẩn bị trước buổi thuyết trình (làm ở nhà, 15 phút)

| Bước | Lệnh / thao tác | Kết quả đúng |
|---|---|---|
| 1 | `git checkout main && git pull` | lấy bản cuối cùng đã merge |
| 2 | `python run_all.py data ingest warehouse` | `Kết luận: ĐẠT`; dòng cuối `Đã ghi …golub.duckdb` |
| 3 | `python -m src.ingest --demo` | `Đã sinh 13 file demo` |
| 4 | `python -m pytest tests/test_app_smoke.py` | `23 passed` |
| 5 | Tắt thông báo, Windows Update, chế độ ngủ; cắm sạc; trình duyệt zoom 100%, toàn màn hình (F11) | |

## 2. Ngay trước khi lên trình bày (5 phút)

1. `python run_all.py app` → mở `http://localhost:8501`.
2. **Làm ấm:** mở lần lượt cả 3 màn hình một lần, bấm qua các thẻ. Lần mở đầu mất khoảng 10–60 giây (nạp thư viện,
   đọc kho, vẽ hình); sau đó mỗi thao tác dưới 1 giây vì hình đã lưu trong bộ nhớ đệm.
3. Quay về Trang chủ. **Không tắt terminal đang chạy app.**

## 3. Kịch bản (theo thứ tự, mỗi bước có câu nói gợi ý)

| # | Màn hình | Thao tác | Người xem phải thấy | Câu nói |
|---|---|---|---|---|
| 1 | Trang chủ | chỉ 3 thẻ vai trò | 3 nhóm người dùng, 3 màn hình | "Mỗi vai trò một màn hình, cùng đọc một kho dữ liệu đã kiểm tra." |
| 2 | Chất lượng dữ liệu | xem 4 ô số liệu, thẻ **Cảnh báo** | 72 mẫu, 4/4 lô đạt, 1 mẫu gắn cờ; mẫu 21 kèm lý do tương quan thấp | "Lý do này lấy thẳng từ bảng chất lượng trong kho, không viết tay." |
| 3 | Chất lượng dữ liệu | thẻ **Tải mẫu mới**, chọn file demo `mau_hop_le_52.csv` | ✅ hợp lệ | "Một chip hợp lệ đi qua bước kiểm tra." |
| 4 | Chất lượng dữ liệu | chọn `loi_thieu_gen.csv` (hoặc `loi_khong_phai_so.csv`) | ⛔ bị chặn: thiếu 29/7129 gen, kèm danh sách | "File lỗi bị chặn kèm lý do, không lọt vào hệ thống." |
| 5 | Chất lượng dữ liệu | thẻ **Kiểm tra lô mới**, chọn `lo_loi_XYZ.csv` | ⛔ cả lô bị chặn: nguồn ngoài danh mục, class lệch subtype, thiếu probe, ô trống | "Kiểm tra ở mức lô: một lô hỏng không ảnh hưởng 4 lô đang có." |
| 6 | Khám phá gen | thẻ **Tra cứu gen**, để mặc định CD33 | hạng 4; cao ở AML ở mọi phòng lab; câu "Kiểu bật/tắt…" | "Chỉ St-Jude có đủ hai lớp, nên màn hình cảnh báo ngay tại chỗ." |
| 7 | Khám phá gen | thẻ **Lô mới**, chọn St-Jude, "Có chẩn đoán" | 42 gen giữ chiều, 0 đảo chiều | "Gen dấu ấn vẫn đúng chiều ở phòng lab chưa dùng để huấn luyện." |
| 8 | Hồ sơ bệnh nhân | "Tải file mẫu mới", chọn `mau_hop_le_52.csv` | gợi ý **AML**, PS 0,45; 6 gen bỏ phiếu; hình thoi trên PCA; 5 bệnh nhân tương tự | "Bác sĩ thấy gợi ý, độ tin cậy, và vì sao." |
| 9 | Hồ sơ bệnh nhân | chọn "Bệnh nhân kiểm tra có sẵn" → **67**, bấm **Hiện chẩn đoán thật** | "Không chắc chắn, cần xét nghiệm thêm"; chẩn đoán thật chỉ hiện sau khi bấm | "Dưới ngưỡng 0,3 hệ thống không kết luận; chẩn đoán thật ẩn mặc định." |

Nếu thiếu thời gian: bỏ bước 5 và 7.

## 4. Sự cố và cách xử lý

| Sự cố | Cách xử lý |
|---|---|
| Trang báo "Chưa có kho dữ liệu" | chạy `python run_all.py ingest warehouse` (khoảng 1 phút), tải lại trang |
| Ô chọn file demo trống | chạy `python -m src.ingest --demo`, tải lại trang |
| Trang quay lâu hơn 1 phút | Ctrl+C ở terminal, chạy lại `python run_all.py app`, làm ấm lại; trong lúc chờ TV1 nói tiếp phần slide |
| Lỗi khác trên màn hình | chuyển sang ảnh chụp dự phòng trong slide (`results/figures/dashboard/`), tiếp tục thuyết trình |
| Máy khác (không phải máy TV6) và không vào được openintro.org | chép thư mục `data/raw/` từ máy TV6 sang (USB / Drive), chạy `python run_all.py fetch` để kiểm MD5, rồi làm mục 1 |

## 5. Kết quả chạy thử

| Ngày | Máy | Kết quả | Ghi chú |
|---|---|---|---|
| 02/12 | bản clone mới trên máy TV6, môi trường mới cài từ `requirements.txt` | dựng lại được toàn bộ; `pytest` 238 passed; dashboard 23 passed | phải chép tay `golub.csv` vì không vào được openintro.org |
| 03/12 | máy TV6 (trình chiếu) | ☐ | |
