# Truy vấn OLAP (công việc 2.3, TV3)

Mỗi câu hỏi nghiệp vụ một file `.sql`, chạy trên `data/warehouse/golub.duckdb` (`make warehouse` trước).
Đặt tên `NN_<mo_ta_ngan>.sql`; các dòng đầu là chú thích ghi câu hỏi mà truy vấn trả lời.

| File | Thao tác | Câu hỏi | Tham số |
|---|---|---|---|
| `01_mau_theo_lop_nguon.sql` | group by | Số mẫu theo tập × lớp × nguồn (Bảng 2.4) | — |
| `02_chat_luong_theo_lo.sql` | join + group by | Chất lượng theo lô (F8, màn hình Chất lượng dữ liệu) | — |
| `03_slice_dice.sql` | slice, dice | Số mẫu của các lát cắt hay dùng | — |
| `04_rollup_mau.sql` | roll-up | Số mẫu gộp dần tập → lớp → nguồn | — |
| `05_gen_theo_lop_nguon.sql` | drill-down | Một gen theo lớp × nguồn (F9) | `probe` |
| `06_truy_vet_mau.sql` | drill-through | Mẫu đến từ lô nào, QC ra sao | `sample_id` |

```python
from src.warehouse import run_sql
run_sql("05_gen_theo_lop_nguon", probe="M23197_at")   # -> DataFrame
```
