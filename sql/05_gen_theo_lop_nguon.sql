-- Câu hỏi: một gen (tham số $probe) biểu hiện thế nào theo lớp và theo phòng lab (drill-down
-- từ gen xuống lớp × nguồn)? Chênh lệch ALL/AML có giữ được trong cùng một nguồn không?
-- Dùng cho hình F9. Thang log10 (tầng curated). Chỉ mô tả: dùng cả 72 mẫu để hiển thị, không
-- dùng để chọn gen hay tính tham số (ADR-014, ADR-052).
-- Chạy: warehouse.run_sql("05_gen_theo_lop_nguon", probe="M23197_at")
SELECT g.probe_id,
       g.description,
       s.source,
       s.class,
       count(*)                                    AS n_samples,
       round(avg(f.value_log10), 4)                AS mean_log10,
       round(stddev_samp(f.value_log10), 4)        AS sd_log10,
       round(min(f.value_log10), 4)                AS min_log10,
       round(max(f.value_log10), 4)                AS max_log10
FROM fact_expression f
JOIN dim_sample s USING (sample_id)
JOIN dim_gene   g USING (probe_id)
WHERE f.probe_id = $probe
GROUP BY ALL
ORDER BY s.source, s.class;
