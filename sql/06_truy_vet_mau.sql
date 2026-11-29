-- Câu hỏi: một mẫu (tham số $sample_id) đi vào kho từ lô nào, lô đó qua kiểm tra lúc nào, mẫu
-- có bị gắn cờ không và có đủ 7129 giá trị biểu hiện không? (truy vết ngược từ kho về lô)
-- Chạy: warehouse.run_sql("06_truy_vet_mau", sample_id=21)
SELECT s.sample_id, s.split, s.class, s.source, s.tissue,
       s.batch_id,
       b.status                                        AS batch_status,
       b.origin                                        AS batch_origin,
       q.qc_outlier,
       q.qc_reason,
       round(q.median_corr_other, 3)                   AS median_corr_other,
       round(q.present_rate, 3)                        AS present_rate,
       (SELECT count(*) FROM fact_expression f WHERE f.sample_id = s.sample_id) AS n_values
FROM dim_sample s
JOIN dim_batch b USING (batch_id)
JOIN fact_qc   q USING (sample_id, batch_id)
WHERE s.sample_id = $sample_id;
