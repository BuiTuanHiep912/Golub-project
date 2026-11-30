-- Câu hỏi: số mẫu theo tập → lớp → nguồn, và tổng khi gộp dần từng cấp (roll-up)?
-- muc_gop = 0: ô chi tiết (split, class, source) của Bảng 2.4; 1: tổng theo (split, class);
-- 3: tổng theo split (38 train, 34 test); 7: tổng cả kho (72). (grouping() là bit mask)
SELECT split, class, source,
       grouping(split, class, source)                        AS muc_gop,
       count(*)                                              AS n_samples
FROM dim_sample
GROUP BY ROLLUP (split, class, source)
ORDER BY split DESC NULLS LAST, class NULLS LAST, source NULLS LAST;
