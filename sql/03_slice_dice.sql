-- Câu hỏi: lát cắt (slice) và khối con (dice) hay dùng có bao nhiêu mẫu?
--   slice: chỉ mẫu tủy xương (BM); chỉ mẫu không bị gắn cờ QC
--   dice : AML của tập test từ St-Jude; ALL tủy xương của tập train
-- Đối chiếu: 62 BM, 71 không gắn cờ, 5 AML test St-Jude, 27 ALL BM train (Bảng 2.4, mục 2.5).
SELECT 'slice' AS thao_tac, 'tissue = BM'                                  AS dieu_kien,
       count(*) FILTER (tissue = 'BM')                                     AS n_samples FROM dim_sample
UNION ALL
SELECT 'slice', 'qc_outlier = false',
       count(*) FILTER (NOT qc_outlier)                                    FROM dim_sample
UNION ALL
SELECT 'dice', 'split = test, class = AML, source = St-Jude',
       count(*) FILTER (split = 'test' AND class = 'AML' AND source = 'St-Jude') FROM dim_sample
UNION ALL
SELECT 'dice', 'split = train, class = ALL, tissue = BM',
       count(*) FILTER (split = 'train' AND class = 'ALL' AND tissue = 'BM')    FROM dim_sample;
