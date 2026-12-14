-- Step 2b: feature + quality tables.

-- Data-quality report: one row per check, so problems are visible, not silently dropped.
CREATE OR REPLACE TABLE data_quality AS
SELECT 'raw rows'                         AS check_name, COUNT(*) AS n FROM raw_cases
UNION ALL SELECT 'clean rows',                   COUNT(*) FROM cases_clean
UNION ALL SELECT 'rows with disposition = other', COUNT(*) FROM cases_clean WHERE disposition = 'other'
UNION ALL SELECT 'missing sub-issue',            COUNT(*) FROM cases_clean WHERE sub_issue = 'Not given'
UNION ALL SELECT 'negative days_to_route',       COUNT(*) FROM cases_clean WHERE days_to_route < 0
UNION ALL SELECT 'exact duplicate narratives',   COUNT(*) - COUNT(DISTINCT narrative) FROM cases_clean;

-- Company-level history: how this company has historically closed cases.
-- Computed only from the TRAIN period (see split below) to avoid leaking test labels.
-- Time-based split: oldest 80% of labelled cases = train, newest 20% = test.
CREATE OR REPLACE TABLE case_split AS
SELECT case_id,
       CASE WHEN ROW_NUMBER() OVER (ORDER BY date_received, case_id) <= 0.8 * COUNT(*) OVER ()
            THEN 'train' ELSE 'test' END AS split
FROM cases_clean
WHERE disposition <> 'other';

-- Rates are smoothed toward the overall rate (20 pseudo-cases) so a company with only
-- 2 past cases doesn't get an extreme 0% / 100%.
CREATE OR REPLACE TABLE company_history AS
WITH tr AS (
    SELECT c.* FROM cases_clean c JOIN case_split s USING (case_id) WHERE s.split = 'train'
), g AS (
    SELECT AVG(CASE WHEN disposition = 'monetary_relief'     THEN 1.0 ELSE 0 END) AS m,
           AVG(CASE WHEN disposition = 'non_monetary_relief' THEN 1.0 ELSE 0 END) AS nm
    FROM tr
)
SELECT tr.company,
       COUNT(*)                                                                         AS hist_cases,
       (SUM(CASE WHEN disposition = 'monetary_relief' THEN 1.0 ELSE 0 END) + 20 * ANY_VALUE(g.m))
           / (COUNT(*) + 20)                                                            AS hist_monetary_rate,
       (SUM(CASE WHEN disposition = 'non_monetary_relief' THEN 1.0 ELSE 0 END) + 20 * ANY_VALUE(g.nm))
           / (COUNT(*) + 20)                                                            AS hist_nonmonetary_rate,
       AVG(CASE WHEN timely_response THEN 1.0 ELSE 0 END)                               AS hist_timely_rate
FROM tr CROSS JOIN g
GROUP BY tr.company;

-- Model-ready feature table.
CREATE OR REPLACE TABLE case_features AS
SELECT c.case_id, s.split, c.disposition, c.narrative, c.issue, c.sub_issue, c.sub_product,
       c.company, c.channel, c.tags, c.state, c.narrative_chars,
       COALESCE(h.hist_cases, 0)             AS company_hist_cases,
       COALESCE(h.hist_monetary_rate, 0)     AS company_hist_monetary_rate,
       COALESCE(h.hist_nonmonetary_rate, 0)  AS company_hist_nonmonetary_rate
FROM cases_clean c
JOIN case_split s USING (case_id)
LEFT JOIN company_history h USING (company)
WHERE c.disposition <> 'other';
