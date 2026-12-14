-- Tableau extracts. Views `predictions`, `repeat_cases` are registered by scripts/08_export_tableau.py.

-- 1) One row per case: the main fact table for every chart.
CREATE OR REPLACE TEMP TABLE t_cases_fact AS
SELECT c.case_id, c.date_received, c.month_received, c.company, c.issue, c.sub_issue,
       c.state, c.channel, c.disposition, c.company_response,
       p.predicted_disposition, p.prediction_confidence,
       c.days_to_route, c.timely_response,
       (r.case_id IS NOT NULL) AS is_repeat,
       CASE WHEN r.case_id IS NOT NULL THEN {minutes} / 60.0 ELSE 0 END * {precision} AS est_hours_saved,
       -- 0/1 number columns so Tableau charts need only SUM / AVG, no calculated fields
       1                                                                   AS case_count,
       CASE WHEN r.case_id IS NOT NULL THEN 1 ELSE 0 END                   AS repeat_flag,
       CASE WHEN c.timely_response THEN 1 ELSE 0 END                       AS timely_flag,
       CASE WHEN c.disposition IN ('monetary_relief', 'non_monetary_relief') THEN 1 ELSE 0 END AS relief_actual,
       CASE WHEN p.predicted_disposition IN ('monetary_relief', 'non_monetary_relief') THEN 1 ELSE 0 END AS relief_predicted
FROM cases_clean c
LEFT JOIN predictions p USING (case_id)
LEFT JOIN repeat_cases r USING (case_id);

-- 2) Top repeat-case drivers (issue / sub-issue).
CREATE OR REPLACE TEMP TABLE t_repeat_drivers AS
SELECT issue, sub_issue,
       COUNT(*)                                        AS cases,
       SUM(CASE WHEN is_repeat THEN 1 ELSE 0 END)      AS repeat_cases,
       ROUND(AVG(CASE WHEN is_repeat THEN 1.0 ELSE 0 END), 4) AS repeat_rate,
       ROUND(SUM(est_hours_saved), 1)                  AS est_hours_saved
FROM t_cases_fact
GROUP BY issue, sub_issue
HAVING COUNT(*) >= 20
ORDER BY repeat_cases DESC;

-- 3) Monthly volume + SLA trend.
CREATE OR REPLACE TEMP TABLE t_monthly AS
SELECT month_received,
       COUNT(*)                                            AS cases,
       SUM(CASE WHEN is_repeat THEN 1 ELSE 0 END)          AS repeat_cases,
       ROUND(AVG(days_to_route), 2)                        AS avg_days_to_route,
       ROUND(AVG(CASE WHEN timely_response THEN 1.0 ELSE 0 END), 4) AS timely_rate,
       ROUND(SUM(est_hours_saved), 1)                      AS est_hours_saved
FROM t_cases_fact
GROUP BY month_received
ORDER BY month_received;
