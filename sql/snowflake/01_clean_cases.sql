-- Snowflake version of sql/duckdb/01_clean_cases.sql (same logic).
CREATE OR REPLACE TABLE cases_clean AS
WITH base AS (
    SELECT
        CAST(complaint_id AS NUMBER)                            AS case_id,
        TO_DATE(date_received)                                  AS date_received,
        TO_DATE(date_sent_to_company)                           AS date_sent_to_company,
        COALESCE(NULLIF(TRIM(sub_product), ''), 'Unknown')     AS sub_product,
        TRIM(issue)                                             AS issue,
        COALESCE(NULLIF(TRIM(sub_issue), ''), 'Not given')     AS sub_issue,
        TRIM(company)                                           AS company,
        COALESCE(NULLIF(TRIM(state), ''), 'Unknown')           AS state,
        COALESCE(NULLIF(TRIM(tags), ''), 'None')               AS tags,
        TRIM(submitted_via)                                     AS channel,
        TRIM(company_response)                                  AS company_response,
        LOWER(TRIM(timely_response)) = 'yes'                    AS timely_response,
        TRIM(REGEXP_REPLACE(
                 REGEXP_REPLACE(narrative, 'X{2,}([/-]X{2,})*', ' '),
                 '[[:space:]]+', ' '))                          AS narrative
    FROM raw_cases
)
SELECT
    *,
    CASE
        WHEN company_response = 'Closed with explanation'          THEN 'explanation'
        WHEN company_response = 'Closed with non-monetary relief'  THEN 'non_monetary_relief'
        WHEN company_response = 'Closed with monetary relief'      THEN 'monetary_relief'
        ELSE 'other'
    END                                                    AS disposition,
    DATEDIFF('day', date_received, date_sent_to_company)   AS days_to_route,
    DATE_TRUNC('month', date_received)                     AS month_received,
    LENGTH(narrative)                                      AS narrative_chars
FROM base
WHERE narrative IS NOT NULL
  AND LENGTH(narrative) >= 30;
