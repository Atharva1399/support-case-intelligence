"""Step 8: write the CSVs the Tableau Public dashboard reads (exports/tableau/)."""
import json
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, DUCKDB_PATH, MINUTES_PER_DUPLICATE_CASE, RESULTS, ROOT, TABLEAU  # noqa: E402


def main() -> None:
    dup = json.loads((RESULTS / "duplicate_metrics.json").read_text())
    disp = json.loads((RESULTS / "disposition_metrics.json").read_text())
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    con.execute(f"CREATE TEMP VIEW predictions AS SELECT * FROM read_parquet('{(DATA / 'disposition_predictions.parquet').as_posix()}')")
    con.execute(f"CREATE TEMP VIEW repeat_cases AS SELECT * FROM read_parquet('{(DATA / 'repeat_cases.parquet').as_posix()}')")
    sql = (ROOT / "sql" / "exports" / "tableau_exports.sql").read_text(encoding="utf-8")
    con.execute(sql.format(minutes=MINUTES_PER_DUPLICATE_CASE, precision=dup["precision"]))

    for table, name in [("t_cases_fact", "cases_fact"), ("t_repeat_drivers", "repeat_drivers"),
                        ("t_monthly", "monthly_trend")]:
        out = TABLEAU / f"{name}.csv"
        con.execute(f"COPY {table} TO '{out.as_posix()}' (HEADER, DELIMITER ',')")
        print(f"{name}.csv: {con.execute(f'SELECT COUNT(*) FROM {table}').fetchall()[0][0]:,} rows")

    # the deployed model = the main approach with the best VALIDATION score (same rule as step 4)
    best = max((r for r in disp["results"] if r.get("kind") in ("tfidf", "embedding")),
               key=lambda r: r["validation_macro_f1"])
    kpi = con.execute("""SELECT COUNT(*) AS total_cases,
                            ROUND(AVG(CASE WHEN timely_response THEN 1.0 ELSE 0 END), 4) AS timely_rate,
                            ROUND(AVG(days_to_route), 2) AS avg_days_to_route,
                            SUM(CASE WHEN is_repeat THEN 1 ELSE 0 END) AS repeat_cases_flagged,
                            ROUND(SUM(est_hours_saved), 0) AS est_hours_saved
                     FROM t_cases_fact""").df()
    kpi["dup_precision"] = round(dup["precision"], 3)
    kpi["dup_recall"] = round(dup["recall"], 3)
    kpi["disposition_model"] = best["model"]
    kpi["disposition_accuracy"] = best["accuracy"]
    kpi["disposition_macro_f1"] = best["macro_f1"]
    kpi.to_csv(TABLEAU / "kpi_summary.csv", index=False)
    print("kpi_summary.csv:\n" + kpi.T.to_string(header=False))
    con.close()


if __name__ == "__main__":
    main()
