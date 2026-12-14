"""Step 2: load the raw subset into a local DuckDB database and run the SQL cleaning +
feature scripts in sql/duckdb/ (in file-name order).

This is the local fallback. The same logic for Snowflake lives in sql/snowflake/.
"""
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DUCKDB_PATH, RAW_COLUMNS, RAW_PARQUET, SQL_DUCKDB  # noqa: E402


def main() -> None:
    if not RAW_PARQUET.exists():
        sys.exit(f"missing {RAW_PARQUET}; run scripts/01_download_data.py first")
    con = duckdb.connect(str(DUCKDB_PATH))
    cols = ", ".join(f'"{src}" AS {dst}' for src, dst in RAW_COLUMNS.items())
    con.execute(f"CREATE OR REPLACE TABLE raw_cases AS SELECT {cols} FROM read_parquet('{RAW_PARQUET.as_posix()}')")
    for sql_file in sorted(SQL_DUCKDB.glob("*.sql")):
        print(f"running {sql_file.name}")
        con.execute(sql_file.read_text(encoding="utf-8"))
    print("\nData quality:")
    print(con.sql("SELECT * FROM data_quality").df().to_string(index=False))
    print("\nDisposition mix (train / test):")
    print(con.sql("""SELECT split, disposition, COUNT(*) n FROM case_features
                     GROUP BY 1,2 ORDER BY 1,3 DESC""").df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
