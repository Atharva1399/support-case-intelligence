"""Optional: run the same SQL pipeline in Snowflake and check it matches DuckDB.

Needs a .env file in the project root (copy .env.example, fill it in yourself):
    SNOWFLAKE_ACCOUNT=xy12345.ap-south-1.aws   (Snowsight -> your name -> Account -> copy account identifier)
    SNOWFLAKE_USER=...
    SNOWFLAKE_PASSWORD=...
    SNOWFLAKE_ROLE=ACCOUNTADMIN
    SNOWFLAKE_AUTHENTICATOR=snowflake          (or username_password_mfa if your user has MFA)

Steps: create warehouse/db/schema -> upload raw_cases with write_pandas -> run sql/snowflake/01,02
-> compare row counts and the train/test split with the local DuckDB build.
"""
import os
import sys
from pathlib import Path

import duckdb
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DUCKDB_PATH, RAW_COLUMNS, RAW_PARQUET, ROOT  # noqa: E402

SQL_DIR = ROOT / "sql" / "snowflake"


def connect():
    """Key-pair sign-in when SNOWFLAKE_PRIVATE_KEY_PATH is set (recommended: a SERVICE user, no password),
    otherwise username + password."""
    import snowflake.connector
    load_dotenv(ROOT / ".env")
    key_path = os.getenv("SNOWFLAKE_PRIVATE_KEY_PATH")
    needed = ["SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER"] + ([] if key_path else ["SNOWFLAKE_PASSWORD"])
    missing = [k for k in needed if not os.getenv(k)]
    if missing:
        sys.exit(f"missing in .env: {', '.join(missing)}")
    common = dict(account=os.environ["SNOWFLAKE_ACCOUNT"], user=os.environ["SNOWFLAKE_USER"],
                  role=os.getenv("SNOWFLAKE_ROLE", "SYSADMIN"))
    if key_path:
        return snowflake.connector.connect(**common, authenticator="SNOWFLAKE_JWT",
                                           private_key_file=str(ROOT / key_path))
    return snowflake.connector.connect(
        **common, password=os.environ["SNOWFLAKE_PASSWORD"],
        authenticator=os.getenv("SNOWFLAKE_AUTHENTICATOR", "snowflake"), client_request_mfa_token=True,
    )


def run_file(con, path: Path) -> None:
    print(f"running {path.relative_to(ROOT)}")
    for cur in con.execute_string(path.read_text(encoding="utf-8")):
        cur.close()


def main() -> None:
    from snowflake.connector.pandas_tools import write_pandas

    con = connect()
    run_file(con, SQL_DIR / "00_setup.sql")

    raw = pd.read_parquet(RAW_PARQUET).rename(columns=RAW_COLUMNS)[list(RAW_COLUMNS.values())]
    raw.columns = [c.upper() for c in raw.columns]
    ok, _, nrows, _ = write_pandas(con, raw, "RAW_CASES", auto_create_table=True, overwrite=True,
                                   quote_identifiers=False)
    print(f"uploaded RAW_CASES: {nrows:,} rows (success={ok})")

    run_file(con, SQL_DIR / "01_clean_cases.sql")
    run_file(con, SQL_DIR / "02_features.sql")

    # Parity check against the local DuckDB build.
    checks = {
        "data_quality": "SELECT check_name, n FROM data_quality ORDER BY check_name",
        "split": "SELECT split, disposition, COUNT(*) AS n FROM case_features GROUP BY 1,2 ORDER BY 1,2",
    }
    local = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    all_match = True
    for name, q in checks.items():
        sf = pd.read_sql(q, con)
        sf.columns = [c.lower() for c in sf.columns]
        dd = local.sql(q).df()
        same = sf.astype(str).reset_index(drop=True).equals(dd.astype(str).reset_index(drop=True))
        all_match &= same
        print(f"\n{name}: {'MATCH' if same else 'DIFFERENT'}\n{sf.to_string(index=False)}")
    local.close()
    con.close()
    print("\nSnowflake and DuckDB agree." if all_match else "\nCheck differences above.")


if __name__ == "__main__":
    main()
