# Snowflake run (14 Dec 2026)

`scripts/09_snowflake_load.py`, key-pair sign-in as a SERVICE user (role SYSADMIN), X-Small warehouse with a 60 s auto-suspend.

- Uploaded RAW_CASES: 9,924 rows
- Ran sql/snowflake/01_clean_cases.sql and 02_features.sql
- data_quality table: **MATCH** with DuckDB (raw 9,924 · clean 9,918 · other 77 · missing sub-issue 8 · negative days 0 · exact duplicate narratives 47)
- train/test split by disposition: **MATCH** with DuckDB (train 7,219 / 473 / 180 · test 1,790 / 130 / 49)
