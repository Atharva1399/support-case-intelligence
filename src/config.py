from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_PARQUET = DATA / "raw" / "cases_raw.parquet"
DUCKDB_PATH = DATA / "cases.duckdb"
LABELS_DIR = DATA / "labels"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
TABLEAU = ROOT / "exports" / "tableau"
SQL_DUCKDB = ROOT / "sql" / "duckdb"

# Raw CFPB column -> snake_case name used by both DuckDB and Snowflake SQL.
RAW_COLUMNS = {
    "Complaint ID": "complaint_id", "Date received": "date_received", "Product": "product",
    "Sub-product": "sub_product", "Issue": "issue", "Sub-issue": "sub_issue",
    "Consumer complaint narrative": "narrative", "Company public response": "company_public_response",
    "Company": "company", "State": "state", "Tags": "tags", "Submitted via": "submitted_via",
    "Date sent to company": "date_sent_to_company",
    "Company response to consumer": "company_response", "Timely response?": "timely_response",
}

EMBED_MODEL ="sentence-transformers/all-MiniLM-L6-v2"
LABELS = ["explanation", "non_monetary_relief", "monetary_relief"]

# Assumption used for the "hours saved" estimate. Change it here and re-run; the README
# states it explicitly. 20 minutes is a typical figure for triaging + closing a repeat ticket.
MINUTES_PER_DUPLICATE_CASE = 20

for p in (DATA, LABELS_DIR, MODELS, RESULTS, TABLEAU):
    p.mkdir(parents=True, exist_ok=True)
