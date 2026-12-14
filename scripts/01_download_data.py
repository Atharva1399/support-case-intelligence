"""Step 1: download public CFPB complaints (with narratives) and keep a small, relevant subset.

Source: CFPB Consumer Complaint Database — narratives archive
https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
CFPB stopped publishing narratives on 14 Aug 2026 and posted this archive of everything published
before then; CFPB states its complaint data "is freely available for anyone to use, analyze, and build on".

We use the last 12 months of the archive (Sep 2025 - Aug 2026) and keep only complaints that
  * are about "Vehicle loan or lease" (closest public analogue to fleet / parts customer support),
  * have a free-text narrative,
  * have a final company response (not "In progress").
Output: data/raw/cases_raw.parquet
"""
from pathlib import Path
import sys
import urllib.request
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ARCHIVE = RAW / "archive"
OUT = RAW / "cases_raw.parquet"
BASE = "https://files.consumerfinance.gov/f/documents/CCDB_Export_{}.zip"
FILES = [
    "13_September_2025_through_October_2025",
    "14_November_2025_through_December_2025",
    "15_January_2026_through_February_2026",
    "16_March_2026", "17_April_2026", "18_May_2026", "19_June_2026", "20_July_2026",
    # 21_August_2026 is skipped: it contains no narratives for this product.
]
PRODUCT = "Vehicle loan or lease"
KEEP_COLS = [
    "Complaint ID", "Date received", "Product", "Sub-product", "Issue", "Sub-issue",
    "Consumer complaint narrative", "Company public response", "Company", "State",
    "Tags", "Submitted via", "Date sent to company", "Company response to consumer",
    "Timely response?",
]


def download(name: str) -> Path:
    path = ARCHIVE / f"CCDB_Export_{name}.zip"
    if path.exists():
        return path
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    print(f"downloading {path.name} ...", flush=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(BASE.format(name), tmp)
    tmp.rename(path)
    return path


def filter_zip(path: Path) -> pd.DataFrame:
    parts = []
    with zipfile.ZipFile(path) as zf:
        csv_name = [n for n in zf.namelist() if n.endswith(".csv")][0]
        with zf.open(csv_name) as fh:
            for chunk in pd.read_csv(fh, chunksize=200_000, dtype=str, usecols=KEEP_COLS):
                parts.append(chunk[(chunk["Product"] == PRODUCT) & chunk["Consumer complaint narrative"].notna()])
    df = pd.concat(parts, ignore_index=True)
    print(f"  {path.name}: kept {len(df):,} vehicle-loan cases with narratives", flush=True)
    return df


def main() -> None:
    frames = [filter_zip(download(name)) for name in FILES]
    df = pd.concat(frames, ignore_index=True).drop_duplicates("Complaint ID")
    df = df[df["Company response to consumer"].fillna("").str.lower() != "in progress"]
    df.to_parquet(OUT, index=False)
    print(f"saved {len(df):,} rows -> {OUT}")
    if "--keep-zips" not in sys.argv:
        for p in ARCHIVE.glob("*.zip"):
            p.unlink()
        print("deleted archive zips (pass --keep-zips to keep them)")


if __name__ == "__main__":
    main()
