"""Run the whole project end to end:  python run_pipeline.py

Steps already done are skipped (e.g. the download). Duplicate evaluation and the Tableau export need
the hand labels in data/labels/pair_labels.csv (committed to the repo); if they are missing, the
runner stops after drawing the pairs and tells you to run the labelling tool.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
S = ROOT / "scripts"


def run(script: str) -> None:
    print(f"\n========== {script} ==========", flush=True)
    subprocess.run([sys.executable, str(S / script)], check=True, cwd=ROOT)


def main() -> None:
    if not (ROOT / "data" / "raw" / "cases_raw.parquet").exists():
        run("01_download_data.py")
    run("02_build_database.py")
    run("03_embed_cases.py")
    run("04_train_disposition.py")
    run("05_find_duplicate_candidates.py")
    if not (ROOT / "data" / "labels" / "pair_labels.csv").exists():
        print("\nNo labels yet. Run:  python scripts/06_label_pairs.py   then re-run this script.")
        return
    run("07_evaluate_duplicates.py")
    run("08_export_tableau.py")
    print("\nDone. Results in results/, Tableau CSVs in exports/tableau/.  "
          "Start the API with:  uvicorn app.main:app")


if __name__ == "__main__":
    main()
