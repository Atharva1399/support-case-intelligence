"""Step 3: embed every case narrative once and cache the vectors (data/embeddings.npy).

Model: sentence-transformers/all-MiniLM-L6-v2 (384-dim, runs on a laptop CPU).
Note: the model reads the first ~256 word-pieces (~180 words) of each narrative.
"""
import sys
import time
from pathlib import Path

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, DUCKDB_PATH  # noqa: E402
from src.embeddings import embed  # noqa: E402


def main() -> None:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    df = con.sql("SELECT case_id, narrative FROM cases_clean ORDER BY case_id").df()
    con.close()
    ids_file = DATA / "embedding_ids.npy"
    if ids_file.exists() and np.array_equal(np.load(ids_file), df["case_id"].to_numpy()) \
            and "--force" not in sys.argv:
        print("embeddings already up to date (pass --force to recompute)")
        return
    t0 = time.time()
    vecs = embed(df["narrative"].tolist(), show_progress=True)
    np.save(DATA / "embeddings.npy", vecs)
    np.save(DATA / "embedding_ids.npy", df["case_id"].to_numpy())
    print(f"embedded {len(df):,} cases in {time.time() - t0:,.0f}s -> {vecs.shape}")


if __name__ == "__main__":
    main()
