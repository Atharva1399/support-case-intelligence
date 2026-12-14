"""Step 5: find near-duplicate case pairs with embeddings, then draw ~200 pairs to hand-label.

A "duplicate request" = the same underlying problem raised again to the SAME company within
180 days (what a support desk would merge into one case).

For each case we compare it with every other case of the same company in that window
(cosine similarity of MiniLM embeddings) and keep its top-3 neighbours with similarity >= 0.50.

Labelling sample: stratified by similarity band, so we can estimate precision AND recall
across the whole range, not only for the obvious near-identical pairs.
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, DUCKDB_PATH, LABELS_DIR  # noqa: E402

TOP_K, MIN_SIM, WINDOW_DAYS = 3, 0.50, 180
BANDS = [0.50, 0.70, 0.80, 0.85, 0.90, 0.95, 1.0001]
PER_BAND = [34, 34, 33, 33, 33, 33]          # 200 pairs in total
SEED = 42


def main() -> None:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    cases = con.sql("SELECT case_id, company, date_received, narrative FROM cases_clean ORDER BY case_id").df()
    con.close()
    vecs = np.load(DATA / "embeddings.npy")
    ids = np.load(DATA / "embedding_ids.npy")
    assert (ids == cases["case_id"].to_numpy()).all(), "embeddings out of date; re-run step 3"
    days = cases["date_received"].values.astype("datetime64[D]").astype(np.int64)

    rows = []
    for _, idx in cases.groupby("company").indices.items():
        if len(idx) < 2:
            continue
        v = vecs[idx]
        sim = v @ v.T
        np.fill_diagonal(sim, -1)
        gap = np.abs(days[idx][:, None] - days[idx][None, :])
        sim[gap > WINDOW_DAYS] = -1
        k = min(TOP_K, len(idx) - 1)
        top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
        for i_local, nbrs in enumerate(top):
            for j_local in nbrs:
                s = sim[i_local, j_local]
                if s >= MIN_SIM:
                    a, b = idx[i_local], idx[j_local]
                    rows.append((min(a, b), max(a, b), float(s)))

    pairs = pd.DataFrame(rows, columns=["ia", "ib", "similarity"]).drop_duplicates(["ia", "ib"])
    pairs["case_a"] = cases["case_id"].to_numpy()[pairs.ia]
    pairs["case_b"] = cases["case_id"].to_numpy()[pairs.ib]
    pairs["band"] = pd.cut(pairs["similarity"], BANDS, right=False, labels=False)
    pairs["days_apart"] = np.abs(days[pairs.ia] - days[pairs.ib])
    pairs = pairs.drop(columns=["ia", "ib"])
    pairs.to_parquet(DATA / "candidate_pairs.parquet", index=False)

    band_counts = pairs.groupby("band").size().reindex(range(len(PER_BAND)), fill_value=0)
    print(f"{len(pairs):,} candidate pairs (sim >= {MIN_SIM}); per band:")
    for b, n in band_counts.items():
        print(f"  [{BANDS[b]:.2f}, {min(BANDS[b + 1], 1):.2f}): {n:,}")

    out = LABELS_DIR / "pairs_to_label.csv"
    if out.exists():
        print(f"\n{out.name} already exists - not resampling (delete it to draw a new sample).")
        return
    sample = pd.concat([
        pairs[pairs.band == b].sample(min(n, band_counts[b]), random_state=SEED)
        for b, n in enumerate(PER_BAND)
    ])
    # Shuffle so the labeller can't infer similarity from order (blind labelling).
    sample = sample.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sample.insert(0, "pair_id", range(1, len(sample) + 1))
    sample.to_csv(out, index=False)
    band_counts.rename("population").to_csv(LABELS_DIR / "band_population.csv")
    print(f"\nwrote {len(sample)} pairs to label -> {out}")


if __name__ == "__main__":
    main()
