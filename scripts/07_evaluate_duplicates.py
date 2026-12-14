"""Step 7: measure duplicate detection against the labels, choose a rule + threshold,
then flag repeat cases across all cases and estimate the agent hours saved.

Two rules are compared:
  A. embedding only        : cosine similarity >= t
  B. embedding + same state: cosine similarity >= t AND both cases from the same US state
Rule B exists because labelling showed many near-identical texts are template letters sent by
different people (different states).

The labelled sample is stratified by similarity band, so each labelled pair is weighted by
(pairs in its band) / (labelled pairs in its band) to estimate precision/recall for the full
candidate set. 95% intervals: bootstrap resampling within each band.

Recall caveat: recall is measured over candidate pairs (same company, <=180 days, top-3
neighbours, similarity >= 0.50). Duplicates scored below 0.50 are not covered.
"""
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, DUCKDB_PATH, LABELS_DIR, MINUTES_PER_DUPLICATE_CASE, RESULTS  # noqa: E402

THRESHOLDS = np.round(np.arange(0.70, 0.991, 0.01), 2)
MIN_PRECISION = 0.90   # a flag should be right at least 9 times in 10 before agents trust it
N_BOOT = 1000
RULES = {"embedding_only": False, "embedding_plus_same_state": True}


def add_same_state(pairs: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    st = con.sql("SELECT case_id, state FROM cases_clean").df().set_index("case_id")["state"]
    con.close()
    pairs = pairs.copy()
    pairs["same_state"] = (pairs.case_a.map(st) == pairs.case_b.map(st)) & pairs.case_a.map(st).ne("Unknown")
    return pairs


def flags(df: pd.DataFrame, t: float, need_state: bool) -> pd.Series:
    f = df.similarity >= t
    return f & df.same_state if need_state else f


def metrics(df: pd.DataFrame, t: float, need_state: bool) -> tuple[float, float]:
    f = flags(df, t, need_state)
    tp = (df.w * (f & df.y)).sum()
    fp = (df.w * (f & ~df.y)).sum()
    fn = (df.w * (~f & df.y)).sum()
    return (tp / (tp + fp) if tp + fp else np.nan), (tp / (tp + fn) if tp + fn else np.nan)


def main() -> None:
    pairs = pd.read_csv(LABELS_DIR / "pairs_to_label.csv")
    labels = pd.read_csv(LABELS_DIR / "pair_labels.csv")
    pop = pd.read_csv(LABELS_DIR / "band_population.csv", index_col=0)["population"]
    df = add_same_state(pairs.merge(labels[["pair_id", "label"]], on="pair_id"))
    n_unsure = int((df.label == "unsure").sum())
    df = df[df.label != "unsure"].copy()
    df["y"] = df.label == "duplicate"
    df["w"] = df.band.map(pop) / df.band.map(df.band.value_counts())
    labeller = labels["labeller"].iloc[0] if "labeller" in labels else "unknown"
    print(f"{len(df)} labelled pairs used ({n_unsure} 'unsure' excluded); "
          f"{int(df.y.sum())} duplicates, {int((~df.y).sum())} not  [labeller: {labeller}]")

    rng = np.random.default_rng(0)
    boots = [pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                        for _, g in df.groupby("band")]) for _ in range(N_BOOT)]
    curves, chosen = [], {}
    for rule, need_state in RULES.items():
        rows = []
        for t in THRESHOLDS:
            p, r = metrics(df, t, need_state)
            bp, br = zip(*(metrics(b, t, need_state) for b in boots))
            rows.append({"rule": rule, "threshold": t, "precision": p, "recall": r,
                         "f1": 2 * p * r / (p + r) if (p + r) else np.nan,
                         "precision_lo": np.nanpercentile(bp, 2.5), "precision_hi": np.nanpercentile(bp, 97.5),
                         "recall_lo": np.nanpercentile(br, 2.5), "recall_hi": np.nanpercentile(br, 97.5)})
        c = pd.DataFrame(rows)
        ok = c[c.precision >= MIN_PRECISION]
        chosen[rule] = (ok.sort_values(["recall", "threshold"], ascending=[False, True]).iloc[0] if len(ok)
                        else c.sort_values("f1", ascending=False).iloc[0])
        curves.append(c)
        best = chosen[rule]
        print(f"[{rule}] best threshold {best.threshold:.2f}: precision {best.precision:.3f} "
              f"[{best.precision_lo:.2f}-{best.precision_hi:.2f}]  recall {best.recall:.3f} "
              f"[{best.recall_lo:.2f}-{best.recall_hi:.2f}]  F1 {best.f1:.3f}")
    pd.concat(curves).round(4).to_csv(RESULTS / "duplicate_threshold_curve.csv", index=False)

    # Final rule: highest F1 among the two rules' chosen operating points.
    rule = max(chosen, key=lambda k: chosen[k].f1)
    best = chosen[rule]
    t, need_state = float(best.threshold), RULES[rule]

    cand = add_same_state(pd.read_parquet(DATA / "candidate_pairs.parquet"))
    flagged = cand[flags(cand, t, need_state)]
    repeat_cases = set(flagged.case_b)          # later-filed complaint of each flagged pair
    n_cases = len(np.load(DATA / "embedding_ids.npy"))
    est_true = len(repeat_cases) * float(best.precision)
    summary = {
        "labeller": labeller,
        "labelled_pairs_used": int(len(df)), "unsure_excluded": n_unsure,
        "duplicates_in_labels": int(df.y.sum()),
        "rule": rule, "threshold": t, "require_same_state": need_state,
        "precision": round(float(best.precision), 4), "recall": round(float(best.recall), 4),
        "f1": round(float(best.f1), 4),
        "precision_95ci": [round(float(best.precision_lo), 3), round(float(best.precision_hi), 3)],
        "recall_95ci": [round(float(best.recall_lo), 3), round(float(best.recall_hi), 3)],
        "other_rule": {k: {"threshold": float(v.threshold), "precision": round(float(v.precision), 4),
                           "recall": round(float(v.recall), 4), "f1": round(float(v.f1), 4)}
                       for k, v in chosen.items() if k != rule},
        "total_cases": int(n_cases), "flagged_pairs": int(len(flagged)),
        "cases_flagged_as_repeat": int(len(repeat_cases)),
        "estimated_true_repeats": round(est_true),
        "minutes_per_duplicate_assumption": MINUTES_PER_DUPLICATE_CASE,
        "estimated_hours_saved": round(est_true * MINUTES_PER_DUPLICATE_CASE / 60, 1),
    }
    (RESULTS / "duplicate_metrics.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame({"case_id": sorted(repeat_cases)}).to_parquet(DATA / "repeat_cases.parquet", index=False)
    flagged.to_parquet(DATA / "flagged_pairs.parquet", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
