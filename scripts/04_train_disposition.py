"""Step 4: Case Disposition model.

Predicts how a case will be closed (explanation / non-monetary relief / monetary relief)
from its text and fields. Compares:
  0. majority-class floor
  1. baseline  : TF-IDF(narrative) + structured fields -> logistic regression
  2. embedding : MiniLM sentence embedding(narrative) + same structured fields -> logistic regression

Held-out split is by time: the newest 20% of cases are the test set (see sql/duckdb/02_features.sql),
which is how the model would actually be used — trained on the past, scored on new cases.
"""
import json
import sys
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, DUCKDB_PATH, LABELS, MODELS, RESULTS  # noqa: E402
from src.features import (add_derived, embedding_transformer, structured_only_transformer,  # noqa: E402
                          text_only_transformer, tfidf_transformer)


def load() -> pd.DataFrame:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    df = con.sql("SELECT * FROM case_features ORDER BY case_id").df()
    con.close()
    return add_derived(df)


def attach_embeddings(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    vecs = np.load(DATA / "embeddings.npy")
    ids = np.load(DATA / "embedding_ids.npy")
    pos = pd.Series(np.arange(len(ids)), index=ids)
    sub = vecs[pos.loc[df["case_id"]].to_numpy()]
    cols = [f"e{i}" for i in range(sub.shape[1])]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(sub, columns=cols)], axis=1), cols


def evaluate(name, y_true, y_pred) -> dict:
    rep = classification_report(y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    out = {
        "model": name,
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0), 4),
        "per_class_f1": {k: round(rep[k]["f1-score"], 4) for k in LABELS},
        "per_class_support": {k: int(rep[k]["support"]) for k in LABELS},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }
    print(f"\n== {name}: accuracy {out['accuracy']:.3f}  macro-F1 {out['macro_f1']:.3f}")
    print(classification_report(y_true, y_pred, labels=LABELS, digits=3, zero_division=0))
    return out


C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]


def make_pipe(transformer, C: float) -> Pipeline:
    # class_weight="balanced": relief outcomes are the minority but the ones worth catching.
    return Pipeline([("features", transformer),
                     ("clf", LogisticRegression(max_iter=3000, C=C, class_weight="balanced"))])


def tune_and_fit(name, transformer_fn, train: pd.DataFrame):
    """Pick C on a time-based validation slice (newest 20% of TRAIN), then refit on all of train.
    The test set is never used for any choice."""
    order = train.sort_values("case_id")          # complaint ids increase with time
    cut = int(len(order) * 0.8)
    fit, val = order.iloc[:cut], order.iloc[cut:]
    scores = {}
    for C in C_GRID:
        p = make_pipe(transformer_fn(), C).fit(fit, fit["disposition"])
        scores[C] = f1_score(val["disposition"], p.predict(val), labels=LABELS, average="macro", zero_division=0)
    best_C = max(scores, key=scores.get)
    print(f"[{name}] validation macro-F1 by C: " + ", ".join(f"{c}: {s:.3f}" for c, s in scores.items())
          + f"  -> C={best_C}")
    return make_pipe(transformer_fn(), best_C).fit(train, train["disposition"]), best_C, scores[best_C]


def relief_view(y_true, y_pred) -> dict:
    """Business view: 'will this case need relief (any kind)?' — yes/no."""
    t = pd.Series(y_true).ne("explanation").to_numpy()
    p = pd.Series(y_pred).ne("explanation").to_numpy()
    tp, fp, fn = (t & p).sum(), (~t & p).sum(), (t & ~p).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"relief_precision": round(float(prec), 4), "relief_recall": round(float(rec), 4),
            "relief_f1": round(float(2 * prec * rec / max(prec + rec, 1e-9)), 4),
            "relief_cases_in_test": int(t.sum()), "flagged_for_relief": int(p.sum())}


def main() -> None:
    df = load()
    df, emb_cols = attach_embeddings(df)
    train, test = df[df.split == "train"], df[df.split == "test"]
    print(f"train {len(train):,}  test {len(test):,}")
    results = []

    majority = train["disposition"].mode()[0]
    r = evaluate(f"majority class ('{majority}')", test["disposition"], [majority] * len(test))
    results.append({**r, **relief_view(test["disposition"], [majority] * len(test))})

    candidates = {
        "tfidf": ("baseline: TF-IDF + fields -> logistic regression", tfidf_transformer),
        "embedding": ("embedding: MiniLM + fields -> logistic regression", lambda: embedding_transformer(emb_cols)),
        "text_only": ("ablation: TF-IDF text only", text_only_transformer),
        "fields_only": ("ablation: structured fields only", structured_only_transformer),
    }
    fitted = {}
    for kind, (name, fn) in candidates.items():
        pipe, C, val_f1 = tune_and_fit(name, fn, train)
        pred = pipe.predict(test)
        res = evaluate(name, test["disposition"], pred)
        results.append({**res, "kind": kind, "C": C, "validation_macro_f1": round(val_f1, 4),
                        **relief_view(test["disposition"], pred)})
        fitted[kind] = (pipe, val_f1)

    (RESULTS / "disposition_metrics.json").write_text(json.dumps(
        {"n_train": len(train), "n_test": len(test),
         "split": "time-based: oldest 80% train, newest 20% test", "results": results}, indent=2))

    # Model for the API: the better of the two main approaches, chosen on VALIDATION score.
    best_kind = max(["tfidf", "embedding"], key=lambda k: fitted[k][1])
    best_pipe = fitted[best_kind][0]
    joblib.dump({"kind": best_kind, "pipeline": best_pipe, "emb_cols": emb_cols},
                MODELS / "disposition_model.joblib")
    print(f"\nsaved model chosen on validation macro-F1: {best_kind} -> models/disposition_model.joblib")

    # Predictions for every case (used by the Tableau export).
    pred = best_pipe.predict(df)
    proba = best_pipe.predict_proba(df).max(axis=1)
    pd.DataFrame({"case_id": df["case_id"], "predicted_disposition": pred,
                  "prediction_confidence": proba.round(4)}).to_parquet(DATA / "disposition_predictions.parquet")


if __name__ == "__main__":
    main()
