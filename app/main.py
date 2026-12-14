"""Support Case Intelligence API.

Run:   uvicorn app.main:app --reload
Docs:  http://127.0.0.1:8000/docs

POST /cases  -> predicted disposition (+ confidence) and likely duplicate cases.
"""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import duckdb
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA, DUCKDB_PATH, MODELS, RESULTS  # noqa: E402
from src.embeddings import embed  # noqa: E402
from src.features import add_derived  # noqa: E402

WINDOW_DAYS = 180
DEFAULT_THRESHOLD = 0.90

_model = joblib.load(MODELS / "disposition_model.joblib")
_dup_file = RESULTS / "duplicate_metrics.json"
_dup = json.loads(_dup_file.read_text()) if _dup_file.exists() else {}
THRESHOLD = _dup.get("threshold", DEFAULT_THRESHOLD)
REQUIRE_SAME_STATE = _dup.get("require_same_state", False)

_con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
_history = _con.sql("SELECT * FROM company_history").df().set_index("company")
_cases = _con.sql("""SELECT case_id, company, state, date_received, issue, disposition,
                            LEFT(narrative, 300) AS snippet FROM cases_clean ORDER BY case_id""").df()
_con.close()
_vecs = np.load(DATA / "embeddings.npy")
assert (np.load(DATA / "embedding_ids.npy") == _cases.case_id.to_numpy()).all()
_case_days = _cases.date_received.values.astype("datetime64[D]").astype(np.int64)

app = FastAPI(title="Support Case Intelligence",
              description="Case Disposition prediction + duplicate request detection")


class NewCase(BaseModel):
    narrative: str = Field(..., min_length=30, description="Customer's free-text description")
    company: str = Field(..., examples=["Ally Financial Inc."])
    issue: str = Field("Unknown", examples=["Managing the loan or lease"])
    sub_issue: str = "Not given"
    sub_product: str = "Unknown"
    channel: str = "Web"
    tags: str = "None"
    state: str | None = Field(None, examples=["TX"], description="2-letter US state; used by the duplicate rule")
    date_received: date | None = None


class Duplicate(BaseModel):
    case_id: int
    similarity: float
    date_received: date
    issue: str
    disposition: str
    snippet: str


class Prediction(BaseModel):
    predicted_disposition: str
    confidence: float
    probabilities: dict[str, float]
    duplicate_threshold: float
    duplicate_rule: str
    likely_duplicates: list[Duplicate]


@app.get("/health")
def health():
    return {"status": "ok", "model": _model["kind"], "cases_indexed": len(_cases), "threshold": THRESHOLD,
            "require_same_state": REQUIRE_SAME_STATE}


@app.post("/cases", response_model=Prediction)
def score_case(case: NewCase) -> Prediction:
    vec = embed([case.narrative])[0]
    h = _history.loc[case.company] if case.company in _history.index else None
    row = pd.DataFrame([{
        "narrative": case.narrative, "issue": case.issue, "sub_issue": case.sub_issue,
        "sub_product": case.sub_product, "company": case.company, "channel": case.channel, "tags": case.tags,
        "narrative_chars": len(case.narrative),
        "company_hist_cases": 0 if h is None else h.hist_cases,
        "company_hist_monetary_rate": 0 if h is None else h.hist_monetary_rate,
        "company_hist_nonmonetary_rate": 0 if h is None else h.hist_nonmonetary_rate,
    }])
    row = add_derived(row)
    if _model["kind"] == "embedding":
        row = pd.concat([row, pd.DataFrame([vec], columns=_model["emb_cols"])], axis=1)
    pipe = _model["pipeline"]
    proba = pipe.predict_proba(row)[0]
    classes = list(pipe.classes_)
    best = int(np.argmax(proba))

    # Duplicates: same company, within the time window, similarity >= threshold.
    today = np.datetime64(case.date_received or date.today(), "D").astype(np.int64)
    mask = (_cases.company.to_numpy() == case.company) & (np.abs(_case_days - today) <= WINDOW_DAYS)
    if REQUIRE_SAME_STATE and case.state:
        mask &= _cases.state.to_numpy() == case.state
    dups: list[Duplicate] = []
    if mask.any():
        idx = np.flatnonzero(mask)
        sims = _vecs[idx] @ vec
        for j in np.argsort(-sims)[:5]:
            if sims[j] < THRESHOLD:
                break
            c = _cases.iloc[idx[j]]
            dups.append(Duplicate(case_id=int(c.case_id), similarity=round(float(sims[j]), 4),
                                  date_received=c.date_received, issue=c.issue,
                                  disposition=c.disposition, snippet=c.snippet))

    return Prediction(predicted_disposition=classes[best], confidence=round(float(proba[best]), 4),
                      probabilities={c: round(float(p), 4) for c, p in zip(classes, proba)},
                      duplicate_threshold=THRESHOLD,
                      duplicate_rule="similarity + same state" if REQUIRE_SAME_STATE and case.state else "similarity",
                      likely_duplicates=dups)
