"""Step 6: hand-label candidate pairs in the browser (http://127.0.0.1:8001).

Keys:  D = duplicate   N = not duplicate   U = unsure (excluded from metrics)   B = back
Every answer is written immediately to data/labels/pair_labels.csv, so you can stop and
resume any time. The similarity score is hidden on purpose (blind labelling).

Rule of thumb for "duplicate": would a support agent merge these into ONE case?
Same customer situation + same ask, even if worded differently -> D.
Same topic but clearly different customers / events / asks -> N.
"""
import csv
import html
import sys
import webbrowser
from pathlib import Path

import duckdb
import pandas as pd
import uvicorn
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, RedirectResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DUCKDB_PATH, LABELS_DIR  # noqa: E402

PAIRS = pd.read_csv(LABELS_DIR / "pairs_to_label.csv")
OUT = LABELS_DIR / "pair_labels.csv"
con = duckdb.connect(str(DUCKDB_PATH), read_only=True)
ids = sorted(set(PAIRS.case_a) | set(PAIRS.case_b))
CASES = con.sql(f"""SELECT case_id, date_received, company, issue, sub_issue, state, narrative
                    FROM cases_clean WHERE case_id IN ({','.join(map(str, ids))})""").df().set_index("case_id")
con.close()

app = FastAPI()


def _rows() -> dict[int, dict]:
    if not OUT.exists():
        return {}
    with OUT.open(newline="", encoding="utf-8") as fh:
        return {int(r["pair_id"]): r for r in csv.DictReader(fh)}


def load_labels() -> dict[int, str]:
    return {k: r["label"] for k, r in _rows().items()}


def save_labels(labels: dict[int, str]) -> None:
    """Keeps existing labeller/reason columns; a label changed here is marked labeller=human."""
    rows = _rows()
    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "label", "labeller", "reason"])
        for k in sorted(labels):
            old = rows.get(k, {})
            changed = old.get("label") != labels[k]
            w.writerow([k, labels[k], "human" if changed else old.get("labeller", "human"),
                        "" if changed else old.get("reason", "")])


def card(cid: int) -> str:
    c = CASES.loc[cid]
    return f"""<div class=card><div class=meta><b>#{cid}</b> · {c.date_received:%Y-%m-%d} · {html.escape(c.state)}<br>
      {html.escape(c.issue)} → {html.escape(c.sub_issue)}</div>
      <div class=txt>{html.escape(c.narrative)}</div></div>"""


PAGE = """<!doctype html><meta charset=utf-8><title>Label pairs</title><style>
body{{font:15px/1.5 system-ui,sans-serif;margin:0;background:#f6f6f4;color:#222}}
header{{padding:12px 20px;background:#1f2a37;color:#fff;display:flex;gap:24px;align-items:center}}
.bar{{flex:1;height:8px;background:#455;border-radius:4px}}.bar i{{display:block;height:100%;background:#7bd389;border-radius:4px;width:{pct}%}}
main{{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:16px 20px}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px;max-height:68vh;overflow:auto}}
.meta{{color:#555;font-size:13px;margin-bottom:8px;border-bottom:1px solid #eee;padding-bottom:6px}}
.txt{{white-space:pre-wrap}} footer{{padding:0 20px 20px;display:flex;gap:10px}}
button{{font:inherit;padding:10px 18px;border-radius:6px;border:1px solid #999;cursor:pointer;background:#fff}}
.d{{background:#d9534f;color:#fff;border:0}}.n{{background:#2e7d32;color:#fff;border:0}}
.prev{{color:#777;align-self:center}}
.guide{{margin:12px 20px 0;padding:10px 14px;background:#fff8e1;border:1px solid #f0d98c;border-radius:6px;font-size:14px}}</style>
<header><b>Pair {pos} / {total}</b> · company: {company}<div class=bar><i></i></div>{done} labelled</header>
<div class=guide><b>Would an agent merge these into ONE case?</b>
 <b>D</b> = same person, same problem: matching specifics (state, amounts, dates, vehicle, story) or an explicit follow-up.
 <b>N</b> = different situations, or a generic template letter with no shared specifics (many people send the same template).
 <b>U</b> = can't tell (excluded from the metrics). Don't overthink: ~10 s per pair.</div>
<main>{a}{b}</main>
<form method=post action="/label/{pair_id}"><footer>
<button class=d name=label value=duplicate>D · Duplicate</button>
<button class=n name=label value=not_duplicate>N · Not duplicate</button>
<button name=label value=unsure>U · Unsure</button>
<a href="/?pos={back}"><button type=button>B · Back</button></a>
<span class=prev>{current}</span></footer></form>
<script>document.onkeydown=e=>{{const k=e.key.toLowerCase();
 const m={{d:'duplicate',n:'not_duplicate',u:'unsure'}};
 if(m[k]){{document.querySelector(`button[value=${{m[k]}}]`).click()}}
 if(k==='b'){{location='/?pos={back}'}}}}</script>"""


@app.get("/", response_class=HTMLResponse)
def show(pos: int | None = None):
    labels = load_labels()
    total = len(PAIRS)
    if pos is None:
        pos = next((i for i, p in enumerate(PAIRS.pair_id) if p not in labels), total)
    if pos >= total:
        counts = pd.Series(labels).value_counts().to_dict()
        return f"<h2 style='font-family:sans-serif;padding:20px'>All {total} pairs labelled 🎉 {counts}<br>" \
               f"Close this tab and stop the server (Ctrl+C), then run scripts/07_evaluate_duplicates.py</h2>"
    row = PAIRS.iloc[pos]
    cur = labels.get(int(row.pair_id))
    return PAGE.format(pos=pos + 1, total=total, done=len(labels), pct=100 * len(labels) / total,
                       company=html.escape(CASES.loc[row.case_a].company), a=card(row.case_a), b=card(row.case_b),
                       pair_id=int(row.pair_id), back=max(pos - 1, 0),
                       current=f"current label: <b>{cur}</b>" if cur else "")


@app.post("/label/{pair_id}")
def label(pair_id: int, label: str = Form(...)):
    labels = load_labels()
    labels[pair_id] = label
    save_labels(labels)
    pos = int(PAIRS.index[PAIRS.pair_id == pair_id][0]) + 1
    return RedirectResponse(f"/?pos={pos}", status_code=303)


if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:8001")
    uvicorn.run(app, host="127.0.0.1", port=8001, log_level="warning")
