# Support Case Intelligence

A small, end-to-end version of two support-operations problems: **Case Disposition** (predict how a
new case will be closed) and **duplicate request detection** (flag a case that repeats an earlier one).
Built on real public complaint data, with SQL in Snowflake (DuckDB as the local fallback), a Python ML pipeline, a FastAPI
service and a Tableau Public dashboard.

**Tableau dashboard:** [Support Case Intelligence on Tableau Public](https://public.tableau.com/app/profile/atharva.gaikwad4664/viz/SupportCaseIntelligence/SupportCaseIntelligence) (built in Tableau web authoring from `exports/tableau/cases_fact.csv`)

## Results (measured, held-out data)

### 1. Case Disposition: how will this case be closed?
9,841 cases with a final outcome. **Time-based split:** the model trains on the oldest 80% and is tested on
the newest 20% (1,969 cases), the way it would be used on new cases. Model settings were tuned on a
validation slice of the training data; the test set was used once.

| Model | Accuracy | Macro-F1 | F1: explanation | F1: non-monetary relief | F1: monetary relief |
|---|---|---|---|---|---|
| Always predict "explanation" | 0.909 | 0.318 | 0.952 | 0.000 | 0.000 |
| **TF-IDF + case fields → logistic regression** | **0.877** | **0.508** | 0.934 | **0.414** | **0.177** |
| MiniLM embeddings + case fields → logistic regression | 0.781 | 0.464 | 0.877 | 0.359 | 0.158 |
| Ablation: TF-IDF text only | 0.866 | 0.472 | 0.928 | 0.332 | 0.156 |
| Ablation: case fields only | 0.691 | 0.442 | 0.813 | 0.393 | 0.118 |

What this means:
- **Accuracy is misleading here.** 91% of cases close "with explanation", so guessing that every time
  scores 91% accuracy and never finds a single relief case. Macro-F1 weighs each outcome equally.
- **Text + fields beats either alone**, so the free-text description carries signal the dropdown fields don't.
- **TF-IDF beat the embedding model.** Likely reasons: the MiniLM model reads only the first ~180 words of
  each complaint, and specific words ("repossession", "refund", "GAP", "title") matter more than general meaning.
- **Business view ("does this case need relief?"):** the model flags 219 of 1,969 test cases (11%).
  37% of those really ended in relief, versus a 9% base rate, which is **4.1× better than random**. It catches 46% of all
  relief cases. Use: route flagged cases to a senior agent early.
- Monetary relief is hard to predict (49 test cases, F1 0.18). It's the weakest part.

### 2. Duplicate request detection
A **duplicate request** means the same person raising the same problem again with the same company within 180 days:
something an agent would merge into one case.

- Each complaint is embedded with `all-MiniLM-L6-v2`. Within each company and 180-day window, each case's 3 nearest
  neighbours with cosine similarity ≥ 0.50 become candidate pairs (22,128 pairs).
- **197 pairs were labelled**, sampled across six similarity bands so both precision and recall can be estimated.
  Each band is weighted back to its real size. 22 pairs were "unsure" and excluded, leaving 175 (29 duplicates).

| Rule | Threshold | Precision | Recall | F1 |
|---|---|---|---|---|
| Text similarity only | 0.89 | 0.46 | 0.32 | 0.38 |
| **Text similarity + same state** | **0.83** | **0.94** (95% CI 0.78–1.00) | **0.76** (95% CI 0.40–1.00) | **0.84** |

Key finding: **high text similarity alone is not a duplicate.** Among pairs with ≥ 0.95 similarity, under half are
true duplicates. The rest are identical template / credit-repair letters sent by different people. Adding one cheap
field check (same state) doubles precision.

Applied to all 9,918 cases, the rule flags **134 repeat cases**. Assuming **20 minutes** of agent time per repeat
case (an assumption, set in `src/config.py`) and 94% precision, that is **≈ 42 agent-hours** over 11 months for this one product line.

**Read these numbers with care:**
- **Labels were made by an LLM (Claude), not a human.** Each label has a written reason in
  `data/labels/pair_labels.csv`. They have not been human-verified. Re-label or review with `scripts/06_label_pairs.py`
  (any label changed there is marked `labeller=human`).
- The threshold and the same-state rule were chosen on the same 175 labels they are scored on, so the numbers are
  optimistic. The confidence intervals are wide because there are only 29 duplicates.
- Recall only covers candidate pairs (similarity ≥ 0.50). Duplicates worded completely differently are not counted.

### 3. Operations metrics (for the dashboard)
- 97.9% of cases got a timely company response; on average a case reached the company 2.6 days after it was received.
- The public data has **no case-close date**, so "resolution time" is shown as days-to-route plus the on-time response rate.

## Data
**CFPB Consumer Complaint Database: narratives archive**
([source](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)).
Real US consumer complaints. CFPB states its complaint data "is freely available for anyone to use, analyze, and build on".
CFPB stopped publishing complaint text on 14 Aug 2026 and released this archive of everything published before.

Subset used: product **"Vehicle loan or lease"** (the closest public match to fleet / parts customer support),
received Sep 2025 – Jul 2026, with a narrative: **9,924 complaints → 9,918 after cleaning**.
Target `disposition` = CFPB's "Company response to consumer": *Closed with explanation* / *non-monetary relief* /
*monetary relief* (77 other outcomes excluded from modelling).

## How it works

```
CFPB archive ─► 01 download + filter ─► DuckDB (local) / Snowflake (cloud)
                                          │  sql/*/01_clean_cases.sql   clean, mask removal, label mapping
                                          │  sql/*/02_features.sql      data-quality table, time split,
                                          │                             smoothed company history, feature table
                                          ▼
               03 embed (MiniLM) ─► 04 disposition models ─► models/disposition_model.joblib
                                 └► 05 candidate pairs ─► 06 label ─► 07 evaluate + flag repeats
                                                                      ▼
                                   08 Tableau CSVs (exports/tableau)   app/main.py  FastAPI  POST /cases
```

| Path | What |
|---|---|
| `sql/duckdb/`, `sql/snowflake/` | Same cleaning + feature logic for both engines |
| `scripts/01…09` | Pipeline steps (run in order, or use `run_pipeline.py`) |
| `src/` | Shared config, feature builders, embedding helper |
| `app/main.py` | FastAPI service |
| `data/labels/` | Labelling sample, band sizes, labels with reasons (committed) |
| `results/` | Metrics JSON + threshold curve |
| `exports/tableau/` | CSVs the dashboard reads |
| `docs/tableau_build_steps.md` | How the dashboard was built |
| Business summary | 5-slide deck for a non-technical manager (Claude artifact; download as .pptx or PDF) |

## Run it

Windows / PowerShell, Python 3.12:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_pipeline.py          # ~10 min: download (~250 MB, deleted after), build, train, evaluate, export
.venv\Scripts\uvicorn app.main:app            # API at http://127.0.0.1:8000/docs
```

Example request:

```powershell
curl.exe -X POST http://127.0.0.1:8000/cases -H "Content-Type: application/json" -d '{\"narrative\": \"I paid off my auto loan three months ago and still have not received my title. I have called five times.\", \"company\": \"ALLY FINANCIAL INC.\", \"issue\": \"Problems at the end of the loan or lease\", \"state\": \"TX\"}'
```

The response holds the predicted disposition, the probability of each outcome, and any earlier cases from the same company
(and state) within 180 days that score above the duplicate threshold.

### Snowflake
The same cleaning and feature SQL runs in Snowflake (`sql/snowflake/`). **It has been run on a Snowflake trial account:**
all 9,924 cases were uploaded, and the data-quality counts and train/test split **matched the DuckDB build exactly**
(`results/snowflake_parity.md`). DuckDB is the local fallback, so the project still runs after the trial ends.

To run it yourself:
1. In a Snowsight worksheet (role ACCOUNTADMIN), create a key-only service user. The SQL is generated in
   `.secrets/create_loader_user.sql`, or write your own with your public key.
2. Copy `.env.example` to `.env` and set `SNOWFLAKE_ACCOUNT`, `SNOWFLAKE_USER=CASE_INTEL_LOADER`, `SNOWFLAKE_ROLE=SYSADMIN` and
   `SNOWFLAKE_PRIVATE_KEY_PATH=.secrets/snowflake_rsa_key.p8` (`.env` and `.secrets/` are git-ignored).
3. `.venv\Scripts\python scripts\09_snowflake_load.py` creates an X-Small warehouse that suspends after 60 s, uploads the cases,
   runs the SQL, and checks that the results match DuckDB.

## Limitations and next steps
- A public consumer-finance dataset stands in for PACCAR-style parts and fleet cases. The methods carry over; the numbers won't.
- Monetary relief is rare and hard to predict. Next: more history, calibrated probabilities, and a cost-weighted threshold.
- Duplicate labels are LLM-made. Next: have a human review them, and add customer / account IDs, which real case systems have,
  in place of the same-state stand-in.
- Embeddings read only the start of long complaints. Next: split long texts into chunks, or use an LLM to summarise first.
