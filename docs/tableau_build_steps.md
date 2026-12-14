# How the Tableau Public dashboard was built

Live: https://public.tableau.com/app/profile/atharva.gaikwad4664/viz/SupportCaseIntelligence/SupportCaseIntelligence

Built in Tableau Public **web authoring** (no desktop install) from one file:
`exports/tableau/cases_fact.csv` (one row per case, 9,918 rows). Run
`python scripts/08_export_tableau.py` to regenerate it.

The export has 0/1 helper columns so every number is a plain SUM or AVG:
`case_count`, `repeat_flag`, `timely_flag`, `relief_actual`, `relief_predicted`.

## Steps

1. public.tableau.com → **Create → Web Authoring** → **Files** → upload `cases_fact.csv`.
2. Rename fields in the Data pane (right-click → Rename) so labels read well:
   Case Count → **Cases**, Repeat Flag → **Repeat cases**,
   Est Hours Saved → **Agent hours saved**, Timely Flag → **On-time rate**.
3. **Monthly case volume**: Month Received on Columns (set to continuous *Month*),
   SUM(Cases) on Rows → line chart.
4. **Top repeat-case drivers**: Issue on Rows, SUM(Repeat cases) → Show Me horizontal bars,
   sort descending.
5. **How cases were closed**: Disposition on Rows, SUM(Cases) → horizontal bars, sort descending.
6. **Key numbers**: SUM(Cases), SUM(Agent hours saved), SUM(Repeat cases), On-time rate →
   Show Me text table; change On-time rate to **Average**, format as percentage (1 decimal);
   swap rows/columns; Text mark → Edit Text → font size 20.
7. New dashboard named **Support Case Intelligence**, title on. Key numbers on top,
   monthly volume in the middle, repeat drivers and closure mix side by side at the bottom.
8. **Publish As** → "Support Case Intelligence".

## Checks (should match the Python pipeline)

| Number | Value |
|---|---|
| Cases | 9,918 |
| Repeat cases | 134 |
| Agent hours saved | 42 |
| On-time rate | 97.9% |
| Top repeat driver | Repossession (35) |
