# Model card: Restatement Risk ML v0.1

## Intended use
Prioritizing human review of SEC filers: audit planning, forensic triage, regulatory screening, due diligence and research.
**Not intended** for automated decisions about individuals or companies, for trading, or as evidence of wrongdoing.

## Model
- Gradient-boosted decision trees (scikit-learn `HistGradientBoostingClassifier`: depth 3, 400 iterations, learning rate 0.05, balanced class weights), explained with SHAP TreeExplainer.
- Monotonic constraints: filing delay, late-filing notices, auditor changes and listing notices can only move a filing up the ranking.
- Comparison models: logistic regression (glass-box) and the Beneish M-score.

## Data
- Source: SEC EDGAR bulk data (XBRL company facts and filing histories), public domain.
- 51,898 firm-years from 7,858 operating companies, fiscal years 2010–2026. Financial firms and SPACs (SIC 6000–6999) are excluded.
- Features are point-in-time: values as first reported, known on the 10-K filing date.
- Label: an 8-K Item 4.02 non-reliance notice within 2 years after the 10-K (3.5–3.8% positive).

## Evaluation (time split)
- Train: 10-Ks filed 2011–2019 (28,791; 995 positive). Test: 10-Ks filed 2020-01 to 2024-11 (16,793; 632 positive).
- Test ROC AUC 0.732 (logistic 0.714, Beneish 0.469); PR AUC 0.090 (base rate 0.038); top-5% lift 3.0×.
- Stable by test year: AUC 0.727–0.741 (2020–2024).

## Limitations and risks
- The label mixes material misstatements with technical corrections (e.g. 2021 SPAC warrant accounting).
- Most positives are small companies; size is a strong feature, so large-company restatements are harder to rank early.
- Restatements that are never announced through a 4.02 notice are invisible to the label.
- XBRL tagging errors flow into the features; extreme ratios are winsorized at the 1st/99th training percentiles.

## Ethical considerations
- Scores are probabilistic and wrong most of the time at the top of the list (precision about 11–13%). Publishing a score about a named company can harm its reputation if it is presented as a finding. Always present a score as a reason to review, together with its explanation.
- Every score is explainable feature by feature, and the full pipeline is open and reproducible from public data.
