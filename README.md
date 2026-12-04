# Restatement Risk ML

### Explainable machine learning that ranks annual reports for review before a restatement notice, from free SEC data

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](requirements.txt) [![Model: scikit-learn + SHAP](https://img.shields.io/badge/model-scikit--learn%20%2B%20SHAP-orange)](#how-the-model-works) [![Data: SEC EDGAR](https://img.shields.io/badge/data-SEC%20EDGAR%20(free)-brightgreen)](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) [![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24769919.svg)](https://doi.org/10.5281/zenodo.24769919)

When a company files an **8-K Item 4.02** notice, it tells investors that its past financial statements can no longer be relied on. This project trains a model on **every U.S.-listed operating company that filed XBRL financials since 2010**: 7,858 companies and 51,898 annual reports. For each new 10-K, it estimates how likely such a notice is within two years, ranks the filing for review, and explains every ranking in plain English.

Here is the model ranking Tingo Group's FY2022 annual report, a company it never saw in training. In December 2023 the SEC charged the company and its CEO with fraud, alleging fabricated financial statements ([SEC press release 2023-254](https://www.sec.gov/newsroom/press-releases/2023-254); final judgments entered by default in August 2024, [LR-26086](https://www.sec.gov/enforcement-litigation/litigation-releases/lr-26086)):

```
TIO · Tingo Group, Inc. · FY2022 10-K filed 2023-03-31
  review priority: top 5% · ranked above 99.6% of 10-Ks in the 2020+ test set
  ↑ moves it up: days from fiscal year-end to the 10-K: 90 days
  ↑ moves it up: sales growth index (SGI; 2.0 = sales doubled): 2.62
  ↑ moves it up: gross margin index (GMI; above 1 = margin shrinking): 0.37
  ↑ moves it up: late-filing notices (NT 10-K/10-Q) in the prior year: 2
  Note: a high ranking is a reason for closer review, not a finding of error or wrongdoing.
```

You can run it on any SEC filer with `python3 predict.py TICKER`. This README names only companies with an official, public record (an SEC action or court judgment).

> A high ranking is a reason for closer review, not a finding of error or wrongdoing, and not investment advice.

It is the machine-learning companion to [Story vs. Numbers](https://github.com/gokhandogan180385/story-vs-numbers), which explains individual cases with rules and text analysis. This repo learns the patterns from all filers at once.

---

## Results (out-of-sample)

The model was trained on 10-Ks filed 2011–2019 and tested only on 10-Ks filed from 2020 to late 2024, which it never saw during training.

![Cumulative gains chart](results/gains_chart.png)

| Model | ROC AUC | Later restatements found in the top 10% | Top 5% precision (lift over random) |
|---|---|---|---|
| Beneish M-score (classic 1999 rule) | 0.47 | 16% | 7.2% (1.9×) |
| Logistic regression (glass-box) | 0.71 | 27% | 11.2% (3.0×) |
| **Gradient boosting + SHAP** | **0.73** | **26%** | **11.4% (3.0×)** |

- **Reviewing the 20% of filings ranked highest would have found 47% of the later restatements.** The top 30% would have found 63%.
- The result is stable: AUC is between 0.727 and 0.741 in every test year from 2020 to 2024.
- On recent data, the classic Beneish M-score ranks companies no better than chance. The patterns behind misstatements have changed since 1999, and a model trained on current filings picks that up.
- Tingo Group's FY2022 10-K, its first annual report after the Tingo Mobile acquisition and within the period covered by the SEC's complaint, ranked in the **top 0.4%** of all 16,793 test 10-Ks. The model had never seen the company. (The FY2021 10-K, filed by the predecessor company MICT, Inc. before that acquisition, falls outside the period of the SEC's case and is not counted.)

Base rate: 3.8% of test 10-Ks were followed by a non-reliance notice within two years (632 of 16,793). Full metrics are in [`results/metrics.json`](results/metrics.json).

### About the scores file

[`results/test_scores.csv`](results/test_scores.csv) holds every score and outcome behind these results: all 16,793 test 10-Ks, three models each, and whether a restatement notice followed. **Company names, tickers and CIK numbers are left out on purpose**, in random order, so that no company is publicly ranked. Every published number can still be checked from this file.

For researchers who want to go deeper: all data are free, and the included scripts rebuild the full list with company names on your own computer in about 15 minutes (`build_dataset.py`, then `train.py`, which saves it to `results/private/`). That list is yours to study; this project does not publish it. Please keep in mind that a rank is a reason for closer review, not an accusation of fraud or error, and not investment advice. Most highly ranked filings were never followed by a restatement.

## Who it is for

| User | Use |
|---|---|
| **Auditors and audit committees** | Audit planning and client acceptance: a ranked, explained list of where to look first |
| **Forensic accountants and investigators** | Triage across thousands of filers instead of one company at a time |
| **Regulators and exchanges** | A transparent, reproducible ranking of all filers, with the reasons behind every rank |
| **Investors, lenders and credit analysts** | A due-diligence check on a watchlist or before extending credit |
| **Researchers** | An open, point-in-time benchmark dataset for restatement prediction |

## How the model works

**Point-in-time data, no look-ahead.** Every number is taken *as first reported*, from the earliest 10-K that contained it, so a later correction never leaks into training. Each 10-K is scored only with what was public on the day it was filed.

**Features (19):**
- the eight Beneish ratios and the M-score
- days sales outstanding and its jump
- accruals, return on assets and operating cash flow
- revenue growth and company size
- filing behavior: days from year-end to the 10-K, late-filing notices (NT 10-K/10-Q), auditor changes (8-K Item 4.01) and exchange listing notices (8-K Item 3.01)

**Label:** an 8-K Item 4.02 non-reliance notice filed within two years after the 10-K. Company-years already inside a restatement (a notice in the prior 12 months) are excluded, so the task stays *early* review prioritization.

**Models:**
- **Logistic regression:** a glass-box model whose standardized coefficients can be read directly ([chart](results/logistic_coefficients.png)).
- **Gradient-boosted trees** (scikit-learn), explained with **SHAP**: every individual score is broken down into the factors that moved it up or down.
- **Monotonic constraints** encode auditor knowledge in the model: late filings, auditor changes, listing notices and filing delays can only ever move a filing *up* the ranking, never down. This keeps explanations consistent with how a professional would reason.

![What drives the ranking](results/shap_importance.png)

The strongest single signal is **how long a company takes to file its 10-K** after year-end. Next come size (smaller companies restate more often), sales growth, receivables and accruals.

## Quick start

```bash
git clone https://github.com/gokhandogan180385/restatement-risk-ml.git
cd restatement-risk-ml
pip install -r requirements.txt
export SEC_USER_AGENT="Your Name your.email@example.com"   # required by the SEC fair-access policy

python3 predict.py TICKER             # rank the latest 10-K of an SEC filer, with reasons
```

To rebuild everything from scratch (about 3 GB of SEC bulk data, around 15 minutes on a laptop):

```bash
curl -A "$SEC_USER_AGENT" -o data/raw/companyfacts.zip https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
curl -A "$SEC_USER_AGENT" -o data/raw/submissions.zip https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip
python3 build_dataset.py   # -> data/firm_years.parquet (51,898 firm-years)
python3 train.py           # -> models/, results/ (full named list only in results/private/, not published)
```

| File | What it does |
|---|---|
| `features.py` | Point-in-time features from XBRL, EDGAR warning events |
| `build_dataset.py` | Reads the SEC bulk files (no unpacking) and builds the labeled firm-year dataset |
| `train.py` | Time-split training, evaluation against the Beneish baseline, SHAP and charts |
| `predict.py` | Review-priority ranking with explanations for any ticker |
| `MODEL_CARD.md` | Intended use, data, metrics, limitations and ethical considerations |

## Limitations

- **The label is broader than fraud.** Item 4.02 notices include honest technical corrections, such as the 2021 wave of SPAC-related warrant-accounting restatements. The model predicts "past statements will be declared unreliable", not "fraud".
- **Precision is modest.** At a 3.8% base rate, even the top 1% of scores are right about 1 time in 8. The tool is for prioritizing review, not for drawing conclusions.
- **Small companies dominate the positives.** Smaller size moves filings up the ranking. Large-company restatements are rarer and harder to rank early.
- **Excluded:** banks, insurers and other financial firms (SIC 6000–6999), including SPACs, because these accounting ratios don't fit their business.
- **Coverage:** XBRL financials only, so a company needs at least two annual reports to be scored.

More detail is in the [model card](MODEL_CARD.md).

## Roadmap

- [ ] Add text features from the Story vs. Numbers project (10-K similarity, promotional language)
- [ ] Probability calibration
- [ ] Separate models for material (e.g. SEC enforcement-related) and technical restatements
- [ ] Fairness checks across industries and company sizes

Contributions are welcome. If this project is useful to you, please ⭐ star the repo so that more people can find it.

## References

- Beneish, M. D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*, 55(5), 24–36.
- Dechow, P. M., Ge, W., Larson, C. R., & Sloan, R. G. (2011). Predicting material accounting misstatements. *Contemporary Accounting Research*, 28(1), 17–82.
- Efe, A., Sapra, S., & Ahmed, B. (2026). Do earnings calls help predict financial restatements? Evaluating text beyond public firm information. *arXiv:2611.01123*. https://doi.org/10.48550/arXiv.2611.01123
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- U.S. Securities and Exchange Commission. EDGAR bulk data and APIs.

## Citation

```
Dogan, G. (2026). Restatement Risk ML: Explainable machine learning for predicting financial restatements from SEC data (v0.2). Zenodo. https://doi.org/10.5281/zenodo.24769919
```

## Author

**Gokhan Dogan** is a data engineer and applied ML practitioner with 15+ years of experience in banking, insurance, telecom and media. He is on GitHub as [@gokhandogan180385](https://github.com/gokhandogan180385). Released under the [MIT License](LICENSE).
