"""Step 2: train and evaluate the restatement-risk models on a time split (no look-ahead).

Train: 10-Ks filed 2011-2019.  Test: 10-Ks filed 2020 onward whose 2-year outcome is already known.
Models:
  * baseline  - Beneish M-score (the classic 1999 rule, used as a ranking)
  * logistic  - glass-box logistic regression: every coefficient can be read and audited
  * boosting  - gradient-boosted trees (scikit-learn HistGradientBoosting), explained with SHAP
Outputs: models/*.joblib, results/metrics.json, results/test_scores.csv, results/*.png
"""
import json, os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, "models"), exist_ok=True)
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
X_COLS = list(F.FEATURES)
BLUE, ORANGE, AQUA, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#9a9993"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 10.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c9c7c1", "axes.titleweight": "bold"})

df = pd.read_parquet(os.path.join(HERE, "data", "firm_years.parquet"))
df["filed"] = pd.to_datetime(df["filed"])
lab = df[df.label_known].copy()
train = lab[(lab.filed >= "2011-01-01") & (lab.filed < "2020-01-01")]
test = lab[lab.filed >= "2020-01-01"]
print(f"train {len(train):,} rows ({train.y.sum()} restatements, {train.y.mean():.2%})")
print(f"test  {len(test):,} rows ({test.y.sum()} restatements, {test.y.mean():.2%})")

# winsorize at the 1st/99th percentile of the training data, so a few extreme ratios cannot dominate
lo, hi = train[X_COLS].quantile(0.01), train[X_COLS].quantile(0.99)
clip = FunctionTransformer(np.clip, kw_args={"a_min": lo.values, "a_max": hi.values})  # picklable

logistic = make_pipeline(clip, SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
boosting = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=400, min_samples_leaf=80,
                                          l2_regularization=1.0, class_weight="balanced", random_state=7,
                                          monotonic_cst=[1 if c in F.MONOTONE_UP else 0 for c in X_COLS])
logistic.fit(train[X_COLS].values, train.y)
boosting.fit(train[X_COLS].values, train.y)


def evaluate(score, y):
    order = np.argsort(-score)
    ys = y.values[order]
    out = {"roc_auc": round(roc_auc_score(y, score), 3), "pr_auc": round(average_precision_score(y, score), 4)}
    for k in (0.01, 0.05, 0.10):
        n = max(1, int(len(ys) * k))
        out[f"precision_top{int(k * 100)}pct"] = round(ys[:n].mean(), 4)
        out[f"recall_top{int(k * 100)}pct"] = round(ys[:n].sum() / ys.sum(), 3)
    out["lift_top5pct"] = round(out["precision_top5pct"] / y.mean(), 2)
    return out


scores = {
    "Beneish M-score (1999 rule)": test.mscore.fillna(test.mscore.median()).values,
    "Logistic regression (glass-box)": logistic.predict_proba(test[X_COLS].values)[:, 1],
    "Gradient boosting + SHAP": boosting.predict_proba(test[X_COLS].values)[:, 1],
}
metrics = {name: evaluate(s, test.y) for name, s in scores.items()}
rule = (test.mscore > -1.78).values
metrics["Beneish M-score (1999 rule)"]["rule_flags_pct"] = round(rule.mean(), 3)
metrics["Beneish M-score (1999 rule)"]["rule_precision"] = round(test.y.values[rule].mean(), 4)
metrics["Beneish M-score (1999 rule)"]["rule_recall"] = round(test.y.values[rule].sum() / test.y.sum(), 3)
summary = {"train_rows": len(train), "train_positives": int(train.y.sum()), "test_rows": len(test),
           "test_positives": int(test.y.sum()), "test_base_rate": round(test.y.mean(), 4),
           "train_period": "10-Ks filed 2011-2019", "test_period": f"10-Ks filed 2020-01 to {test.filed.max():%Y-%m}",
           "companies": int(df.cik.nunique()), "models": metrics}
json.dump(summary, open(os.path.join(HERE, "results", "metrics.json"), "w"), indent=2)
print(pd.DataFrame(metrics).T.to_string())

# year by year (is the model stable over time?)
by_year = {}
for yr, g in test.assign(s=scores["Gradient boosting + SHAP"]).groupby(test.filed.dt.year):
    if g.y.sum() >= 5:
        by_year[int(yr)] = {"rows": len(g), "restatements": int(g.y.sum()), "roc_auc": round(roc_auc_score(g.y, g.s), 3)}
summary["boosting_by_filing_year"] = by_year
json.dump(summary, open(os.path.join(HERE, "results", "metrics.json"), "w"), indent=2)

joblib.dump({"model": boosting, "columns": X_COLS, "test_scores": np.sort(scores["Gradient boosting + SHAP"])},
            os.path.join(HERE, "models", "boosting.joblib"))
joblib.dump({"model": logistic, "columns": X_COLS}, os.path.join(HERE, "models", "logistic.joblib"))

# Full list with company names: saved locally only (results/private/ is git-ignored, never published).
out = test[["cik", "name", "ticker", "fy", "filed", "y"]].copy()
for name, s in scores.items():
    out[name] = s
os.makedirs(os.path.join(HERE, "results", "private"), exist_ok=True)
out.sort_values("Gradient boosting + SHAP", ascending=False).to_csv(
    os.path.join(HERE, "results", "private", "test_scores_with_names.csv"), index=False)
# Public version: same scores and outcomes, without names, tickers or CIK numbers, in random order.
pub = pd.DataFrame({"fiscal_year": test.fy.values, "filing_year": test.filed.dt.year.values,
                    "restatement_notice_within_2y": test.y.values,
                    "beneish_mscore": scores["Beneish M-score (1999 rule)"].round(3),
                    "logistic_score": scores["Logistic regression (glass-box)"].round(4),
                    "boosting_score": scores["Gradient boosting + SHAP"].round(4)})
pub = pub.sample(frac=1, random_state=42).reset_index(drop=True)
pub.insert(0, "row_id", pub.index + 1)
pub.to_csv(os.path.join(HERE, "results", "test_scores.csv"), index=False)

# chart 1: cumulative gains - share of restatements caught vs share of companies reviewed
fig, ax = plt.subplots(figsize=(7.2, 4.6))
for (name, s), c in zip(scores.items(), (GREY, BLUE, ORANGE)):
    ys = test.y.values[np.argsort(-s)]
    x = np.arange(1, len(ys) + 1) / len(ys)
    ax.plot(x * 100, np.cumsum(ys) / ys.sum() * 100, color=c, lw=2, label=f"{name} (AUC {metrics[name]['roc_auc']:.2f})")
ax.plot([0, 100], [0, 100], color="#d8d6d0", lw=1, ls="--", label="Random review")
ax.set_xlabel("Share of companies reviewed, highest risk first (%)")
ax.set_ylabel("Share of later restatements caught (%)")
ax.set_title("Out-of-sample test: 10-Ks filed 2020 onward", loc="left")
ax.grid(color="#eeede9", lw=0.8)
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "results", "gains_chart.png"), dpi=200)

# chart 2: SHAP - what drives the boosting model, globally
sample = test[X_COLS].sample(min(4000, len(test)), random_state=7)
sv = shap.TreeExplainer(boosting).shap_values(sample.values)
imp = pd.Series(np.abs(sv).mean(axis=0), index=[F.FEATURES[c] for c in X_COLS]).sort_values()
fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.barh(imp.index, imp.values, color=BLUE, height=0.62)
ax.set_xlabel("Average impact on the risk score (mean absolute SHAP value)")
ax.set_title("What drives the risk score", loc="left")
ax.grid(axis="x", color="#eeede9", lw=0.8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "results", "shap_importance.png"), dpi=200)

# chart 3: logistic regression coefficients (the glass-box model, readable directly)
coef = pd.Series(logistic[-1].coef_[0], index=[F.FEATURES[c] for c in X_COLS]).sort_values()
fig, ax = plt.subplots(figsize=(7.2, 5.4))
ax.barh(coef.index, coef.values, color=[ORANGE if v > 0 else AQUA for v in coef.values], height=0.62)
ax.axvline(0, color="#9a9993", lw=1)
ax.set_xlabel("Coefficient (standardized): orange raises risk, green lowers it")
ax.set_title("Glass-box model: logistic regression coefficients", loc="left")
ax.grid(axis="x", color="#eeede9", lw=0.8)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "results", "logistic_coefficients.png"), dpi=200)
print("saved models/, results/metrics.json, results/test_scores.csv, results/*.png")
