"""Step 3: rank the latest 10-K of any SEC filer for review, with the reasons behind the ranking.

Usage:
  export SEC_USER_AGENT="Your Name your.email@example.com"   # required by the SEC
  python3 predict.py TICKER1 TICKER2
  python3 predict.py ACME:1234567                             # ticker with its SEC CIK number

For each company it scores the latest 10-K with the trained gradient-boosting model and prints:
  * its review-priority percentile against all 10-Ks in the out-of-sample test period (2020 onward)
  * the top factors that moved the ranking up or down (SHAP values, in plain English)
A high ranking is a reason for closer review, not a finding of error or wrongdoing, and not investment advice.
"""
import argparse, os, sys, time
import joblib
import numpy as np
import pandas as pd
import requests
import shap
import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
UA = os.environ.get("SEC_USER_AGENT")


def get(url):
    time.sleep(0.35)  # stay far below the SEC's 10 requests per second
    r = requests.get(url, headers={"User-Agent": UA}, timeout=90)
    r.raise_for_status()
    return r.json()


def latest_row(cik):
    facts = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").get("facts", {}).get("us-gaap", {})
    s = F.score_panel(F.first_reported_panel(facts))
    if s.empty:
        return None
    sub = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    ev = F.filing_events(sub["filings"]["recent"])
    r = s.iloc[-1].to_dict()
    r["late_filings_1y"], r["auditor_changes_3y"], r["listing_notices_1y"] = F.warning_counts(ev, r["filed"])
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tickers", nargs="+")
    a = ap.parse_args()
    if not UA:
        sys.exit('Set SEC_USER_AGENT first, e.g. export SEC_USER_AGENT="Your Name your.email@example.com"')
    bundle = joblib.load(os.path.join(HERE, "models", "boosting.joblib"))
    model, cols, ref = bundle["model"], bundle["columns"], bundle["test_scores"]
    explainer = shap.TreeExplainer(model)
    lookup = {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in get("https://www.sec.gov/files/company_tickers.json").values()}
    for t in a.tickers:
        t = t.upper()
        if ":" in t:
            t, c = t.split(":", 1)
            lookup[t] = (int(c), t)
        if t not in lookup:
            print(f"\n{t}: not in the SEC ticker list")
            continue
        cik, name = lookup[t]
        r = latest_row(cik)
        if r is None:
            print(f"\n{t} · {name}: no usable XBRL financials")
            continue
        x = np.array([[r.get(c, np.nan) for c in cols]], dtype=float)
        p = model.predict_proba(x)[0, 1]
        pct = (ref < p).mean() * 100
        level = "top 5%" if pct >= 95 else "top 20%" if pct >= 80 else "not prioritized"
        sv = explainer.shap_values(x)[0]
        order = np.argsort(-np.abs(sv))[:4]
        print(f"\n{t} · {name} · FY{r['fy']} 10-K filed {r['filed']:%Y-%m-%d}")
        print(f"  review priority: {level} · ranked above {pct:.0f}% of 10-Ks in the 2020+ test set")
        for i in order:
            shown = F.display(cols[i], float(x[0, i]))
            print(f"  {'↑ moves it up' if sv[i] > 0 else '↓ moves it down'}: {F.FEATURES[cols[i]]}: {shown}")
        print("  Note: a high ranking is a reason for closer review, not a finding of error or wrongdoing.")


if __name__ == "__main__":
    main()
