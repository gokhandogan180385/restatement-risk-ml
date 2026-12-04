"""Step 1: build the firm-year dataset from the SEC bulk files.

Inputs (download once, about 3 GB; read directly from the zip files, never unpacked):
  data/raw/companyfacts.zip   https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip
  data/raw/submissions.zip    https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip

Output: data/firm_years.parquet, one row per company and fiscal year, with
  * point-in-time features (see features.FEATURES), all known on the day the 10-K was filed
  * label y = 1 if the company filed an 8-K Item 4.02 ("prior financial statements should no longer be
    relied upon") within 2 years after that 10-K. Firm-years that already had a 4.02 in the prior year are dropped.
Banks, insurers and other financial firms (SIC 6000-6999), including blank-check companies (SPACs, SIC 6770),
are excluded: the accounting ratios do not describe their business.
"""
import json, os, sys, time, zipfile
from collections import defaultdict
from multiprocessing import Pool
import pandas as pd
import features as F

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
SUB, FACTS = os.path.join(RAW, "submissions.zip"), os.path.join(RAW, "companyfacts.zip")
HORIZON = pd.Timedelta(days=730)
FIRST_FY = 2010


def _arrays(d):
    keys = ("form", "filingDate", "items")
    return {k: d.get(k, [""] * len(d.get("form", []))) for k in keys}


def read_submissions(names):
    """Worker: company info and dated EDGAR events for companies that file 10-Ks."""
    z = zipfile.ZipFile(SUB)
    out = []
    for main, extras in names:
        try:
            d = json.loads(z.read(main))
        except Exception:
            continue
        recent = _arrays(d["filings"]["recent"])
        frames = [pd.DataFrame(recent)]
        for e in extras:
            try:
                frames.append(pd.DataFrame(_arrays(json.loads(z.read(e)))))
            except Exception:
                pass
        f = pd.concat(frames, ignore_index=True)
        if not f["form"].astype(str).str.startswith("10-K").any():
            continue
        ev = F.filing_events(f)
        out.append(dict(cik=int(d["cik"]), name=d.get("name"), sic=d.get("sic") or "",
                        ticker=(d.get("tickers") or [None])[0], exchange=(d.get("exchanges") or [None])[0],
                        events=ev.assign(date=ev.date.dt.strftime("%Y-%m-%d")).to_dict("list")))
    return out


def read_facts(batch):
    """Worker: point-in-time feature rows for a batch of (cik, meta) pairs."""
    z = zipfile.ZipFile(FACTS)
    names = set(z.namelist())
    rows = []
    for cik, meta in batch:
        fn = f"CIK{cik:010d}.json"
        if fn not in names:
            continue
        try:
            f = json.loads(z.read(fn)).get("facts", {}).get("us-gaap", {})
            s = F.score_panel(F.first_reported_panel(f))
        except Exception:
            continue
        if s.empty:
            continue
        ev = pd.DataFrame(meta["events"])
        ev["date"] = pd.to_datetime(ev["date"]) if len(ev) else pd.Series(dtype="datetime64[ns]")
        nr = ev[ev.kind == "non_reliance"].date if len(ev) else pd.Series(dtype="datetime64[ns]")
        for r in s.itertuples(index=False):
            if r.fy < FIRST_FY:
                continue
            filed = r.filed
            if ((nr < filed) & (nr >= filed - pd.Timedelta(days=365))).any():
                continue  # already in a restatement: not an early warning any more
            nt, au, li = F.warning_counts(ev, filed)
            row = r._asdict()
            row.update(cik=cik, name=meta["name"], ticker=meta["ticker"], exchange=meta["exchange"], sic=meta["sic"],
                       late_filings_1y=nt, auditor_changes_3y=au, listing_notices_1y=li,
                       y=int(((nr > filed) & (nr <= filed + HORIZON)).any()))
            rows.append(row)
    return rows


def chunks(seq, n):
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def main():
    t0 = time.time()
    z = zipfile.ZipFile(SUB)
    groups = defaultdict(list)
    for n in z.namelist():
        if n.endswith(".json"):
            groups[n[:13]].append(n)  # "CIK##########"
    jobs = [(f"{k}.json", sorted(x for x in v if x != f"{k}.json")) for k, v in groups.items() if f"{k}.json" in v]
    print(f"submissions: {len(jobs):,} filers", flush=True)
    with Pool(max(2, os.cpu_count() - 1)) as pool:
        companies = [c for part in pool.imap_unordered(read_submissions, chunks(jobs, 2000)) for c in part]
    print(f"  {len(companies):,} file 10-Ks ({time.time() - t0:.0f}s)", flush=True)

    def keep(sic):
        return not (sic.isdigit() and 6000 <= int(sic) <= 6999)
    companies = [c for c in companies if keep(c["sic"])]
    print(f"  {len(companies):,} after excluding financial firms and SPACs", flush=True)

    batch = [(c["cik"], c) for c in companies]
    with Pool(max(2, os.cpu_count() - 1)) as pool:
        rows = []
        for i, part in enumerate(pool.imap_unordered(read_facts, chunks(batch, 200))):
            rows += part
            if i % 10 == 0:
                print(f"  facts batch {i}: {len(rows):,} firm-years ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df["label_known"] = df["filed"] + HORIZON <= pd.Timestamp(os.environ.get("DATA_CUTOFF", "2026-12-01"))
    df = df.sort_values(["cik", "fy"]).reset_index(drop=True)
    df.to_parquet(os.path.join(HERE, "data", "firm_years.parquet"), index=False)
    k = df[df.label_known]
    print(f"saved data/firm_years.parquet: {len(df):,} firm-years, {df.cik.nunique():,} companies; "
          f"labelled {len(k):,}, positives {k.y.sum():,} ({k.y.mean():.2%}) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
