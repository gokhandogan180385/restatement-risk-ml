"""Point-in-time accounting features from SEC XBRL company facts.

Every value is taken *as first reported*: for each fiscal year, the earliest 10-K that contained it.
That way a model trained on these features never sees a later correction (no look-ahead bias).
"""
from collections import defaultdict
import numpy as np
import pandas as pd

TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "cogs": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
             "CostOfGoodsSoldExcludingDepreciationDepletionAndAmortization"],
    "sga": ["SellingGeneralAndAdministrativeExpense"],
    "dep": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization", "Depreciation",
            "DepreciationAmortizationAndAccretionNet"],
    "ar": ["AccountsReceivableNetCurrent", "AccountsReceivableNet", "ReceivablesNetCurrent"],
    "ca": ["AssetsCurrent"], "ppe": ["PropertyPlantAndEquipmentNet"], "ta": ["Assets"],
    "cl": ["LiabilitiesCurrent"], "ltd": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "ni": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
}
DURATION = {"revenue", "cogs", "sga", "dep", "ni", "cfo"}

# Model inputs, in a fixed order. Plain-English names are used for explanations.
FEATURES = {
    "dsri": "receivables vs. sales index (DSRI; above 1 = receivables outgrowing sales)",
    "gmi": "gross margin index (GMI; above 1 = margin shrinking)",
    "aqi": "asset quality index (AQI; above 1 = more assets of uncertain value)",
    "sgi": "sales growth index (SGI; 2.0 = sales doubled)",
    "depi": "depreciation index (DEPI; above 1 = depreciating more slowly)",
    "sgai": "overhead index (SGAI; above 1 = overhead outgrowing sales)",
    "tata": "accruals (profit minus operating cash flow, / assets)",
    "lvgi": "leverage index (LVGI; above 1 = leverage rising)",
    "mscore": "Beneish M-score",
    "dso": "days of sales not yet collected",
    "dso_jump": "jump in days of sales not yet collected",
    "rev_growth": "revenue growth",
    "roa": "return on assets",
    "cfo_ta": "operating cash flow / assets",
    "log_assets": "company size (total assets)",
    "filing_lag": "days from fiscal year-end to the 10-K",
    "late_filings_1y": "late-filing notices (NT 10-K/10-Q) in the prior year",
    "auditor_changes_3y": "auditor changes (8-K Item 4.01) in the prior 3 years",
    "listing_notices_1y": "exchange listing notices (8-K Item 3.01) in the prior year",
}


# Domain knowledge built into the model: these warning signs may only ever raise risk, never lower it.
MONOTONE_UP = {"filing_lag", "late_filings_1y", "auditor_changes_3y", "listing_notices_1y"}


def display(col, v):
    """Human-readable value for explanations."""
    if v is None or (isinstance(v, float) and v != v):
        return "n/a"
    if col == "log_assets":
        a = 10 ** v
        return f"${a / 1e9:,.1f}B" if a >= 1e9 else f"${a / 1e6:,.0f}M"
    if col in ("dso", "filing_lag"):
        return f"{v:,.0f} days"
    if col in ("rev_growth", "dso_jump", "roa", "cfo_ta", "tata"):
        return f"{v:+.0%}"
    if col.endswith(("_1y", "_3y")):
        return f"{v:.0f}"
    return f"{v:.2f}"


def fy_end_month(f):
    """Most common end month of full-year revenue / net income facts in 10-Ks."""
    months = defaultdict(int)
    for tag in TAGS["revenue"] + TAGS["ni"]:
        for u in f.get(tag, {}).get("units", {}).get("USD", []):
            if u.get("form", "").startswith("10-K") and "start" in u:
                d = (pd.Timestamp(u["end"]) - pd.Timestamp(u["start"])).days
                if 350 <= d <= 380:
                    # snap to the nearest month end, so a 52/53-week year ending Jan 2 counts as December
                    me = pd.Timestamp(u["end"]) - pd.Timedelta(days=15) + pd.offsets.MonthEnd(0)
                    months[me.month] += 1
    return max(months, key=months.get) if months else None


def _points(f, tag, duration, endm):
    out = defaultdict(list)
    for u in f.get(tag, {}).get("units", {}).get("USD", []):
        if not u.get("form", "").startswith("10-K"):
            continue
        end = pd.Timestamp(u["end"])
        if duration:
            if "start" not in u or not 350 <= (end - pd.Timestamp(u["start"])).days <= 380:
                continue
        elif "start" in u:
            continue
        near = [pd.Timestamp(year=end.year + dy, month=endm, day=1) + pd.offsets.MonthEnd(0) for dy in (-1, 0, 1)]
        me = min(near, key=lambda x: abs((end - x).days))
        if abs((end - me).days) > 7:
            continue
        out[me.year].append((u["filed"], u["val"], me))
    return out


def first_reported_panel(f):
    """One row per fiscal year: each item as first reported, plus the date it was first filed."""
    endm = fy_end_month(f)
    if endm is None:
        return pd.DataFrame()
    pts = {c: [_points(f, t, c in DURATION, endm) for t in tags] for c, tags in TAGS.items()}
    years = sorted({y for p in pts["revenue"] for y in p} | {y for p in pts["ta"] for y in p})
    rows = []
    for y in years:
        row = {"fy": y}
        for c in TAGS:
            val, filed, fye = np.nan, None, None
            # earliest filing across all tags for this item (companies switch tags over time)
            cand = sorted((x[0], k, x) for k, p in enumerate(pts[c]) for x in p.get(y, [])
                          if not (c == "ar" and x[1] == 0))
            if cand:
                filed, val, fye = cand[0][2]
            row[c] = val
            if c == "revenue":
                row["filed"], row["fy_end"] = filed, fye
        rows.append(row)
    return pd.DataFrame(rows)


def score_panel(p):
    """Beneish components and other ratios for each fiscal year (needs the prior year)."""
    if p.empty:
        return p
    p = p.sort_values("fy").reset_index(drop=True)
    out = []
    for i in range(1, len(p)):
        a, b = p.loc[i], p.loc[i - 1]
        if b["fy"] != a["fy"] - 1:
            continue
        s, s0 = a["revenue"], b["revenue"]
        if pd.isna(s) or pd.isna(s0) or s <= 0 or s0 <= 0 or pd.isna(a["ta"]) or a["ta"] <= 0 or not a["filed"]:
            continue

        def R(x, y):
            if pd.isna(x) or pd.isna(y) or y == 0:
                return 1.0
            return float(np.clip(x / y, 0.25, 4))
        ta, ta0 = a["ta"], b["ta"]
        dsri = R(a["ar"] / s, b["ar"] / s0)
        gmi = R((s0 - b["cogs"]) / s0, (s - a["cogs"]) / s)
        aqi = R(1 - (a["ca"] + a["ppe"]) / ta, 1 - (b["ca"] + b["ppe"]) / ta0 if ta0 and ta0 > 0 else np.nan)
        sgi = R(s, s0)
        depi = R(b["dep"] / (b["dep"] + b["ppe"]), a["dep"] / (a["dep"] + a["ppe"]))
        sgai = R(a["sga"] / s, b["sga"] / s0)
        tata = (a["ni"] - a["cfo"]) / ta if not (pd.isna(a["ni"]) or pd.isna(a["cfo"])) else 0.0
        tata = float(np.clip(tata, -1, 1))
        ltd = lambda r: 0 if pd.isna(r["ltd"]) else r["ltd"]
        lvgi = R((a["cl"] + ltd(a)) / ta, (b["cl"] + ltd(b)) / ta0 if ta0 and ta0 > 0 else np.nan)
        m = -4.84 + .92 * dsri + .528 * gmi + .404 * aqi + .892 * sgi + .115 * depi - .172 * sgai + 4.679 * tata - .327 * lvgi
        dso = a["ar"] / s * 365 if not pd.isna(a["ar"]) else np.nan
        dso0 = b["ar"] / s0 * 365 if not pd.isna(b["ar"]) else np.nan
        filed = pd.Timestamp(a["filed"])
        out.append(dict(
            fy=int(a["fy"]), fy_end=a["fy_end"], filed=filed,
            dsri=dsri, gmi=gmi, aqi=aqi, sgi=sgi, depi=depi, sgai=sgai, tata=tata, lvgi=lvgi, mscore=m,
            dso=np.clip(dso, 0, 1000) if not pd.isna(dso) else np.nan,
            dso_jump=float(np.clip(dso / dso0 - 1, -1, 5)) if dso0 and not pd.isna(dso0) and not pd.isna(dso) else np.nan,
            rev_growth=float(np.clip(s / s0 - 1, -1, 10)),
            roa=float(np.clip(a["ni"] / ta, -2, 2)) if not pd.isna(a["ni"]) else np.nan,
            cfo_ta=float(np.clip(a["cfo"] / ta, -2, 2)) if not pd.isna(a["cfo"]) else np.nan,
            log_assets=float(np.log10(ta)),
            filing_lag=float((filed - pd.Timestamp(a["fy_end"])).days) if a["fy_end"] is not None else np.nan,
        ))
    out = pd.DataFrame(out)
    if out.empty:
        return out
    # a 10-K also carries prior-year comparatives; keep only the fiscal year the filing is actually for
    return out.sort_values("fy").drop_duplicates("filed", keep="last").reset_index(drop=True)


def warning_counts(events, filed):
    """EDGAR warning filings before a 10-K filing date (events: DataFrame with date, kind)."""
    if events is None or events.empty:
        return 0, 0, 0
    d = events["date"]
    nt = ((events.kind == "late_filing") & (d < filed) & (d >= filed - pd.Timedelta(days=365))).sum()
    au = ((events.kind == "auditor_change") & (d < filed) & (d >= filed - pd.Timedelta(days=3 * 365))).sum()
    li = ((events.kind == "listing_notice") & (d < filed) & (d >= filed - pd.Timedelta(days=365))).sum()
    return int(nt), int(au), int(li)


def filing_events(filings):
    """Turn a submissions 'filings' table (form, filingDate, items) into dated warning/label events."""
    f = pd.DataFrame(filings)
    if f.empty:
        return pd.DataFrame(columns=["date", "kind"])
    items = f.get("items", pd.Series([""] * len(f))).fillna("").astype(str)
    form = f["form"].astype(str)
    ev = []
    for fm, it, dt in zip(form, items, f["filingDate"]):
        if fm in ("NT 10-K", "NT 10-Q"):
            ev.append((dt, "late_filing"))
        elif fm.startswith("8-K"):
            if "4.02" in it:
                ev.append((dt, "non_reliance"))
            if "4.01" in it:
                ev.append((dt, "auditor_change"))
            if "3.01" in it:
                ev.append((dt, "listing_notice"))
    e = pd.DataFrame(ev, columns=["date", "kind"])
    e["date"] = pd.to_datetime(e["date"])
    return e
