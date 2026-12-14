#!/opt/homebrew/bin/python3.13
"""Compute multi-window stock-price co-movement with robotics sector (net of All-A market) for all 987 stocks."""
from __future__ import annotations
import fcntl, json, sys
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.parquet as pq

REPO = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = REPO / "sim-portfolio/data"
sys.path.insert(0, str(REPO / "sim-portfolio/scripts"))
import stock_subsector_kb_ops as kb_ops

EV = json.loads((DATA / "robotics_600_evidence_20261213.json").read_text(encoding="utf-8"))["rows"]
ALL_C = {r["code6"] for r in EV}
CORE_20 = {"688836","002050","601689","688017","601100","603119","688322","603667","603009","301550","300953","605488","301413","002708","002164","300984","301000","603662","603040","603112"}

ad = pq.read_table(
    DATA / "cn_hk_price_db/a_daily.parquet",
    columns=["date", "ticker", "adj_close", "amount"],
    filters=[("date", ">=", pd.Timestamp("2026-06-25"))],
).to_pandas()
ad = ad[~ad["ticker"].astype(str).str.endswith(".BJ")].copy()
ad["date"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
ad["c6"] = ad["ticker"].astype(str).str[:6]
ad = ad.sort_values(["c6", "date"])
ad["r1"] = ad.groupby("c6")["adj_close"].pct_change(fill_method=None)
ad = ad[ad["date"] >= "2026-07-01"].copy()

mkt_r = ad.groupby("date")["r1"].mean()
sub = ad[ad["c6"].isin(ALL_C)].copy()
sub["ex_r1"] = sub["r1"] - sub["date"].map(mkt_r)
rob_idx = sub[sub["c6"].isin(CORE_20)].groupby("date")["ex_r1"].mean()
top15_days = set(rob_idx.sort_values(ascending=False).head(15).index)
rec_dates = set(sorted(rob_idx.index)[-22:])

mat = sub.pivot(index="date", columns="c6", values="ex_r1")
raw_mat = sub.pivot(index="date", columns="c6", values="r1")
rob_s = rob_idx.reindex(mat.index)
rc20 = mat.rolling(20, min_periods=15).corr(rob_s)

months = sorted({d[:7] for d in mat.index})
out = {}
for c in mat.columns:
    s, r, rc = mat[c], raw_mat[c], rc20[c]
    ok = s.notna() & rob_s.notna()
    corr5 = float(s[ok].corr(rob_s[ok])) if ok.sum() >= 20 else 0.0
    m1 = ok & s.index.isin(rec_dates)
    corr1 = float(s[m1].corr(rob_s[m1])) if m1.sum() >= 10 else 0.0
    rc_valid = rc.dropna()
    max_rc20 = float(rc_valid.max()) if len(rc_valid) else 0.0
    peak_d = str(rc_valid.idxmax()) if len(rc_valid) else ""
    m_corrs = {}
    for ym in months:
        mm = ok & s.index.str.startswith(ym)
        if mm.sum() >= 5:
            val = float(s[mm].corr(rob_s[mm]))
            if not np.isnan(val):
                m_corrs[ym] = round(val, 2)
    u_mask = r.index.isin(top15_days) & r.notna()
    up_mean = float(r[u_mask].mean() * 100.0) if u_mask.sum() >= 5 else 0.0
    up_ex = float(s[u_mask].mean() * 100.0) if u_mask.sum() >= 5 else 0.0
    zt_thr = 0.195 if c.startswith(("300", "301", "688")) else 0.095
    up_surge95 = int((r[u_mask] >= 0.095).sum())
    up_true_zt = int((r[u_mask] >= zt_thr).sum())
    if corr5 >= 0.50 and corr1 >= 0.45:
        tier = "持续核心联动"
    elif corr1 >= 0.50 or (corr1 >= 0.45 and (up_mean >= 3.5 or up_surge95 >= 3)):
        tier = "近期切入核心"
    elif corr5 >= 0.50 or max_rc20 >= 0.60:
        tier = "阶段曾强联动"
    elif max_rc20 < 0.30 and corr5 < 0.15 and corr1 < 0.25:
        tier = "长期无关(可排除)"
    else:
        tier = "弱联动观察"
    out[c] = {
        "rob_ex_corr_5m": round(corr5, 3), "rob_ex_corr_1m": round(corr1, 3),
        "rob_max_20d_corr": round(max_rc20, 3), "rob_peak_20d_date": peak_d,
        "rob_monthly_corr": m_corrs, "rob_top15_mean_pct": round(up_mean, 2),
        "rob_top15_ex_pct": round(up_ex, 2), "rob_top15_surge95": up_surge95,
        "rob_top15_true_zt": up_true_zt, "rob_top15_zt": up_true_zt,
        "market_core_tier": tier,
    }

(DATA / "robotics_987_tape_comovement.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
with open(kb_ops.LOCK_PATH, "w") as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    kb = kb_ops.load_kb()
    for code, v in kb["stocks"].items():
        tp = out.get(code)
        if not tp:
            continue
        v.update(tp)
        is_20 = code.startswith(("300", "301", "688"))
        zt_s = f"大涨(>=9.5%){tp['rob_top15_surge95']}次/20cm涨停{tp['rob_top15_true_zt']}次" if is_20 else f"涨停{tp['rob_top15_true_zt']}次"
        v["tape_summary"] = (
            f"{tp['market_core_tier']}｜近5月{tp['rob_ex_corr_5m']:.2f}/近1月{tp['rob_ex_corr_1m']:.2f}/"
            f"20日滚动峰值{tp['rob_max_20d_corr']:.2f}({tp['rob_peak_20d_date'][:7]})，"
            f"前15大涨日均{tp['rob_top15_mean_pct']:+.1f}%({zt_s})"
        )
    kb_ops._atomic_save(kb)
    fcntl.flock(lf, fcntl.LOCK_UN)

print("ALL_987_TIERS:", dict(Counter(v["market_core_tier"] for v in out.values())))
print("KB_586_TIERS:", dict(Counter(v.get("market_core_tier") for v in kb["stocks"].values())))
for c in ("688787", "000810", "301313", "603009", "688017", "603370", "000030", "300308", "002242"):
    print(" ", c, out.get(c, {}).get("market_core_tier"), "5m:", out.get(c, {}).get("rob_ex_corr_5m"), "1m:", out.get(c, {}).get("rob_ex_corr_1m"), "pk20:", out.get(c, {}).get("rob_max_20d_corr"), out.get(c, {}).get("rob_peak_20d_date"))
