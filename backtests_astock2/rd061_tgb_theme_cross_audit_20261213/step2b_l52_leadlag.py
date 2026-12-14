import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

THIS = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"))

import pit_returns_lib as prl  # noqa: E402
import l51_lab_core as core  # noqa: E402
import l50_referee as ref  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402

scores = pd.read_parquet(THIS / "tgb_pit_theme_scores.parquet")
sub_ret = pd.read_parquet(THIS / "subtheme_fwd_returns.parquet")

# 1. Print full 2M>=10人 & 6M>=5人 table + monthly stability of 退潮避坑 & 主攻 (Simpson's Paradox guard!)
s2_csv = pd.read_csv(THIS / "step2_theme_grade_returns.csv")
print("=== 40d_2M>=10人 ALL SCHEMES ===")
for r in s2_csv[(s2_csv["window"] == "40d_2M>=10人") & (s2_csv["grade"] != "低置信参考")].itertuples(index=False):
    print(f"  {r.scheme:15s} {r.grade:4s} (d={r.n_days:2d},n={r.n_obs:3d}) | 3d={r.exEW_3d:+.2f}%({r.wrEW_3d:.0f}%) 5d={r.exEW_5d:+.2f}%({r.wrEW_5d:.0f}%,ex1={r.ex1Hi_5d:+.2f}%) 10d={r.exEW_10d:+.2f}%({r.wrEW_10d:.0f}%) vs300_5d={r.exC3_5d:+.2f}%")

print("\n=== MONTHLY DECOMPOSITION (Simpson's Paradox check: TH_HIT & REG_PIT 退潮避坑 vs 主攻, 5d exEW) ===")
sc_m = scores[scores["day_n_kol"] >= 3].copy()
sc_m["ym"] = sc_m["buy_date"].str[:7]
for s_lbl, gcol in [("RAW", "g_raw"), ("REG_PIT", "g_reg_pit"), ("TH_HIT", "g_th_pit")]:
    print(f"  [{s_lbl}]")
    for ym, grp in sc_m.groupby("ym"):
        a = grp[(grp[gcol] == "主攻") & grp["ex_ew_5d"].notna()]
        f = grp[(grp[gcol] == "退潮避坑") & grp["ex_ew_5d"].notna()]
        if len(a) or len(f):
            sa = f"{a.groupby('buy_date')['ex_ew_5d'].mean().mean()*100:+.2f}%(d={a['buy_date'].nunique()})" if len(a) else "NA"
            sf = f"{f.groupby('buy_date')['ex_ew_5d'].mean().mean()*100:+.2f}%(d={f['buy_date'].nunique()})" if len(f) else "NA"
            print(f"    {ym}: 主攻={sa:16s} | 退潮避坑={sf}")

# 2. LEAD / LAG (-5d .. +5d) against theme's own daily return & Table 2 score_track4_reflex (ZERO Table 2 fwd_*!)
t2_cols = ["trade_date", "theme_layer", "theme_id", "score_track4_reflex", "F_amt_share_2d_chg", "F_up_dn_spread_ratio_2d", "F_rel_strength_2d", "theme_r1"]
t2 = pq.read_table(DATA / "feature_store/mainline_reflexivity_pit.parquet", columns=t2_cols).to_pandas()
t2 = t2[(t2["theme_layer"] == "SUB_THEME") & (t2["trade_date"] >= "2025-01-01")].copy()
t2["t4_rk"] = t2.groupby("trade_date")["score_track4_reflex"].rank(ascending=False, method="min")
t2["is_t2_top5"] = (t2["t4_rk"] <= 5).astype(np.float32)

cal = sorted(t2["trade_date"].unique().tolist())
c2i = {d: i for i, d in enumerate(cal)}
# Pre-index Table 2 & sub_ret by (date_idx, sub_theme)
t2["di"] = t2["trade_date"].map(c2i)
t2_lu = t2.set_index(["di", "theme_id"])[["score_track4_reflex", "is_t2_top5", "theme_r1", "F_amt_share_2d_chg", "F_up_dn_spread_ratio_2d", "F_rel_strength_2d"]].to_dict("index")

print("\n=== LEAD/LAG PROFILE AROUND KOL THEME SIGNAL (k=-5..-1 BEFORE signal vs k=0 SIGNAL_CLOSE vs k=+1..+5 AFTER) ===")
# Note: buy_date=t means KOL posted before t 09:25, reacting to t-1 close (di-1)!
# So lag k=0 in Table 2 = t-1 close (di(t)-1), lag k=-1 = di(t)-2, lag k=+1 = di(t) close (first trading day AFTER post)!
ll_rows = []
for w_lbl, min_k in [("1Y>=3人", 3), ("2M>=10人", 10)]:
    wdf = scores[scores["day_n_kol"] >= min_k]
    for s_lbl, gcol in [("RAW", "g_raw"), ("REG_PIT", "g_reg_pit"), ("TH_HIT", "g_th_pit")]:
        for gr in ("主攻", "轮动观察", "分歧", "退潮避坑"):
            sub = wdf[wdf[gcol] == gr]
            if len(sub) < 10:
                continue
            vals = {}
            for k in (-5, -3, -2, -1, 0, 1, 2, 3, 5):
                # k=0 corresponds to S = prev_trade_day(buy_date), k=+1 = buy_date close, k=-1 = S-1
                r_list, t4_list, top5_list = [], [], []
                for bd, st in zip(sub["buy_date"], sub["sub_theme"]):
                    di = c2i.get(bd)
                    if di is None:
                        continue
                    rec = t2_lu.get((di - 1 + k, st))
                    if rec is not None:
                        r_list.append(rec["theme_r1"] * 100.0)
                        t4_list.append(rec["score_track4_reflex"])
                        top5_list.append(rec["is_t2_top5"] * 100.0)
                vals[k] = (float(np.nanmean(r_list)) if r_list else np.nan,
                           float(np.nanmean(t4_list)) if t4_list else np.nan,
                           float(np.nanmean(top5_list)) if top5_list else np.nan)
            ll_rows.append({"window": w_lbl, "scheme": s_lbl, "grade": gr, "n": len(sub),
                            **{f"r_k{k}": round(vals[k][0], 2) for k in vals},
                            **{f"t4_k{k}": round(vals[k][1], 1) for k in vals},
                            **{f"top5_k{k}": round(vals[k][2], 1) for k in vals}})
            print(f"  {w_lbl} {s_lbl:7s} {gr:4s}(n={len(sub):3d}) | theme_r1%: k-3={vals[-3][0]:+.2f} k-1={vals[-1][0]:+.2f} k0(S)={vals[0][0]:+.2f} | k+1(buyD)={vals[1][0]:+.2f} k+3={vals[3][0]:+.2f} | T2_T4: k-3={vals[-3][1]:.1f} k0(S)={vals[0][1]:.1f} k+3={vals[3][1]:.1f} | T2_Top5%: k-3={vals[-3][2]:.0f}% k0(S)={vals[0][2]:.0f}% k+3={vals[3][2]:.0f}%")
pd.DataFrame(ll_rows).to_csv(THIS / "step2b_leadlag_table2.csv", index=False)

# 3. TRACK 3 COLLINEARITY: KOL scores vs Table 2 (at S = buy_date - 1) & ZSXQ theme features
sc_c = scores[scores["day_n_kol"] >= 3].copy()
sc_c["sig_date"] = sc_c["buy_date"].map(lambda d: cal[c2i[d] - 1] if (d in c2i and c2i[d] > 0) else None)
m_t2 = sc_c.merge(t2, left_on=["sig_date", "sub_theme"], right_on=["trade_date", "theme_id"], how="inner")
print("\n=== TRACK 3 COLLINEARITY (Pearson r with Table 2 at S=t-1, n=%d) ===" % len(m_t2))
corr_out = {}
for sc_col in ("s_raw", "s_reg_pit", "s_reg_warm", "s_th_pit"):
    row = {}
    for fcol in ("score_track4_reflex", "F_amt_share_2d_chg", "F_up_dn_spread_ratio_2d", "F_rel_strength_2d", "theme_r1"):
        ok = m_t2[[sc_col, fcol]].dropna()
        row[fcol] = round(float(ok[sc_col].corr(ok[fcol])), 4) if len(ok) > 10 and ok[sc_col].std() > 0 else 0.0
    corr_out[sc_col] = row
    print(f"  {sc_col:10s}: {row}")
(THIS / "step2b_collinearity.json").write_text(json.dumps(corr_out, ensure_ascii=False, indent=2), encoding="utf-8")
