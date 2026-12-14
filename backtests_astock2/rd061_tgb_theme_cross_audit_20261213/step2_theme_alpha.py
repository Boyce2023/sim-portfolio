import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
from pathlib import Path
import json
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
scores = pd.read_parquet(THIS / "tgb_pit_theme_scores.parquet")
sub_ret = pd.read_parquet(THIS / "subtheme_fwd_returns.parquet")

SCHEMES = [
    ("RAW_纯人数", "g_raw", "s_raw"),
    ("REG_PIT_严审AB", "g_reg_pit", "s_reg_pit"),
    ("REG_WARM_宽启AB", "g_reg_warm", "s_reg_warm"),
    ("TH_HIT_题材命中", "g_th_pit", "s_th_pit"),
    ("STATIC_偷看对照", "g_static_leak", "s_static_leak"),
]
WINDOWS = [("256d_>=2人", 2), ("167d_1Y>=3人", 3), ("62d_6M>=5人", 5), ("40d_2M>=10人", 10)]
GRADES = ["主攻", "轮动观察", "分歧", "退潮避坑", "低置信参考"]


def dew_stats(sub: pd.DataFrame, col: str, fee_bps: float = 0.0) -> dict:
    s = sub[sub[col].notna()].copy()
    if s.empty:
        return {"n_obs": 0, "n_days": 0, "mean": None, "med": None, "wr": None, "neg_wr": None, "ex1_hi": None, "ex1_lo": None}
    g = s.groupby("buy_date")[col].mean() - (fee_bps / 10000.0)
    vals = g.to_numpy(float) * 100.0
    ex1 = float(np.delete(vals, np.argmax(vals)).mean()) if len(vals) >= 2 else float(vals.mean())
    ex1_min = float(np.delete(vals, np.argmin(vals)).mean()) if len(vals) >= 2 else float(vals.mean())
    return {
        "n_obs": int(len(s)), "n_days": int(len(vals)),
        "mean": round(float(vals.mean()), 3), "med": round(float(np.median(vals)), 3),
        "wr": round(float((vals > 0).mean() * 100.0), 1),
        "neg_wr": round(float((vals < 0).mean() * 100.0), 1),
        "ex1_hi": round(ex1, 3), "ex1_lo": round(ex1_min, 3),
    }


rows = []
for w_lbl, min_k in WINDOWS:
    wdf = scores[scores["day_n_kol"] >= min_k]
    for s_lbl, gcol, scol in SCHEMES:
        for gr in GRADES:
            sub = wdf[wdf[gcol] == gr]
            if sub.empty:
                continue
            rec = {"window": w_lbl, "scheme": s_lbl, "grade": gr, "n_obs": int(len(sub)), "n_days": int(sub["buy_date"].nunique())}
            for h in (3, 5, 10, 20):
                ew = dew_stats(sub, f"ex_ew_{h}d", 0.0)
                c3 = dew_stats(sub, f"ex_c3_{h}d", 0.0)
                r0 = dew_stats(sub, f"ret_{h}d", 0.0)
                r80 = dew_stats(sub, f"ret_{h}d", 80.0)
                r120 = dew_stats(sub, f"ret_{h}d", 120.0)
                rec[f"exEW_{h}d"] = ew["mean"]; rec[f"wrEW_{h}d"] = ew["wr"]; rec[f"negWR_{h}d"] = ew["neg_wr"]
                rec[f"ex1Hi_{h}d"] = ew["ex1_hi"]; rec[f"ex1Lo_{h}d"] = ew["ex1_lo"]
                rec[f"exC3_{h}d"] = c3["mean"]; rec[f"ret0_{h}d"] = r0["mean"]
                rec[f"ret80_{h}d"] = r80["mean"]; rec[f"ret120_{h}d"] = r120["mean"]
                rec[f"c3_80_{h}d"] = round((c3["mean"] - 0.80), 3) if c3["mean"] is not None else None
                rec[f"c3_120_{h}d"] = round((c3["mean"] - 1.20), 3) if c3["mean"] is not None else None
            rows.append(rec)

res_df = pd.DataFrame(rows)
res_df.to_csv(THIS / "step2_theme_grade_returns.csv", index=False)

# Print compact headline matrix for 1Y>=3人 and 2M>=10人
for w_lbl in ("167d_1Y>=3人", "40d_2M>=10人", "62d_6M>=5人", "256d_>=2人"):
    print(f"\n=== WINDOW {w_lbl} (ex_AllA_EW %, D15 daily equal-weight) ===")
    sub = res_df[res_df["window"] == w_lbl]
    for s_lbl, _, _ in SCHEMES:
        ss = sub[sub["scheme"] == s_lbl]
        if ss.empty:
            continue
        print(f"  [{s_lbl}]")
        for r in ss.itertuples(index=False):
            if r.grade == "低置信参考":
                continue
            print(f"    {r.grade:4s} (d={r.n_days:3d},obs={r.n_obs:4d}) | "
                  f"3d={r.exEW_3d:+.2f}%({r.wrEW_3d:.0f}%) "
                  f"5d={r.exEW_5d:+.2f}%({r.wrEW_5d:.0f}%,ex1={r.ex1Hi_5d:+.2f}%) "
                  f"10d={r.exEW_10d:+.2f}%({r.wrEW_10d:.0f}%) "
                  f"20d={r.exEW_20d:+.2f}%({r.wrEW_20d:.0f}%) | "
                  f"vs300_5d={r.exC3_5d:+.2f}% net80_5d={r.ret80_5d:+.2f}% net120_5d={r.ret120_5d:+.2f}%")

# Track 2 standalone non-overlapping H-day rebalance rotation check (5d & 10d)
print("\n=== TRACK 2 STANDALONE SECTOR ROTATION (Non-overlapping 5d/10d rebalance, net 80/120bps vs CSI300) ===")
rot_out = []
for w_lbl, min_k in (("167d_1Y>=3人", 3), ("40d_2M>=10人", 10)):
    wdf = scores[scores["day_n_kol"] >= min_k].sort_values("buy_date")
    wdates = sorted(wdf["buy_date"].unique().tolist())
    for s_lbl, gcol, _ in SCHEMES[:4]:
        for h in (5, 10):
            # Step every h trading days on active signal days
            i = 0
            r_net80, r_net120, r_c3, r_ew = [], [], [], []
            used_d = []
            while i < len(wdates):
                d = wdates[i]
                day_att = wdf[(wdf["buy_date"] == d) & (wdf[gcol] == "主攻") & wdf[f"ret_{h}d"].notna()]
                if not day_att.empty:
                    ret_g = float(day_att[f"ret_{h}d"].mean())
                    r_net80.append(ret_g - 0.008)
                    r_net120.append(ret_g - 0.012)
                    r_c3.append(float(day_att[f"c3_{h}d"].iloc[0]))
                    r_ew.append(float(day_att[f"ew_{h}d"].iloc[0]))
                    used_d.append(d)
                    i += h
                else:
                    i += 1
            if r_net80:
                nav80 = float(np.prod([1 + x for x in r_net80]))
                nav120 = float(np.prod([1 + x for x in r_net120]))
                nav_c3 = float(np.prod([1 + x for x in r_c3]))
                nav_ew = float(np.prod([1 + x for x in r_ew]))
                rot_out.append({
                    "window": w_lbl, "scheme": s_lbl, "hold_d": h, "n_trades": len(r_net80),
                    "nav80": round(nav80, 3), "nav120": round(nav120, 3), "nav_c3": round(nav_c3, 3),
                    "ex300_80_pp": round((nav80 - nav_c3) * 100.0, 2), "exEW_80_pp": round((nav80 - nav_ew) * 100.0, 2),
                    "wr80": round(float(np.mean(np.array(r_net80) > 0) * 100.0), 1),
                })
                print(f"  {w_lbl} | {s_lbl:15s} | H={h:2d}d n={len(r_net80):2d} | nav80={nav80:.3f}x nav120={nav120:.3f}x vs300={nav_c3:.3f}x (ex300={((nav80-nav_c3)*100):+.1f}pp, exEW={((nav80-nav_ew)*100):+.1f}pp, wr={np.mean(np.array(r_net80)>0)*100:.0f}%)")
(THIS / "step2_rotation_summary.json").write_text(json.dumps(rot_out, ensure_ascii=False, indent=2), encoding="utf-8")
