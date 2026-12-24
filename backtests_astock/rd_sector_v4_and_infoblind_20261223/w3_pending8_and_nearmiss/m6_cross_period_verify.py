#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""m6_cross_period_verify.py — Red-team cross-period (2021-2024 / 2025 / 2026_OOS / EFF_WIN)
+ exTop1/exTop3 + complement comparison + PIT lookahead sanity audit for ALL standout findings.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock/rd_sector_v4_and_infoblind_20261223/w3_pending8_and_nearmiss"
sys.path.insert(0, str(OUT_DIR))
from m4_run_audit import _apply_eff_mask, _load_hs300, _sim_slots, eval_d15  # noqa: E402


def _ex_top_k(df: pd.DataFrame, ret_col: str, k: int) -> float:
    if len(df) <= k:
        return 1.0
    s = df.sort_values(ret_col, ascending=False).iloc[k:]
    return _sim_slots(s, ret_col, 1)[1]


def check_pair(df: pd.DataFrame, hmap, hkeys, sid: str, label: str, mask_fn, ret_col="net_ret_120"):
    g = df[df["strategy_id"] == sid].copy()
    mask = mask_fn(g).fillna(False).astype(bool)
    wins = [("ALL", g, mask), ("21_24", g[g["buy_date"] < "2025-01-01"], mask[g["buy_date"] < "2025-01-01"]),
            ("2025", g[(g["buy_date"] >= "2025-01-01") & (g["buy_date"] < "2026-01-01")],
             mask[(g["buy_date"] >= "2025-01-01") & (g["buy_date"] < "2026-01-01")]),
            ("2026", g[g["buy_date"] >= "2026-01-01"], mask[g["buy_date"] >= "2026-01-01"])]
    eff = _apply_eff_mask(sid, g)
    if len(eff) != len(g):
        wins.append(("EFF", eff, mask.loc[eff.index]))

    rows = []
    for wnm, sub, sm in wins:
        if sub.empty:
            continue
        on = sub[sm]
        off = sub[~sm]
        mon = eval_d15(on, hmap, hkeys, ret_col, str(sub["buy_date"].min()), str(sub["exit_date"].max()))
        moff = eval_d15(off, hmap, hkeys, ret_col, str(sub["buy_date"].min()), str(sub["exit_date"].max()))
        rows.append({
            "sid": sid, "rule": label, "win": wnm,
            "on_n": mon["n"], "on_wr": mon["wr%"], "on_mu": mon["mean%"], "on_s1": mon["s1_x"], "on_mdd": mon["s1_mdd%"],
            "on_ex3": round(_ex_top_k(on, ret_col, 3), 3), "on_s2": mon["s2_x"],
            "off_n": moff["n"], "off_wr": moff["wr%"], "off_mu": moff["mean%"], "off_s1": moff["s1_x"],
            "spread_pp": round((mon["mean%"] - moff["mean%"]) if (mon["n"] and moff["n"]) else np.nan, 2),
        })
    return rows


def main() -> None:
    df = pd.read_parquet(OUT_DIR / "master_joined_trades.parquet")
    hmap, hkeys = _load_hs300()

    # 1. Verify holder_num_pit date alignment on y4a directly
    hn = pd.read_parquet(SIM / "data/attention_pit/holder_num_pit_2021_2026.parquet",
                         columns=["code6", "pit_avail_date", "end_date", "holder_num_chg_pct"])
    hn["code6"] = hn["code6"].astype(str).str.zfill(6)
    hn["pit_d"] = hn["pit_avail_date"].astype(str).str[:10]
    y4a = df[df["strategy_id"] == "s_y4a_gzb"].copy()
    bad_pit = 0
    for r in y4a.itertuples(index=False):
        sub = hn[(hn["code6"] == r.code6) & (hn["pit_d"] <= r.sig_date)].sort_values("pit_d")
        if not sub.empty:
            assert sub.iloc[-1]["pit_d"] <= r.sig_date and str(sub.iloc[-1]["end_date"])[:10] <= r.sig_date
            if pd.notna(r.pit_holder_chg_pct):
                v = float(sub.iloc[-1]["holder_num_chg_pct"]) if pd.notna(sub.iloc[-1]["holder_num_chg_pct"]) else np.nan
                if np.isfinite(v) and abs(v - float(r.pit_holder_chg_pct)) > 1e-6:
                    bad_pit += 1
    print(f"[audit] y4a holder_num_pit causality check: bad_pit={bad_pit} (0 = 100% causal!)")

    checks = [
        ("s_y4a_gzb", "HOLDER_CHG<0", lambda d: d["pit_holder_chg_pct"] < 0),
        ("s_y4a_gzb", "SURVEY90>=10", lambda d: d["pit_survey_org_90d"] >= 10),
        ("s_y4a_gzb", "EX_CORR60>=0.40", lambda d: d["pit_ind_ex_corr60"] >= 0.40),
        ("s_y5_washout", "FUND_CNT==0", lambda d: d["pit_fund_cnt_strict_pit"].fillna(0) == 0),
        ("s_y5_washout", "REV_ACCEL>0", lambda d: d["pit_rev_accel"] > 0),
        ("s_y5_washout", "MAINOP_TOP1>=0.60", lambda d: d["pit_mainop_top1_pct"] >= 0.60),
        ("s_m5b_abn", "EMERGING_1Y", lambda d: d["pit_emerging_add_1y"] == True),
        ("s_m5b_abn", "REV_YOY>0", lambda d: d["pit_rev_yoy"] > 0),
        ("s_m5b_abn", "SURVEY90>=10", lambda d: d["pit_survey_org_90d"] >= 10),
        ("s_m5b_abn", "EX_CORR60>=0.40", lambda d: d["pit_ind_ex_corr60"] >= 0.40),
        ("s_c1_deepdip", "REAL_MCAP<20Y", lambda d: d["pit_real_free_mcap_yi"] < 20.0),
        ("s_c1_deepdip", "EMERGING_1Y", lambda d: d["pit_emerging_add_1y"] == True),
        ("s_y1b_ice2d", "FUND_CNT>=1", lambda d: d["pit_fund_cnt_strict_pit"] >= 1),
        ("s_y1b_ice2d", "MAINOP_TOP1>=0.80", lambda d: d["pit_mainop_top1_pct"] >= 0.80),
        ("s_duli_20cm_5y_l6b", "EX_CORR60>=0.40", lambda d: d["pit_ind_ex_corr60"] >= 0.40),
        ("s_duli_20cm_5y_l6b", "EMERGING_1Y", lambda d: d["pit_emerging_add_1y"] == True),
        ("s_duli_20cm_26_trans", "REV_ACCEL>0", lambda d: d["pit_rev_accel"] > 0),
        ("s_duli_20cm_26_trans", "REV_YOY>0", lambda d: d["pit_rev_yoy"] > 0),
        ("s_core30_ma5_watch", "FUND_CNT==0", lambda d: d["pit_fund_cnt_strict_pit"].fillna(0) == 0),
        ("s_core30_ma5_watch", "MAINOP_TOP1>=0.80", lambda d: d["pit_mainop_top1_pct"] >= 0.80),
        ("s_proto_a_3to4_watch", "FUND_CNT==0", lambda d: d["pit_fund_cnt_strict_pit"].fillna(0) == 0),
        ("s_proto_a_3to4_watch", "EMERGING_1Y", lambda d: d["pit_emerging_add_1y"] == True),
        ("attn_tgb_s5_bull2", "FUND_CNT==0", lambda d: d["pit_fund_cnt_strict_pit"].fillna(0) == 0),
        ("attn_tgb_s5_bull2", "EX_CORR60<0.25", lambda d: d["pit_ind_ex_corr60"] < 0.25),
        ("attn_tgb_s7_cm2", "FUND_CNT==0", lambda d: d["pit_fund_cnt_strict_pit"].fillna(0) == 0),
        ("attn_tgb_s7_cm2", "REV_YOY>0", lambda d: d["pit_rev_yoy"] > 0),
        ("attn_zsxq_all", "REV_YOY>=20", lambda d: d["pit_rev_yoy"] >= 20.0),
        ("attn_zsxq_20cm", "REV_YOY>=20", lambda d: d["pit_rev_yoy"] >= 20.0),
        ("attn_zsxq_20cm", "MAINOP_TOP1>=0.80", lambda d: d["pit_mainop_top1_pct"] >= 0.80),
        ("s_20cm_l2_inst_live", "REV_YOY>=20", lambda d: d["pit_rev_yoy"] >= 20.0),
        ("s_20cm_l2_inst_live", "REV_ACCEL>0", lambda d: d["pit_rev_accel"] > 0),
        ("s_20cm_l2_inst_live", "IS_LOSS==True", lambda d: d["pit_is_loss"] == True),
    ]
    rows = []
    for sid, lbl, fn in checks:
        rows.extend(check_pair(df, hmap, hkeys, sid, lbl, fn, "net_ret_120"))
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "cross_period_strict_pit_verify.csv", index=False)
    print(res.to_string(index=False))

    # 2. Check V4 excluded/microcap actual trade list on key strategies
    print("\n=== POST-HOC V4 EXCLUDED/MICROCAP TRADES CHECK ===")
    for sid in ["s_duli_20cm_5y_l6b", "s_y4a_gzb", "s_c1_deepdip", "s_proto_a_3to4_watch", "attn_tgb_s5_bull2", "attn_zsxq_all"]:
        sub = df[(df["strategy_id"] == sid) & (df["v4_bucket"].isin(["EXCLUDED_ONLY", "MICROCAP"]))]
        if not sub.empty:
            print(f"  {sid} ({len(sub)}):", list(zip(sub["buy_date"], sub["code6"], sub["v4_bucket"], (sub["net_ret_120"]*100).round(1)))[:8])

    # 3. Also check EFF_WIN of s_duli_20cm_26_trans, s_core30_ma5_watch, s_proto_a_3to4_watch for V4_CORE & top PIT
    print("\n=== EFF_WIN QUICK SNAPSHOT (120bps) ===")
    for sid in ["s_duli_20cm_26_trans", "s_y5_washout", "s_c1_deepdip", "s_core30_ma5_watch", "s_proto_a_3to4_watch"]:
        g = _apply_eff_mask(sid, df[df["strategy_id"] == sid])
        base = eval_d15(g, hmap, hkeys, "net_ret_120")
        v4c = eval_d15(g[g["v4_bucket"].isin(["CORE_SINGLE", "CORE_DUAL"])], hmap, hkeys, "net_ret_120")
        ry = eval_d15(g[g["pit_rev_yoy"] > 0], hmap, hkeys, "net_ret_120")
        print(f"  {sid:22s} | BASE n={base['n']:2d} wr={base['wr%']:4.1f} mu={base['mean%']:5.2f} s1={base['s1_x']:.3f}x | V4_CORE n={v4c['n']:2d} mu={v4c['mean%']:5.2f} s1={v4c['s1_x']:.3f}x | PIT_RY>0 n={ry['n']:2d} mu={ry['mean%']:5.2f} s1={ry['s1_x']:.3f}x")


if __name__ == "__main__":
    main()
