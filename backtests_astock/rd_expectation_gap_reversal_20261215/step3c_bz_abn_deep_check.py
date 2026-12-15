#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3c_bz_abn_deep_check.py — Deep D15 audit of B_Zhaban_Damian (<10Y vs >=10Y) & S6_A2 Tier-2 test."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects") / "sim-portfolio"
T4 = SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic"
W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
W4D = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w4d_capital_and_ablation"
W5 = SIM / "backtests_astock/rd_grand_marathon_s6_20261214/w5_redteam_final"
for _p in (CUR, T4, W3, W4D, W5, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common_lib import CACHE_DIR, OUT_DIR, d15_eval_slice, load_indices_and_csi300  # noqa: E402
from step3b_s6_exact_counterfactual import make_s6_rank_fn, make_zdjk_cached, run_s6_mirror, strip_casc_nav  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from _w5a_helpers import load_s5_variant_pools  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from _w4d_eval_engine import compute_perf_stats  # noqa: E402


def main() -> None:
    t0 = time.time()
    bms, d2prev, _ = load_indices_and_csi300()
    c300 = bms["sh000300"]
    df2 = pd.read_parquet(CACHE_DIR / "dir2_10cm.parquet")
    bz = df2[df2["t0_buyable"] & df2["in_b"].fillna(False) & ((df2["t1_ret"] < 0.0) | (df2["t1_intra_ret"] <= -0.05))].copy()

    # 1. Inspect B_Zhaban_Damian <10Y vs >=10Y under GE13T & W2S_[+2%, +9.5%)
    bz_lt10 = bz[(bz["mkt_amt_t1_t"] >= 1.3) & (bz["t1_amt_yi"] < 10.0) & (bz["t0_open_ret"] >= 0.02) & (bz["t0_open_ret"] < 0.095)].sort_values("buy_date")
    n_lt10_25 = len(bz_lt10[bz_lt10["buy_date"] >= "2025-01-01"])
    print(f"=== B_ZHABAN <10Y GE13T W2S_[+2%,+9.5%) ALL TRADES IN 2025-2026 (n={n_lt10_25}) ===")
    print(bz_lt10[bz_lt10["buy_date"] >= "2025-01-01"][["buy_date", "code6", "name", "t1_amt_yi", "t1_ret", "t1_intra_ret", "t0_open_ret", "t0_is_zt", "s2_ret"]].to_string(index=False))

    # Strip Top1 & Top3 on 21-24 and 25-26 for bz_lt10 vs bz_ge10
    for lbl, sub in [("LT10Y_W2S_GE13T", bz_lt10), ("ALL_W2S_GE13T", bz[(bz["mkt_amt_t1_t"] >= 1.3) & (bz["t0_open_ret"] >= 0.02) & (bz["t0_open_ret"] < 0.095)])]:
        for ep, lo_d, hi_d in [("21-24", "2021-01-04", "2024-12-31"), ("25-26", "2025-01-01", "2026-12-11"), ("26_OOS", "2026-01-01", "2026-12-11")]:
            p = sub[(sub["buy_date"] >= lo_d) & (sub["buy_date"] <= hi_d)].copy()
            r80 = np.sort(p["s2_ret"].to_numpy(float))
            st_full = d15_eval_slice(p, c300, d2prev, lo_d, hi_d)
            ex1 = round(float(r80[:-1].mean() * 100), 2) if len(r80) > 1 else np.nan
            ex3 = round(float(r80[:-3].mean() * 100), 2) if len(r80) > 3 else np.nan
            print(f"{lbl:18s} {ep:6s} | n={st_full['n_raw']:2d} dew={st_full['dew_avg%']:+6.2f}% raw_avg={st_full['raw_avg%']:+6.2f}% exTop1={ex1:+6.2f}% exTop3={ex3:+6.2f}% nav80x={st_full['nav80x']:.3f} ex300x={st_full['ex300x']:.3f}")

    # 2. Check Gate 5 / S6_A2 Tier-2 injection (if we add bz_w2s_ge13 clean A14 at sub_prio=0.2 behind Abn_V3)
    p13 = pickle.load(open(W3 / "s5_p13_baseline_cache.pkl", "rb"))
    cal_h, cal_l, prev_all, mkt_amt_t, hs300_map = p13["cal_h"], p13["cal_l"], p13["prev_all"], p13["mkt_amt_t"], p13["hs300_map"]
    hi_l = str(cal_l[-1])
    s5_pools = load_s5_variant_pools()
    v2_base, v3_base = s5_pools["v2_plus_a"], s5_pools["v3_plus_a"]
    abn_raw = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_V3", prev_all, mkt_amt_t, p13["ice_3d_max"], min_amt_t=1.3, sub_prio=0.0)

    # Build stk_map for bz_w2s_ge13 + S6_A2 codes to compute exact mtm_pairs_json
    bz_all_ge13 = bz[(bz["mkt_amt_t1_t"] >= 1.3) & (bz["t0_open_ret"] >= 0.02) & (bz["t0_open_ret"] < 0.095) & (~bz["t1_zdjk"]) & (bz["t1_reg_letter_10d"] == 0) & (bz["t1_sp30"].fillna(999.0) > 18.0)].copy()
    bz_codes = set(bz_all_ge13["code6"].astype(str).str.zfill(6))
    base_codes = set(v2_base["code6"].astype(str).str.zfill(6)) | set(v3_base["code6"].astype(str).str.zfill(6)) | set(t2_abn["code6"].astype(str).str.zfill(6))
    for df_x in (v2_base, v3_base):
        for lj in df_x.loc[df_x["sid"] == "s_fangong", "legs_json"]:
            if isinstance(lj, str) and lj:
                for lg in json.loads(lj):
                    base_codes.add(str(lg["code6"]).zfill(6))
    stk_map = load_universal_stk_map({c for c in (bz_codes | base_codes) if c.isdigit()})
    cal_set = set(cal_h) | set(cal_l) | set(stk_map.get("000001", {}).get("dates", []))

    t2_bz_rows = []
    for r in bz_all_ge13.itertuples(index=False):
        c6, bd, ed = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10]
        stk = stk_map.get(c6)
        if not stk or bd not in stk["d2i"] or ed not in stk["d2i"]:
            continue
        b0, ex_k = stk["d2i"][bd], stk["d2i"][ed]
        buy_adj = float(stk["ao"][b0])
        ex_adj = float(stk["ao"][ex_k]) if int(r.exit_hhmm) <= 925 else float(stk["ac"][ex_k])
        if not (buy_adj > 0 and ex_adj > 0):
            continue
        gr = ex_adj / buy_adj - 1.0
        pairs, prev_a = [], buy_adj
        for tk in range(b0, ex_k + 1):
            ds_s = stk["dates"][tk]
            if tk < ex_k:
                ac_t = float(stk["ac"][tk]) if float(stk["ac"][tk]) > 0 else prev_a
                m = ac_t / prev_a
                prev_a = ac_t
            else:
                m = (ex_adj * 0.992) / prev_a
            if ds_s in cal_set:
                pairs.append([ds_s, float(m)])
        t2_bz_rows.append({
            "buy_date": bd, "sig_date": str(r.t1_date)[:10], "buy_hhmm": 925,
            "exit_date": ed, "exit_hhmm": int(r.exit_hhmm), "code6": c6, "name": str(r.name),
            "sid": "tier2_fill", "strategy": "BZ_W2S", "tier": "t2_BZ_W2S",
            "score": float(r.t1_amt_yi), "gross_ret": float(gr), "net_ret": float((1.0 + gr) * 0.992 - 1.0),
            "is_untrig": False, "mtm_pairs_json": json.dumps(pairs), "tie_amt_bps": float(r.t1_amt_yi),
            "is_wide": False, "is_tier2": True, "t2_sub_prio": 0.2,
            "mkt_ice_3d_max": int(p13["ice_3d_max"].get(str(r.t1_date)[:10], 0)),
        })
    t2_bz = pd.DataFrame(t2_bz_rows)
    y4a_raw = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track1_y4a_y5/y4a/opt_trades.parquet")
    t2_y4a = prepare_tier2_candidates(y4a_raw, "Y4a_V3", prev_all, mkt_amt_t, p13["ice_3d_max"], min_amt_t=1.3, sub_prio=0.2)

    rk_fn = make_s6_rank_fn()
    zdjk_fn = make_zdjk_cached()
    b_r2_120 = run_s6_mirror(v2_base, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, None, False)
    b_r3_120 = run_s6_mirror(v3_base, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, zdjk_fn, True)

    print("\n=== S6_A2 TIER-2 INJECTION TEST (120bps) ===")
    for tag, t2_cand in [("A2_BASE(Abn)", t2_abn), ("A2_plus_Y4a", pd.concat([t2_abn, t2_y4a], ignore_index=True)), ("A2_plus_BZ_W2S", pd.concat([t2_abn, t2_bz], ignore_index=True))]:
        r2 = run_s6_mirror(v2_base, t2_cand, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, None, False)
        r3 = run_s6_mirror(v3_base, t2_cand, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, zdjk_fn, True)
        st2, c2 = strip_casc_nav(v2_base, b_r2_120["tdf"], v2_base, t2_cand, r2, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, None, False)
        st3, c3 = strip_casc_nav(v3_base, b_r3_120["tdf"], v3_base, t2_cand, r3, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, zdjk_fn, True)
        pm2 = compute_perf_stats(cal_h, r2["dr"], r2["c300"], "2021-11-16", "2024-12-31")
        pp2 = compute_perf_stats(cal_l, r3["dr"], r3["c300"], "2025-02-13", "2025-12-31")
        pp3 = compute_perf_stats(cal_l, r3["dr"], r3["c300"], "2026-01-01", hi_l)
        pm3 = compute_perf_stats(cal_l, r3["dr"], r3["c300"], "2025-02-13", hi_l)
        print(f"{tag:16s} | M2={pm2['nav']:.1f} (stC={st2:.1f}, c={c2}) | P2={pp2['nav']:.1f} | P3_26={pp3['nav']:.1f} | M3={pm3['nav']:.1f} MDD={pm3['mdd%']}% (stC={st3:.1f}, c={c3})")
    print(f"[STEP3C DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
