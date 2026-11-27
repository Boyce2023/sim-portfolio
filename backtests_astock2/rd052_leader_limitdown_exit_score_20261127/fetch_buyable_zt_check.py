#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Independent Replication Check on Untouched Non-Official Buyable Pool (2,769 trades):
Fetches 5m bars for all `is_pass_official==0` rows where `cbl1_hit_ld_d & my_hit_zt` (57 trades, 118 pairs),
tests `S3 cbl1 5m · is_zt_at_tld==1` purely out-of-sample, and also inspects V22_7S_1S replacement trades
after 2022-07-01 赣能股份 early exit.
"""
import os
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy",
           "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    if "PROXY" in _k.upper():
        os.environ.pop(_k, None)
    else:
        os.environ[_k] = "1"

import pickle
import sys
import time
import warnings
import numpy as np
import pandas as pd
import scipy.stats as stats

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT_DIR = f"{SIM}/backtests_astock2/rd052_leader_limitdown_exit_score_20261127"
RD038 = f"{SIM}/backtests_astock2/rd038_grand_bundle_assembly_20261126"
RD049 = f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126"
P1A = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual"
P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
for p in (OUT_DIR, RD038, RD049, P1A, P3):
    if p not in sys.path:
        sys.path.insert(0, p)

import _rd049_common as cm49
import _v22_engine as v22
import step2_fetch_5m_and_scenarios as s2
import step3_exit_scorecard_and_portfolio_sim as s3


def main():
    hold6 = pd.read_parquet(f"{OUT_DIR}/rd052_holding_days_pit.parquet")
    buy = hold6[(hold6["is_pass_official"] == 0) & (hold6["hold_offset"] >= 1) & ~((hold6["is_exit_day"]) & (hold6["exit_hhmm"] == 925))].copy()
    cands = buy[buy["cbl1_hit_ld_d"] & (~buy["cbl1_is_ld_opn_d"]) & (buy["my_high"] >= buy["my_zt_px"] - 0.005)].copy()

    pairs = set()
    raw_px = {}
    for r in cands.itertuples(index=False):
        pairs.add((r.c6, r.hold_d))
        pairs.add((r.cbl1_c6, r.hold_d))
        raw_px[(r.c6, r.hold_d)] = (float(r.my_open), float(r.my_close))

    bars = s3.load_5m_dict()
    rem = sorted(pairs - set(bars.keys()))
    print(f"Need {len(pairs)} pairs | already cached={len(pairs)-len(rem)} | fetching={len(rem)}")

    if rem:
        # Check local parquet first
        rem_codes = {c for c, _ in rem}
        for p in [f"{SIM}/data/all_strategies_5m_complete_pit.parquet"]:
            if os.path.exists(p):
                dfp = pd.read_parquet(p, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"])
                dfp["c6"] = dfp["c6"].astype(str).str.zfill(6)
                dfp = dfp[dfp["c6"].isin(rem_codes)].copy()
                if not dfp.empty:
                    dfp["dt"] = dfp["date"].astype(str).str[:10]
                    dfp = dfp[[(c, d) in pairs for c, d in zip(dfp["c6"], dfp["dt"])]].sort_values(["c6", "dt", "hhmm_int"])
                    for (c6, dt), g in dfp.groupby(["c6", "dt"], sort=False):
                        if (c6, dt) not in bars:
                            bars[(c6, dt)] = g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(float)

    rem = sorted(pairs - set(bars.keys()))
    print(f"After local parquet: still need Baostock={len(rem)}")
    if rem:
        import baostock as bs
        lg = bs.login()
        assert lg.error_code == "0"
        for i, (c6, dt) in enumerate(rem, 1):
            rs = bs.query_history_k_data_plus(s2.to_bs_code(c6), "date,time,code,open,high,low,close,volume,amount", start_date=dt, end_date=dt, frequency="5", adjustflag="3")
            if rs.error_code == "0" and rs.data:
                arr = np.array([[int(str(row[1])[8:12]), float(row[3]), float(row[4]), float(row[5]), float(row[6]), float(row[7] or 0.0), float(row[8] or 0.0)] for row in rs.data], dtype=float)
                arr = arr[np.argsort(arr[:, 0])]
                rc = raw_px.get((c6, dt))
                if rc is not None and rc[1] > 0 and arr[-1, 4] > 0 and abs(arr[-1, 4] / rc[1] - 1.0) > 0.015:
                    sc = rc[1] / arr[-1, 4]
                    arr[:, 1:5] *= sc
                bars[(c6, dt)] = arr
        bs.logout()

    # Evaluate S3 cbl1 is_zt_at_tld on untouched non-official buyable pool
    evs = []
    for r in cands.itertuples(index=False):
        lb = bars.get((r.cbl1_c6, r.hold_d))
        mb = bars.get((r.c6, r.hold_d))
        if lb is None or mb is None or not np.isfinite(r.cbl1_ld_px_d):
            continue
        hm = lb[:, 3] <= float(r.cbl1_ld_px_d) + 0.005
        if not hm.any():
            continue
        t_ld = int(lb[int(np.argmax(hm)), 0])
        if t_ld >= 1500:
            continue
        m_hh = mb[:, 0].astype(int)
        p_at = min(int(np.searchsorted(m_hh, t_ld)), len(mb) - 1)
        p_nx = int(np.searchsorted(m_hh, t_ld + 1))
        if p_nx >= len(mb):
            continue
        t_sell = int(m_hh[p_nx])
        if r.is_exit_day and int(r.exit_hhmm) <= t_sell:
            continue
        px_at = float(mb[p_at, 4])
        if not (np.isfinite(r.my_zt_px) and px_at >= float(r.my_zt_px) - 0.005):
            continue
        bn = mb[p_nx]
        if np.isfinite(r.my_ld_px) and bn[2] <= float(r.my_ld_px) + 0.005:
            continue
        px_mid = 0.5 * (float(bn[1]) + float(bn[4]))
        r0 = ((px_mid * float(r.my_adj) / float(r.buy_px_adj)) * 0.997 - 1.0)
        evs.append({
            "trade_uid": r.trade_uid, "strategy": r.strategy, "buy_date": r.buy_date,
            "hold_d": r.hold_d, "c6": r.c6, "name": r.name, "leader": f"{r.cbl1_c6}({r.cbl1_name})",
            "t_ld": t_ld, "t_sell": t_sell,
            "orig_pct": round(float(r.net_ret_030) * 100.0, 2),
            "new_0bps_pct": round(r0 * 100.0, 2),
            "delta_0_pp": round((r0 - float(r.net_ret_030)) * 100.0, 2),
            "win": "IS" if r.buy_date <= "2024-12-31" else "OOS",
        })
    df_ev = pd.DataFrame(evs).sort_values(["trade_uid", "hold_d"]).groupby("trade_uid", as_index=False).first()
    print(f"\n=== UNTOUCHED NON-OFFICIAL BUYABLE POOL: S3 CBL1 ZT_SEALED (n={len(df_ev)}) ===")
    if not df_ev.empty:
        print(df_ev.sort_values("buy_date").to_string(index=False))
        d0 = df_ev["delta_0_pp"].to_numpy(float)
        t0, p0 = stats.ttest_1samp(d0, 0.0) if len(d0) >= 2 else (0.0, 1.0)
        print(f"Summary All (n={len(d0)}): better={(d0>0).mean()*100:.1f}% mean={d0.mean():+.2f}pp med={np.median(d0):+.2f}pp t={t0:.3f} p={p0:.4f}")
        for w in ("IS", "OOS"):
            dw = df_ev[df_ev["win"] == w]["delta_0_pp"].to_numpy(float)
            if len(dw):
                print(f"  {w} (n={len(dw)}): better={(dw>0).mean()*100:.1f}% mean={dw.mean():+.2f}pp med={np.median(dw):+.2f}pp")

    # Also inspect V22_7S_1S Table B replacement trades after 2022-07-01 赣能股份
    with open(f"{RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cache_base = pickle.load(f)
    reg = pd.read_parquet(f"{RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    c_champ = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]

    base_1s = v22.run_v22_sim(c_champ, v22.CFG_V21, raw_4to5_df=raw45, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
    em_zt = {"2to3|2022-06-30|000899": ("2022-07-01", 940, 0.216059), "3to4|2024-11-01|002416": ("2024-11-04", 940, 0.117676), "2to3|2026-04-09|600743": ("2026-04-14", 940, 0.454714)}
    c_mod = s3.patch_cache_with_exits(c_champ, em_zt)
    mod_1s = v22.run_v22_sim(c_mod, v22.CFG_V21, raw_4to5_df=raw45, pos_mode="Pos5", fee_mode="030", tier_lbl="SJ114_7f_DtDefer")
    tb1 = base_1s["trades_df"]
    tm1 = mod_1s["trades_df"]
    print("\n=== V22_7S_1S Trades around 2022-06-28..2022-07-18 (BASE vs S3_CBL1_ZT) ===")
    print("BASE:", tb1[tb1["buy_date"].between("2022-06-28", "2022-07-18")][["strategy","buy_date","exit_date","code","net_ret"]].to_string(index=False))
    print("MOD :", tm1[tm1["buy_date"].between("2022-06-28", "2022-07-18")][["strategy","buy_date","exit_date","code","net_ret"]].to_string(index=False))


if __name__ == "__main__":
    main()
