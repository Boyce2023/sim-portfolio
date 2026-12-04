#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit Step 1: Deep PIT causality trace for Policy Super-Amplifier in HA6c & HA6d."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W7A_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_a_smash_and_prune")
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/critic_7a_policy_amp")
sys.path.insert(0, str(W7A_DIR))

from _w7a_common import CACHE_DIR, IS_LO, VLT_HI, VLT_LO, W2B_DIR, load_unified_hub, slice_d15_metrics
from _w7a_graft_lib import compute_base_scores, load_w7a_tags, patch_w7a_exit
from _w7a_policy_amp import MASTER_EVENTS_PQ, POL_SECTOR_KEYWORDS, load_causal_policy_context
import w5_sim_engine as sim_e

assert "yfinance" not in sys.modules

def main() -> None:
    patch_w7a_exit(True)
    hub, siphon = load_unified_hub("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_full_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    bsc = compute_base_scores(dfs, hub)
    del dfs["w6b"]
    TH0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
    d2i, t2m = hub["d2i"], hub["t2m"]

    def mk_pol(fam: str, h: int):
        df = dfs[fam.lower()]
        m_pol = (df["pol_amp_super_score"] >= 3.0) | (df["pol_amp_tech_match"] > 0.0)
        hm = {}
        for i in np.flatnonzero(m_pol):
            st = d2i.get(str(df["date"].iloc[i])[:10], -1)
            m = t2m.get(str(df["ticker"].iloc[i]), -1)
            if st >= 0 and m >= 0:
                hm[(fam, st, m)] = h
        return hm

    q_v3 = {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", TH0[f], end_cutoff=VLT_HI) for f in ("S1", "S2", "S3", "S4")}
    r_p1 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED"}, None, prio_order=("S1", "S3", "S2", "S4"))
    r_s2 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": mk_pol("S2", 15)}, None, prio_order=("S1", "S3", "S2", "S4"))
    r_s23 = sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": {**mk_pol("S2", 15), **mk_pol("S3", 15)}}, None, prio_order=("S1", "S3", "S2", "S4"))

    # Load policy source tables for exact event attribution
    me = pd.read_parquet(MASTER_EVENTS_PQ)
    me["ev_d"] = me["event_date"].astype(str).str[:10]
    cal = [str(d) for d in hub["dates"]]
    d2i_cal = {d: i for i, d in enumerate(cal)}

    ev_rows = []
    for r in me.itertuples(index=False):
        ed = str(r.ev_d)
        slot = str(getattr(r, "release_slot", "AMC"))
        td = str(getattr(r, "tradable_date", ""))[:10]
        pub_d = ed if slot in ("BMO", "INTRADAY") else (td if td and td != "PENDING_NEXT_OPEN" else ed)
        ti = bisect.bisect_left(cal, pub_d)
        if 0 <= ti < len(cal):
            ev_rows.append({
                "ti": ti, "pub_d": pub_d, "eff_cal_d": cal[ti],
                "master_id": r.master_id, "event_date": ed, "release_slot": slot, "tradable_date": td,
                "authority_level": r.authority_level, "is_joint": bool(r.is_joint_ministry),
                "rescue": float(r.market_rescue_signal or 0), "tech": float(r.tech_innovation_support or 0),
                "liq": float(r.liquidity_long_term_capital or 0), "brk": float(r.brokerage_investment_bank or 0),
                "crack": float(r.speculation_fraud_crackdown or 0),
                "title": str(r.title_or_occasion), "source": str(r.source), "shard_src": str(r.shard_src),
            })
    ev_df = pd.DataFrame(ev_rows)

    p_s1 = pd.concat([
        pd.read_parquet(W2B_DIR / "_cache/pool_s1_isval.parquet", columns=["date", "ticker", "name", "sw2", "pol_sc", "sc_C_sector_leader"]),
        pd.read_parquet(W2B_DIR / "_cache/pool_s1_vault.parquet", columns=["date", "ticker", "name", "sw2", "pol_sc", "sc_C_sector_leader"]),
    ], ignore_index=True)
    p_s1_trig = p_s1[p_s1["sc_C_sector_leader"] >= 125.0].copy()
    p_s1_trig["ti"] = p_s1_trig["date"].astype(str).map(d2i_cal)

    # Map S2 & S3 features by (date, ticker)
    feat_map = {}
    for fam in ("s2", "s3"):
        d = dfs[fam]
        for r in d.itertuples(index=False):
            feat_map[(fam.upper(), str(r.date)[:10], str(r.ticker))] = {
                "sw2": str(r.sw2),
                "pol_amp_macro_5d": float(r.pol_amp_macro_5d),
                "pol_amp_macro_10d": float(r.pol_amp_macro_10d),
                "pol_amp_s1_win10": float(r.pol_amp_s1_win10),
                "pol_amp_s1_win15": float(r.pol_amp_s1_win15),
                "pol_amp_tech_match": float(r.pol_amp_tech_match),
                "pol_amp_crack_5d": float(r.pol_amp_crack_5d),
                "pol_amp_super_score": float(r.pol_amp_super_score),
            }

    # Check both HA6c and HA6d trades
    ao, ht, T = hub["ao"], hub["ht"], int(hub["T"])
    for nm, r in [("Base_P1", r_p1), ("HA6c_S2Only", r_s2), ("HA6d_S2S3", r_s23)]:
        tr = r["trades"]
        m_full = slice_d15_metrics(r, IS_LO, VLT_HI)
        m_vlt = slice_d15_metrics(r, VLT_LO, VLT_HI)
        print(f"=== {nm}: FULL={m_full['mult']}x (ex3={m_full['ex3_mult']}x, n={m_full['n']}, mdd={m_full['mdd_pct']}%) | VAULT={m_vlt['mult']}x (ex3={m_vlt['ex3_mult']}x, n={m_vlt['n']}) ===")

    # Dump detailed trace for ALL amplified trades in HA6d (covers HA6c + S3)
    tr_s23 = r_s23["trades"].copy()
    tr_s2 = r_s2["trades"].copy()
    tr_p1 = r_p1["trades"].copy()
    tr_s23.to_csv(OUT_DIR / "trades_ha6d_s2s3.csv", index=False)
    tr_s2.to_csv(OUT_DIR / "trades_ha6c_s2.csv", index=False)
    tr_p1.to_csv(OUT_DIR / "trades_base_p1.csv", index=False)

    # Trace every S2/S3 trade in HA6c and HA6d across ALL periods, highlighting VAULT
    trace_lines = []
    for label, tr in [("HA6c_S2", tr_s2), ("HA6d_S2S3", tr_s23)]:
        trace_lines.append(f"\n==================== {label} AMPLIFIED TRADES ====================")
        for row in tr.itertuples(index=False):
            if row.strat not in ("S2", "S3"):
                continue
            fm = feat_map.get((row.strat, str(row.signal_date), str(row.ticker)), {})
            sup = fm.get("pol_amp_super_score", 0.0)
            tm = fm.get("pol_amp_tech_match", 0.0)
            is_amp = (sup >= 3.0) or (tm > 0.0)
            if row.strat == "S3" and label == "HA6c_S2":
                is_amp = False
            # Compute 10d vs 15d vs 20d return
            et, m, pin = int(row.ent_t), t2m[str(row.ticker)], float(row.entry_adj_px)
            rets_h = {}
            for h in (10, 15, 20):
                xt = min(et + h, T - 1)
                while xt < T - 1 and (not ht[xt, m] or not np.isfinite(ao[xt, m]) or ao[xt, m] <= 0):
                    xt += 1
                rets_h[h] = round((float(ao[xt, m]) / pin * (1 - 0.003) - 1.0) * 100.0, 2) if (ht[xt, m] and ao[xt, m] > 0) else np.nan
            if is_amp or str(row.entry_date) >= VLT_LO:
                st = d2i_cal[str(row.signal_date)]
                # Contributing master_events in [st-9 .. st]
                evs = ev_df[(ev_df["ti"] >= st - 9) & (ev_df["ti"] <= st)]
                s1s = p_s1_trig[(p_s1_trig["ti"] >= st - 14) & (p_s1_trig["ti"] <= st)]
                reg = "VAULT" if str(row.entry_date) >= VLT_LO else ("VAL" if str(row.entry_date) >= "2024-01-01" else "IS")
                trace_lines.append(
                    f"[{reg}] {row.strat} {row.code} {row.name} ({row.sw2}) | sig={row.signal_date} ent={row.entry_date} ex={row.exit_date} hold={row.hold_days}d | "
                    f"amp={is_amp} sup={sup:.2f} tm={tm:.2f} mac5={fm.get('pol_amp_macro_5d',0):.1f} s1w10={fm.get('pol_amp_s1_win10',0):.0f} | "
                    f"actual={row.ret_pct:+.2f}% (10d={rets_h[10]:+.2f}% 15d={rets_h[15]:+.2f}% 20d={rets_h[20]:+.2f}%)"
                )
                if is_amp:
                    for er in evs.itertuples(index=False):
                        trace_lines.append(
                            f"    EV[{er.master_id}] ev_d={er.event_date} slot={er.release_slot} td={er.tradable_date} eff_d={er.eff_cal_d} "
                            f"(lag={st - er.ti}d) auth={er.authority_level} R={er.rescue} T={er.tech} L={er.liq} C={er.crack} | {er.title[:60]}"
                        )
                    for sr in s1s.itertuples(index=False):
                        trace_lines.append(
                            f"    S1_TRIG date={sr.date} (lag={st - sr.ti}d) {sr.ticker} {sr.name} sw2={sr.sw2} pol_sc={sr.pol_sc} sc125={sr.sc_C_sector_leader}"
                        )

    (OUT_DIR / "step1_policy_trace.txt").write_text("\n".join(trace_lines), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'step1_policy_trace.txt'} ({len(trace_lines)} lines)")

if __name__ == "__main__":
    main()
