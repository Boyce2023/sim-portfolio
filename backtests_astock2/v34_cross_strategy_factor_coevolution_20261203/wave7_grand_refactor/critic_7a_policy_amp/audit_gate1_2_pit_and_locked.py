#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Audit Gates 1 & 2: PIT Bug Fix Sensitivity + Alternative Match Filters + Exact Locked-Entry vs Slot-Domino Decomposition."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W7A_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/step_a_smash_and_prune")
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave7_grand_refactor/critic_7a_policy_amp")
sys.path.insert(0, str(W7A_DIR))

from _w7a_common import CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, W2B_DIR, load_unified_hub, rss_mb, slice_d15_metrics
from _w7a_graft_lib import compute_base_scores, load_w7a_tags, patch_w7a_exit
from _w7a_policy_amp import MASTER_EVENTS_PQ, POL_SECTOR_KEYWORDS, load_causal_policy_context, score_policy_amplifier_for_df
import w5_sim_engine as sim_e
import wave3_unified_engine as w3e

assert "yfinance" not in sys.modules

TH0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
H0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}


def load_clean_policy_ctx(dates: np.ndarray, cutoff: str = "2026-12-02", drop_pre_cal: bool = True) -> dict:
    """Replicate load_causal_policy_context with optional fix for pre-cal[0] pileup."""
    cal = [str(d) for d in dates if str(d) <= cutoff]
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    me = pd.read_parquet(MASTER_EVENTS_PQ)
    me["ev_d"] = me["event_date"].astype(str).str[:10]
    me = me[me["ev_d"] <= cutoff].copy()

    ev_eff_idx = []
    for r in me.itertuples(index=False):
        ed = str(r.ev_d)
        slot = str(getattr(r, "release_slot", "AMC"))
        td = str(getattr(r, "tradable_date", ""))[:10]
        pub_d = ed if slot in ("BMO", "INTRADAY") else (td if td and td != "PENDING_NEXT_OPEN" else ed)
        if pub_d > cutoff:
            continue
        if drop_pre_cal and pub_d < cal[0]:
            continue
        ti = bisect.bisect_left(cal, pub_d)
        if 0 <= ti < T:
            ev_eff_idx.append((ti, r))

    rescue_1d = np.zeros(T, dtype=np.float32)
    tech_1d = np.zeros(T, dtype=np.float32)
    liq_1d = np.zeros(T, dtype=np.float32)
    brk_1d = np.zeros(T, dtype=np.float32)
    crack_1d = np.zeros(T, dtype=np.float32)
    top_auth = {"POLITBURO", "CENTRAL_FIN_CONF", "CENTRAL_ECON_CONF", "FSDC_VICE_PREMIER",
                "STATE_COUNCIL_EXEC", "STATE_COUNCIL_NINE_ARTICLES", "PBOC_HARD_TOOL",
                "HUIJIN_NATIONAL_TEAM", "JOINT_MINISTRY_SCIO"}
    for ti, r in ev_eff_idx:
        auth = 1.5 if str(getattr(r, "authority_level", "")) in top_auth else 1.0
        jm = 1.3 if bool(getattr(r, "is_joint_ministry", False)) else 1.0
        wt = auth * jm
        rescue_1d[ti] += float(getattr(r, "market_rescue_signal", 0) or 0) * wt
        tech_1d[ti] += float(getattr(r, "tech_innovation_support", 0) or 0) * wt
        liq_1d[ti] += float(getattr(r, "liquidity_long_term_capital", 0) or 0) * wt
        brk_1d[ti] += float(getattr(r, "brokerage_investment_bank", 0) or 0) * wt
        crack_1d[ti] += float(getattr(r, "speculation_fraud_crackdown", 0) or 0) * wt

    def _roll_sum(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(arr, dtype=np.float64)])
        hi = np.arange(1, T + 1)
        lo = np.maximum(0, hi - w)
        return (cs[hi] - cs[lo]).astype(np.float32)

    p_s1 = [pd.read_parquet(W2B_DIR / "_cache/pool_s1_isval.parquet", columns=["date", "sw2", "pol_sc", "sc_C_sector_leader"])]
    if cutoff > "2025-06-30":
        p_s1.append(pd.read_parquet(W2B_DIR / "_cache/pool_s1_vault.parquet", columns=["date", "sw2", "pol_sc", "sc_C_sector_leader"]))
    df_s1 = pd.concat(p_s1, ignore_index=True)
    df_s1 = df_s1[df_s1["date"].astype(str) <= cutoff].copy()
    s1_trig_1d = np.zeros(T, dtype=np.float32)
    s1_sw2_by_t = {}
    for ds, g in df_s1[df_s1["sc_C_sector_leader"] >= 125.0].groupby("date"):
        ti = d2i.get(str(ds), -1)
        if ti >= 0:
            s1_trig_1d[ti] = 1.0
            s1_sw2_by_t[ti] = set(g["sw2"].astype(str))
    return {
        "dates": np.array(cal, dtype="<U10"), "d2i": d2i,
        "rescue_5d": _roll_sum(rescue_1d, 5), "rescue_10d": _roll_sum(rescue_1d, 10),
        "tech_5d": _roll_sum(tech_1d, 5), "tech_10d": _roll_sum(tech_1d, 10),
        "liq_5d": _roll_sum(liq_1d, 5), "brk_5d": _roll_sum(brk_1d, 5), "crack_5d": _roll_sum(crack_1d, 5),
        "s1_trig_10d": _roll_sum(s1_trig_1d, 10), "s1_trig_15d": _roll_sum(s1_trig_1d, 15),
        "s1_sw2_by_t": s1_sw2_by_t,
    }


def locked_trade_ret(hub: dict, row, target_h: int, c_buy: float, c_sell: float) -> tuple[float, int, str]:
    """Simulate exact exit for a locked entry trade at target_h days (respecting sellable_open_v3 / T-1)."""
    ent_t = int(row.ent_t)
    m = hub["t2m"][str(row.ticker)]
    T = int(hub["T"])
    px_in = float(row.entry_adj_px)
    if str(row.exit_reason) == "HOLDING_OPEN_EOD":
        # Open at end of dataset
        pass
    ex_t = None
    last_ac = px_in
    for t in range(ent_t, T):
        ht_t = bool(hub["ht"][t, m])
        if ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0:
            last_ac = float(hub["ac_ff"][t, m])
        age = t - ent_t + 1
        if age >= target_h:
            # Pending set at close of t, sell at next open t_nx >= t+1
            for t_nx in range(t + 1, T):
                if hub["ht"][t_nx, m] and hub["sellable_open_v3"][t_nx, m] and np.isfinite(hub["ao"][t_nx, m]) and hub["ao"][t_nx, m] > 0:
                    ex_px = float(hub["ao"][t_nx, m])
                    net_r = (ex_px * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
                    return float(net_r), t_nx - ent_t, str(hub["dates"][t_nx])
            # Still open at EOD T-1
            net_r = (last_ac * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
            return float(net_r), (T - 1) - ent_t, str(hub["dates"][T - 1])
    net_r = (last_ac * (1.0 - c_sell)) / (px_in * (1.0 + c_buy)) - 1.0
    return float(net_r), (T - 1) - ent_t, str(hub["dates"][T - 1])


def summarize_metrics(res: dict) -> dict:
    return {
        "is": slice_d15_metrics(res, IS_LO, IS_HI)["mult"],
        "val_ex924": slice_d15_metrics(res, VAL_LO, VAL_HI, exclude_924=True)["mult"],
        "vault": slice_d15_metrics(res, VLT_LO, VLT_HI)["mult"],
        "vault_n": slice_d15_metrics(res, VLT_LO, VLT_HI)["n"],
        "vault_ex3": slice_d15_metrics(res, VLT_LO, VLT_HI)["ex3_mult"],
        "full": slice_d15_metrics(res, IS_LO, VLT_HI)["mult"],
        "full_n": slice_d15_metrics(res, IS_LO, VLT_HI)["n"],
        "full_ex3": slice_d15_metrics(res, IS_LO, VLT_HI)["ex3_mult"],
        "mdd": slice_d15_metrics(res, IS_LO, VLT_HI)["mdd_pct"],
        "calmar": slice_d15_metrics(res, IS_LO, VLT_HI)["calmar"],
    }


def main() -> None:
    patch_w7a_exit(True)
    hub, siphon = load_unified_hub("2026-12-02")
    dfs = {f: pd.read_parquet(CACHE_DIR / f"s3p_full_{f}.parquet") for f in ("s1", "s2", "s3", "s4", "w6b")}
    tags = load_w7a_tags(hub, dfs)
    bsc = compute_base_scores(dfs, hub)
    del dfs["w6b"]; gc.collect()

    d2i, t2m = hub["d2i"], hub["t2m"]
    q_v3 = {f: sim_e.build_fam_queue_w5(dfs[f.lower()].assign(sc_run=bsc[f.lower()]), f, hub, "sc_run", TH0[f], end_cutoff=VLT_HI) for f in ("S1", "S2", "S3", "S4")}

    def mk_hold(fam: str, mask: np.ndarray, h: int):
        df = dfs[fam.lower()]
        hm = {}
        for i in np.flatnonzero(mask):
            st = d2i.get(str(df["date"].iloc[i])[:10], -1)
            m = t2m.get(str(df["ticker"].iloc[i]), -1)
            if st >= 0 and m >= 0:
                hm[(fam, st, m)] = h
        return hm

    def run_cfg(psh: dict):
        return sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": psh}, None, prio_order=("S1", "S3", "S2", "S4"))

    # 1. Test ti=0 pileup bug fix & sub-condition ablations
    pol_clean = load_clean_policy_ctx(hub["dates"], VLT_HI, drop_pre_cal=True)
    pa_s2_clean = score_policy_amplifier_for_df(dfs["s2"], pol_clean, date_col="date", sector_col="sw2")
    pa_s3_clean = score_policy_amplifier_for_df(dfs["s3"], pol_clean, date_col="date", sector_col="sw2")

    m_s2_w7a = ((dfs["s2"]["pol_amp_super_score"] >= 3.0) | (dfs["s2"]["pol_amp_tech_match"] > 0.0)).to_numpy()
    m_s3_w7a = ((dfs["s3"]["pol_amp_super_score"] >= 3.0) | (dfs["s3"]["pol_amp_tech_match"] > 0.0)).to_numpy()
    m_s2_fix = ((pa_s2_clean["pol_amp_super_score"] >= 3.0) | (pa_s2_clean["pol_amp_tech_match"] > 0.0)).to_numpy()
    m_s3_fix = ((pa_s3_clean["pol_amp_super_score"] >= 3.0) | (pa_s3_clean["pol_amp_tech_match"] > 0.0)).to_numpy()
    m_s2_sup = (pa_s2_clean["pol_amp_super_score"] >= 3.0).to_numpy()
    m_s3_sup = (pa_s3_clean["pol_amp_super_score"] >= 3.0).to_numpy()
    m_s2_tm = (pa_s2_clean["pol_amp_tech_match"] > 0.0).to_numpy()
    m_s3_tm = (pa_s3_clean["pol_amp_tech_match"] > 0.0).to_numpy()

    abls = [
        ("Base_P1", {}),
        ("HA6c_W7A_Orig_S2_15d", mk_hold("S2", m_s2_w7a, 15)),
        ("HA6c_FixTi0_S2_15d", mk_hold("S2", m_s2_fix, 15)),
        ("HA6c_SupOnly_S2_15d", mk_hold("S2", m_s2_sup, 15)),
        ("HA6c_TechMatchOnly_S2_15d", mk_hold("S2", m_s2_tm, 15)),
        ("HA6d_W7A_Orig_S2S3_15d", {**mk_hold("S2", m_s2_w7a, 15), **mk_hold("S3", m_s3_w7a, 15)}),
        ("HA6d_FixTi0_S2S3_15d", {**mk_hold("S2", m_s2_fix, 15), **mk_hold("S3", m_s3_fix, 15)}),
        ("HA6d_SupOnly_S2S3_15d", {**mk_hold("S2", m_s2_sup, 15), **mk_hold("S3", m_s3_sup, 15)}),
        ("HA6d_TechMatchOnly_S2S3_15d", {**mk_hold("S2", m_s2_tm, 15), **mk_hold("S3", m_s3_tm, 15)}),
    ]
    abl_res = {}
    print("=== Gate 1 Ablations (ti=0 bug fix & sup vs tech_match) ===")
    for nm, psh in abls:
        r = run_cfg(psh)
        m = summarize_metrics(r)
        abl_res[nm] = m
        print(f"  {nm:28s} | FULL={m['full']:7.2f}x (ex3={m['full_ex3']:6.2f}x) | IS={m['is']:5.2f}x VAL={m['val_ex924']:5.2f}x VLT={m['vault']:5.2f}x (ex3={m['vault_ex3']:.2f}x,n={m['vault_n']}) MDD={m['mdd']:.2f}%")

    # 2. Gate 2: Exact Locked-Entry Paired Decomposition on Base_P1 (85 trades), Base_S2 (77), Base_S3 (41)
    c_buy, c_sell = w3e.calc_fee_rates(30.0, fee_mode="fusion")
    r_p1 = run_cfg({})
    tr_p1 = r_p1["trades"]
    s2_pol_keys = set(mk_hold("S2", m_s2_w7a, 15).keys())
    s3_pol_keys = set(mk_hold("S3", m_s3_w7a, 15).keys())

    # Verify locked_trade_ret reproduces Base_P1 exact returns
    repro_errs = []
    for row in tr_p1.itertuples(index=False):
        h_orig = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}[row.strat]
        nr, hd, exd = locked_trade_ret(hub, row, h_orig, c_buy, c_sell)
        repro_errs.append(abs(nr - float(row.ret)))
    print(f"\nLocked-entry exact reproduction max_ret_diff vs Base_P1: {max(repro_errs):.3e}")

    locked_out = {}
    print("\n=== Gate 2: Locked-Entry Paired Decomposition on Base_P1 85 Trades ===")
    for cfg_nm, use_s2, use_s3, h_tgt in [
        ("Locked_Base_P1", False, False, 10),
        ("Locked_P1_S2Pol_15d", True, False, 15),
        ("Locked_P1_S2Pol_20d", True, False, 20),
        ("Locked_P1_S2S3Pol_15d", True, True, 15),
        ("Locked_P1_S2S3Pol_20d", True, True, 20),
    ]:
        recs = []
        for row in tr_p1.itertuples(index=False):
            key = (row.strat, int(row.sig_t), int(hub["t2m"][str(row.ticker)]))
            hit = (use_s2 and row.strat == "S2" and key in s2_pol_keys) or (use_s3 and row.strat == "S3" and key in s3_pol_keys)
            if hit:
                nr, hd, exd = locked_trade_ret(hub, row, h_tgt, c_buy, c_sell)
            else:
                nr, hd, exd = float(row.ret), int(row.hold_days), str(row.exit_date)
            recs.append({
                "strat": row.strat, "code": row.code, "name": row.name, "entry_date": str(row.entry_date),
                "hit": hit, "orig_ret": float(row.ret), "new_ret": nr, "delta_pp": (nr - float(row.ret)) * 100.0,
            })
        rdf = pd.DataFrame(recs)
        full_m = float(np.prod(1.0 + rdf["new_ret"]))
        vlt_df = rdf[rdf["entry_date"] >= VLT_LO]
        vlt_m = float(np.prod(1.0 + vlt_df["new_ret"]))
        is_m = float(np.prod(1.0 + rdf[rdf["entry_date"] <= IS_HI]["new_ret"]))
        val_m = float(np.prod(1.0 + rdf[(rdf["entry_date"] >= VAL_LO) & (rdf["entry_date"] <= VAL_HI) & ~((rdf["entry_date"] >= "2024-09-24") & (rdf["entry_date"] <= "2024-10-10"))]["new_ret"]))
        hits = rdf[rdf["hit"]]
        # ex3
        sr = np.sort(1.0 + rdf["new_ret"].to_numpy())
        ex3_full = float(np.prod(sr[:-3]))
        vsr = np.sort(1.0 + vlt_df["new_ret"].to_numpy())
        ex3_vlt = float(np.prod(vsr[:-3]))
        locked_out[cfg_nm] = {
            "n_trades": len(rdf), "n_amp_hits": int(len(hits)),
            "n_amp_vault": int((vlt_df["hit"]).sum()),
            "full_mult": round(full_m, 4), "full_ex3": round(ex3_full, 4),
            "is_mult": round(is_m, 4), "val_ex924_mult": round(val_m, 4),
            "vault_mult": round(vlt_m, 4), "vault_ex3": round(ex3_vlt, 4),
            "hit_orig_mean_pct": round(float(hits["orig_ret"].mean() * 100), 2) if len(hits) else 0.0,
            "hit_new_mean_pct": round(float(hits["new_ret"].mean() * 100), 2) if len(hits) else 0.0,
            "hit_win_improve": f"{int((hits['delta_pp'] > 0).sum())}/{len(hits)}" if len(hits) else "0/0",
        }
        print(f"  {cfg_nm:24s} | hits={len(hits):2d}(vlt={int(vlt_df['hit'].sum())}) | FULL={full_m:7.2f}x (ex3={ex3_full:6.2f}x) | IS={is_m:5.2f}x VAL={val_m:5.2f}x VLT={vlt_m:5.2f}x (ex3={ex3_vlt:.2f}x) | hit_mean: {locked_out[cfg_nm]['hit_orig_mean_pct']:+.2f}% -> {locked_out[cfg_nm]['hit_new_mean_pct']:+.2f}% ({locked_out[cfg_nm]['hit_win_improve']})")
        if cfg_nm in ("Locked_P1_S2Pol_15d", "Locked_P1_S2S3Pol_15d"):
            for hr in hits.itertuples(index=False):
                reg = "VLT" if hr.entry_date >= VLT_LO else ("VAL" if hr.entry_date >= VAL_LO else "IS")
                print(f"      [{reg}] {hr.strat} {hr.code} {hr.name} ent={hr.entry_date}: {hr.orig_ret*100:+.2f}% -> {hr.new_ret*100:+.2f}% (d={hr.delta_pp:+.2f}pp)")

    # Also compare Free-Slot 20d for S2Only and S2S3
    print("\n=== Free-Slot Comparison (15d vs 20d) ===")
    free_out = {}
    for nm, psh in [
        ("Free_P1_Base", {}),
        ("Free_P1_S2Pol_15d", mk_hold("S2", m_s2_w7a, 15)),
        ("Free_P1_S2Pol_20d", mk_hold("S2", m_s2_w7a, 20)),
        ("Free_P1_S2S3Pol_15d", {**mk_hold("S2", m_s2_w7a, 15), **mk_hold("S3", m_s3_w7a, 15)}),
        ("Free_P1_S2S3Pol_20d", {**mk_hold("S2", m_s2_w7a, 20), **mk_hold("S3", m_s3_w7a, 20)}),
    ]:
        r = run_cfg(psh)
        m = summarize_metrics(r)
        free_out[nm] = m
        print(f"  {nm:24s} | FULL={m['full']:7.2f}x (ex3={m['full_ex3']:6.2f}x) | IS={m['is']:5.2f}x VAL={m['val_ex924']:5.2f}x VLT={m['vault']:5.2f}x (ex3={m['vault_ex3']:.2f}x,n={m['vault_n']}) MDD={m['mdd']:.2f}% Cal={m['calmar']:.2f}")

    # Standalone S2 and S3 locked-entry vs free-slot
    print("\n=== Standalone S2 & S3 Locked-Entry vs Free-Slot ===")
    sa_out = {}
    for fam, pol_k in [("S2", s2_pol_keys), ("S3", s3_pol_keys)]:
        r_sa = sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, (fam,), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED"}, None, prio_order=(fam,))
        tr_sa = r_sa["trades"]
        base_m = slice_d15_metrics(r_sa, IS_LO, VLT_HI)
        base_vlt = slice_d15_metrics(r_sa, VLT_LO, VLT_HI)
        sa_out[f"{fam}_Base"] = {"full": base_m["mult"], "vault": base_vlt["mult"], "n": base_m["n"]}
        for h_tgt in (15, 20):
            rets_l = []
            hits_n = 0
            for row in tr_sa.itertuples(index=False):
                key = (fam, int(row.sig_t), int(hub["t2m"][str(row.ticker)]))
                if key in pol_k:
                    nr, _, _ = locked_trade_ret(hub, row, h_tgt, c_buy, c_sell)
                    hits_n += 1
                else:
                    nr = float(row.ret)
                rets_l.append((str(row.entry_date), nr))
            l_full = float(np.prod([1 + x[1] for x in rets_l]))
            l_vlt = float(np.prod([1 + x[1] for x in rets_l if x[0] >= VLT_LO]))
            # free slot
            m_mask = m_s2_w7a if fam == "S2" else m_s3_w7a
            r_fr = sim_e.run_w5_sim(hub, siphon, q_v3, tags, None, (fam,), IS_LO, VLT_HI, 30.0, "fusion", TH0, {"mode": "FIXED", "holds": H0}, {"mode": "FIXED", "per_sig_hold": mk_hold(fam, m_mask, h_tgt)}, None, prio_order=(fam,))
            fr_m = slice_d15_metrics(r_fr, IS_LO, VLT_HI)
            fr_vlt = slice_d15_metrics(r_fr, VLT_LO, VLT_HI)
            sa_out[f"{fam}_H{h_tgt}"] = {
                "locked_full": round(l_full, 2), "locked_vlt": round(l_vlt, 2), "hits": hits_n,
                "free_full": fr_m["mult"], "free_vlt": fr_vlt["mult"], "free_n": fr_m["n"],
            }
            print(f"  {fam} H={h_tgt}d | Base={base_m['mult']:.2f}x (VLT={base_vlt['mult']:.2f}x, n={base_m['n']}) | Locked({hits_n} hits)={l_full:.2f}x (VLT={l_vlt:.2f}x) | Free={fr_m['mult']:.2f}x (VLT={fr_vlt['mult']:.2f}x, n={fr_m['n']})")

    out = {"gate1_ablations": abl_res, "gate2_locked_p1": locked_out, "gate2_free_p1": free_out, "gate2_standalone": sa_out, "peak_rss_mb": rss_mb()}
    (OUT_DIR / "audit_gate1_2.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nDone Gate 1+2. Peak RSS={rss_mb()} MB")

if __name__ == "__main__":
    main()
