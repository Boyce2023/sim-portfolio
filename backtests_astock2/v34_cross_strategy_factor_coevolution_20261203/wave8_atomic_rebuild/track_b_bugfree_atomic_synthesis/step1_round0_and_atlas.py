#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_round0_and_atlas.py — Round 0 P1 Baseline Parity + 250+ PIT Factor Atlas (IS+VAL ONLY, ZERO VAULT)."""
from __future__ import annotations

import gc
import glob
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import spearmanr

from w8b_common import (
    ANCHORS_12, ANCHORS_6, CACHE_DIR, IS_HI, IS_LO, VAL_924_HI, VAL_924_LO, VAL_HI, VAL_LO,
    VLT_HI, VLT_LO, W2B_DIR, W7A_DIR, W7B_DIR, W7C_DIR, W8B_DIR,
    assert_no_fwd, attach_theme_keys, ex_top_k, gcol, load_theme_maps, rss_mb,
)
from w8b_policy_clean import load_clean_policy_context, score_clean_policy_for_df

import w3b_engine as eng
import w5_sim_engine as sim_e
import wave2b_engine as w2be
import wave2b_coev_harness as harn
import run_s2_wave2b_10rounds as rs2
import run_s4_wave2b_10rounds as rs4
import wave3_unified_engine as w3e
from w7c_engine import run_w7c_sim
from w7c_common import compute_csi300_excess

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def run_round0_p1_parity() -> dict[str, Any]:
    """Reproduce exact V3.4 (P1) baseline metrics (Round 0 reference only)."""
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    w2bc = W2B_DIR / "_cache"
    dfs = {
        f: pd.concat([
            pd.read_parquet(w2bc / f"pool_{f.lower()}_isval.parquet"),
            pd.read_parquet(w2bc / f"pool_{f.lower()}_vault.parquet"),
        ], ignore_index=True)
        for f in ("S1", "S2", "S3", "S4")
    }
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)
    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    dfs["S1"]["sc_eval"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_orig_raw"] = gcol(dfs["S2"], "sc_orig", np.nan)
    dfs["S2"]["sc_eval"] = harn.score_from_terms(dfs["S2"], "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_eval"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_orig_raw"] = gcol(dfs["S4"], "orig_sc", np.nan)
    dfs["S4"]["sc_eval"] = harn.score_from_terms(dfs["S4"], "sc_orig_raw", s4_t, 1.0)

    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    hcfg = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20}}
    q0 = {f: sim_e.build_fam_queue_w5(dfs[f], f, hub, "sc_eval", th0[f]) for f in ("S1", "S2", "S3", "S4")}

    r30 = sim_e.run_w5_sim(hub, siphon, q0, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", th0, hcfg, {"mode": "FIXED"}, None)
    r120 = sim_e.run_w5_sim(hub, siphon, q0, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 120.0, "fusion", th0, hcfg, {"mode": "FIXED"}, None)

    mf = w3e.slice_7metrics(r30, IS_LO, VLT_HI)
    m120 = w3e.slice_7metrics(r120, IS_LO, VLT_HI)
    mis = w3e.slice_7metrics(r30, IS_LO, IS_HI)
    mval = w3e.slice_7metrics(r30, VAL_LO, VAL_HI, exclude_924=True)
    mvlt_c = w3e.slice_7metrics(r30, VLT_LO, VLT_HI)

    a6, a12 = {}, {}
    for ad in ANCHORS_6:
        ra = sim_e.run_w5_sim(hub, siphon, q0, tags, None, ("S1", "S2", "S3", "S4"), ad, VLT_HI, 30.0, "fusion", th0, hcfg, {"mode": "FIXED"}, None)
        ma = w3e.slice_7metrics(ra, ad, VLT_HI)
        a6[ad] = {"mult": ma["mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}
    for ad in ANCHORS_12:
        ra = sim_e.run_w5_sim(hub, siphon, q0, tags, None, ("S1", "S2", "S3", "S4"), ad, VLT_HI, 30.0, "fusion", th0, hcfg, {"mode": "FIXED"}, None)
        ma = w3e.slice_7metrics(ra, ad, VLT_HI)
        a12[ad] = {"mult": ma["mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}

    # P1 all4 5-point offset perturbation (W5 canonical spec)
    grid_w5 = []
    for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
        th_g = {k: v + off for k, v in th0.items()}
        qg = {f: sim_e.build_fam_queue_w5(dfs[f], f, hub, "sc_eval", th_g[f]) for f in ("S1", "S2", "S3", "S4")}
        rg = sim_e.run_w5_sim(hub, siphon, qg, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, "fusion", th_g, hcfg, {"mode": "FIXED"}, None)
        mg = w3e.slice_7metrics(rg, IS_LO, VLT_HI)
        grid_w5.append({"off": off, "mult": mg["mult"], "mdd": mg["mdd_pct"]})

    # Verify same-day swap == 0
    tr = r30["trades"]
    swaps = int((tr["ent_t"].to_numpy()[1:] <= tr["ex_t"].to_numpy()[:-1]).sum()) if len(tr) > 1 else 0
    assert abs(mf["mult"] - 158.4283) < 1e-3 and mf["n"] == 85 and swaps == 0

    out = {
        "name": "P1_V34_Base",
        "full_30": mf["mult"], "n": mf["n"], "ex3": mf["ex3_mult"], "ex5": ex_top_k(tr, 5),
        "full_120": m120["mult"], "mdd": mf["mdd_pct"], "calmar": mf["calmar"],
        "is_30": mis["mult"], "val_ex924_30": mval["mult"],
        "vault_cont_30": mvlt_c["mult"], "vault_cont_ex3": mvlt_c["ex3_mult"],
        "vlt_0701_reset": a6["2025-07-01"]["mult"],
        "csi300_excess_pct": compute_csi300_excess(r30, IS_LO, VLT_HI),
        "a12_med": round(float(np.median([v["mult"] for v in a12.values()])), 4),
        "a12_min": round(min(v["mult"] for v in a12.values()), 4),
        "a12_worst_mdd": round(min(v["mdd"] for v in a12.values()), 2),
        "all4_w5_med": round(float(np.median([g["mult"] for g in grid_w5])), 4),
        "all4_w5_min": round(min(g["mult"] for g in grid_w5), 4),
        "all4_w5_wmdd": round(min(g["mdd"] for g in grid_w5), 2),
        "a6": a6, "a12": a12,
        "yearly": {str(y): w3e.slice_7metrics(r30, f"{y}-01-01", f"{y}-12-31")["mult"] for y in range(2021, 2027)},
    }
    print(f"[Round 0 P1 Parity] FULL={out['full_30']:.4f}x (n={out['n']}, ex3={out['ex3']:.2f}x, 120bp={out['full_120']:.2f}x, MDD={out['mdd']:.2f}%, Cal={out['calmar']:.2f}) | IS={out['is_30']:.2f}x VALex924={out['val_ex924_30']:.2f}x VLT0701={out['vlt_0701_reset']:.2f}x | A12_med={out['a12_med']:.2f}x | all4={out['all4_w5_med']:.2f}x/{out['all4_w5_min']:.2f}x | RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    tr.to_csv(CACHE_DIR / "_r0_trades_p1.csv", index=False)
    (CACHE_DIR / "r0_p1_baseline.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    del hub, siphon, dfs, tags, q0, r30, r120
    gc.collect()
    return out


def _eval_factor_slice(vals: np.ndarray, rets: np.ndarray, m_is: np.ndarray, m_val: np.ndarray, m_bull: np.ndarray) -> dict[str, Any] | None:
    ok = np.isfinite(vals) & np.isfinite(rets)
    ok_is = ok & m_is
    ok_val = ok & m_val
    if ok_is.sum() < 40 or ok_val.sum() < 20:
        return None
    if np.std(vals[ok_is]) < 1e-12 or np.std(vals[ok_val]) < 1e-12:
        return None
    ic_is = float(spearmanr(vals[ok_is], rets[ok_is])[0])
    ic_val = float(spearmanr(vals[ok_val], rets[ok_val])[0])
    if not (np.isfinite(ic_is) and np.isfinite(ic_val)):
        return None

    # Q5 - Q1 spread in bps on IS and VAL
    def _q_spread(m: np.ndarray) -> float:
        v, r = vals[m], rets[m]
        q20, q80 = np.nanpercentile(v, [20, 80])
        if q80 <= q20:
            hi = v > np.median(v)
            lo = ~hi
        else:
            hi = v >= q80
            lo = v <= q20
        if hi.sum() < 5 or lo.sum() < 5:
            return 0.0
        return float((np.mean(r[hi]) - np.mean(r[lo])) * 1e4)

    sp_is = _q_spread(ok_is)
    sp_val = _q_spread(ok_val)

    ok_bull = ok & (m_is | m_val) & m_bull
    ok_bear = ok & (m_is | m_val) & (~m_bull)
    ic_bull = float(spearmanr(vals[ok_bull], rets[ok_bull])[0]) if ok_bull.sum() >= 25 and np.std(vals[ok_bull]) > 1e-12 else np.nan
    ic_bear = float(spearmanr(vals[ok_bear], rets[ok_bear])[0]) if ok_bear.sum() >= 25 and np.std(vals[ok_bear]) > 1e-12 else np.nan

    same_sign = (ic_is * ic_val > 0) and (abs(ic_is) >= 0.025) and (abs(ic_val) >= 0.025)
    bull_flip = np.isfinite(ic_bull) and np.isfinite(ic_bear) and (ic_bull * ic_bear < -0.002) and (abs(ic_bull) > 0.05 and abs(ic_bear) > 0.05)
    if bull_flip and not same_sign:
        status = "PRUNE_BULL_BEAR_FLIP"
    elif ic_is * ic_val < 0:
        status = "PRUNE_FLIPPED_VAL"
    elif same_sign:
        status = "KEEP_BOOST" if ic_is > 0 else "KEEP_DEMINE"
    else:
        status = "NEUTRAL_OR_WEAK"

    return {
        "n_is": int(ok_is.sum()), "n_val": int(ok_val.sum()),
        "ic_is": round(ic_is, 4), "ic_val": round(ic_val, 4),
        "sp_is_bps": round(sp_is, 1), "sp_val_bps": round(sp_val, 1),
        "ic_bull": round(ic_bull, 4) if np.isfinite(ic_bull) else None,
        "ic_bear": round(ic_bear, 4) if np.isfinite(ic_bear) else None,
        "status": status,
    }


def build_250plus_factor_atlas_iv() -> None:
    """Scan >=250 unique PIT factors strictly in IS+VAL (<=2025-06-30, ZERO VAULT) across S1..S4 & W7B."""
    t0 = time.time()
    golden_df = pd.read_csv(W7A_DIR / "golden_atomic_factors.csv")
    golden_set = set(golden_df["raw_col"].astype(str))
    golden_meta = golden_df.set_index("raw_col").to_dict("index")

    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    bull_arr = eng.build_ew_regime(siphon, hub)
    tmap = load_theme_maps("2025-06-30")
    pol_ctx = load_clean_policy_context(np.array(tmap["cal"]), tmap["sub_ids"], tmap["sw2_list"], cutoff="2025-06-30")

    d2i, t2m = hub["d2i"], hub["t2m"]
    T_iv = int(np.sum(hub["dates"] <= "2025-06-30"))
    T = T_iv
    ao, ht, sell_v3 = hub["ao"], hub["ht"], hub["sellable_open_v3"]

    def _calc_fwd_ret(df: pd.DataFrame, date_col: str, eoff: int, hold_d: int) -> np.ndarray:
        n = len(df)
        out = np.full(n, np.nan, dtype=np.float64)
        ds = df[date_col].astype(str).str[:10].to_numpy()
        tks = df["ticker"].astype(str).to_numpy()
        for i in range(n):
            st = d2i.get(ds[i], -1)
            m = t2m.get(tks[i], -1)
            et = st + eoff
            if st < 0 or m < 0 or et >= T - 1:
                continue
            if not (ht[et, m] and np.isfinite(ao[et, m]) and ao[et, m] > 0):
                continue
            px_in = float(ao[et, m])
            xt_tgt = et + hold_d
            if xt_tgt >= T:
                continue
            for xt in range(xt_tgt, min(T, xt_tgt + 5)):
                if ht[xt, m] and sell_v3[xt, m] and np.isfinite(ao[xt, m]) and ao[xt, m] > 0:
                    out[i] = float(ao[xt, m]) / px_in - 1.0
                    break
        return out

    skip_cols = {
        "date", "sig_date", "t1_date", "t2_date", "ticker", "code", "code6", "name", "pit_name", "sw2", "sw2_name",
        "best_theme", "best_sub_id", "kpl_best_plate", "zt_plate", "mkt", "pit_sw2", "pit_sub_mask",
        "buyable_next", "orig_pass_gate", "t1_eod_ok", "t1_buyable_open", "t2_buyable_open",
        "sc_orig", "score", "orig_sc", "sc_C_sector_leader", "sc_eval", "sc_2b", "sc_w6b_B", "sc_w6b_A",
        "j", "r1", "amt20_yi", "pol_sc", "tie_orig", "s5a_strict", "d6_s5a_strict",
    }

    rows: list[dict[str, Any]] = []
    for fam, hold_d in [("S1", 15), ("S2", 10), ("S3", 10), ("S4", 20)]:
        df = pd.read_parquet(W7C_DIR / f"_cache/w7c_iv_{fam.lower()}.parquet")
        assert_no_fwd(df)
        pa = score_clean_policy_for_df(df, pol_ctx, "date", "pit_sw2")
        for c in pa.columns:
            df[c] = pa[c]
        ret = _calc_fwd_ret(df, "date", 1, hold_d)
        ds = df["date"].astype(str).str[:10].to_numpy()
        m_is = ds <= IS_HI
        m_val = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= VAL_924_LO) & (ds <= VAL_924_HI)))
        ti_arr = np.array([d2i.get(d, 0) for d in ds], dtype=np.int32)
        m_bull = bull_arr[np.clip(ti_arr, 0, T - 1)]

        cand_cols = [
            c for c in df.columns
            if c not in skip_cols and not c.startswith("fwd_") and pd.api.types.is_numeric_dtype(df[c])
        ]
        # Skip raw absolute amount columns (violation if un-normalized)
        for col in cand_cols:
            if col in ("d1_real_free_mcap", "d1_amt_yi", "t1_amt_20d_mean", "t1_lhb_inst_net_1d_yi", "amt_yi", "float_mv_yi"):
                continue
            vals = gcol(df, col, np.nan)
            res = _eval_factor_slice(vals, ret, m_is, m_val, m_bull)
            if res is None:
                continue
            origin = "POL_CLEAN" if col.startswith("pol_clean_") else ("GOLDEN_92" if col in golden_set else "W7C_PIT")
            fam_cat = golden_meta[col]["atomic_family"] if col in golden_meta else ("F6_Clean_Policy" if col.startswith("pol_clean_") else "F0_PIT_Domain")
            rows.append({"factor": col, "domain": fam, "origin": origin, "atomic_family": fam_cat, "is_golden_92": col in golden_set, **res})
        del df; gc.collect()

    # Scan W7B Theme Cold-Start + Dragon-1 Leader + Clean Policy on IS+VAL!
    w7b_parts = sorted(glob.glob(str(W7B_DIR / "_cache/pool_isval_part*.parquet")))
    fwd_parts = sorted(glob.glob(str(W7B_DIR / "_cache/fwd_isval_part*.parquet")))
    df_w7b = pd.concat([pd.read_parquet(p) for p in w7b_parts], ignore_index=True)
    fwd_w7b = pd.concat([pd.read_parquet(p, columns=["f_ao_1", "f_ao_2", "f_ao_5", "f_ao_7", "f_ht_1", "f_ht_2", "f_ht_5", "f_ht_7"]) for p in fwd_parts], ignore_index=True)
    assert_no_fwd(df_w7b)
    df_w7b = attach_theme_keys(df_w7b, tmap, "sig_date", "code6")
    pa_w7b = score_clean_policy_for_df(df_w7b, pol_ctx, "sig_date", "pit_sw2")
    for c in pa_w7b.columns:
        df_w7b[c] = pa_w7b[c]

    # Mode A (T+1 -> T+5 open) & Mode B (T+2 -> T+7 open) causal returns
    ok_a = df_w7b["t1_buyable_open"].to_numpy(bool) & (fwd_w7b["f_ht_1"].to_numpy(int) == 1) & (fwd_w7b["f_ao_1"].to_numpy(float) > 0) & (fwd_w7b["f_ao_5"].to_numpy(float) > 0)
    ret_a4 = np.where(ok_a, fwd_w7b["f_ao_5"].to_numpy(float) / np.maximum(fwd_w7b["f_ao_1"].to_numpy(float), 1e-6) - 1.0, np.nan)
    ok_b = df_w7b["t1_eod_ok"].to_numpy(bool) & df_w7b["t2_buyable_open"].to_numpy(bool) & (fwd_w7b["f_ht_2"].to_numpy(int) == 1) & (fwd_w7b["f_ao_2"].to_numpy(float) > 0) & (fwd_w7b["f_ao_7"].to_numpy(float) > 0)
    ret_b5 = np.where(ok_b, fwd_w7b["f_ao_7"].to_numpy(float) / np.maximum(fwd_w7b["f_ao_2"].to_numpy(float), 1e-6) - 1.0, np.nan)

    ds_w = df_w7b["sig_date"].astype(str).str[:10].to_numpy()
    m_is_w = ds_w <= IS_HI
    m_val_w = (ds_w >= VAL_LO) & (ds_w <= VAL_HI) & (~((ds_w >= VAL_924_LO) & (ds_w <= VAL_924_HI)))
    ti_w = np.array([d2i.get(d, 0) for d in ds_w], dtype=np.int32)
    m_bull_w = bull_arr[np.clip(ti_w, 0, T - 1)]

    raw_money_skip = {"amt_yi", "float_mv_yi", "real_free_mcap_yi", "amt_20d_mean", "mkt_amt_yi", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_north_net_yi", "lhb_inst_3d_sum", "lhb_inst_10d_sum", "rzye_yi", "rzjme_yi", "sig_ti", "sw2_id", "best_sub_k", "sub_mask_u64"}
    w7b_cols = [c for c in df_w7b.columns if c not in skip_cols and c not in raw_money_skip and not c.startswith(("fwd_", "f_")) and pd.api.types.is_numeric_dtype(df_w7b[c])]
    for dom, rvec in [("W7B_ModeA", ret_a4), ("W7B_ModeB", ret_b5)]:
        for col in w7b_cols:
            vals = gcol(df_w7b, col, np.nan)
            res = _eval_factor_slice(vals, rvec, m_is_w, m_val_w, m_bull_w)
            if res is None:
                continue
            origin = "POL_CLEAN" if col.startswith("pol_clean_") else ("GOLDEN_92" if col in golden_set else ("W7B_COLD_DRAGON1" if any(k in col for k in ("cold", "dormant", "intra_", "kpl_", "ix_")) else "W7B_PIT"))
            rows.append({"factor": col, "domain": dom, "origin": origin, "atomic_family": "W7B_ColdStart_Dragon1" if origin == "W7B_COLD_DRAGON1" else "F0_PIT_Domain", "is_golden_92": col in golden_set, **res})

    fa = pd.DataFrame(rows)
    fa["abs_mean_ic"] = (fa["ic_is"].abs() + fa["ic_val"].abs()) / 2.0
    fa = fa.sort_values(["status", "abs_mean_ic"], ascending=[True, False]).reset_index(drop=True)
    fa.to_csv(W8B_DIR / "factor_atlas_200plus.csv", index=False)

    n_uniq = int(fa["factor"].nunique())
    n_keep = int(fa["status"].isin(["KEEP_BOOST", "KEEP_DEMINE"]).sum())
    print(f"[Atlas IV Built] rows={len(fa)} | unique_factors={n_uniq} | KEEP_BOOST/DEMINE={n_keep} | W7B_COLD_DRAGON1_KEEP={int(((fa['origin']=='W7B_COLD_DRAGON1') & fa['status'].isin(['KEEP_BOOST','KEEP_DEMINE'])).sum())} | RSS={rss_mb()} MB ({time.time()-t0:.1f}s)")
    assert n_uniq >= 200, f"Factor atlas < 200: {n_uniq}"


def main() -> None:
    import argparse, subprocess
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "r0", "atlas"])
    args = ap.parse_args()
    if args.stage == "r0":
        run_round0_p1_parity()
    elif args.stage == "atlas":
        build_250plus_factor_atlas_iv()
    else:
        subprocess.run([sys.executable, __file__, "--stage", "r0"], check=True)
        subprocess.run([sys.executable, __file__, "--stage", "atlas"], check=True)
    assert rss_mb() <= 1550.0, f"Peak RSS exceeded: {rss_mb()}"


if __name__ == "__main__":
    main()
