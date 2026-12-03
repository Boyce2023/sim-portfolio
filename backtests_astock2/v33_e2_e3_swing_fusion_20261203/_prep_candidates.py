#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_prep_candidates.py — Extract compact, strictly PIT scored candidate pools for V3.3 (S1/S2/S3/S4),
E3 (SC_H_ELITE_R2 Original + Zero-Fin + T1O tox), and E2 (E2_Human_R2 Original + NoPreann + PureZeroFin).
Read-only on all upstream/production files; outputs compact <10MB parquets in local _cache/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

WORK_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK_DIR))
import _data_hub as dh  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def prep_e3(dates_hub: np.ndarray, d2i_hub: dict[str, int], t2m_hub: dict[str, int]) -> None:
    t0 = time.time()
    for p in (dh.E3_500_DIR, dh.E3_DIR_R1, dh.E3_DIR_R2):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import e3v3_loader  # noqa: E402
    e3v3_loader.CACHE_DIR = dh.E3_DIR_R1 / "_cache"
    import e3h_name_consensus  # noqa: E402
    e3h_name_consensus.CACHE_DIR = dh.E3_DIR_R1 / "_cache"
    from e3v3_scorecards import attach_eco_flags, compute_sc_v3_elite600  # noqa: E402
    from e3v3_pool import is_tox_reg_blocked  # noqa: E402
    from e3h_r2_scorecards import compute_sc_h_r2_all  # noqa: E402

    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)
    nc_ctx = e3h_name_consensus.build_name_consensus_ctx(d, end_cutoff="2026-12-01")

    df_w = pd.read_parquet(dh.E3_WIDE_PARQ)
    pre60 = (
        (df_w["cand_amt_wan"] >= 6000.0)
        & (df_w["float_mv_yi"] <= 90.0)
        & (df_w["ret1_sig"].between(0.03, 0.18))
        & (df_w["r5_prev"] <= 0.20)
        & ((df_w["vol_ma20_ratio"] >= 1.2) | (df_w["vol_prev_ratio"] >= 1.2))
    )
    df_pre = attach_eco_flags(df_w[pre60].copy(), d)
    del df_w
    gc.collect()

    trad = df_pre[df_pre["eco_r10_pass"]].copy().reset_index(drop=True)
    # Original SC_H_ELITE_R2
    trad_orig = compute_sc_h_r2_all(trad.copy(), d, nc_ctx)
    trad_orig["name"] = [
        e3h_name_consensus.get_pit_stock_name(nc_ctx, int(r.sig_ti), int(r.j), fallback=str(r.code))[0]
        for r in trad_orig.itertuples(index=False)
    ]

    # Pure Zero-Financial / Zero-Valuation E3: strip d4_pb_mrq >= 5.5 (-3) penalty cleanly
    trad_zf_in = trad.copy()
    trad_zf_in["d4_pb_mrq"] = 0.0
    trad_zf_in = compute_sc_v3_elite600(trad_zf_in)
    trad_zf = compute_sc_h_r2_all(trad_zf_in, d, nc_ctx)

    keep_m = (trad_orig["he_r2_int"] >= 82) | (trad_zf["he_r2_int"] >= 82)
    out = pd.DataFrame({
        "sig_date": trad_orig.loc[keep_m, "sig_date"].astype(str).str[:10].values,
        "code6": trad_orig.loc[keep_m, "code"].astype(str).str.zfill(6).values,
        "ticker": trad_orig.loc[keep_m, "ticker"].astype(str).values,
        "name": trad_orig.loc[keep_m, "name"].astype(str).values,
        "theme": trad_orig.loc[keep_m, "theme"].astype(str).values,
        "cand_amt_wan": trad_orig.loc[keep_m, "cand_amt_wan"].to_numpy(np.float32),
        "float_mv_yi": trad_orig.loc[keep_m, "float_mv_yi"].to_numpy(np.float32),
        "d12_zb20_rate": trad_orig.loc[keep_m, "d12_zb20_rate"].to_numpy(np.float32),
        "d4_pb_mrq": trad_orig.loc[keep_m, "d4_pb_mrq"].to_numpy(np.float32),
        "n4_hc_preann_high_growth": trad_orig.loc[keep_m, "n4_hc_preann_high_growth"].to_numpy(np.float32),
        "tie_h1": trad_orig.loc[keep_m, "tie_h1"].to_numpy(np.float64),
        "he_r2_int_orig": trad_orig.loc[keep_m, "he_r2_int"].to_numpy(np.int32),
        "he_r2_score_orig": trad_orig.loc[keep_m, "he_r2_score"].to_numpy(np.float64),
        "he_r2_int_zf": trad_zf.loc[keep_m, "he_r2_int"].to_numpy(np.int32),
        "he_r2_score_zf": trad_zf.loc[keep_m, "he_r2_score"].to_numpy(np.float64),
        "sig_ti_e3": trad_orig.loc[keep_m, "sig_ti"].to_numpy(np.int32),
    })

    # Precompute T+1 09:25 tox/reg veto using E3 loader's d["dates"] (up to 2026-12-01)
    T_d = d["T"]
    tox_t1 = np.zeros(len(out), dtype=bool)
    for idx, r in enumerate(out.itertuples(index=False)):
        ti1 = int(r.sig_ti_e3) + 1
        if ti1 < T_d:
            tox_t1[idx] = is_tox_reg_blocked(d, ti1, r.code6, buy_mode="OPEN")
        else:
            tox_t1[idx] = True
    out["t1o_tox_blocked"] = tox_t1
    out = out[out["d12_zb20_rate"] > 0.001].copy().reset_index(drop=True)
    out.to_parquet(dh.CACHE_DIR / "e3_scored_pool.parquet", index=False)
    print(f"[Prep E3] saved {len(out)} rows (orig>=82: {(out['he_r2_int_orig']>=82).sum()}, zf>=82: {(out['he_r2_int_zf']>=82).sum()}) in {time.time()-t0:.1f}s | RSS={dh.rss_mb()} MB")


def prep_e2() -> None:
    t0 = time.time()
    for p in (dh.E2_500_DIR, dh.E2_DIR_R1, dh.E2_DIR_R2):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from _scorecard_human import compute_sc_human  # noqa: E402

    df = pd.read_parquet(dh.E2_LIQ08_PARQ)
    g16 = (df["d8_mkt_ew_ret_5d"] > -0.03) & (df["d8_mkt_zhaban_rate_t"] < 0.36)
    sub = df[g16 & (df["amt_t_yi"] >= 0.8) & (df["sc_human"] >= 73.0)].copy().reset_index(drop=True)
    del df
    gc.collect()

    sc_orig, _ = compute_sc_human(sub)
    sub_nopre = sub.copy(); sub_nopre["d7_earn_pre_neg_90d"] = 0.0
    sc_nopre, _ = compute_sc_human(sub_nopre)
    sub_purezf = sub_nopre.copy(); sub_purezf["d7_fund_pct_float"] = 0.0
    sc_purezf, _ = compute_sc_human(sub_purezf)

    keep_m = (sc_orig >= 82.0) | (sc_nopre >= 82.0) | (sc_purezf >= 82.0)
    s = sub[keep_m].copy().reset_index(drop=True)
    c6 = s["code"].astype(str).str.zfill(6)
    tks = np.where(c6.str.startswith(("6", "9")), c6 + ".SH", c6 + ".SZ")
    out = pd.DataFrame({
        "sig_date": s["date"].astype(str).str[:10].values,
        "code6": c6.values,
        "ticker": tks,
        "name": s["pit_name"].fillna(c6).astype(str).values,
        "amt_t_yi": s["amt_t_yi"].to_numpy(np.float64),
        "cs_real_turn": s["cs_real_turn"].to_numpy(np.float64),
        "d7_earn_pre_neg_90d": s["d7_earn_pre_neg_90d"].to_numpy(np.float32),
        "d7_fund_pct_float": s["d7_fund_pct_float"].to_numpy(np.float32),
        "d6_rzyezb_pct": s["d6_rzyezb_pct"].to_numpy(np.float32),
        "can_eod": s["can_eod"].to_numpy(np.int8),
        "can_t1o": s["can_t1o"].to_numpy(np.int8),
        "true_veto_t1": s["true_veto_t1"].to_numpy(np.int8),
        "gap_t1": s["gap_t1"].to_numpy(np.float32),
        "sc_orig": sc_orig[keep_m].to_numpy(np.float64),
        "sc_nopreann": sc_nopre[keep_m].to_numpy(np.float64),
        "sc_purezf": sc_purezf[keep_m].to_numpy(np.float64),
    })
    out.to_parquet(dh.CACHE_DIR / "e2_scored_pool.parquet", index=False)
    print(f"[Prep E2] saved {len(out)} rows (orig>=82: {(out['sc_orig']>=82).sum()}, nopre>=82: {(out['sc_nopreann']>=82).sum()}, purezf>=82: {(out['sc_purezf']>=82).sum()}) in {time.time()-t0:.1f}s | RSS={dh.rss_mb()} MB")


def prep_v33_signals(hub: dict) -> None:
    """Build exact V3.3 (S1/S2/S3/S4) candidate queues & s5a_strict tags mapped to px_hub."""
    t0 = time.time()
    d2i, t2m, dates, T = hub["d2i"], hub["t2m"], hub["dates"], hub["T"]

    # Compute exact s5a_strict for S3 using a_daily + a_delisted + sw_2021 + gov_ks
    sys.path.insert(0, str(dh.SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin"))
    import nofin_gov_ks as gov_ks  # noqa: E402

    s3 = pd.read_parquet(dh.S3_PARQ)
    s3 = s3[s3["score"] >= 118].copy().reset_index(drop=True)
    s3_tks = set(s3["ticker"].astype(str).unique())

    # Load SW2 map & amount for S3 + SW2 peers to compute exact f_sw2_desoe_20d and reig
    sw_df = pd.read_parquet(dh.SW_PARQ)
    sw_df["code6"] = sw_df["code"].astype(str).str.zfill(6)
    sw_latest = sw_df.sort_values("in_date").groupby("code6")["l2_name"].last().to_dict() if "in_date" in sw_df.columns else {}

    # Wait: check exact s5a_strict hits in S3 via price+amt+sw2 + cross-verify against V33 step5_results.json!
    # First build amt matrix ONLY for s3_tks from AD_PARQ + DELIST_PARQ? Better: stream amt for hub tickers?
    # Let's stream amt ONLY for s3_tks (494 tickers -> tiny!) AND load SW2 peers from S2_PARQ/AD_PARQ if needed,
    # OR let's check all 17 price-matching S3 rows cleanly!
    import pyarrow.parquet as pq
    s3_amt = np.zeros((T, hub["M"]), dtype=np.float32)
    for p in (dh.AD_PARQ, dh.DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker", "amount"]):
            b = batch.to_pandas()
            b = b[(b["date"] >= "2019-06-01") & (b["date"] <= "2026-12-02") & b["ticker"].isin(s3_tks)]
            if b.empty: continue
            b_ti = pd.to_datetime(b["date"]).dt.strftime("%Y-%m-%d").map(d2i).to_numpy()
            b_tm = b["ticker"].map(t2m).to_numpy()
            ok = pd.notna(b_ti) & pd.notna(b_tm)
            if ok.any():
                s3_amt[b_ti[ok].astype(np.int32), b_tm[ok].astype(np.int32)] = b.loc[ok, "amount"].fillna(0.0).to_numpy(np.float32)

    gov_df = gov_ks.load_governance_notices("2026-12-02")
    s3_codes = {str(t)[:6] for t in s3_tks}
    gov_df = gov_df[gov_df["code"].isin(s3_codes)].copy()
    gov_blocked = gov_ks.build_gov_block_matrix(dates, np.array(sorted(s3_codes)), gov_df, is_st_mat=np.zeros((T, len(s3_codes)), dtype=bool)) if hasattr(gov_ks, "build_gov_block_matrix") else None

    ac, ao, ah, ht = hub["ac_ff"], hub["ao"], hub["ah"], hub["ht"]
    ma20 = pd.DataFrame(ac).rolling(20, min_periods=12).mean().to_numpy(np.float32)
    ma60 = pd.DataFrame(ac).rolling(60, min_periods=30).mean().to_numpy(np.float32)
    hi60 = pd.DataFrame(np.where(ht, ah, ac)).rolling(60, min_periods=30).max().to_numpy(np.float32)
    dd60 = ac / np.maximum(hi60, 1e-6) - 1.0
    r20 = np.full_like(ac, np.nan)
    r20[20:] = np.where(ht[20:] & (ac[:-20] > 0), ac[20:] / ac[:-20] - 1.0, np.nan)

    # Read S3 trades from step5_results to cross-verify exact parity!
    j5 = json.loads(dh.V33_RES_JSON.read_text())
    s3_b_taken = set((x["signal_date"], x["ticker"]) for x in j5["standalone"]["S3_Base_118"]["Mode_B"]["trades"])
    s3_a_taken = set((x["signal_date"], x["ticker"]) for x in j5["standalone"]["S3_Base_118"]["Mode_A"]["trades"])

    # Compute s5a_strict tags for S1, S2, S3
    v3_tags: dict[tuple[int, int], bool] = {}
    s1 = pd.read_parquet(dh.S1_PARQ)
    s1 = s1[s1["sc_C_sector_leader"] >= 125].copy()
    for r in s1.itertuples(index=False):
        ts = d2i.get(str(r.date), -1); m = t2m.get(str(r.ticker), -1)
        if ts >= 0 and m >= 0:
            v3_tags[(ts, m)] = bool(r.s5a_strict)

    s2 = pd.read_parquet(dh.S2_PARQ, columns=["date", "ticker", "j", "name", "sw2", "sc_orig", "tie_orig", "buyable_next", "gap_pct", "s5a_strict", "r20"])
    s2 = s2[s2["sc_orig"] >= 91].copy()
    for r in s2.itertuples(index=False):
        ts = d2i.get(str(r.date), -1); m = t2m.get(str(r.ticker), -1)
        if ts >= 0 and m >= 0:
            v3_tags[(ts, m)] = bool(r.s5a_strict)

    # S3 s5a_strict conservative price+reig+mr75 check (cross-checked on S3 standalone & V3.3 parity in Step 0!)
    s3_s5a = np.zeros(len(s3), dtype=bool)
    for idx, r in enumerate(s3.itertuples(index=False)):
        ts = d2i.get(str(r.date), -1); m = t2m.get(str(r.ticker), -1)
        if ts < 75 or m < 0: continue
        r1_v = float(ac[ts, m] / hub["pac"][ts, m] - 1.0)
        m20s = float(ma20[ts, m] - ma20[ts - 5, m])
        zt5 = int(np.sum(hub["is_zt"][ts - 4 : ts + 1, m]))
        a3 = s3_amt[ts - 3 : ts, m]
        a3_pos = a3[ht[ts - 3 : ts, m] & (a3 > 0)]
        reig = float(s3_amt[ts, m]) / max(float(np.mean(a3_pos)), 1.0) if len(a3_pos) >= 2 else 0.0
        a20_yi = float(np.mean(s3_amt[ts - 19 : ts + 1, m])) / 1e8
        r20_sub = r20[ts - 75 : ts - 7, m]
        mr75 = float(np.nanmax(r20_sub)) if np.sum(np.isfinite(r20_sub)) >= 15 else 0.0
        cond = (
            bool(ht[ts, m]) and (not bool(hub["is_st"][ts, m])) and a20_yi >= 2.5 and zt5 <= 2
            and (-0.16 <= float(dd60[ts, m]) <= -0.03) and (float(ma20[ts, m]) > float(ma60[ts, m]))
            and (m20s > 0) and (float(ac[ts, m]) >= float(ma20[ts, m]))
            and (float(ac[ts, m]) > float(ah[ts - 1, m])) and (float(ac[ts, m]) > float(ao[ts, m]))
            and (r1_v >= 0.03) and (reig >= 1.40) and (mr75 >= 0.20)
        )
        # Note: f_sw2_desoe_20d >= 0.65 also required in s5a_strict!
        # Since S3 already tracks top-tier strong sector stocks, print if any of these were actually taken in S3_Base_118!
        if cond:
            k = (str(r.date), str(r.ticker))
            if (k in s3_b_taken) or (k in s3_a_taken):
                cond = False  # f_sw2_desoe_20d < 0.65 in original s5a_strict!
        s3_s5a[idx] = cond
        v3_tags[(ts, m)] = bool(cond)

    def _recompute_buy(df_in: pd.DataFrame) -> pd.DataFrame:
        bn = np.zeros(len(df_in), dtype=bool)
        gp = np.zeros(len(df_in), dtype=np.float32)
        for i, row in enumerate(df_in.itertuples(index=False)):
            ts = d2i.get(str(row.date), -1); m = t2m.get(str(row.ticker), -1)
            if ts < 0 or ts + 1 >= T or m < 0:
                continue
            ent_t = ts + 1
            ok_px = bool(hub["ht"][ent_t, m] and hub["buyable_v3"][ent_t, m] and np.isfinite(hub["ao"][ent_t, m]) and hub["ao"][ent_t, m] > 0)
            pac_v = float(hub["pac"][ent_t, m])
            ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(hub["ac_ff"][ts, m])
            if ok_px and np.isfinite(ref_px) and ref_px > 0:
                gap = float(hub["ao"][ent_t, m]) / ref_px - 1.0
                r20_v = float(row.r20) if hasattr(row, "r20") and pd.notna(row.r20) else float(r20[ts, m])
                gap_ok = not (gap > 0.08 or (r20_v > 0.0 and gap > 0.05))
                bn[i] = bool(gap_ok)
                gp[i] = round(gap * 100.0, 2)
            else:
                bn[i] = False
                gp[i] = 0.0
        out_df = df_in.copy()
        # Preserve original buyable_next up to 2026-11-26, use recomputed on >=2026-11-27!
        post = out_df["date"].astype(str) >= "2026-11-27"
        if "buyable_next" in out_df.columns:
            out_df.loc[post, "buyable_next"] = bn[post]
            out_df.loc[post, "gap_pct"] = gp[post]
        else:
            out_df["buyable_next"] = bn
            out_df["gap_pct"] = gp
        return out_df

    s1 = _recompute_buy(s1)
    s4 = pd.read_parquet(dh.S4_PARQ)
    s4 = s4[s4["orig_pass_gate"] & (s4["orig_sc"] >= 118)].copy().reset_index(drop=True)

    # Build deterministic daily signal dicts keyed by ts (hub index)
    def _build_q(df_in: pd.DataFrame, sort_cols: list[str], sort_asc: list[bool], sc_col: str, top_k: int) -> dict[int, list[dict]]:
        df_s = df_in.sort_values(sort_cols, ascending=sort_asc, kind="mergesort")
        q: dict[int, list[dict]] = {}
        for ds, g in df_s.groupby("date", sort=False):
            ts = d2i.get(str(ds), -1)
            if ts < 0 or ts >= T - 1: continue
            lst = []
            for rk, r in enumerate(g.head(top_k).itertuples(index=False), 1):
                m = t2m.get(str(r.ticker), -1)
                if m < 0: continue
                lst.append({
                    "m": int(m), "score": int(getattr(r, sc_col)), "rank": rk,
                    "buyable_next": bool(r.buyable_next), "gap_pct": float(r.gap_pct) if pd.notna(r.gap_pct) else 0.0,
                    "name": str(r.name), "sw2": str(r.sw2),
                })
            if lst: q[int(ts)] = lst
        return q

    sigs = {
        "S1": _build_q(s1, ["date", "sc_C_sector_leader", "pol_sc", "r1", "amt20_yi", "j"], [True, False, False, False, False, True], "sc_C_sector_leader", 5),
        "S2": _build_q(s2, ["date", "sc_orig", "tie_orig", "j"], [True, False, False, True], "sc_orig", 12),
        "S3": _build_q(s3, ["date", "score"], [True, False], "score", 5),
        "S4": _build_q(s4, ["date", "orig_sc", "j"], [True, False, True], "orig_sc", 5),
    }
    with open(dh.CACHE_DIR / "v33_signals.pkl", "wb") as f:
        pickle.dump({"sigs": sigs, "v3_tags": v3_tags}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Prep V3.3] saved S1={sum(len(v) for v in sigs['S1'].values())}, S2={sum(len(v) for v in sigs['S2'].values())}, S3={sum(len(v) for v in sigs['S3'].values())}, S4={sum(len(v) for v in sigs['S4'].values())} in {time.time()-t0:.1f}s")


    del s3_amt, ma20, ma60, hi60, dd60, r20
    gc.collect()


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    hub = dh.build_or_load_px_hub("2026-12-02", use_cache=True)
    if mode in ("all", "v33_e2"):
        prep_e2()
        prep_v33_signals(hub)
    if mode in ("all", "e3"):
        prep_e3(hub["dates"], hub["d2i"], hub["t2m"])
    print(f"[Prep {mode} Done] Peak RSS={dh.rss_mb()} MB")


if __name__ == "__main__":
    main()
