#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_ten_strategy_assets.py
Build clean, strictly PIT, 100% reproducible local caches for the 10-strategy
forward mirror, pairwise collision PK, and master fusion verification suite.
Zero yfinance (D12). Zero 2016-2020. Read-only on all upstream/production files.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

V23_CACHE_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202/cache_v23_baseline"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
FG_DIR = SIM / "backtests_astock/v22_fangong_scorecard_20261201"
E3_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
E3_R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus"
E3_R2_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_r2"
E2_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
E2_R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
E2_R2_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_r2"

for _p in (P3_V22_DIR, E3_500_DIR, E3_R1_DIR, E3_R2_DIR, E2_500_DIR, E2_R1_DIR, E2_R2_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _v22_engine as v22  # noqa: E402
import step2_truncation_proof as v22_trunc  # noqa: E402
import e3v3_loader  # noqa: E402
e3v3_loader.CACHE_DIR = E3_R1_DIR / "_cache"
import e3h_name_consensus  # noqa: E402
e3h_name_consensus.CACHE_DIR = E3_R1_DIR / "_cache"
from e3v3_scorecards import attach_eco_flags  # noqa: E402
from e3h_r2_scorecards import compute_sc_h_r2_all  # noqa: E402
from e3h_r2_exits import simulate_exit_vec  # noqa: E402
from e3v3_eval import select_s1_trades  # noqa: E402
from _hub_500vec import load_price_hub  # noqa: E402
from _build_r2_pools import build_liq08_r2  # noqa: E402
from _eval_helpers_r2 import extract_trades_cd  # noqa: E402


EXPECTED_TAPE17 = [
    "2022-03-16", "2022-04-27", "2022-10-12", "2022-11-01", "2022-11-29",
    "2023-07-25", "2023-12-28", "2024-02-08", "2024-02-29", "2024-04-17",
    "2024-07-31", "2024-09-24", "2024-10-14", "2024-11-05", "2025-01-14",
    "2026-04-08", "2026-11-04",
]


def _build_compact_px(d: dict[str, Any], codes_needed: set[str], lo_dt: str, hi_dt: str) -> dict[str, Any]:
    """Slice lightweight price & tradability matrices from `e3v3_loader` PIT data."""
    dates_all = np.array([str(x)[:10] for x in d["dates"]], dtype="<U10")
    mask_t = (dates_all >= lo_dt) & (dates_all <= hi_dt)
    ti_arr = np.flatnonzero(mask_t)
    cal = dates_all[ti_arr].tolist()
    d2i = {dt: i for i, dt in enumerate(cal)}

    c2j_d = d["c2j"]
    valid_codes = sorted(c for c in codes_needed if c in c2j_d)
    j_arr = np.array([c2j_d[c] for c in valid_codes], dtype=np.int32)
    c2j = {c: i for i, c in enumerate(valid_codes)}

    def _sl(key: str, dtype=np.float32):
        return np.asarray(d[key][np.ix_(ti_arr, j_arr)], dtype=dtype)

    ao = _sl("adj_open", np.float32)
    ah = _sl("adj_high", np.float32)
    al = _sl("adj_low", np.float32)
    ac = _sl("adj_close", np.float32)
    pac = _sl("prev_adj_c", np.float32)
    oraw = _sl("open_raw", np.float32)
    hraw = _sl("high_raw", np.float32)
    lraw = _sl("low_raw", np.float32)
    craw = _sl("close_raw", np.float32)
    dt_px = _sl("dt_px", np.float32)
    zt_px = _sl("zt_px", np.float32)
    ht = _sl("has_trade", bool)
    isst = _sl("is_st", bool)
    is_zt = _sl("is_zt", bool)
    is_ldt = _sl("is_locked_dt", bool)
    is_20 = _sl("is_20_mat", bool)
    is_30_row = np.asarray(d["is_30_mat"][0, j_arr], dtype=bool)
    is_30 = np.broadcast_to(is_30_row[None, :], (len(cal), len(valid_codes)))

    eff_lim = np.where(is_30, 0.30, np.where(is_20, 0.20, np.where(isst, 0.05, 0.10))).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
        cl_ret = np.where(ht & (pac > 0), ac / pac - 1.0, np.nan).astype(np.float32)

    one_dt = ht & (np.abs(hraw - lraw) <= np.maximum(hraw * 1e-4, 1e-4)) & (op_ret <= -eff_lim + 0.0025)
    at_dt_open = np.isfinite(dt_px) & np.isfinite(oraw) & (oraw <= dt_px + 0.01)
    sell_open = ht & (~one_dt) & (~at_dt_open) & (op_ret > -eff_lim + 0.0025) & np.isfinite(ao) & (ao > 0)

    at_dt_close = np.isfinite(dt_px) & np.isfinite(craw) & (craw <= dt_px + 0.01)
    sell_close = ht & (~is_ldt) & (~at_dt_close) & (cl_ret > -eff_lim + 0.0025) & np.isfinite(ac) & (ac > 0)

    one_zt = ht & (np.abs(hraw - lraw) <= np.maximum(hraw * 1e-4, 1e-4)) & (op_ret >= eff_lim - 0.0025)
    at_zt_open = np.isfinite(zt_px) & np.isfinite(oraw) & (oraw >= zt_px - 0.01)
    buy_open = ht & (~isst) & (~one_zt) & (~at_zt_open) & np.isfinite(ao) & (ao > 0)

    ac_ff = pd.DataFrame(np.where(ht & np.isfinite(ac) & (ac > 0), ac, np.nan)).ffill().to_numpy(np.float32)

    c300 = np.asarray(d["csi300_c"][ti_arr], dtype=np.float64)
    c1k = np.asarray(d["csi1000_c"][ti_arr], dtype=np.float64)
    c300_prev = np.asarray(d["csi300_c"][np.maximum(ti_arr - 1, 0)], dtype=np.float64)
    c1k_prev = np.asarray(d["csi1000_c"][np.maximum(ti_arr - 1, 0)], dtype=np.float64)
    csi300_ret = np.where(ti_arr > 0, c300 / np.maximum(c300_prev, 1e-12) - 1.0, 0.0)
    csi1000_ret = np.where(ti_arr > 0, c1k / np.maximum(c1k_prev, 1e-12) - 1.0, 0.0)
    if len(cal) > 0 and cal[0] == "2020-08-24":
        csi300_ret[0] = 0.0
        csi1000_ret[0] = 0.0

    return {
        "cal": cal, "d2i": d2i, "codes": valid_codes, "c2j": c2j,
        "ao": ao, "ah": ah, "al": al, "ac": ac, "ac_ff": ac_ff, "pac": pac,
        "ht": ht, "isst": isst, "is_zt": is_zt, "is_ldt": is_ldt,
        "sell_open": sell_open, "sell_close": sell_close, "buy_open": buy_open,
        "csi300_ret": csi300_ret, "csi1000_ret": csi1000_ret,
    }


def _build_fangong_waves(d: dict[str, Any], max_dt: str = "2026-11-16", fee_rt: float = 0.0030) -> pd.DataFrame:
    """Build exact Top-3 equal-weight Fangong (jiushi) standalone wave pool strictly <= max_dt."""
    w2 = pd.read_parquet(FG_DIR / "data/w2_winner_scores.parquet")
    sub = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_tape17"])].copy()
    sub["t0_date"] = sub["t0_date"].astype(str).str[:10]
    sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
    sub = sub[sub["buy_date"] <= max_dt].drop_duplicates(["t0_date", "code6"]).copy()

    dates = [str(x)[:10] for x in d["dates"]]
    d2i = d["d2i"]
    c2j = d["c2j"]
    max_ti = d2i[max_dt] if max_dt in d2i else (len(dates) - 1)

    rows = []
    for t0 in EXPECTED_TAPE17:
        g = sub[sub["t0_date"] == t0].copy()
        if g.empty:
            continue
        bdt = str(g["buy_date"].iloc[0])
        if bdt > max_dt or bdt not in d2i:
            continue
        i1 = d2i[bdt]
        g["j"] = g["code6"].astype(str).str.zfill(6).map(c2j)
        g = g[g["j"].notna()].copy()
        if g.empty:
            continue
        jj = g["j"].astype(int).to_numpy()
        ao1, pac1 = d["adj_open"][i1, jj], d["prev_adj_c"][i1, jj]
        ah1, al1 = d["adj_high"][i1, jj], d["adj_low"][i1, jj]
        op_r = ao1 / pac1 - 1.0
        is20 = d["is_20_mat"][i1, jj]
        is30 = d["is_30_mat"][0, jj]
        st = d["is_st"][i1, jj]
        lim = np.where(is30, 0.30, np.where(is20, 0.20, np.where(st, 0.05, 0.10)))
        one_zt = (np.abs(ah1 - al1) <= np.maximum(ah1 * 1e-4, 1e-4)) & (op_r >= lim - 0.003)
        ok = d["has_trade"][i1, jj] & (~st) & (~one_zt) & np.isfinite(op_r) & (op_r < lim - 0.003) & (op_r >= -0.08) & (op_r <= 0.08) & (ao1 > 0)
        g = g[ok].sort_values(["M4_PureTape_Integer", "ticker"], ascending=[False, True]).head(3)
        if g.empty:
            continue

        legs = []
        for r in g.itertuples(index=False):
            j = int(r.j)
            c6 = str(r.code6).zfill(6)
            p_in = float(d["adj_open"][i1, j])
            t_tgt = min(i1 + 5, max_ti)
            ei = None
            for tk in range(t_tgt, min(t_tgt + 10, max_ti + 1)):
                if not d["has_trade"][tk, j]:
                    continue
                pac_tk = float(d["prev_adj_c"][tk, j])
                ac_tk = float(d["adj_close"][tk, j])
                lim_tk = 0.30 if d["is_30_mat"][0, j] else (0.20 if d["is_20_mat"][tk, j] else (0.05 if d["is_st"][tk, j] else 0.10))
                if pac_tk > 0 and ac_tk > 0 and (ac_tk / pac_tk - 1.0) > (-lim_tk + 0.0025):
                    ei = tk
                    break
            if ei is None:
                for tk in range(max_ti, i1, -1):
                    if d["has_trade"][tk, j] and np.isfinite(d["adj_close"][tk, j]) and d["adj_close"][tk, j] > 0:
                        ei = tk
                        break
            if ei is None:
                ei = min(i1 + 1, max_ti)
            p_out = float(d["adj_close"][ei, j])
            # daily closing prices from i1 to ei
            seg_px = []
            prev_p = p_in
            for tk in range(i1, ei + 1):
                if tk < ei:
                    cp = float(d["adj_close"][tk, j]) if (d["has_trade"][tk, j] and np.isfinite(d["adj_close"][tk, j]) and d["adj_close"][tk, j] > 0) else prev_p
                else:
                    cp = p_out
                seg_px.append((dates[tk], cp / prev_p * ((1.0 - fee_rt) if tk == ei else 1.0)))
                prev_p = cp
            legs.append({
                "code6": c6, "name": str(r.name), "ei": int(ei), "exit_date": dates[ei],
                "exit_hhmm": 1500, "p_in": p_in, "p_out": p_out,
                "net_ret": float((p_out / p_in) * (1.0 - fee_rt) - 1.0),
                "seg_px": seg_px,
            })

        # Combine equal-weight legs daily MTM
        max_ei = max(lg["ei"] for lg in legs)
        k = len(legs)
        leg_curves = []
        for lg in legs:
            v_cur = 1.0 / k
            mp = {dt: m for dt, m in lg["seg_px"]}
            c_dict = {}
            for tk in range(i1, max_ei + 1):
                dt_k = dates[tk]
                if tk <= lg["ei"]:
                    v_cur *= mp.get(dt_k, 1.0)
                c_dict[dt_k] = v_cur
            leg_curves.append(c_dict)

        p_prev = 1.0
        mtm_pairs = []
        for tk in range(i1, max_ei + 1):
            dt_k = dates[tk]
            p_cur = sum(c_dict[dt_k] for c_dict in leg_curves)
            mtm_pairs.append([dt_k, p_cur / p_prev])
            p_prev = p_cur

        rows.append({
            "t0_date": t0,
            "buy_date": bdt,
            "buy_hhmm": 925,
            "exit_date": dates[max_ei],
            "exit_hhmm": 1500,
            "code6": "|".join(lg["code6"] for lg in legs),
            "name": "|".join(lg["name"] for lg in legs),
            "strategy": "jiushi",
            "tier": "jiushi",
            "score": float(g["M4_PureTape_Integer"].mean()),
            "net_ret": float(p_prev - 1.0),
            "legs_json": json.dumps([{kk: vv for kk, vv in lg.items() if kk != "seg_px"} for lg in legs], ensure_ascii=False),
            "mtm_pairs_json": json.dumps(mtm_pairs),
        })
    return pd.DataFrame(rows)


def _extract_e3_pool(end_cutoff: str) -> pd.DataFrame:
    d = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff=end_cutoff, use_cache=True)
    nc_ctx = e3h_name_consensus.build_name_consensus_ctx(d, end_cutoff=end_cutoff)
    if end_cutoff == "2026-12-01":
        df_w = pd.read_parquet(E3_500_DIR / "_cache/wide_20cm_600vec.parquet")
        pre60 = (df_w["cand_amt_wan"] >= 6000.0) & (df_w["float_mv_yi"] <= 90.0) & (df_w["ret1_sig"].between(0.03, 0.18)) & (df_w["r5_prev"] <= 0.20) & ((df_w["vol_ma20_ratio"] >= 1.2) | (df_w["vol_prev_ratio"] >= 1.2))
        df_pre = attach_eco_flags(df_w[pre60].copy(), d)
        del df_w
    else:
        from e3v3_factors_base import build_base_factor_context, enrich_base_286
        from e3v3_factors_500 import build_500vec_context, enrich_500plus
        from e3v3_pool import compute_v2_sc_b, extract_wide_20cm_pool
        bctx = build_base_factor_context(d, end_cutoff=end_cutoff)
        ctx500 = build_500vec_context(d, bctx, end_cutoff=end_cutoff)
        raw = extract_wide_20cm_pool(d, lo_date="2020-08-24", hi_date=end_cutoff, min_ret=0.015, min_vol=1.05)
        enr_b, dims_b = enrich_base_286(raw, d, bctx)
        enr_b = compute_v2_sc_b(enr_b)
        enr, _ = enrich_500plus(enr_b, dims_b, d, bctx, ctx500)
        pre60 = (enr["cand_amt_wan"] >= 6000.0) & (enr["float_mv_yi"] <= 90.0) & (enr["ret1_sig"].between(0.03, 0.18)) & (enr["r5_prev"] <= 0.20) & ((enr["vol_ma20_ratio"] >= 1.2) | (enr["vol_prev_ratio"] >= 1.2))
        df_pre = attach_eco_flags(enr[pre60].copy(), d)

    trad60 = compute_sc_h_r2_all(df_pre[df_pre["eco_r10_pass"]].copy(), d, nc_ctx)
    trad60["name"] = [e3h_name_consensus.get_pit_stock_name(nc_ctx, int(r.sig_ti), int(r.j), fallback=str(r.code))[0] for r in trad60.itertuples(index=False)]
    trad60["g_best"], trad60["ex_best"], trad60["rsn_best"] = simulate_exit_vec(trad60, d, "X16_TP30_T16_60_EXT2", "EOD")
    cand = trad60[(trad60["he_r2_int"] >= 82) & (trad60["d12_zb20_rate"] > 0.001) & trad60["eco_r10_pass"]].copy()
    cand = cand[np.isfinite(cand["g_best"]) & (cand["ex_best"] > cand["buy_ti"])].copy()
    cand["code6"] = cand["code"].astype(str).str.zfill(6)
    cand["buy_date"] = cand["buy_date"].astype(str).str[:10]
    cand["exit_date"] = cand["ex_best"].astype(int).map(lambda x: str(d["dates"][x])[:10])
    cand["buy_hhmm"] = 1455
    cand["exit_hhmm"] = np.where(cand["rsn_best"].astype(str).str.startswith("TP"), 1430, 1500)
    cand["strategy"] = "E3"
    cand["score"] = cand["he_r2_score"].astype(float)
    cand["score_int"] = cand["he_r2_int"].astype(int)
    cand["gross_ret"] = cand["g_best"].astype(float)
    cand["exit_rsn"] = cand["rsn_best"].astype(str)
    cand["tie_val"] = cand["tie_h1"].astype(float)
    cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name", "strategy", "score_int", "score", "tie_val", "gross_ret", "exit_rsn", "cand_amt_wan", "float_mv_yi", "theme"]
    return cand[cols].sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)


def _extract_e2_pool(end_cutoff: str, use_cache: bool) -> pd.DataFrame:
    hub = load_price_hub(end_cutoff=end_cutoff)
    hd = hub["d"]
    liq, _, _ = build_liq08_r2(end_cutoff=end_cutoff, use_cache=use_cache, hub=hub, rules=["TP16_F8_D7"])
    g16 = (liq["d8_mkt_ew_ret_5d"] > -0.03) & (liq["d8_mkt_zhaban_rate_t"] < 0.36)
    cand = liq[g16 & (liq["amt_t_yi"] >= 0.8) & (liq["sc_human"] >= 82.0)].copy()
    cand = cand[cand["TP16_F8_D7_ex"] >= 0].copy()
    cand["code6"] = cand["code"].astype(str).str.zfill(6)
    cand["buy_date"] = cand["date"].astype(str).str[:10]
    cand["exit_date"] = cand["TP16_F8_D7_ex"].astype(int).map(lambda x: str(hd["dates"][x])[:10])
    cand = cand[cand["exit_date"] > cand["buy_date"]].copy()
    cand["buy_hhmm"] = 1455
    cand["exit_hhmm"] = np.where(cand["TP16_F8_D7_rsn"].astype(str).str.startswith("TP"), 1430, 1500)
    cand["strategy"] = "E2"
    cand["name"] = cand["pit_name"].fillna("").astype(str)
    cand["score_int"] = cand["sc_human"].round().astype(int)
    cand["score"] = cand["sc_human"].astype(float) + 1e-6 * np.clip(cand["amt_t_yi"].fillna(0.0).to_numpy(float), 0.0, 1000.0)
    cand["tie_val"] = cand["amt_t_yi"].astype(float)
    cand["gross_ret"] = cand["TP16_F8_D7_ret"].astype(float)
    cand["exit_rsn"] = cand["TP16_F8_D7_rsn"].astype(str)
    cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name", "strategy", "score_int", "score", "tie_val", "gross_ret", "exit_rsn", "amt_t_yi", "cs_real_turn"]
    return cand[cols].sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)


def _extract_v23_pools(d: dict[str, Any], max_dt: str, is_trunc: bool = False) -> dict[str, Any]:
    with open(f"{v22.RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cb_full = pickle.load(f)
    if not is_trunc:
        reg = pd.read_parquet(f"{v22.RD049}/_cache/rd049_daily_regime_pit.parquet")
        reg_idx = v22.cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
        dirA_raw = pd.read_parquet(f"{v22.P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
        with open(P3_V22_DIR / "_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
            raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]
        c_v22 = v22.apply_v22_modifications(cb_full, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    else:
        reg_trunc = v22_trunc.s0.build_regime_table(end_cutoff=max_dt)
        reg_idx = v22.cm49.build_2d_states(reg_trunc, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
        cb_tr = v22_trunc.build_trunc_master_cache(cb_full)
        dirA_tr = v22_trunc.build_trunc_dira_raw(cb_tr["cal_5y"])
        with open(P3_V22_DIR / "_cache/v22_dirb_ledgers_trunc2024.pkl", "rb") as f:
            raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]
        c_v22 = v22.apply_v22_modifications(cb_tr, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_tr)

    cal_5y = [str(x)[:10] for x in c_v22["cal_5y"]]
    d2i_5y = {dt: i for i, dt in enumerate(cal_5y)}

    def _convert_pool_rows(df_in: pd.DataFrame, fm: str) -> pd.DataFrame:
        rows = []
        for r in df_in.itertuples(index=False):
            segs = getattr(r, "mtm_use", None)
            mtm_pairs = [[cal_5y[int(ti)], float(m)] for ti, m in segs if 0 <= int(ti) < len(cal_5y)] if segs else []
            rows.append({
                "buy_date": str(r.buy_date)[:10],
                "buy_hhmm": int(r.buy_hhmm),
                "exit_date": str(r.exit_date)[:10],
                "exit_hhmm": int(r.exit_hhmm),
                "code6": str(r.code).zfill(6),
                "name": str(getattr(r, "name", "")),
                "strategy": str(r.strategy),
                "tier": str(r.tier),
                "score": float(r.score),
                "net_ret": float(r.net_ret),
                "is_untrig": bool(getattr(r, "is_untrig", False)),
                "mtm_pairs_json": json.dumps(mtm_pairs),
            })
        return pd.DataFrame(rows)

    pools_by_fee = {}
    for fm in ("030", "050", "080"):
        pool6, ut_df = v22.eng.build_bundle_pools(c_v22, v22.CFG_V21, fee_mode=fm)
        ep45 = v22.prepare_4to5_pool(raw45, "Pos5", fm, cal_5y, "4to5_SJ114_7f_DtDefer")
        fg_df = _build_fangong_waves(d, max_dt=cal_5y[-1], fee_rt=float(fm) / 10000.0)
        pools_by_fee[fm] = {
            "pool6": _convert_pool_rows(pool6, fm),
            "ut_df": _convert_pool_rows(ut_df, fm),
            "ep45": _convert_pool_rows(ep45, fm),
            "fangong": fg_df,
        }

    return {"cal_5y": cal_5y, "pools_by_fee": pools_by_fee}


def main() -> None:
    t0 = time.time()
    print("[Step 0] Loading full PIT universe (2020-08-24..2026-12-01)...", flush=True)
    d_full = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)

    print("[Step 0.1] Extracting E3 full passing candidate pool & verifying R2 parity...", flush=True)
    e3_full = _extract_e3_pool("2026-12-01")
    e3_ref = pd.read_csv(E3_R2_DIR / "trades_best.csv", dtype={"code": str})
    e3_ref["code6"] = e3_ref["code"].str.zfill(6)
    # Verify S1 parity
    e3_s1_chk = e3_full.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).groupby("buy_date", sort=True).head(1)
    kept, free_dt = [], ""
    for r in e3_s1_chk.itertuples(index=False):
        if (not free_dt) or r.buy_date > free_dt:
            kept.append((r.buy_date, r.code6, round((1.0 + r.gross_ret) * 0.995 - 1.0, 8)))
            free_dt = r.exit_date
    ref_list = [(str(r.buy_date), str(r.code6), round(float(r.net_50bps), 8)) for r in e3_ref.itertuples(index=False)]
    assert len(kept) == len(ref_list) == 48 and kept == ref_list, f"E3 S1 parity fail: {len(kept)} vs {len(ref_list)}"
    e3_full.to_parquet(CACHE_DIR / "e3_cand_full.parquet", index=False)
    print(f"  E3 candidate pool: {len(e3_full)} rows, {e3_full['buy_date'].nunique()} days | S1=48/48 exact match [PASS]", flush=True)

    print("[Step 0.2] Extracting E2 full passing candidate pool & verifying R2 parity...", flush=True)
    e2_full = _extract_e2_pool("2026-12-01", use_cache=True)
    e2_ref = pd.read_csv(E2_R2_DIR / "trades_best.csv", dtype={"code": str})
    e2_ref["code6"] = e2_ref["code"].str.zfill(6)
    # Verify E2 S1 with 20-day STOP/STALL cooldown
    cal_e2 = sorted(e2_full["buy_date"].unique())
    d_dates = [str(x)[:10] for x in d_full["dates"]]
    d2i = d_full["d2i"]
    kept_e2, free_ti, cd_until = [], -1, {}
    for r in e2_full.sort_values(["buy_date", "score", "tie_val", "code6"], ascending=[True, False, False, False]).itertuples(index=False):
        bti = d2i[r.buy_date]
        if bti < free_ti:
            continue
        if bti <= cd_until.get(r.code6, -9999):
            continue
        eti = d2i[r.exit_date]
        free_ti = eti + 1
        if str(r.exit_rsn).startswith(("STOP", "STALL")):
            cd_until[r.code6] = max(cd_until.get(r.code6, -9999), eti + 20)
        kept_e2.append((r.buy_date, r.code6, round(((1.0 + r.gross_ret) * 0.997 - 1.0) * 100.0, 3)))
    ref_e2_list = [(str(r.entry_date), str(r.code6), float(r.net30_ret_pct)) for r in e2_ref.itertuples(index=False)]
    assert len(kept_e2) == len(ref_e2_list) == 85 and kept_e2 == ref_e2_list, f"E2 S1 parity fail: {len(kept_e2)} vs {len(ref_e2_list)}"
    e2_full.to_parquet(CACHE_DIR / "e2_cand_full.parquet", index=False)
    print(f"  E2 candidate pool: {len(e2_full)} rows, {e2_full['buy_date'].nunique()} days | S1=85/85 exact match [PASS]", flush=True)

    print("[Step 0.3] Extracting V23.0 8-strategy pools...", flush=True)
    v23_full = _extract_v23_pools(d_full, "2026-11-16", is_trunc=False)
    with open(CACHE_DIR / "v23_pools_full.pkl", "wb") as f:
        pickle.dump(v23_full, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Collect all codes needed across ALL pools + V23 baseline
    v23_tr = pd.read_parquet(V23_CACHE_DIR / "v23_trades.parquet")
    codes_needed = set(e3_full["code6"]) | set(e2_full["code6"])
    for fm_blk in v23_full["pools_by_fee"].values():
        for k in ("pool6", "ut_df", "ep45"):
            df_k = fm_blk[k]
            if not df_k.empty:
                codes_needed |= set(df_k["code6"])
        for c_str in fm_blk["fangong"]["code6"]:
            codes_needed |= set(str(c_str).split("|"))
    for c_str in v23_tr["code6"]:
        codes_needed |= set(str(c_str).split("|"))

    print(f"[Step 0.4] Building compact price cache for {len(codes_needed)} unique stocks...", flush=True)
    px_full = _build_compact_px(d_full, codes_needed, "2020-08-24", "2026-12-01")
    with open(CACHE_DIR / "px_compact_full.pkl", "wb") as f:
        pickle.dump(px_full, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("[Step 0.5] Building physical 2024-12-31 truncated caches (zero lookahead proof)...", flush=True)
    d_tr = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2024-12-31", use_cache=True)
    e3_tr = _extract_e3_pool("2024-12-31")
    e2_tr = _extract_e2_pool("2024-12-31", use_cache=False)
    v23_tr_pools = _extract_v23_pools(d_tr, "2024-12-31", is_trunc=True)
    e3_tr.to_parquet(CACHE_DIR / "e3_cand_trunc2024.parquet", index=False)
    e2_tr.to_parquet(CACHE_DIR / "e2_cand_trunc2024.parquet", index=False)
    with open(CACHE_DIR / "v23_pools_trunc2024.pkl", "wb") as f:
        pickle.dump(v23_tr_pools, f, protocol=pickle.HIGHEST_PROTOCOL)
    codes_tr = set(e3_tr["code6"]) | set(e2_tr["code6"]) | codes_needed
    px_tr = _build_compact_px(d_tr, codes_tr, "2020-08-24", "2024-12-31")
    with open(CACHE_DIR / "px_compact_trunc2024.pkl", "wb") as f:
        pickle.dump(px_tr, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Assert exact parity on truncated E2 & E3 vs full <= 2024-12-16
    m3 = e3_full[e3_full["exit_date"] <= "2024-12-31"].merge(e3_tr[e3_tr["exit_date"] <= "2024-12-31"], on=["buy_date", "code6"], suffixes=("_f", "_t"))
    m2 = e2_full[e2_full["exit_date"] <= "2024-12-31"].merge(e2_tr[e2_tr["exit_date"] <= "2024-12-31"], on=["buy_date", "code6"], suffixes=("_f", "_t"))
    assert float(np.max(np.abs(m3["gross_ret_f"] - m3["gross_ret_t"]))) < 1e-12
    assert float(np.max(np.abs(m2["gross_ret_f"] - m2["gross_ret_t"]))) < 1e-12

    print(f"[Step 0 COMPLETE in {time.time() - t0:.2f}s] All caches saved to {CACHE_DIR}", flush=True)


if __name__ == "__main__":
    main()
