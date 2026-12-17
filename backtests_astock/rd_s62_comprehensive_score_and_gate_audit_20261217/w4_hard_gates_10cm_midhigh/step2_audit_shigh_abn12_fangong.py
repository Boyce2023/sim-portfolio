#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_audit_shigh_abn12_fangong.py — Hard-gate LOO ablation for s_high, s_abn12, and s_fangong."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _w4_common as wc  # noqa: E402

for _p in (
    wc.W2C_DIR, wc.T2_HFG_DIR,
    wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine",
    wc.SIM / "backtests_astock/rd_high_dragon_playbooks_20261209",
    wc.SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209",
    wc.SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209",
    wc.SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    wc.SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    wc.SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    wc.RD_V3 / "track2_abn_m5b",
    wc.SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2",
    wc.SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration",
    wc.SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor",
    wc.SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt",
    wc.SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _hd_common as hdc  # noqa: E402
import _w2c_lib as w2c  # noqa: E402
import part1_shigh_boundary_slope as p1sh  # noqa: E402
import part2_fangong_boundary_slope as p2fg  # noqa: E402
import _v3_common as vc  # noqa: E402
import _v3_sim as vs  # noqa: E402
import _v3_eval as ve  # noqa: E402
import _common_26h2 as c26  # noqa: E402
from _lhb_1d import load_pure_1d_lhb  # noqa: E402
import s44_rules_engine as eng  # noqa: E402


# ===================== 1. s_high =====================
def _build_shigh_px_and_5m(codes: set[str]) -> tuple[dict[str, Any], dict[tuple[str, str], np.ndarray]]:
    c_list = sorted({str(c).zfill(6) for c in codes})
    sfc = pq.read_table(
        wc.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", c_list), ("date", ">=", "2021-10-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    px_dict: dict[str, Any] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        qf = g["qfq_factor"].to_numpy(float)
        adjf = np.where((cl > 0) & np.isfinite(ac) & (ac > 0), ac / cl, np.where(qf > 0, 1.0 / qf, 1.0))
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        dts = g["date"].tolist()
        px_dict[str(c6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": cl, "ac": ac, "adjf": adjf,
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": is_dt, "is_yizi_dt": is_dt & is_yz,
        }

    idx_j = json.loads((wc.SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text(encoding="utf-8"))
    def _to_m(raw):
        if isinstance(raw, dict):
            return {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
        return {str(r[0])[:10]: float(r[2] if len(r) > 2 else r[1]) for r in raw}

    df5 = pq.read_table(
        wc.SIM / "data/all_strategies_5m_complete_pit.parquet",
        columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"],
        filters=[("c6", "in", c_list)],
    ).to_pandas()
    df5["c6"] = df5["c6"].astype(str).str.zfill(6)
    df5["date"] = df5["date"].astype(str).str[:10]
    df5 = df5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    lu_5m = {
        (c6, dt): grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)
        for (c6, dt), grp in df5.groupby(["c6", "date"], sort=False)
    }
    return {"px_dict": px_dict, "sh_map": _to_m(idx_j.get("sh000002", {})), "sz_map": _to_m(idx_j.get("sz399107", {}))}, lu_5m


def audit_shigh() -> pd.DataFrame:
    t0 = time.time()
    hv = pd.read_pickle(wc.W2C_DIR / "_cache/shigh_119_sim.pkl").copy()
    hv["sig_date"] = hv["sig_date"].astype(str).str[:10]
    hv["buy_date"] = hv["buy_date"].astype(str).str[:10]
    hv["code6"] = hv["code6"].astype(str).str.zfill(6)
    px_b, lu_5m = _build_shigh_px_and_5m(set(hv["code6"]))
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    cal_set = set(cal_5y)
    hs_map, _, _ = hdc.load_hs300_nav()

    for idx, r in hv.iterrows():
        if not bool(r["sim_ok"]):
            sim = p1sh.sim_shigh_unbounded(str(r["code6"]), str(r["buy_date"]), float(r["op2"]), px_b, lu_5m, cal_set)
            if sim is not None:
                hv.at[idx, "sim_ok"] = True
                for k, v in sim.items():
                    hv.at[idx, k] = v

    # Attach A1..A4 and tox subtypes
    hv["a1_zdjk"] = hv["zdjk_active"].fillna(False).astype(bool)
    hv["a2_letter"] = hv["reg_letter_10d"].fillna(0).astype(float) > 0
    hv["a3_sp10"] = hv["space_10d100_t1"].fillna(100.0).astype(float) <= 0.0
    hv["a4_sp30_18"] = hv["space_30d200_t1"].fillna(200.0).astype(float) <= 18.0
    hv["a1_a4_veto"] = hv["a1_zdjk"] | hv["a2_letter"] | hv["a3_sp10"] | hv["a4_sp30_18"]

    tox_df = wc.classify_tox_notices_pit(list(zip(hv["sig_date"], hv["code6"])))
    hv = hv.merge(tox_df, on=["sig_date", "code6"], how="left")
    pickle.dump(hv, open(wc.CACHE_DIR / "w4_shigh_full_pool.pkl", "wb"))

    sc = np.where((hv["base_v51"] >= 88.0) & hv["in_pion_sweet"].fillna(False).to_numpy(bool), hv["base_v51"] + 6.0, hv["base_v51"])
    hv["sc_final"] = sc

    c_op = (hv["op2"] <= 0.045) & (hv["op2"] >= -0.065)
    c_sreg = ~hv["s_reg"].fillna(False).astype(bool)
    c_tox = ~hv["tox"].fillna(False).astype(bool)
    c_exreg5 = hv["ex_reg5"].fillna(0) < 2
    c_lh1 = hv["lh1"].fillna(0) < 3
    c_us = ~hv["us_drop_veto"].fillna(False).astype(bool)
    c_early = ~hv["early_launch_veto"].fillna(False).astype(bool)
    c_to = hv["d1_to"].fillna(0.0) <= 35.0
    c_a14 = ~hv["a1_a4_veto"]

    base_m = hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14

    def _run_sh(mask: pd.Series, use_cb: bool = True):
        sel = hv.loc[mask].copy()
        sel["score"] = sel["sc_final"]
        sel["sid"] = "s_high"
        r30, r80 = w2c.run_single_slot_5y(sel, cal_5y, hs_map, use_cb=use_cb)
        tdf = r80["tdf"].copy()
        if not tdf.empty:
            tdf["net_ret_080"] = tdf["net_ret"].astype(float)
            # Recover net_ret_030 and mtm_pairs_030 from sel for exact 120bps evaluation
            sel_lu = sel.set_index(["buy_date", "code6"])
            tdf["net_ret_030"] = [float(sel_lu.loc[(r.buy_date, r.code6), "net_ret_030"]) for r in tdf.itertuples(index=False)]
            tdf["mtm_pairs_030"] = [sel_lu.loc[(r.buy_date, r.code6), "mtm_030"] for r in tdf.itertuples(index=False)]
        return wc.eval_single_slot_periods(tdf, r30["dr"], r80["dr"], cal_5y, r80["c300"], "buy_date")

    perf_base = _run_sh(base_m, use_cb=True)

    specs = [
        ("00_BASE_V51_CB1", "现役V5.1 + preW1熔断 (d1_to<=35, lh1<3, [-6.5%,+4.5%], us/early/exreg5/tox/A1..A4<=18%)", base_m, True, None),
        ("G1_DROP_CB", "取消 preW1 连亏2笔熔断 (CB=False)", base_m, False, None),
        ("G2_DROP_d1_to_35", "放开 首断真阳换手<=35.0%", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_a14 & (~c_to)),
        ("G3_d1_to_45", "首断真阳换手放宽 <=45.0%", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_a14 & (hv["d1_to"] <= 45.0), True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_a14 & hv["d1_to"].between(35.0001, 45.0)),
        ("G4_DROP_lh1_ge3", "放开 首阴拉萨>=3 硬否", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_us & c_early & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & (~c_lh1) & c_us & c_early & c_to & c_a14),
        ("G5_DROP_op_lo_m65", "放开 开盘下界 <-6.5%", hv["sim_ok"].astype(bool) & (sc >= 88.0) & (hv["op2"] <= 0.045) & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & (hv["op2"] < -0.065) & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14),
        ("G6_DROP_op_hi_45", "放开 开盘上界 >+4.5%", hv["sim_ok"].astype(bool) & (sc >= 88.0) & (hv["op2"] >= -0.065) & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & (hv["op2"] > 0.045) & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14),
        ("G7_DROP_us_drop", "放开 美股昨夜<-3% 硬否", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_early & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & (~c_us) & c_early & c_to & c_a14),
        ("G8_DROP_early_launch", "放开 主概念D1..D3 硬否", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & (~c_early) & c_to & c_a14),
        ("G9_DROP_ex_reg5", "放开 5日交易所监管>=2 硬否", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_lh1 & c_us & c_early & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & (~c_exreg5) & c_lh1 & c_us & c_early & c_to & c_a14),
        ("G10_DROP_tox", "放开 90日毒丸 tox", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & (~c_tox) & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14),
        ("G11_DROP_s_reg", "放开 个股监管 s_reg", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & (~c_sreg) & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & c_a14),
        ("G12_DROP_A1_A4", "放开 A1..A4<=18% 异动监管门", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to, True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & (~c_a14)),
        ("G13_DROP_A4_18", "仅放开 A4(space30<=18%)", hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & (~hv["a1_zdjk"]) & (~hv["a2_letter"]) & (~hv["a3_sp10"]), True, hv["sim_ok"].astype(bool) & (sc >= 88.0) & c_op & c_sreg & c_tox & c_exreg5 & c_lh1 & c_us & c_early & c_to & hv["a4_sp30_18"]),
    ]

    rows = []
    for nm, desc, mk, cb, blk_mk in specs:
        pv = _run_sh(mk, use_cb=cb)
        bs = wc.eval_blocked_windows(hv[~hv["is_untrig"].fillna(False)], blk_mk, "buy_date", "net_ret_080") if blk_mk is not None else None
        row: dict[str, Any] = {"strategy": "s_high", "variant": nm, "desc": desc}
        for wn in ("IS_21_24", "OOS_25_26", "2026", "2026H2", "5Y"):
            v, b = pv[wn], perf_base[wn]
            row[f"{wn}_n"] = v["n"]
            row[f"{wn}_wr80"] = v["wr80%"]
            row[f"{wn}_wr120"] = v["wr120%"]
            row[f"{wn}_avg80"] = v["avg80%"]
            row[f"{wn}_nav80x"] = v["slot_nav80x"]
            row[f"{wn}_nav120x"] = v["slot_nav120x"]
            row[f"{wn}_d_nav120x"] = round(v["slot_nav120x"] / max(b["slot_nav120x"], 1e-9), 4)
            row[f"{wn}_ex2_120x"] = v["exTop2_120x"]
            row[f"{wn}_mdd120"] = v["mdd120%"]
            row[f"{wn}_cal120"] = v["calmar120"]
            row[f"{wn}_ex300pp"] = v["ex300_120pp"]
        if bs is not None:
            for wn in ("IS_21_24", "OOS_25_26", "2026", "2026H2", "5Y"):
                s = bs[wn]
                row[f"blk_{wn}_n"] = s["n"]
                row[f"blk_{wn}_wr80"] = s["wr80%"]
                row[f"blk_{wn}_wr120"] = s["wr120%"]
                row[f"blk_{wn}_avg80"] = s["avg80%"]
                row[f"blk_{wn}_avg120"] = s["avg120%"]
                row[f"blk_{wn}_l8_80"] = s["l8_80%"]
                row[f"blk_{wn}_ex2_avg80"] = s["exTop2_avg80%"]
                row[f"blk_{wn}_pval"] = s["pval"]
        rows.append(row)
    print(f"[s_high DONE in {time.time()-t0:.1f}s]", flush=True)
    return pd.DataFrame(rows)


# ===================== 2. s_abn12 =====================
def _build_stk_map_from_sfc(codes: set[str], ctx: dict) -> tuple[dict[str, dict], dict[str, tuple]]:
    c_list = sorted({str(c).zfill(6) for c in codes if c})
    sfc = pq.read_table(
        wc.SFC_PQ,
        columns=["date", "code6", "mkt", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", c_list), ("date", ">=", "2021-01-04")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)
    _, rst_map = c26.compute_abn_series_for_codes(sfc, ctx["cal"], ctx["idx_maps"])
    stk_map: dict[str, dict] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        stk_map[str(c6)] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)}, "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_close": g["adj_close"].to_numpy(float),
            "qfq_factor": g["qfq_factor"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }
    return stk_map, rst_map


def _sim_abn_leg(pool: pd.DataFrame, stk_map: dict, rst_map: dict, ctx: dict, cfg: dict, leg_name: str, score_col: str) -> pd.DataFrame:
    bms = {"60": ctx["idx_maps"]["sh000002"], "00": ctx["idx_maps"]["sz399107"], "30": ctx["idx_maps"]["sz399102"], "68": ctx["idx_maps"]["sh000688"]}
    rows = []
    for r in pool.to_dict("records"):
        c6 = str(r["code6"]).zfill(6)
        bd = str(r["date"])[:10]
        stk = stk_map.get(c6)
        if stk is None or bd not in stk["d2i"]:
            continue
        b0 = stk["d2i"][bd]
        t10, t30 = rst_map.get(c6, ([], []))
        res = vs.sim_exit_daily(stk, b0, c6, bms.get(c6[:2], bms["00"]), t10, t30, cfg, fee_rt=0.0080)
        if not res.get("ok"):
            continue
        gr = float(res["gross_ret"])
        mtm_pairs = json.loads(res["mtm_pairs_json"]) if isinstance(res["mtm_pairs_json"], str) else res["mtm_pairs_json"]
        rows.append({
            "strategy": leg_name, "leg": leg_name, "code6": c6, "name": str(r.get("name", "")),
            "mkt": str(r.get("mkt", "")), "sig_date": str(r["t1_date"])[:10], "buy_date": bd,
            "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "score": float(r.get(score_col, 0.0) if pd.notna(r.get(score_col, 0.0)) else 0.0),
            "gross_ret": gr, "net_ret_080": (1.0 + gr) * 0.992 - 1.0,
            "net_ret_120": (1.0 + gr) * 0.988 - 1.0,
            "mtm_pairs_080": mtm_pairs,
            "mtm_pairs_json": res["mtm_pairs_json"],
            "t1_mkt_t": float(r.get("t1_mkt_t", np.nan)),
            "t1_min_abn_space": float(r.get("t1_min_abn_space", np.nan)),
            "t1_space_30d": float(r.get("t1_space_30d", 200.0)),
            "t1_amt_vs_ma5": float(r.get("t1_amt_vs_ma5", np.nan)) if "t1_amt_vs_ma5" in r else np.nan,
            "t1_tox_90d": bool(r.get("t1_tox_90d", False)) if pd.notna(r.get("t1_tox_90d", False)) else False,
            "open_ret": float(r.get("open_ret", np.nan)),
        })
    return pd.DataFrame(rows)


def audit_abn12() -> pd.DataFrame:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    s4_raw = pd.read_parquet(wc.RD_V3 / "track2_abn_m5b/_cache/s4_mother_pool.parquet")
    c3_raw = pd.read_parquet(wc.RD_V3 / "track2_abn_m5b/_cache/c3_mother_pool.parquet")

    # Also recover tox_90d=True rows for C3 directly from SFC_PQ
    sfc_c3 = pq.read_table(
        wc.SFC_PQ,
        columns=["date", "code6", "name", "mkt", "board_type", "is_st", "listed_days", "open", "close",
                 "pre_close", "adj_close", "qfq_factor", "open_ret", "amt_yi", "is_zt", "is_yizi",
                 "streak", "ret_20d", "zt_cnt_20d", "halt_10d", "reg_letter_10d", "zdjk_active", "tox_90d"],
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-10-01")],
    ).to_pandas()
    sfc_c3["date"] = sfc_c3["date"].astype(str).str[:10]
    sfc_c3["code6"] = sfc_c3["code6"].astype(str).str.zfill(6)
    sfc_c3 = sfc_c3[sfc_c3["board_type"].astype(str) != "30cm"].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    n_c = len(sfc_c3)
    idx_c = np.arange(n_c, dtype=np.int32)
    chg_c = (sfc_c3["code6"] != sfc_c3["code6"].shift(1)).values
    gs_c = np.maximum.accumulate(np.where(chg_c, idx_c, 0))
    lz_c = np.maximum.accumulate(np.where(sfc_c3["is_zt"].astype(bool).values, idx_c, -1))
    sfc_c3["ds_zt"] = np.where(lz_c >= gs_c, idx_c - lz_c, 999).astype(np.int32)
    g_c = sfc_c3.groupby("code6", sort=False)
    sfc_c3["max_stk25"] = g_c["streak"].rolling(25, min_periods=1).max().to_numpy(np.int32)
    sfc_c3["amt_5d_mean"] = g_c["amt_yi"].rolling(5, min_periods=1).mean().to_numpy(np.float64)
    sfc_c3["amt_vs_ma5"] = np.where(sfc_c3["amt_5d_mean"] > 0.0, sfc_c3["amt_yi"] / sfc_c3["amt_5d_mean"], 99.0)
    for col in ("date", "is_st", "listed_days", "ds_zt", "max_stk25", "zt_cnt_20d", "ret_20d",
                "amt_vs_ma5", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d"):
        sfc_c3[f"t1_{col}"] = g_c[col].shift(1)
    is_sp1 = (sfc_c3["t1_max_stk25"] >= 3) | (sfc_c3["t1_zt_cnt_20d"].fillna(0) >= 3) | (sfc_c3["t1_ret_20d"].fillna(0.0) >= 0.45)
    c3_tox = sfc_c3[
        (sfc_c3["date"] >= "2021-11-01") & (sfc_c3["t1_date"] == sfc_c3["date"].map(ctx["prev_map"]))
        & (~sfc_c3["is_st"].fillna(True)) & (~sfc_c3["t1_is_st"].fillna(True))
        & (~sfc_c3["is_yizi"].fillna(True)) & (sfc_c3["t1_listed_days"].fillna(0) > 20)
        & is_sp1 & sfc_c3["t1_ds_zt"].between(3, 18) & (sfc_c3["t1_amt_vs_ma5"] <= 0.90)
        & (sfc_c3["t1_reg_letter_10d"].fillna(0) == 0) & (sfc_c3["t1_halt_10d"].fillna(0) == 0)
        & (~sfc_c3["t1_zdjk_active"].fillna(False)) & sfc_c3["t1_tox_90d"].fillna(False)
        & sfc_c3["open_ret"].between(-0.04, 0.02)
    ].copy()
    if not c3_tox.empty:
        if str(wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit") not in sys.path:
            sys.path.insert(0, str(wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"))
        import _fm_pit_audit as pa  # noqa: E402
        zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
        c3_tox["zdjk_ext"] = [zdjk_fn(str(sd), str(bd), str(c6)) for sd, bd, c6 in zip(c3_tox["t1_date"], c3_tox["date"], c3_tox["code6"])]
        sp_c3_m, _ = c26.compute_abn_series_for_codes(sfc_c3[sfc_c3["code6"].isin(set(c3_tox["code6"]))], ctx["cal"], ctx["idx_maps"])
        sp_p = [sp_c3_m.get((sd, c6), (100.0, 200.0)) for sd, c6 in zip(c3_tox["t1_date"], c3_tox["code6"])]
        c3_tox["t1_space_10d"] = [x[0] for x in sp_p]
        c3_tox["t1_space_30d"] = [x[1] for x in sp_p]
        c3_tox["t1_min_abn_space"] = np.minimum(c3_tox["t1_space_10d"], c3_tox["t1_space_30d"])
        c3_tox = c3_tox[(c3_tox["t1_space_10d"] > 0.0) & (c3_tox["t1_space_30d"] > 18.0) & c3_tox["t1_min_abn_space"].between(0.01, 12.0)].copy()
        c3_tox["t1_mkt_t"] = c3_tox["t1_date"].map(ctx["mkt_t_map"])
        c3_tox["leg"] = "C3_AbnCtrl"
    del sfc_c3
    c3_all = pd.concat([c3_raw, c3_tox], ignore_index=True).drop_duplicates(["date", "code6"], keep="first").reset_index(drop=True)

    codes = set(s4_raw["code6"]) | set(c3_all["code6"])
    stk_map, rst_map = _build_stk_map_from_sfc(codes, ctx)

    cfg_s4 = {"hold_cap": 1, "zt_ride": True, "abn93": True, "d0_zt_only": True, "max_zt_hold": 8}
    cfg_c3 = {"hold_cap": 3, "zt_ride": False, "abn93": False}

    # Pre-sim all S4 & C3 wide candidate rows once
    s4_wide_m = (~s4_raw["zdjk_ext"]) & s4_raw["t1_ds_zt"].between(1, 2) & (s4_raw["t1_amt_yi"] >= 8.0) & (s4_raw["t1_real_turn"] > 35.0) & (s4_raw["t1_reg_risk_10d"].fillna(0) > 0) & s4_raw["t1_min_abn_space"].between(0.01, 12.0)
    c3_wide_m = (~c3_all["zdjk_ext"]) & (c3_all["t1_space_10d"] > 0.0) & c3_all["t1_ds_zt"].between(3, 18) & c3_all["t1_min_abn_space"].between(0.01, 12.0)

    s4_sim = _sim_abn_leg(s4_raw[s4_wide_m], stk_map, rst_map, ctx, cfg_s4, "S4_Pure", "t1_amt_yi")
    c3_sim = _sim_abn_leg(c3_all[c3_wide_m], stk_map, rst_map, ctx, cfg_c3, "C3_A14", "t1_min_abn_space")
    # Merge extra columns needed for gate filtering onto s4_sim & c3_sim
    s4_lu = s4_raw.set_index(["date", "code6"])
    s4_sim["t1_tox_90d"] = [bool(s4_lu.loc[(r.buy_date, r.code6), "t1_tox_90d"]) if (r.buy_date, r.code6) in s4_lu.index else False for r in s4_sim.itertuples(index=False)]

    pickle.dump({"s4_sim": s4_sim, "c3_sim": c3_sim}, open(wc.CACHE_DIR / "w4_abn12_full_legs.pkl", "wb"))

    def _eval_abn(s4_m: pd.Series, c3_m: pd.Series, tag: str, desc: str) -> dict[str, Any]:
        s4_sub = s4_sim.loc[s4_m].copy()
        c3_sub = c3_sim.loc[c3_m].copy()
        combo = pd.concat([s4_sub, c3_sub], ignore_index=True)
        combo = combo.sort_values(["buy_date", "code6", "leg"], ascending=[True, True, False]).drop_duplicates(["buy_date", "code6"], keep="first").reset_index(drop=True)
        # Priority S4_Pure > C3_A14
        combo["prio_sc"] = np.where(combo["leg"] == "S4_Pure", 1e6 + combo["score"], combo["score"])
        combo["score"] = combo["prio_sc"]
        wins = [("IS_21_24", "2021-11-01", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-11"), ("2026", "2026-01-01", "2026-12-11"), ("2026H2", "2026-07-01", "2026-12-11"), ("5Y", "2021-11-01", "2026-12-11")]
        res = ve.eval_windows_v3(combo, cal, c3_ret, wins, n_slots=1, run_rand_on=set())
        row: dict[str, Any] = {"strategy": "s_abn12", "variant": tag, "desc": desc, "s4_pool_n": len(s4_sub), "c3_pool_n": len(c3_sub)}
        for wnm, md in res.items():
            row[f"{wnm}_n"] = md["exec_n"]
            row[f"{wnm}_wr80"] = md["wr%"]
            row[f"{wnm}_avg80"] = md["avg80%"]
            row[f"{wnm}_nav80x"] = md["nav_80x"]
            row[f"{wnm}_nav120x"] = md["nav_120x"]
            row[f"{wnm}_mdd120"] = md["mdd_120%"]
            row[f"{wnm}_exTop3_120x"] = md["exTop3_120x"]
            row[f"{wnm}_ex300pp"] = md["ex300_120_pp"]
            # Also add exact L8 & raw stats on combo pool
            cw = combo[(combo["buy_date"] >= dict((w[0], w[1]) for w in wins)[wnm]) & (combo["buy_date"] <= dict((w[0], w[2]) for w in wins)[wnm])]
            cs = wc.summarize_trades(cw["net_ret_080"].to_numpy(float) if not cw.empty else np.array([]))
            row[f"{wnm}_pool_n"] = cs["n"]
            row[f"{wnm}_pool_avg80"] = cs["avg80%"]
            row[f"{wnm}_pool_avg120"] = cs["avg120%"]
            row[f"{wnm}_pool_l8_80"] = cs["l8_80%"]
            row[f"{wnm}_pool_ex2_avg80"] = cs["exTop2_avg80%"]
        return row

    s4_b = s4_sim["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9)
    c3_b = c3_sim["open_ret"].between(-0.04 - 1e-9, 0.02 + 1e-9) & (c3_sim["t1_amt_vs_ma5"] <= 0.90 + 1e-9) & (c3_sim["t1_space_30d"] > 18.0) & (~c3_sim["t1_tox_90d"])
    s4_13t = s4_sim["t1_mkt_t"] >= 1.3
    c3_13t = c3_sim["t1_mkt_t"] >= 1.3
    s4_false = pd.Series(False, index=s4_sim.index)
    c3_false = pd.Series(False, index=c3_sim.index)

    tests = [
        ("00_BASE_S60_ge13T", "现役S6.0: S4_Pure+C3_A14 (>=1.3T)", s4_b & s4_13t, c3_b & c3_13t),
        ("G1_DROP_13T_AllMkt", "拆除 1.3T 硬门 (S4+C3全市场放开)", s4_b, c3_b),
        ("G2_ONLY_lt13T_Combo", "【单看被挡<1.3T】S4+C3 缩量区间本身表现", s4_b & (~s4_13t), c3_b & (~c3_13t)),
        ("G3_ONLY_lt13T_S4", "【单看被挡<1.3T】仅 S4_Pure 缩量表现", s4_b & (~s4_13t), c3_false),
        ("G4_ONLY_lt13T_C3", "【单看被挡<1.3T】仅 C3_A14 缩量表现", s4_false, c3_b & (~c3_13t)),
        ("G5_HYBRID_S4All_C3_13T", "混合: S4_Pure全市场 + C3_A14>=1.3T", s4_b, c3_b & c3_13t),
        ("G6_HYBRID_S4_13T_C3All", "混合: S4_Pure>=1.3T + C3_A14全市场", s4_b & s4_13t, c3_b),
        ("G7_MKT_ge_10T", "量能门槛下调 >=1.0T", s4_b & (s4_sim["t1_mkt_t"] >= 1.0), c3_b & (c3_sim["t1_mkt_t"] >= 1.0)),
        ("G8_MKT_ge_12T", "量能门槛下调 >=1.2T", s4_b & (s4_sim["t1_mkt_t"] >= 1.2), c3_b & (c3_sim["t1_mkt_t"] >= 1.2)),
        ("G9_C3_vol_100", "C3_A14 缩量放宽 <=1.00 (>=1.3T)", s4_b & s4_13t, c3_sim["open_ret"].between(-0.04 - 1e-9, 0.02 + 1e-9) & (c3_sim["t1_amt_vs_ma5"] <= 1.00 + 1e-9) & (c3_sim["t1_space_30d"] > 18.0) & (~c3_sim["t1_tox_90d"]) & c3_13t),
        ("G10_C3_vol_105_ONLY", "【单看被挡】C3_A14 缩量 in (0.90, 1.05]", s4_false, c3_sim["open_ret"].between(-0.04 - 1e-9, 0.02 + 1e-9) & c3_sim["t1_amt_vs_ma5"].between(0.900001, 1.05 + 1e-9) & (c3_sim["t1_space_30d"] > 18.0) & (~c3_sim["t1_tox_90d"]) & c3_13t),
        ("G11_C3_DROP_sp30_18", "C3_A14 放开 30d>18% (仅sp10>0, >=1.3T)", s4_b & s4_13t, c3_sim["open_ret"].between(-0.04 - 1e-9, 0.02 + 1e-9) & (c3_sim["t1_amt_vs_ma5"] <= 0.90 + 1e-9) & (~c3_sim["t1_tox_90d"]) & c3_13t),
        ("G12_C3_sp30_le18_ONLY", "【单看被挡】C3_A14 30d<=18%", s4_false, c3_sim["open_ret"].between(-0.04 - 1e-9, 0.02 + 1e-9) & (c3_sim["t1_amt_vs_ma5"] <= 0.90 + 1e-9) & (c3_sim["t1_space_30d"] <= 18.0) & (~c3_sim["t1_tox_90d"]) & c3_13t),
        ("G13_C3_DROP_tox90", "C3_A14 放开 tox_90d (>=1.3T)", s4_b & s4_13t, c3_sim["open_ret"].between(-0.04 - 1e-9, 0.02 + 1e-9) & (c3_sim["t1_amt_vs_ma5"] <= 0.90 + 1e-9) & (c3_sim["t1_space_30d"] > 18.0) & c3_13t),
        ("G14_S4_ADD_tox90", "S4_Pure 补加 tox_90d 拦截 (>=1.3T)", s4_b & s4_13t & (~s4_sim["t1_tox_90d"]), c3_b & c3_13t),
        ("G15_OPEN_WIDE", "开盘放宽: S4[-4.5%,+4%]+C3[-5%,+3%] (>=1.3T)", s4_sim["open_ret"].between(-0.045, 0.040) & s4_13t, c3_sim["open_ret"].between(-0.050, 0.030) & (c3_sim["t1_amt_vs_ma5"] <= 0.90 + 1e-9) & (c3_sim["t1_space_30d"] > 18.0) & (~c3_sim["t1_tox_90d"]) & c3_13t),
        ("G16_OPEN_WIDE_AllMkt", "开盘放宽 + 拆1.3T (全市场)", s4_sim["open_ret"].between(-0.045, 0.040), c3_sim["open_ret"].between(-0.050, 0.030) & (c3_sim["t1_amt_vs_ma5"] <= 0.90 + 1e-9) & (c3_sim["t1_space_30d"] > 18.0) & (~c3_sim["t1_tox_90d"])),
    ]
    rows = [_eval_abn(sm, cm, tg, ds) for tg, ds, sm, cm in tests]
    print(f"[s_abn12 DONE in {time.time()-t0:.1f}s]", flush=True)
    return pd.DataFrame(rows)


# ===================== 3. s_fangong =====================
def audit_fangong() -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.time()
    mkt, c20, _ = p2fg.build_fangong_5y_tables()
    tox_df = wc.classify_tox_notices_pit(list(zip(c20["date"], c20["code6"])))
    c20 = c20.merge(tox_df, left_on=["date", "code6"], right_on=["sig_date", "code6"], how="left")
    sfc_tox = pq.read_table(wc.SFC_PQ, columns=["date", "code6", "tox_90d"], filters=[("code6", "in", sorted(c20["code6"].unique()))]).to_pandas()
    sfc_tox["date"] = sfc_tox["date"].astype(str).str[:10]
    sfc_tox["code6"] = sfc_tox["code6"].astype(str).str.zfill(6)
    c20 = c20.merge(sfc_tox.drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")

    specs = [
        ("00_BASE_V25", "现役T0_TAPE (cy>=3.5|c3>=2.5|ck>=3.5, up>=82%, dd60<=-6%, cd>8d) + 池(dd20,r1>=5,up<25,[-3,6))", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=8)),
        ("T1_LOO_drop_cy", "LOO去创指条件 (仅c3>=2.5|ck>=3.5)", dict(cy_thr=9.0, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=8)),
        ("T2_LOO_drop_c3", "LOO去沪深300条件 (仅cy>=3.5|ck>=3.5)", dict(cy_thr=0.035, c3_thr=9.0, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=8)),
        ("T3_LOO_drop_ck", "LOO去中证1000条件 (仅cy>=3.5|c3>=2.5)", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=9.0, up_thr=0.82, dd_thr=-0.06, cool_days=8)),
        ("T4_IDX_30_20_30", "指数暴涨放宽 -> 3.0%/2.0%/3.0%", dict(cy_thr=0.030, c3_thr=0.020, ck_thr=0.030, up_thr=0.82, dd_thr=-0.06, cool_days=8)),
        ("T5_IDX_25_18_25", "指数暴涨放宽 -> 2.5%/1.8%/2.5%", dict(cy_thr=0.025, c3_thr=0.018, ck_thr=0.025, up_thr=0.82, dd_thr=-0.06, cool_days=8)),
        ("T6_UP_78", "普涨比例放宽 up_ratio>=82% -> 78%", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.78, dd_thr=-0.06, cool_days=8)),
        ("T7_UP_75", "普涨比例放宽 up_ratio>=82% -> 75%", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.75, dd_thr=-0.06, cool_days=8)),
        ("T8_UP_DROP", "取消 up_ratio 限制 (>=0%)", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.0, dd_thr=-0.06, cool_days=8)),
        ("T9_DD60_m5", "此前深跌放宽 dd60<=-6% -> -5%", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.05, cool_days=8)),
        ("T10_DD60_m4", "此前深跌放宽 dd60<=-6% -> -4%", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.04, cool_days=8)),
        ("T11_DD60_DROP", "取消 dd60 深跌前提", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=9.0, cool_days=8)),
        ("T12_CD_5", "冷却期缩短 >8日 -> >5日", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=5)),
        ("T13_CD_0", "取消冷却期 (>0日)", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=0)),
        ("T14_RELAX_COMBO", "联合温和放宽 (3.0/2.0/3.0, up>=78%, dd60<=-5%, cd>5d)", dict(cy_thr=0.030, c3_thr=0.020, ck_thr=0.030, up_thr=0.78, dd_thr=-0.05, cool_days=5)),
        ("C1_CAND_dd15", "个股池放宽 dd60_pre<=-20% -> -15%", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=8, dd_cand=-0.15)),
        ("C2_CAND_r3", "个股池放宽 r1>=5% -> 3%", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=8, r1_cand=0.03)),
        ("C3_CAND_up35", "个股池放宽 上影<25% -> <35%", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=8, upsh_cand=0.35)),
        ("C4_CAND_gap58", "个股池放宽 开盘[-3%,6%) -> [-5%,8%)", dict(cy_thr=0.035, c3_thr=0.025, ck_thr=0.035, up_thr=0.82, dd_thr=-0.06, cool_days=8, gap_lo=-0.05, gap_hi=0.08)),
    ]

    # Also test tox_90d veto on baseline
    rows, wv_all = [], []
    base_dates: set[str] = set()
    for nm, desc, kw in specs:
        _, r80, wv = p2fg.build_fangong_baskets(mkt, c20, cal_hi="2026-12-03", **kw)
        if nm == "00_BASE_V25" and not wv.empty:
            base_dates = set(wv["sig_date"].astype(str))
        row: dict[str, Any] = {"strategy": "s_fangong", "variant": nm, "desc": desc}
        for wn, lo, hi in wc.WINDOWS_5Y:
            sub = wv[(wv["buy_date"] >= lo) & (wv["buy_date"] <= hi)] if not wv.empty else pd.DataFrame()
            s = wc.summarize_trades(sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([]))
            row[f"{wn}_n"] = s["n"]
            row[f"{wn}_wr80"] = s["wr80%"]
            row[f"{wn}_wr120"] = s["wr120%"]
            row[f"{wn}_avg80"] = s["avg80%"]
            row[f"{wn}_avg120"] = s["avg120%"]
            row[f"{wn}_nav80x"] = s["nav80x"]
            row[f"{wn}_nav120x"] = s["nav120x"]
            row[f"{wn}_ex2_avg80"] = s["exTop2_avg80%"]
            # Extra waves only (newly unlocked vs base)
            if nm != "00_BASE_V25" and not sub.empty:
                ext = sub[~sub["sig_date"].astype(str).isin(base_dates)]
                se = wc.summarize_trades(ext["net_ret_080"].to_numpy(float) if not ext.empty else np.array([]))
                row[f"blk_{wn}_n"] = se["n"]
                row[f"blk_{wn}_wr80"] = se["wr80%"]
                row[f"blk_{wn}_avg80"] = se["avg80%"]
                row[f"blk_{wn}_l8_80"] = se["l8_80%"]
        rows.append(row)
        if not wv.empty:
            wvc = wv.copy()
            wvc.insert(0, "variant", nm)
            wv_all.append(wvc)

    # Test adding strict tox_90d / tox_true_evil veto on c20
    c20_notox = c20[~c20["tox_true_evil"].fillna(False)].copy()
    _, _, wv_nt = p2fg.build_fangong_baskets(mkt, c20_notox, cal_hi="2026-12-03")
    row_nt: dict[str, Any] = {"strategy": "s_fangong", "variant": "C5_ADD_tox_veto", "desc": "叠加90日毒丸过滤(立案/减持/退市/问询)"}
    for wn, lo, hi in wc.WINDOWS_5Y:
        sub = wv_nt[(wv_nt["buy_date"] >= lo) & (wv_nt["buy_date"] <= hi)] if not wv_nt.empty else pd.DataFrame()
        s = wc.summarize_trades(sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([]))
        row_nt[f"{wn}_n"], row_nt[f"{wn}_wr80"], row_nt[f"{wn}_wr120"], row_nt[f"{wn}_avg80"], row_nt[f"{wn}_avg120"], row_nt[f"{wn}_nav80x"], row_nt[f"{wn}_nav120x"], row_nt[f"{wn}_ex2_avg80"] = s["n"], s["wr80%"], s["wr120%"], s["avg80%"], s["avg120%"], s["nav80x"], s["nav120x"], s["exTop2_avg80%"]
    rows.append(row_nt)
    print(f"[s_fangong DONE in {time.time()-t0:.1f}s]", flush=True)
    return pd.DataFrame(rows), pd.concat(wv_all, ignore_index=True) if wv_all else pd.DataFrame()


def main() -> None:
    t0 = time.time()
    df_sh = audit_shigh()
    df_sh.to_csv(wc.OUT_DIR / "w4_shigh_gates.csv", index=False)

    df_abn = audit_abn12()
    df_abn.to_csv(wc.OUT_DIR / "w4_abn12_gates.csv", index=False)

    df_fg, df_fg_wv = audit_fangong()
    df_fg.to_csv(wc.OUT_DIR / "w4_fangong_gates.csv", index=False)
    df_fg_wv.to_csv(wc.OUT_DIR / "w4_fangong_waves_detail.csv", index=False)

    print(f"\n[Step 2 ALL DONE in {time.time()-t0:.1f}s]")
    print("=== s_high GATES ===")
    print(df_sh[["variant", "IS_21_24_n", "IS_21_24_d_nav120x", "OOS_25_26_n", "OOS_25_26_d_nav120x", "2026_d_nav120x", "5Y_nav120x", "5Y_mdd120", "blk_5Y_n", "blk_5Y_wr80", "blk_5Y_avg80"]].to_string(index=False))
    print("=== s_abn12 GATES (2025+ Primary & 5Y Ref) ===")
    print(df_abn[["variant", "OOS_25_26_n", "OOS_25_26_wr80", "OOS_25_26_avg80", "OOS_25_26_nav120x", "OOS_25_26_mdd120", "2025_nav120x", "2026_nav120x", "2026H2_nav120x", "IS_21_24_nav120x", "5Y_nav120x"]].to_string(index=False))
    print("=== s_fangong GATES ===")
    print(df_fg[["variant", "IS_21_24_n", "IS_21_24_avg80", "OOS_25_26_n", "OOS_25_26_avg80", "5Y_n", "5Y_wr80", "5Y_avg80", "5Y_nav120x"]].to_string(index=False))


if __name__ == "__main__":
    main()
