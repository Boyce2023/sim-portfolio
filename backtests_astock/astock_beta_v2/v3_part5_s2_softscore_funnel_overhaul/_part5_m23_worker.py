#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_part5_m23_worker.py
Isolated memory-lean worker for V3 Part 5 Module 2 & Module 3:
Reads precomputed day_table.parquet + lightweight simulation mmaps so Peak RSS stays < 1.2 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _part5_common as p5  # noqa: E402
import _part2_common as cm  # noqa: E402
from s2_v2_cache import hyst  # noqa: E402


NAMED_ROCKETS = [
    ("688353.SH", "华盛锂电", "2025-10-15"),
    ("002131.SZ", "利欧股份", "2024-10-18"),
    ("300502.SZ", "新易盛", "2023-03-27"),
    ("300502.SZ", "新易盛", "2025-06-06"),
    ("002378.SZ", "章源钨业", "2025-12-18"),
    ("300302.SZ", "同有科技", "2026-04-10"),
    ("000977.SZ", "浪潮信息", "2023-01-16"),
    ("000977.SZ", "浪潮信息", "2023-02-08"),
    ("300073.SZ", "当升科技", "2024-04-01"),
]


def _load_sim_env_lite(base_cdir: Path, extra_cdir: Path) -> dict:
    mmaps = []
    dates_all = np.load(base_cdir / "dates.npy").astype("<U10")
    dates = np.load(extra_cdir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, str(dates[0]), side="left"))
    i_end = int(np.searchsorted(dates_all, str(dates[-1]), side="right"))
    sl = slice(i0, i_end)
    T = len(dates)

    def _mm(fn: str):
        m = np.load(base_cdir / fn, mmap_mode="r")
        mmaps.append(m)
        return m[sl]

    ht = _mm("has_trade.npy")
    tr = _mm("tradable_T.npy")
    st = _mm("is_st.npy")
    gov = _mm("gov_block.npy")
    dl = _mm("days_listed.npy")
    cr = _mm("close_raw.npy")
    a20 = _mm("amt20_yi.npy")
    ac_raw = _mm("adj_close.npy")
    N = ac_raw.shape[1]

    codes = np.load(base_cdir / "codes.npy")
    tickers = np.load(base_cdir / "tickers.npy")
    bt = np.load(base_cdir / "board_type.npy")
    is_bj = (bt == 2) | np.char.endswith(tickers, ".BJ") | np.char.startswith(codes, "8") | np.char.startswith(codes, "4") | np.char.startswith(codes, "920")
    elig = np.asarray(ht) & np.asarray(tr) & (~np.asarray(st)) & (~is_bj[None, :]) & (np.asarray(dl) >= 60) & (np.asarray(cr) >= 1.2) & (np.asarray(a20) >= 2.0) & (~np.asarray(gov))
    cm.close_mm(mmaps[1]); cm.close_mm(mmaps[2]); cm.close_mm(mmaps[4]); cm.close_mm(mmaps[5])

    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800)
        hc = np.array(ht[:, c0:c1])
        acc = np.array(ac_raw[:, c0:c1])
        ac_ff[:, c0:c1] = pd.DataFrame(np.where(hc & (acc > 0), acc, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    cm.close_mm(mmaps[7])

    with open(cm.SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json", encoding="utf-8") as f:
        sw_vocab = json.load(f)

    mdf = pd.read_parquet(extra_cdir / "macro.parquet")
    c3c = mdf["dmp_csi300_close"].to_numpy(np.float64)
    c1kc = mdf["dmp_csi1000_close"].to_numpy(np.float64)
    c3_r5 = np.zeros(T); c3_r5[5:] = c3c[5:] / c3c[:-5] - 1.0
    c1k_r5 = np.zeros(T); c1k_r5[5:] = c1kc[5:] / c1kc[:-5] - 1.0
    g1c = hyst((mdf["dmp_chinext_close"] > mdf["chinext_ma60"]) | (mdf["dmp_csi300_close"] > mdf["csi300_ma60"]) | (mdf["dmp_csi1000_close"] > mdf["csi1000_ma60"]), 3)
    rebound_ok = (c3c > mdf["csi300_ma10"].to_numpy()) | (c1kc > mdf["csi1000_ma10"].to_numpy()) | (c3_r5 > 0.0) | (c1k_r5 > 0.0)

    return {
        "_mmaps": mmaps, "dates": dates, "T": T, "N": N, "codes": codes, "tickers": tickers,
        "sw1_names": sw_vocab["sw1"], "sw2_names": sw_vocab["sw2"],
        "ht": ht, "gov": gov, "a20": a20, "elig": elig, "ac": ac_ff,
        "ao": _mm("adj_open.npy"), "ah": _mm("adj_high.npy"), "pac": _mm("prev_adj_close.npy"),
        "buy_d": _mm("buyable_day.npy"), "sell_d": _mm("sellable_day.npy"),
        "amt_y": _mm("amount_yuan.npy"), "ma20": _mm("ma20.npy"), "ma20_sl5": _mm("ma20_slope5.npy"),
        "r1": _mm("r1.npy"), "r20": _mm("r20.npy"), "amtr20": _mm("amt_ratio20.npy"),
        "upsh1": _mm("upsh_1d.npy"), "ret_lag": _mm("retail_lag_pct.npy"), "xq_5v60": _mm("xq_surge_5v60.npy"),
        "sw1": _mm("sw1.npy"), "sw2": _mm("sw2.npy"),
        "fh_cnt": _mm("fh_cnt.npy"), "pm_prev4q": _mm("pm_prev4q_max.npy"),
        "g1c": g1c, "rebound_ok": rebound_ok,
    }


def _make_minimal_builder(sec_mode: str, rot_pen: int = 0):
    def _b(df: pd.DataFrame, rebound_on: bool, p: dict):
        rkw = df["rk_wave"].to_numpy(np.float32)
        rk20 = df["rk_20cm"].to_numpy(np.float32)
        p180 = df["pos180"].to_numpy(np.float32)
        fh = df["fh_cnt"].to_numpy(np.float32)
        pm = df["pm_prev4q"].to_numpy(np.float32)

        w_pts = np.where(rkw >= 0.90, 10, np.where(rkw >= 0.75, 5, np.where(rk20 >= 0.90, 5, 0)))
        crd = np.where((pm >= 3) | (fh >= 220), -10, np.where((pm >= 2) | (fh >= 120), -5, 0))
        clx = np.where((p180 >= 0.70) & (df["amtr20"].to_numpy(np.float32) >= 2.2) & (df["upsh1"].to_numpy(np.float32) >= 0.35) & (df["r1"].to_numpy(np.float32) < 0), -12, 0)
        sc = 60 + w_pts + df["R2_brk_vol"].to_numpy(np.int32) + df["R3_ignite"].to_numpy(np.int32) + df["R5_fund"].to_numpy(np.int32) + crd + clx

        rk_t5 = df["k2_rk_t5_r20"].to_numpy(np.int16)
        rk_nat = df["k2_rk_native"].to_numpy(np.int16)
        stk = df["sw2_streak"].to_numpy(np.float32)
        k_r20 = df["k2_ew_r20"].to_numpy(np.float32)
        k_r5 = df["k2_ew_r5"].to_numpy(np.float32)
        k_dd40 = df["k2_dd40_min10"].to_numpy(np.float32)
        hl = df["h_lead"].to_numpy(np.float32)
        hl_pos = np.isfinite(hl) & (hl >= 0.0)

        if sec_mode == "NONE":
            pass
        elif sec_mode == "F3_NATIVE":
            sc = sc + np.where(rk_nat <= 8, 10, np.where(rk_nat <= 20, 4, np.where(rk_nat > 40, -8, 0))).astype(np.int32)
        elif sec_mode == "F4_S3TOP5_NO_AS":
            sc = sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32)
        elif sec_mode == "F4_S3TOP5_AS":
            sc = sc + np.where(rk_t5 <= 8, 10, np.where(rk_t5 <= 20, 4, np.where(rk_t5 > 40, -8, 0))).astype(np.int32) - np.where(stk >= 3, 6, 0).astype(np.int32)
        elif sec_mode == "F5_REVERSE":
            low_pb = (np.isfinite(k_dd40) & (k_dd40 <= -0.04)) | (np.isfinite(k_r20) & (k_r20 <= 0.06))
            fresh = np.isfinite(k_r5) & (k_r5 >= 0.015)
            not_hot = (stk < 2.0) & (~(np.isfinite(k_r20) & (k_r20 >= 0.15)))
            overhot = (stk >= 3.0) | (np.isfinite(k_r20) & (k_r20 >= 0.18))
            sc = sc + np.where(low_pb & fresh & hl_pos & not_hot, 10, np.where(overhot, -10, 0)).astype(np.int32)
        else:
            raise ValueError(sec_mode)

        if rot_pen != 0 and not rebound_on:
            sc = sc - rot_pen
        tie = (np.nan_to_num(rkw, nan=0.0) + 0.2 * np.nan_to_num(df["sw2_el"].to_numpy(np.float32), nan=0.5)).astype(np.float32)
        return sc, tie, np.ones(len(df), dtype=bool)
    return _b


def run_m23(work_dir: Path) -> None:
    t0 = time.time()
    env = _load_sim_env_lite(p5.CACHE_NF_FULL, p5.S2_EXTRA_FULL)
    pit_names = cm.load_pit_names(cm.CUTOFF_DATE)
    d2i = {str(d): i for i, d in enumerate(env["dates"])}

    tbl = pd.read_parquet(work_dir / "day_table.parquet")
    day_dfs = {int(ts_k): grp.reset_index(drop=True) for ts_k, grp in tbl.groupby("ts", sort=False)}
    del tbl; gc.collect()

    # Exact parity check vs V2.1 reference trades
    tr_ref = pd.read_csv(cm.S2_V21_DIR / "trades_2021_2026.csv")
    res_f0 = p5.simulate_s2_fast(env, day_dfs, pit_names, cm.TUNE_START, None, 95, "F0_V21")
    tr_f0 = res_f0["trades"]
    assert len(tr_f0) == len(tr_ref) == 31, f"Parity count mismatch: {len(tr_f0)} vs {len(tr_ref)}"
    assert list(tr_f0["ticker"]) == list(tr_ref["ticker"]) and list(tr_f0["signal_date"]) == list(tr_ref["signal_date"]), "Parity trade list mismatch!"

    def _f1_override(fn_col: str):
        # We wrap F1 using pre-stored boolean column in_fnl_no_stock
        def _b(df: pd.DataFrame, rebound_on: bool, p: dict):
            sc = df["score_v21"].to_numpy(np.int32).copy()
            if p.get("pen4", False):
                sc = sc - np.where((~df["ac_gt_ma20"].to_numpy(bool)) & (~df["sB_f"].to_numpy(bool)), 4, 0).astype(np.int32)
            return sc, df["tie_v21"].to_numpy(np.float32), df[fn_col].to_numpy(bool)
        return _b

    variants = [
        ("F0_V21_BE17", "F0", "V2.1锁定基准(3硬门槛+12规则+BE17)", "F0_V21", {}, 95, 0.17, 15),
        ("F0_V21_NOBE", "F0", "V2.1基准去保本(BE=None, Part1对照)", "F0_V21", {}, 95, None, 15),
        ("F1_STOCK_SOFT_0_T95", "F1", "仅废除个股硬过滤(ac<ma20给0分, 保留板块漏斗, T95)", "F7_CUSTOM", {"use_rot_gate": True, "pen4": False, "builder": _f1_override("in_fnl_no_stock")}, 95, 0.17, 14),
        ("F1_STOCK_SOFT_0_CAL", "F1", "仅废除个股硬过滤(ac<ma20给0分, 保留板块漏斗, 21至24校准T93)", "F7_CUSTOM", {"use_rot_gate": True, "pen4": False, "builder": _f1_override("in_fnl_no_stock")}, 93, 0.17, 14),
        ("F1_STOCK_SOFT_M4_T95", "F1", "仅废除个股硬过滤(ac<ma20扣4分, 保留板块漏斗, T95)", "F7_CUSTOM", {"use_rot_gate": True, "pen4": True, "builder": _f1_override("in_fnl_no_stock")}, 95, 0.17, 14),
        ("F1_STOCK_SOFT_M4_CAL", "F1", "仅废除个股硬过滤(ac<ma20扣4分, 保留板块漏斗, 21至24校准T93)", "F7_CUSTOM", {"use_rot_gate": True, "pen4": True, "builder": _f1_override("in_fnl_no_stock")}, 93, 0.17, 14),
        ("F2_FLAT_SW2_TOP6_CAP", "F2", "拆一级套娃+拆SW1容量切: 扁平SW2前6(留SW2容量底线, T104)", "F2_FLAT_SW2_TOP6", {"keep_sw2_cap": True}, 104, 0.17, 13),
        ("F2_FLAT_SW2_TOP10_CAP", "F2", "拆一级套娃+拆SW1容量切: 扁平SW2前10(留SW2容量底线, T104)", "F2_FLAT_SW2_TOP10", {"keep_sw2_cap": True}, 104, 0.17, 13),
        ("F2_FLAT_SW2_TOP15_CAP", "F2", "拆一级套娃+拆SW1容量切: 扁平SW2前15(留SW2容量底线, T107)", "F2_FLAT_SW2_TOP15", {"keep_sw2_cap": True}, 107, 0.17, 13),
        ("F2_FLAT_SW2_TOP6_NOCAP", "F2", "全拆硬切与套娃: 扁平SW2前6(零容量切, 21至24内测Top6胜出T98)", "F2_FLAT_SW2_TOP6", {"keep_sw2_cap": False}, 98, 0.17, 13),
        ("F2_FLAT_SW2_TOP10_NOCAP", "F2", "全拆硬切与套娃: 扁平SW2前10(零容量切, T102)", "F2_FLAT_SW2_TOP10", {"keep_sw2_cap": False}, 102, 0.17, 13),
        ("F3_NATIVE_SOFT_T95", "F3", "全打分主线A(原规则): 原生轮动弹性扣连涨梯度加扣分(+10/+4/-8, T95)", "F3_NATIVE_SOFT", {}, 95, 0.17, 13),
        ("F3_NATIVE_SOFT_CAL", "F3", "全打分主线A(原规则): 原生轮动弹性扣连涨梯度加扣分(+10/+4/-8, 校准T108)", "F3_NATIVE_SOFT", {}, 108, 0.17, 13),
        ("F4_S3_TOP5_SOFT_T95", "F4", "全打分主线B(原规则): 同向照搬主升浪大票前5_20日涨幅梯度加扣分(T95)", "F4_S3_TOP5_SOFT", {}, 95, 0.17, 13),
        ("F4_S3_TOP5_SOFT_CAL", "F4", "全打分主线B(原规则): 同向照搬主升浪大票前5_20日涨幅梯度加扣分(校准T112)", "F4_S3_TOP5_SOFT", {}, 112, 0.17, 13),
        ("F5_REVERSE_ROT_SOFT_T95", "F5", "全打分主线C(原规则): 反向低位回调+刚起势+重罚连涨过热(T95)", "F5_REVERSE_ROT_SOFT", {}, 95, 0.17, 13),
        ("F5_REVERSE_ROT_SOFT_CAL", "F5", "全打分主线C(原规则): 反向低位回调+刚起势+重罚连涨过热(校准T112)", "F5_REVERSE_ROT_SOFT", {}, 112, 0.17, 13),
        ("F6_NO_SEC_KEEP_R7_CAL", "F6", "零板块漏斗与板块分(原规则去R6/R11, 保留R7, T107)", "F6_NO_SEC_KEEP_R7", {}, 107, 0.17, 10),
        ("F6_PURE_STOCK_CAL", "F6", "彻底零板块规则纯个股打分(原规则去板块全部规则, T102)", "F6_PURE_STOCK", {}, 102, 0.17, 8),
        ("F7_CTRL_PURE_STOCK", "F7_CTRL", "极简6规则纯个股基线(零板块规则, 21至24锁定T91)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("NONE", 0)}, 91, 0.17, 6),
        ("F7_CTRL_F3_NATIVE", "F7_CTRL", "极简6规则+主线A原生轮动软打分(21至24锁定T98)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("F3_NATIVE", 0)}, 98, 0.17, 7),
        ("F7_CTRL_F5_REVERSE", "F7_CTRL", "极简6规则+主线C反向低位切换软打分(21至24锁定T101)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("F5_REVERSE", 0)}, 101, 0.17, 7),
        ("F7_CTRL_F4_S3TOP5_NO_AS", "F7_CTRL", "极简6规则+主线B纯主升浪大票前5(无连涨扣分, 21至24锁定T106)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("F4_S3TOP5_NO_AS", 0)}, 106, 0.17, 7),
        ("F7a_WINNER_BE17", "F7", "极简7规则全打分胜出架构(大票前5+连涨>=3扣6+多波弹性, BE17, T106)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("F4_S3TOP5_AS", 0)}, 106, 0.17, 7),
        ("F7a_WINNER_BE17_T105", "F7", "极简7规则胜出架构平台邻点对照(BE17, T105)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("F4_S3TOP5_AS", 0)}, 105, 0.17, 7),
        ("F7b_WINNER_NOBE", "F7", "极简7规则全打分胜出架构去保本(BE=None, T104)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("F4_S3TOP5_AS", 0)}, 104, None, 7),
        ("F7b_WINNER_NOBE_T106", "F7", "极简7规则全打分胜出架构去保本对照(BE=None, T106)", "F7_CUSTOM", {"use_rot_gate": True, "builder": _make_minimal_builder("F4_S3TOP5_AS", 0)}, 106, None, 7),
        ("F7c_WINNER_ROTSOFT6", "F7", "极简7规则胜出架构+大盘轮动闸门软化为扣6分(T106)", "F7_CUSTOM", {"use_rot_gate": False, "builder": _make_minimal_builder("F4_S3TOP5_AS", 6)}, 106, 0.17, 7),
        ("F7d_WINNER_ROTOFF", "F7", "极简7规则胜出架构+完全取消大盘轮动闸门(T106)", "F7_CUSTOM", {"use_rot_gate": False, "builder": _make_minimal_builder("F4_S3TOP5_AS", 0)}, 106, 0.17, 7),
    ]

    abl_rows = []
    tr_winner = None
    nav_winner = None

    for vid, grp, desc, cfg, p_d, thr, bep, n_rules in variants:
        res_v = p5.simulate_s2_fast(env, day_dfs, pit_names, cm.TUNE_START, None, thr, cfg, p_d, bep, None)
        tr_v = res_v["trades"]
        if vid == "F7a_WINNER_BE17":
            tr_winner = tr_v.copy()
            nav_winner = res_v["daily_ret"].copy()

        gap_v = cm.eval_inst_leader_gaps(
            tr_v, 30, env["dates"], env["tickers"], env["codes"], env["sw1"], env["sw2"],
            env["sw1_names"], env["sw2_names"], env["elig"], env["fh_cnt"], env["pm_prev4q"], env["ht"], env["sell_d"],
            env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], pit_names,
            lambda ts_x, ent_x, bj_x, oj_x: {"bucket": "NA", "score": 0, "rank_funnel": -1, "rank_broad": -1, "detail": ""},
        ) if not tr_v.empty else pd.DataFrame()

        for seg_nm, d0, d1 in [
            ("IS_2021_2024", cm.TUNE_START, cm.TUNE_END),
            ("OOS_2025_2026", cm.BLIND_START, cm.CUTOFF_DATE),
            ("FIVE_Y_2022_2026", cm.FIVE_Y_START, cm.CUTOFF_DATE),
        ]:
            ns = cm.summarize_north_star(tr_v, d0, d1)
            g_sub = gap_v[(gap_v["signal_date"] >= d0) & (gap_v["signal_date"] <= d1)] if not gap_v.empty else pd.DataFrame()
            abl_rows.append({
                "variant_id": vid, "family": grp, "description": desc, "thr": int(thr), "n_rules": int(n_rules),
                "be_mode": "BE17" if bep is not None else "NO_BE", "segment": seg_nm,
                "n_trades": ns.get("n_trades", 0),
                "mfe60_ge40_vol2x_pct": ns.get("mfe60_ge40_vol2x_pct"), "mfe60_ge40_pct": ns.get("mfe60_ge40_pct"),
                "mfe40_ge20_pct": ns.get("mfe40_ge20_pct"), "mfe30_ge30_pct": ns.get("mfe30_ge30_pct"),
                "mfe30_ge40_pct": ns.get("mfe30_ge40_pct"),
                "med_mfe60_pct": ns.get("med_mfe60_pct"), "mean_mfe60_pct": ns.get("mean_mfe60_pct"),
                "med_mfe30_pct": ns.get("med_mfe30_pct"), "mean_mfe30_pct": ns.get("mean_mfe30_pct"),
                "flop20_lt5_pct": ns.get("flop20_lt5_pct"),
                "inst20_hold_med_gap_top1_pp": round(float(g_sub["inst20_hold_gap_top1_mfe_pp"].median()), 2) if len(g_sub) else None,
                "inst20_hold_med_our_pctile": round(float(g_sub["inst20_hold_our_mfe_pctile"].median()), 2) if len(g_sub) else None,
                "inst20_30d_med_gap_top1_pp": round(float(g_sub["inst20_30d_gap_top1_mfe_pp"].median()), 2) if len(g_sub) else None,
                "inst50_hold_med_gap_top1_pp": round(float(g_sub["inst50_hold_gap_top1_mfe_pp"].median()), 2) if len(g_sub) else None,
            })

    f0_5y = [r for r in abl_rows if r["variant_id"] == "F0_V21_BE17" and r["segment"] == "FIVE_Y_2022_2026"][0]
    assert abs(f0_5y["inst20_hold_med_gap_top1_pp"] - 73.75) < 0.05, f"F0 5Y Inst20 gap mismatch: {f0_5y}"

    assert tr_winner is not None and nav_winner is not None
    cmp_rows: list[dict] = []
    for var_lbl, df_t in [("V21_BASE", tr_f0), ("F7a_WINNER_BE17", tr_winner)]:
        for i_r, r in enumerate(df_t.itertuples(index=False), 1):
            cmp_rows.append({
                "record_kind": "TRADE_COMPARE", "variant": var_lbl, "trade_idx": i_r,
                "signal_date": str(r.signal_date), "entry_date": str(r.entry_date), "exit_date": str(r.exit_date),
                "hold_days": int(r.hold_days), "ticker": str(r.ticker), "name": str(r.name), "sw2": str(r.sw2),
                "score": int(r.score), "exit_reason": str(r.exit_reason),
                "mfe_h_20": float(r.mfe_h_20), "mfe_h_30": float(r.mfe_h_30), "mfe_h_40": float(r.mfe_h_40),
                "mfe_h_60": float(r.mfe_h_60), "vol_x_60": float(r.vol_x_60),
                "is_td60_2x": int(float(r.mfe_h_60) >= 40.0 and float(r.vol_x_60) >= 2.0),
                "is_flop20": int(float(r.mfe_h_20) < 5.0),
                "v21_status": "", "f7_rank_on_sig_date": None, "f7_score_on_sig_date": None, "f7_trade_hit": "", "rescue_verdict": "",
            })

    builder_f7 = _make_minimal_builder("F4_S3TOP5_AS", 0)
    gap_v21_ref = pd.read_csv(cm.OUT_DIR / "inst_leader_gap_s2.csv")
    audit_targets = list(NAMED_ROCKETS)
    seen_pairs = {(tk, ds) for tk, _, ds in audit_targets}
    for _, gr in gap_v21_ref.iterrows():
        key_p = (str(gr["inst20_hold_top1_ticker"]), str(gr["signal_date"]))
        if str(gr["inst20_hold_autopsy_bucket"]) != "0_CAPTURED_TOP1" and key_p not in seen_pairs:
            audit_targets.append((key_p[0], str(gr["inst20_hold_top1_name"]), key_p[1]))
            seen_pairs.add(key_p)

    for tk_t, nm_t, sig_ds in audit_targets:
        ts = d2i.get(sig_ds, -1)
        if ts < 0 or ts not in day_dfs:
            continue
        df_d = day_dfs[ts]
        ent_t = ts + 1
        j_arr = np.flatnonzero(env["tickers"] == tk_t)
        j_t = int(j_arr[0]) if len(j_arr) else -1
        row_d = df_d[df_d["j"] == j_t]
        in_elig = bool(len(row_d) > 0)
        v21_sc = int(row_d.iloc[0]["score_v21"]) if in_elig else -1
        v21_fnl = bool(row_d.iloc[0]["in_fnl_v21"]) if in_elig else False

        df_f7_s = p5.score_and_filter_day(df_d, bool(env["rebound_ok"][ts]), "F7_CUSTOM", {"use_rot_gate": True, "builder": builder_f7})
        js_s = df_f7_s["j"].to_numpy(np.int32)
        buy_ok = np.asarray(env["buy_d"][ent_t, js_s], bool) & np.isfinite(env["ao"][ent_t, js_s]) & (np.asarray(env["ao"][ent_t, js_s]) > 0)
        df_f7_b = df_f7_s[buy_ok].reset_index(drop=True)
        hit_f7 = df_f7_b[df_f7_b["j"] == j_t]
        f7_rk = int(hit_f7.index[0] + 1) if len(hit_f7) else -1
        f7_sc = int(hit_f7.iloc[0]["score"]) if len(hit_f7) else -1

        tr_same = tr_winner[tr_winner["ticker"] == tk_t]
        tr_near = tr_same[(tr_same["sig_t"] >= ts - 15) & (tr_same["sig_t"] <= ts + 30)] if not tr_same.empty else pd.DataFrame()
        tr_on_day = tr_winner[tr_winner["signal_date"] == sig_ds]

        mfe60_v = vx60_v = np.nan
        if j_t >= 0 and ent_t < env["T"] and bool(env["ht"][ent_t, j_t]) and np.isfinite(env["ao"][ent_t, j_t]) and env["ao"][ent_t, j_t] > 0:
            md = cm.compute_forward_mfe_vx(ent_t, ts, np.array([j_t]), env["ht"], env["ao"], env["ah"], env["ac"], env["amt_y"], env["a20"], env["T"], horizons=(60,))
            mfe60_v = round(float(md["mfe60"][0]), 2); vx60_v = round(float(md["vx60"][0]), 2)

        if not tr_near.empty:
            r_hit = tr_near.iloc[0]
            f7_hit_s = f"{r_hit['signal_date']}买入(sc={int(r_hit['score'])},60d={float(r_hit['mfe_h_60']):.1f}%)"
            verdict = "直接买中救回"
        elif f7_rk == 1 and f7_sc >= 106:
            f7_hit_s = f"当日排第1(sc={f7_sc}>=106,因单槽在持或高开让位)"
            verdict = "当日排第1已解锁"
        elif 1 <= f7_rk <= 10 and f7_sc >= 106:
            f7_hit_s = f"当日达标排第{f7_rk}(sc={f7_sc}>=106)"
            verdict = "达标进前10已解锁"
        elif f7_sc >= 100:
            f7_hit_s = f"当日排第{f7_rk}(sc={f7_sc},接近门槛106)"
            verdict = "硬封锁已解除接近门槛"
        else:
            on_s = f"当日选{tr_on_day.iloc[0]['name']}({float(tr_on_day.iloc[0]['mfe_h_60']):.1f}%)" if not tr_on_day.empty else "当日非空仓或无买点"
            f7_hit_s = f"当日排第{f7_rk}(sc={f7_sc}); {on_s}"
            verdict = "已解除硬封锁但分值未达106" if in_elig else "不满足底层可交易底线"

        g_match = gap_v21_ref[(gap_v21_ref["signal_date"] == sig_ds) & (gap_v21_ref["inst20_hold_top1_ticker"] == tk_t)]
        v21_bkt = str(g_match.iloc[0]["inst20_hold_autopsy_bucket"]) if len(g_match) else "D_HARD_FILTER_BLOCKED"
        v21_det = str(g_match.iloc[0]["inst20_hold_autopsy_detail"]) if len(g_match) else f"in_fnl={v21_fnl}, sc={v21_sc}"

        cmp_rows.append({
            "record_kind": "NAMED_ROCKET_AUDIT" if (tk_t, sig_ds) in {(x[0], x[2]) for x in NAMED_ROCKETS} else "OTHER_INST20_AUDIT",
            "variant": "COMPARE_V21_VS_F7a", "trade_idx": 0,
            "signal_date": sig_ds, "entry_date": str(env["dates"][ent_t]) if ent_t < env["T"] else "", "exit_date": "", "hold_days": 0,
            "ticker": tk_t, "name": nm_t, "sw2": env["sw2_names"][int(env["sw2"][ts, j_t])] if j_t >= 0 else "",
            "score": int(v21_sc), "exit_reason": "", "mfe_h_20": np.nan, "mfe_h_30": np.nan, "mfe_h_40": np.nan,
            "mfe_h_60": mfe60_v, "vol_x_60": vx60_v,
            "is_td60_2x": int(np.isfinite(mfe60_v) and mfe60_v >= 40.0 and np.isfinite(vx60_v) and vx60_v >= 2.0),
            "is_flop20": 0, "v21_status": f"{v21_bkt}: {v21_det}",
            "f7_rank_on_sig_date": f7_rk, "f7_score_on_sig_date": f7_sc,
            "f7_trade_hit": f7_hit_s, "rescue_verdict": verdict,
        })

    for m in env["_mmaps"]:
        cm.close_mm(m)
    gc.collect()

    pd.DataFrame(abl_rows).to_csv(work_dir / "s2_overhaul_ablation.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cmp_rows).to_csv(work_dir / "s2_rescued_rockets_compare.csv", index=False, encoding="utf-8-sig")
    tr_f0.to_csv(work_dir / "f0_trades.csv", index=False, encoding="utf-8-sig")
    tr_winner.to_csv(work_dir / "f7_winner_trades.csv", index=False, encoding="utf-8-sig")
    np.save(work_dir / "f7_winner_nav.npy", nav_winner)

    meta = {"rss_mb": cm.rss_mb(), "elapsed_sec": round(time.time() - t0, 1), "n_variants": len(variants)}
    (work_dir / "m23_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    assert meta["rss_mb"] < 1800.0, f"M23 RSS exceeded 1.8 GB: {meta['rss_mb']}"
    print(f"[M23 Worker] Done in {meta['elapsed_sec']}s RSS={meta['rss_mb']} MB")


if __name__ == "__main__":
    run_m23(Path(sys.argv[1]))
