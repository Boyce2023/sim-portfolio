#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""part4_s5ban_abn12_boundary_slope.py — Fine boundary & soft-slope audit for s_5ban & s_abn12 in Wave 5B."""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

T2_DIR = Path(__file__).resolve().parent
if str(T2_DIR) not in sys.path:
    sys.path.insert(0, str(T2_DIR))

import _t2_common as t2  # noqa: E402
import _abn_engine as abn_eng  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _hd_common as hdc  # noqa: E402
import _w4a_builder as wb  # noqa: E402
import s5_s43_integration as s5i  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402


def run_s5ban_audit(ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit s_5ban mkt_amt < 2.2T decay curves & Wave 5B H2/26Full counterfactual sweeps."""
    df5 = pd.read_parquet(t2.W2C_DIR / "_cache/s5ban_5y_enriched.parquet")
    df5 = df5[df5["buy_date"] <= "2026-12-03"].copy()
    c_clean = (df5["zdjk_active"].fillna(False) == False) & (df5["reg_letter_10d"].fillna(0) == 0)
    c_a34 = (df5["space_10d100_t1"].fillna(100.0) > 0.0) & (df5["space_30d200_t1"].fillna(200.0) > 15.0)
    sz_clean = df5[(df5["mkt"] == "SZ") & c_clean & c_a34].copy()

    # Also build exact 2026 actionable_sz_avoid_sw table (from comp["pack"]["df_5b"])
    d5_26 = ctx["comp"]["pack"]["df_5b"][ctx["comp"]["pack"]["df_5b"]["actionable_sz_avoid_sw"]].copy()
    d5_26["mkt_t"] = d5_26["signal_date"].astype(str).str[:10].map(ctx["raw_pit"]["mkt_amt_t"]).fillna(0.0)
    d5_26 = d5_26[d5_26["buy_date"] <= "2026-12-03"].copy()

    # 1. Decay curves
    pds_5y = [("21_24", "2021-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-03"), ("26_H2", "2026-07-01", "2026-12-03"), ("ALL", "2021-01-01", "2026-12-03")]
    dec_rows = []
    mt = sz_clean["mkt_t"]
    dec_rows.extend(t2.eval_decay_buckets(sz_clean, "SZ_CleanA34__mkt_t", [
        ("<1.0T", mt < 1.0), ("[1.0,1.4T)", mt.between(1.0, 1.3999)), ("[1.4,1.6T)", mt.between(1.4, 1.5999)),
        ("[1.6,1.8T)", mt.between(1.6, 1.7999)), ("[1.8,2.0T)", mt.between(1.8, 1.9999)),
        ("[2.0,2.2T)", mt.between(2.0, 2.1999)), ("[2.2,2.5T)", mt.between(2.2, 2.4999)),
        ("[2.5,3.0T)", mt.between(2.5, 2.9999)), (">=3.0T", mt >= 3.0),
    ], "net_ret_080", "buy_date", pds_5y))
    dec_rows.extend(t2.eval_decay_buckets(sz_clean, "SZ_CleanA34__yizi_max_run", [
        ("0", sz_clean["yizi_max_run_5b"] == 0), ("1", sz_clean["yizi_max_run_5b"] == 1),
        ("2", sz_clean["yizi_max_run_5b"] == 2), (">=3", sz_clean["yizi_max_run_5b"] >= 3),
    ], "net_ret_080", "buy_date", pds_5y))
    pds_26 = [("26_H1", "2026-01-01", "2026-06-30"), ("26_H2", "2026-07-01", "2026-12-03"), ("26_ALL", "2026-01-01", "2026-12-03")]
    mt26 = d5_26["mkt_t"]
    dec_rows.extend(t2.eval_decay_buckets(d5_26, "26ActSZ__mkt_t", [
        ("<1.6T", mt26 < 1.6), ("[1.6,1.8T)", mt26.between(1.6, 1.7999)), ("[1.8,2.0T)", mt26.between(1.8, 1.9999)),
        ("[2.0,2.2T)", mt26.between(2.0, 2.1999)), (">=2.2T", mt26 >= 2.2),
    ], "net_ret_080", "buy_date", pds_26))

    # 2. Wave 5B sweeps on BOTH H2_26 (actual active window) and CF_26Full (counterfactual full 2026)
    cfg_no_u6 = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    d30_h2, pm3, sp3 = wb.build_step_dfs(ctx["comp"], cfg_no_u6, "TrackB_Tier0_SZ", "030")
    d80_h2, _, _ = wb.build_step_dfs(ctx["comp"], cfg_no_u6, "TrackB_Tier0_SZ", "080")
    d30_fy, _, _ = wb.build_step_dfs(ctx["comp"], cfg_no_u6, "TrackB_Tier0_SZ_FY26", "030")
    d80_fy, _, _ = wb.build_step_dfs(ctx["comp"], cfg_no_u6, "TrackB_Tier0_SZ_FY26", "080")

    amt_map = ctx["raw_pit"]["mkt_amt_t"]
    yz_map = dict(zip(df5["buy_date"].astype(str) + "|" + df5["code6"].astype(str), df5["yizi_max_run_5b"]))
    rt_map = dict(zip(df5["buy_date"].astype(str) + "|" + df5["code6"].astype(str), df5["real_turn_sig"]))

    def _filt_5ban(df_in: pd.DataFrame, amt_lim: float, soft_mode: str | None = None) -> pd.DataFrame:
        d = df_in.copy()
        is5 = (d["sid"] == "s_5ban").to_numpy(bool)
        if not is5.any():
            return d
        sd = d["sig_date"].astype(str).str[:10]
        amt = sd.map(amt_map).fillna(0.0).to_numpy(float)
        if soft_mode is None:
            drop = is5 & (amt >= amt_lim)
            return d[~drop].copy()
        ks = (d["buy_date"].astype(str).str[:10] + "|" + d["code6"].astype(str).str.zfill(6))
        yz = ks.map(yz_map).fillna(9).to_numpy(float)
        rt = ks.map(rt_map).fillna(0.0).to_numpy(float)
        if soft_mode == "soft_2.0_2.4_yizi0_rt35":
            # <2.0T pass; [2.0T, 2.4T) pass ONLY if yizi_max_run==0 & real_turn>=35%; >=2.4T veto
            drop = is5 & ((amt >= 2.4) | ((amt >= 2.0) & ((yz > 0) | (rt < 35.0))))
        elif soft_mode == "soft_2.2_2.5_yizi0":
            drop = is5 & ((amt >= 2.5) | ((amt >= 2.2) & (yz > 0)))
        else:
            raise ValueError(soft_mode)
        return d[~drop].copy()

    sw_rows = []
    for scope_nm, b30, b80 in [("H2_Applicable", d30_h2, d80_h2), ("CF_26Full", d30_fy, d80_fy)]:
        for lim in (1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 2.2, 2.4, 2.6, 2.8, 3.0, 99.0):
            r = t2.eval_w5b_variant(
                ctx, f"{scope_nm}__amt_lt_{lim:.1f}T",
                ctx["d30_m2"], ctx["d80_m2"], _filt_5ban(b30, lim), _filt_5ban(b80, lim),
                apply_u6_5ban_amt=False, do_strip=True, target_sid="s_5ban",
            )
            sw_rows.append(r)
        for sm in ("soft_2.0_2.4_yizi0_rt35", "soft_2.2_2.5_yizi0"):
            r = t2.eval_w5b_variant(
                ctx, f"{scope_nm}__{sm}",
                ctx["d30_m2"], ctx["d80_m2"], _filt_5ban(b30, 99.0, sm), _filt_5ban(b80, 99.0, sm),
                apply_u6_5ban_amt=False, do_strip=True, target_sid="s_5ban",
            )
            sw_rows.append(r)

    return pd.DataFrame(dec_rows), pd.DataFrame(sw_rows)


def build_abn12_unbounded_with_reset_fix(ctx: dict[str, Any]) -> pd.DataFrame:
    """Build widened s_abn12 pool (open in [-7%,+7%], real_turn>15%, sp<=25%) with exact reset-fixed ZTRide93."""
    hce = pd.read_parquet(t2.HD_DIR / "_cache/hd_candidates_enriched.parquet")
    px_b = pickle.load(open(t2.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    m_base = (
        hce["t1_mkt"].isin(["SH10", "SZ10"]) & (~hce["t1_is_st"].astype(bool))
        & (hce["t1_listed_days"] > 20) & (hce["t1_max_streak_20d"] >= 3)
        & hce["t1_days_since_last_zt"].between(1, 5) & (hce["t1_amt_yi"] >= 8.0)
        & (hce["t1_reg_risk_10d"] > 0) & (hce["t1_reg_letter_10d"] == 0)
        & (~hce["t1_zdjk_active"].astype(bool)) & (~hce["open_zt"].astype(bool)) & (~hce["open_dt"].astype(bool))
        & (hce["buy_d"] <= "2026-12-03")
        & hce["open_ret"].between(-0.07, 0.07) & (hce["t1_real_turn_pct"] > 15.0) & (hce["t1_min_abn_space"] <= 25.0)
    )
    sub_raw = hce[m_base].copy().reset_index(drop=True)
    target_codes = set(sub_raw["code6"].astype(str).str.zfill(6))

    sfc = pd.read_parquet(t2.SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "board_type", "listed_days", "adj_close", "ret", "float_mv_yi"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["board_type"].isin(["SH10", "SZ10", "20cm"]) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    all_dts = sorted(sfc["date"].unique())
    d2pos = {d: i for i, d in enumerate(all_dts)}
    bms = abn_eng.load_benchmarks(sfc[["date", "code6", "ret", "float_mv_yi"]], all_dts)
    bm_arrs = {k: [bms[k].get(d, 0.0) for d in all_dts] for k in ("60", "00", "30", "68")}

    trig_map: dict[str, tuple[list[str], list[str]]] = {}
    for c6, g in sfc[sfc["code6"].isin(target_codes)].sort_values(["code6", "date"], kind="mergesort").groupby("code6", sort=False):
        pref = str(c6)[:2]
        dts = g["date"].tolist()
        ab = abn_eng.compute_stock_pit_abnormal(
            dts, g["adj_close"].fillna(0.0).astype(float).tolist(), g["listed_days"].fillna(0.0).astype(float).tolist(),
            [d2pos[d] for d in dts], bm_arrs[pref], 30.0 if pref in ("30", "68") else 20.0, [True] * len(dts),
        )
        trig_map[str(c6)] = ([dts[i] for i, v in enumerate(ab["trig10"]) if v], [dts[i] for i, v in enumerate(ab["trig30"]) if v])

    def _double_dev_px_93_reset(c6: str, dc: dict[str, Any], k: int, sh_map: dict[str, float], sz_map: dict[str, float]) -> float:
        if k < 1:
            return 99999.0
        imap = sh_map if str(c6).startswith("60") else sz_map
        dt_prev = dc["dates"][k - 1]
        ir = imap.get(dt_prev)
        adj_k = float(dc["adjf"][k])
        if not ir or adj_k <= 0:
            return 99999.0
        t10, t30 = trig_map.get(str(c6).zfill(6), ([], []))
        f10 = max([d for d in t10 if d <= dt_prev], default="1900-01-01")
        f30 = max([d for d in t30 if d <= dt_prev], default="1900-01-01")
        bp = 99999.0
        for win, dev, fl in ((10, 0.93, f10), (30, 1.93, f30)):
            for m in range(1, min(win + 1, k + 1)):
                p = k - m
                dp = dc["dates"][p]
                if dp < fl:
                    break
                bi = imap.get(dp)
                bc = float(dc["ac"][p]) / adj_k
                if bi and bc > 0:
                    bp = min(bp, bc * (1.0 + dev + (ir / bi - 1.0)))
        return float(bp)

    cal_5y_all = sorted({str(d)[:10] for d in ctx["assets"]["ra_full"]["cal_5y"]} | set(ctx["assets"]["cal_full"]))
    orig_fn = hdc.double_dev_px_93
    try:
        hdc.double_dev_px_93 = _double_dev_px_93_reset
        a30 = s5i.build_abn_s4_records(sub_raw, px_b, cal_5y_all, "zt_ride_93", 0.0030)
        a80 = s5i.build_abn_s4_records(sub_raw, px_b, cal_5y_all, "zt_ride_93", 0.0080)
    finally:
        hdc.double_dev_px_93 = orig_fn

    # Attach exact metadata from sub_raw onto a80/a30
    meta = sub_raw[["buy_d", "code6", "t1_date", "open_ret", "t1_real_turn_pct", "t1_min_abn_space", "t1_days_since_last_zt", "t1_amt_yi"]].copy()
    meta["code6"] = meta["code6"].astype(str).str.zfill(6)
    meta["buy_date"] = meta["buy_d"].astype(str).str[:10]
    a80["code6"] = a80["code6"].astype(str).str.zfill(6)
    a30["code6"] = a30["code6"].astype(str).str.zfill(6)
    m80 = a80.merge(meta.drop(columns=["buy_d"]), on=["buy_date", "code6"], how="left")
    m80["sig_date"] = m80["t1_date"].astype(str).str[:10]
    m80["net_ret_080"] = m80["net_ret"]
    m80["net_ret_030"] = a30["net_ret"].values
    m80["mtm_030"] = a30["mtm_pairs_json"].values
    for col, val in [("space_10d100_t1", 5.0), ("space_30d200_t1", 20.0), ("reg_letter_10d", 0), ("zdjk_active", False), ("mkt_ice_3d_max", 0)]:
        if col not in m80.columns:
            m80[col] = val
    return m80


def run_abn12_audit(ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit s_abn12 open_ret / real_turn / min_abn_space decay curves, 5Y 4-period solo, and Wave5B M4."""
    m80 = build_abn12_unbounded_with_reset_fix(ctx)
    # Verify exact parity with BASE S3_Pure (open in [-3,3], rt>35, sp in (0,12])
    m_s3_b = (m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 12.0) & (m80["t1_real_turn_pct"] > 35.0) & m80["open_ret"].between(-0.03, 0.03)
    ref_s3 = ctx["comp"]["abn_s3"][1]
    assert len(m80[m_s3_b]) == len(ref_s3), f"s_abn12 parity mismatch: {len(m80[m_s3_b])} vs {len(ref_s3)}"

    # 1. Decay curves (hold other 2 gates at BASE so marginal effect is clean; also show ds_zt)
    pds_4 = [("21_22", "2021-01-01", "2022-12-31"), ("23_24", "2023-01-01", "2024-12-31"), ("21_24", "2021-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-03"), ("ALL", "2021-01-01", "2026-12-03")]
    dec_rows = []
    # Open_ret (holding sp in (0,12], rt>35)
    d_op = m80[(m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 12.0) & (m80["t1_real_turn_pct"] > 35.0)].copy()
    op = d_op["open_ret"]
    dec_rows.extend(t2.eval_decay_buckets(d_op, "open_ret", [
        ("[-7%,-5%)", (op >= -0.07) & (op < -0.05)), ("[-5%,-4%)", (op >= -0.05) & (op < -0.04)),
        ("[-4%,-3%)", (op >= -0.04) & (op < -0.03)), ("[-3%,-2%)", (op >= -0.03) & (op < -0.02)),
        ("[-2%,0%)", (op >= -0.02) & (op < 0.0)), ("[0%,+2%]", (op >= 0.0) & (op <= 0.02)),
        ("(+2%,+3%]", (op > 0.02) & (op <= 0.03)), ("(+3%,+4.5%]", (op > 0.03) & (op <= 0.045)),
        (">+4.5%", op > 0.045),
    ], "net_ret_080", "buy_date", pds_4))
    # Real turn (holding sp in (0,12], open in [-3%,+3%])
    d_rt = m80[(m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 12.0) & m80["open_ret"].between(-0.03, 0.03)].copy()
    rt = d_rt["t1_real_turn_pct"]
    dec_rows.extend(t2.eval_decay_buckets(d_rt, "real_turn_pct", [
        ("(15,25]", rt.between(15, 25)), ("(25,30]", rt.between(25.001, 30)),
        ("(30,35]", rt.between(30.001, 35)), ("(35,40]", rt.between(35.001, 40)),
        ("(40,50]", rt.between(40.001, 50)), ("(50,65]", rt.between(50.001, 65)), (">65%", rt > 65),
    ], "net_ret_080", "buy_date", pds_4))
    # Min abn space (holding rt>35, open in [-3%,+3%])
    d_sp = m80[(m80["t1_real_turn_pct"] > 35.0) & m80["open_ret"].between(-0.03, 0.03)].copy()
    sp = d_sp["t1_min_abn_space"]
    dec_rows.extend(t2.eval_decay_buckets(d_sp, "min_abn_space", [
        ("<=-3%", sp <= -3.0), ("(-3%,0%]", (sp > -3.0) & (sp <= 0.0)),
        ("(0%,2%]", (sp > 0.0) & (sp <= 2.0)), ("(2%,5%]", (sp > 2.0) & (sp <= 5.0)),
        ("(5%,8%]", (sp > 5.0) & (sp <= 8.0)), ("(8%,10%]", (sp > 8.0) & (sp <= 10.0)),
        ("(10%,12%]", (sp > 10.0) & (sp <= 12.0)), ("(12%,15%]", (sp > 12.0) & (sp <= 15.0)),
        ("(15%,20%]", (sp > 15.0) & (sp <= 20.0)), ("(20%,25%]", (sp > 20.0) & (sp <= 25.0)),
    ], "net_ret_080", "buy_date", pds_4))
    # ds_zt (BASE S3_Pure)
    d_ds = m80[m_s3_b].copy()
    dec_rows.extend(t2.eval_decay_buckets(d_ds, "ds_zt", [(f"ds={k}", d_ds["t1_days_since_last_zt"] == k) for k in (1, 2, 3, 4, 5)], "net_ret_080", "buy_date", pds_4))

    # 2. Standalone 5Y 4-period + Wave 5B SubSolo & M4 sweeps
    cal_5y = sorted([d for d in ctx["cal_all"] if "2021-01-04" <= d <= "2026-12-03"])
    rk_sub = t2.s2b.make_custom_rank_key({"s_abn12": 1.0, "s_duli_4b": 2.0}, "s4_default", None)
    d4_30, d4_80 = ctx["comp"]["d4_oct"][0], ctx["comp"]["d4_oct"][1]
    assets, prev_all, rp = ctx["assets"], ctx["prev_all"], ctx["raw_pit"]

    specs: list[tuple[str, pd.Series]] = [
        ("00_BASE_S3Pure", m_s3_b),
        ("01_BASE_S4Pure(ds1..2)", m_s3_b & m80["t1_days_since_last_zt"].between(1, 2)),
    ]
    for lo, hi in [(-0.02, 0.02), (-0.035, 0.035), (-0.04, 0.04), (-0.045, 0.045), (-0.05, 0.03), (-0.03, 0.045), (-0.04, 0.02)]:
        specs.append((f"OPEN_{lo*100:.1f}_{hi*100:+.1f}", (m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 12.0) & (m80["t1_real_turn_pct"] > 35.0) & m80["open_ret"].between(lo, hi)))
    for rt_min in (20.0, 25.0, 30.0, 40.0, 45.0, 50.0):
        specs.append((f"RT_gt_{rt_min:.0f}", (m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 12.0) & (m80["t1_real_turn_pct"] > rt_min) & m80["open_ret"].between(-0.03, 0.03)))
    for sp_hi in (6.0, 8.0, 10.0, 15.0, 18.0, 20.0, 25.0):
        specs.append((f"SP_hi_{sp_hi:.0f}", (m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= sp_hi) & (m80["t1_real_turn_pct"] > 35.0) & m80["open_ret"].between(-0.03, 0.03)))
    for sp_lo in (-2.0, -1.0, 1.0, 2.0):
        specs.append((f"SP_lo_{sp_lo:+.0f}", (m80["t1_min_abn_space"] > sp_lo) & (m80["t1_min_abn_space"] <= 12.0) & (m80["t1_real_turn_pct"] > 35.0) & m80["open_ret"].between(-0.03, 0.03)))

    # Soft-slope composite admission: narrow passes unconditionally; wide (open [-4.5,4], rt>30, sp<=15) passes if ds_zt<=2 & rt>=45 & sp<=10
    wide_zone = (m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 15.0) & (m80["t1_real_turn_pct"] > 30.0) & m80["open_ret"].between(-0.045, 0.04)
    high_conv = (m80["t1_days_since_last_zt"] <= 2) & (m80["t1_real_turn_pct"] >= 45.0) & (m80["t1_min_abn_space"] <= 10.0)
    specs.append(("SOFT_S3_WideHighConv", m_s3_b | (wide_zone & high_conv)))
    soft_rt = m80["t1_real_turn_pct"] >= np.where(m80["t1_min_abn_space"] <= 12.0, 35.0, 50.0)
    specs.append(("SOFT_SP15_RequireRT50", (m80["t1_min_abn_space"] > 0) & (m80["t1_min_abn_space"] <= 15.0) & soft_rt & m80["open_ret"].between(-0.03, 0.03)))

    sw_rows = []
    for nm, mask in specs:
        s80 = m80[mask].copy()
        s30 = s80.copy()
        s30["net_ret"], s30["mtm_pairs_json"] = s80["net_ret_030"], s80["mtm_030"]

        # 5Y single-slot (all 4 periods + OOS)
        r30_5y = fe.run_daybyday_forward_mirror(assets, s30, rk_sub, cal_5y, prev_all, rp["hs300_map"], "030", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True)
        r80_5y = fe.run_daybyday_forward_mirror(assets, s80, rk_sub, cal_5y, prev_all, rp["hs300_map"], "080", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True)
        p5_2122 = fe.calc_full_d15_metrics(r30_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2021-01-04", "2022-12-31")
        p5_2324 = fe.calc_full_d15_metrics(r30_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2023-01-01", "2024-12-31")
        p5_2124 = fe.calc_full_d15_metrics(r30_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2021-01-04", "2024-12-31")
        p5_25 = fe.calc_full_d15_metrics(r30_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2025-01-01", "2025-12-31")
        p5_26 = fe.calc_full_d15_metrics(r30_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2026-01-01", "2026-12-03")
        p5_all = fe.calc_full_d15_metrics(r30_5y["dr"], r80_5y["dr"], r80_5y["c300"], r80_5y["tdf"], r80_5y["cal"], "2021-01-04", "2026-12-03")

        # Wave 5B M4 (25% SubAccount + Strict0925_PosLock & DailyCap100)
        sub30 = pd.concat([s30, d4_30], ignore_index=True)
        sub80 = pd.concat([s80, d4_80], ignore_index=True)
        m4 = fe.run_m4_buyflat_cap100(assets, ctx["r30_m3"], ctx["r80_m3"], sub30, sub80, ctx["cal_l2"], prev_all, rp["hs300_map"], ctx["zdjk_fn"], w_s=0.25)
        solo_2y = fe.calc_full_d15_metrics(m4["sub_solo_30"]["dr"], m4["sub_solo_80"]["dr"], m4["sub_solo_80"]["c300"], m4["sub_solo_80"]["tdf"], m4["cal"], "2025-02-13", "2026-12-03")
        m4_st = fe.calc_full_d15_metrics(m4["strict0925_30"], m4["strict0925_80"], m4["c300"], m4["strict0925_tdf"], m4["cal"], "2025-02-13", "2026-12-03")
        m4_dy = fe.calc_full_d15_metrics(m4["daily_30"], m4["daily_80"], m4["c300"], m4["daily_tdf"], m4["cal"], "2025-02-13", "2026-12-03")
        m4_dy_26 = fe.calc_full_d15_metrics(m4["daily_30"], m4["daily_80"], m4["c300"], m4["daily_tdf"], m4["cal"], "2026-01-01", "2026-12-03")

        sw_rows.append({
            "scheme": nm, "raw_n": int(len(s80)),
            "s5y_n": p5_all["n"], "s5y_wr%": p5_all["wr%"], "s5y_80x": p5_all["nav_80x"], "s5y_mdd": p5_all["mdd%"],
            "s21_22_80x": p5_2122["nav_80x"], "s23_24_80x": p5_2324["nav_80x"], "s21_24_80x": p5_2124["nav_80x"],
            "s25_80x": p5_25["nav_80x"], "s26_n": p5_26["n"], "s26_80x": p5_26["nav_80x"], "s26_wr%": p5_26["wr%"],
            "sub_solo_2y_n": solo_2y["n"], "sub_solo_2y_80x": solo_2y["nav_80x"], "sub_solo_mdd": solo_2y["mdd%"],
            "m4_daily_2y_80x": m4_dy["nav_80x"], "m4_daily_26_80x": m4_dy_26["nav_80x"], "m4_strict0925_80x": m4_st["nav_80x"], "m4_mdd": m4_st["mdd%"],
        })

    return pd.DataFrame(dec_rows), pd.DataFrame(sw_rows)


def main() -> None:
    t0 = time.time()
    ctx = t2.load_w5b_context()
    d5, s5 = run_s5ban_audit(ctx)
    d5.to_csv(t2.T2_DIR / "part4_s5ban_decay_curves.csv", index=False)
    s5.to_csv(t2.T2_DIR / "part4_s5ban_w5b_sweeps.csv", index=False)

    da, sa = run_abn12_audit(ctx)
    da.to_csv(t2.T2_DIR / "part4_abn12_decay_curves.csv", index=False)
    sa.to_csv(t2.T2_DIR / "part4_abn12_w5b_sweeps.csv", index=False)
    print(f"[part4 DONE in {time.time()-t0:.1f}s] 5ban={len(s5)}, abn12={len(sa)}")


if __name__ == "__main__":
    main()
