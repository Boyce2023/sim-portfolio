#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w1c_candidates_opt.py — RD068 Wave 1C Unified V3.0 Evaluation of All Research Candidates & Fillers."""
from __future__ import annotations

import os
import sys

for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

import gc
import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
RD068_DIR = ROOT / "sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214"
for _p in (str(L50_DIR), str(RD068_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee as ref  # noqa: E402
import w1c_eval_lib as ev  # noqa: E402
import w1c_builders as bld  # noqa: E402


def run_joint50_cand(
    px: dict[str, Any], df_src: pd.DataFrame, build_fn: Any,
    name: str, hold_d: int, exit_mode: str, n_runs: int = 50,
    l53_df: pd.DataFrame | None = None, yield_to_l53: bool = False,
) -> dict[str, Any]:
    """50x +-10% joint threshold & weight perturbation (excluding 924 window) on FULL & OOS26."""
    dates, c300 = px["dates"], px["c300_c"]
    i1_cut = int(np.searchsorted(dates, ev.FULL_END, side="right")) - 1
    i0_full = int(np.searchsorted(dates, ev.IS_LO, side="left"))
    i0_o26 = int(np.searchsorted(dates, ev.OOS_LO, side="left"))
    Tw = i1_cut + 1
    d_cut, c_cut = dates[:Tw], c300[:Tw]
    cb80, cs80 = ev.calc_fee_rates(80.0)
    tcache: dict[tuple[int, int, int, str, float], tuple[int, np.ndarray, float]] = {}
    rng = np.random.default_rng(20261214)

    l53_pool_map: dict[int, tuple[int, int, int, str]] = {}
    if l53_df is not None:
        l53_p = ev._cand_df_to_pool(l53_df, px, ev.FULL_END)
        for et, g in l53_p.groupby("ent_ti", sort=True):
            r0 = g.iloc[0]
            l53_pool_map[int(et)] = (int(r0["sig_ti"]), int(r0["j"]), int(r0["hold_d"]), str(r0["exit_mode"]))

    ew_fu, a1_fu, ew_26, a1_26 = [], [], [], []
    for _ in range(n_runs):
        cdf = build_fn(df_src, rng)
        sub = ev._cand_df_to_pool(cdf, px, ev.FULL_END)
        if l53_df is None:
            day_r: list[list[float]] = [[] for _ in range(Tw)]
            tr80: dict[int, tuple[int, np.ndarray, float, int]] = {}
            for et, g in sub.groupby("ent_ti", sort=True):
                et_i = int(et)
                r0 = g.iloc[0]
                mj, sti = int(r0["j"]), int(r0["sig_ti"])
                k = (mj, et_i, hold_d, exit_mode, 80.0)
                if k not in tcache:
                    tcache[k] = ev.trace_trade_unified(px, mj, et_i, i1_cut, hold_d, exit_mode, cb80, cs80)
                ex_t, dr_t, net_t = tcache[k]
                tr80[et_i] = (ex_t, dr_t, net_t, sti)
                for si, rv in enumerate(dr_t):
                    if et_i + si < Tw:
                        day_r[et_i + si].append(float(rv))
            p80 = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
            hf = np.ones(Tw, dtype=np.float64)
            ew_fu.append(ref._slice_metrics(d_cut, p80, hf, c_cut, pd.DataFrame(), ev.IS_LO, ev.FULL_END)["mult"])
            ew_26.append(ref._slice_metrics(d_cut, p80, hf, c_cut, pd.DataFrame(), ev.OOS_LO, ev.FULL_END)["mult"])
            a1_fu.append(ref._replay_single_slot(tr80, d_cut, c_cut, i0_full, i1_cut, 0)["mult"])
            a1_26.append(ref._replay_single_slot(tr80, d_cut, c_cut, i0_o26, i1_cut, 0)["mult"])
        else:
            fill_map = {}
            for et, g in sub.groupby("ent_ti", sort=True):
                et_i = int(et)
                if et_i not in l53_pool_map:
                    r0 = g.iloc[0]
                    fill_map[et_i] = (int(r0["sig_ti"]), int(r0["j"]), int(r0["hold_d"]), str(r0["exit_mode"]))
            dr_f, hf_f, df_f, _ = ev._sim_1s_l53_filler(px, l53_pool_map, fill_map, i0_full, i1_cut, 80.0, yield_to_l53, tcache)
            dr_o, hf_o, df_o, _ = ev._sim_1s_l53_filler(px, l53_pool_map, fill_map, i0_o26, i1_cut, 80.0, yield_to_l53, tcache)
            a1_fu.append(ref._slice_metrics(d_cut[i0_full : i1_cut + 1], dr_f, hf_f, c_cut[i0_full : i1_cut + 1], df_f, ev.IS_LO, ev.FULL_END)["mult"])
            a1_26.append(ref._slice_metrics(d_cut[i0_o26 : i1_cut + 1], dr_o, hf_o, c_cut[i0_o26 : i1_cut + 1], df_o, ev.OOS_LO, ev.FULL_END)["mult"])
            ew_fu.append(a1_fu[-1])
            ew_26.append(a1_26[-1])
    c3_fu = float(c_cut[i1_cut] / max(c_cut[i0_full], 1e-9))
    c3_26 = float(c_cut[i1_cut] / max(c_cut[max(0, i0_o26 - 1)], 1e-9))
    return {
        "Spec": name, "n_runs": n_runs,
        "J50_EW80_Med": round(float(np.median(ew_fu)), 2),
        "J50_EW80_P10": round(float(np.percentile(ew_fu, 10)), 2),
        "J50_1S80_Med": round(float(np.median(a1_fu)), 2),
        "J50_1S80_P10": round(float(np.percentile(a1_fu, 10)), 2),
        "J50_OOS26_EW_Med": round(float(np.median(ew_26)), 2),
        "J50_OOS26_1S_Med": round(float(np.median(a1_26)), 2),
        "J50_Beat_C300_FULL_Pct": round(float(np.mean(np.asarray(a1_fu) > c3_fu) * 100.0), 1),
        "J50_Beat_C300_OOS26_Pct": round(float(np.mean(np.asarray(a1_26) > c3_26) * 100.0), 1),
    }
def verify_all_trunc24(df_all: pd.DataFrame, px: dict[str, Any], mkt_map: dict[str, float]) -> dict[str, Any]:
    """Verify physical 2024-12-31 truncation drift == 0.0 across all candidate families."""
    t_cut = ev.TRUNC_CUT
    px_t = ref._get_px(t_cut)
    df_t = df_all[df_all["date"].astype(str).str[:10] <= t_cut].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    b53_f = bld.build_l53_baseline_ctx(df_all, px, mkt_map, ev.FULL_END)
    b53_t = bld.build_l53_baseline_ctx(df_t, px_t, mkt_map, t_cut)

    def _cmp_df(df_f: pd.DataFrame, df_tr: pd.DataFrame) -> float:
        f24 = df_f[df_f["sig_date"].astype(str) <= t_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
        t24 = df_tr[df_tr["sig_date"].astype(str) <= t_cut].sort_values(["sig_date", "code6"]).reset_index(drop=True)
        if len(f24) != len(t24):
            return 999.0
        if f24.empty:
            return 0.0
        if not f24["code6"].astype(str).equals(t24["code6"].astype(str)):
            return 888.0
        return float(np.max(np.abs(f24["score"].to_numpy(np.float64) - t24["score"].to_numpy(np.float64))))

    res = {"L53_POL_HYB": _cmp_df(b53_f["l53_df"], b53_t["l53_df"])}

    # RD064 AWH on L5.3
    awh_f = bld.build_rd064_awh_l53_specs(b53_f["bun53"], px, mkt_map, ev.FULL_END)
    awh_t = bld.build_rd064_awh_l53_specs(b53_t["bun53"], px_t, mkt_map, t_cut)
    res["RD064_AWH_RE_W8"] = _cmp_df(awh_f["RD064_AWH_RE_W8_13_20T_ALL"], awh_t["RD064_AWH_RE_W8_13_20T_ALL"])

    # RD061 TGB (empty <= 2024-12-31, identically matches L5.3)
    tgb_f = bld.build_rd061_tgb_l53_specs(df_all, b53_f["bun53"], px, mkt_map, ev.FULL_END)
    tgb_t = bld.build_rd061_tgb_l53_specs(df_t, b53_t["bun53"], px_t, mkt_map, t_cut)
    res["RD061_TGB_FADE"] = _cmp_df(tgb_f["TGB_TH_FADE_VETO_ALL"], tgb_t["TGB_TH_FADE_VETO_ALL"])

    # L50 Orthogonal Fillers
    f_fu = bld.build_l50_fillers_specs(df_all, px, mkt_map, ev.FULL_END)
    f_tr = bld.build_l50_fillers_specs(df_t, px_t, mkt_map, t_cut)
    res["L50_F1_D3_SWITCH"] = _cmp_df(f_fu["F1_20CM_INST_D3_SWITCH"], f_tr["F1_20CM_INST_D3_SWITCH"])
    res["L50_F2_EWDD20"] = _cmp_df(f_fu["F2_TAPE_EWDD20_D5"], f_tr["F2_TAPE_EWDD20_D5"])
    res["L50_F3_REBUILT"] = _cmp_df(f_fu["F3_GROWTH_ROT_REBUILT"], f_tr["F3_GROWTH_ROT_REBUILT"])

    # RD067 INST
    inst_f, _, _ = bld.build_rd067_inst_specs(ev.FULL_END)
    inst_t, _, _ = bld.build_rd067_inst_specs(t_cut)
    res["RD067_L6_INST"] = _cmp_df(inst_f["L6_INST_ONLY_17T_NC_15L"], inst_t["L6_INST_ONLY_17T_NC_15L"])

    # RD067 YOUZI (rebuild via 03_l6_youzi_engine trunc24 check or parquet vs trunc)
    yz03 = bld._load_mod("yz03_w1c", bld.RD067_DIR / "03_l6_youzi_engine.py")
    df_yz_tr, _ = yz03.build_youzi_pit_panel(t_cut)
    df_yz_tr = yz03.merge_dna_and_radar(df_yz_tr, t_cut)
    fz_tr = yz03.build_frozen_youzi_specs(df_yz_tr)
    sp_tr = {nm: (msk, sc) for nm, msk, sc, *_ in fz_tr["specs"]}
    m_yz = sp_tr["YZ_PB_CORE_FT5"][0] & df_yz_tr["t1_open_gap_pct"].between(-2.5, 3.5).to_numpy(bool) & (df_yz_tr["buyable_t1o"].to_numpy() == 1)
    yz_tr_df = pd.DataFrame({
        "sig_date": df_yz_tr.loc[m_yz, "date"].astype(str).to_numpy(),
        "code6": df_yz_tr.loc[m_yz, "code6"].astype(str).str.zfill(6).to_numpy(),
        "score": sp_tr["YZ_PB_CORE_FT5"][1][m_yz].astype(np.float32).astype(np.float64),
    })
    yz_f = bld.build_rd067_youzi_specs(ev.FULL_END)["L6_YOUZI_PBCORE_FT5"]
    res["RD067_L6_YOUZI"] = _cmp_df(yz_f, yz_tr_df)

    del df_yz_tr, fz_tr, inst_f, inst_t, f_fu, f_tr
    gc.collect()
    res["all_zero_drift"] = all(v == 0.0 for v in res.values())
    return res
def _make_inst_perturb_fn(comp_inst: dict[str, np.ndarray], mkt_thr: float) -> Any:
    def _fn(df_i: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        u = lambda lo, hi: float(rng.uniform(lo, hi))
        c = comp_inst
        hpf = df_i["hold_pct_float_full"].fillna(0.0).to_numpy(np.float64)
        hmv = df_i["hold_mv_full_yi"].fillna(0.0).to_numpy(np.float64)
        rt20 = df_i["real_turn_20d"].fillna(5.0).to_numpy(np.float64)
        l2_ex20 = df_i["daily_l2_ex20"].fillna(0.0).to_numpy(np.float64)
        chain_sc = df_i["chain_score"].fillna(20.0).to_numpy(np.float64)
        ret20 = df_i["ret_20d"].fillna(0.0).to_numpy(np.float64)
        ret5 = df_i["ret_5d"].fillna(0.0).to_numpy(np.float64)
        dma20 = df_i["dist_ma20"].fillna(0.0).to_numpy(np.float64)
        avm20 = df_i["amt_vs_ma20"].fillna(1.0).to_numpy(np.float64)
        ret1 = df_i["ret"].fillna(0.0).to_numpy(np.float64)
        clv = df_i["clv"].fillna(0.5).to_numpy(np.float64)
        ret60 = df_i["ret_60d"].fillna(0.0).to_numpy(np.float64)
        dd120 = df_i["dd120"].fillna(-0.2).to_numpy(np.float64)
        l2_zt = df_i["daily_l2_zt_cnt"].fillna(0.0).to_numpy(np.float64)
        c6_sp = (df_i["amt_vs_ma20_prev"].fillna(1.0).to_numpy(np.float64) < 1.5) & (avm20 >= 1.8)
        pb_p = (ret20 >= 0.05 * u(0.9, 1.1)) & (ret5 <= 0.03 * u(0.9, 1.1)) & (dma20 >= -0.04 * u(0.9, 1.1)) & (dma20 <= 0.08 * u(0.9, 1.1)) & (avm20 >= 0.45 * u(0.9, 1.1)) & (avm20 <= 1.25 * u(0.9, 1.1)) & (ret1 >= -0.04) & (ret1 <= 0.035) & (ret60 <= 0.65) & (dd120 >= -0.22)
        bo_p = (ret20 >= 0.05 * u(0.9, 1.1)) & (ret5 <= 0.06 * u(0.9, 1.1)) & (dma20 >= 0.0) & (dma20 <= 0.12 * u(0.9, 1.1)) & (avm20 >= 1.10 * u(0.9, 1.1)) & (avm20 <= 2.20 * u(0.9, 1.1)) & (ret1 >= 0.015) & (ret1 <= 0.075) & (clv >= 0.55) & (ret60 <= 0.60)
        mk = (
            c["hyg"] & c["amt5"] & c["u_inst_only"] & c["c_t12"] & c["elo_act"] & c["no_crash"]
            & (l2_zt <= 2.0) & (~c6_sp) & (df_i["buyable_t1o"].to_numpy() == 1)
            & df_i["t1_open_gap_pct"].between(-2.0 * u(0.9, 1.1), 4.5 * u(0.9, 1.1)).to_numpy(bool)
            & (c["mkt"] >= mkt_thr * u(0.9, 1.1))
            & (hpf >= 5.0 * u(0.9, 1.1)) & (hmv >= 10.0 * u(0.9, 1.1))
            & (rt20 <= 12.0 * u(0.9, 1.1)) & (l2_ex20 >= 0.03 * u(0.9, 1.1))
            & (chain_sc >= 25.0 * u(0.9, 1.1)) & (pb_p | bo_p)
        )
        return pd.DataFrame({
            "sig_date": df_i.loc[mk, "date"].astype(str).str[:10].to_numpy(),
            "code6": df_i.loc[mk, "code6"].astype(str).str.zfill(6).to_numpy(),
            "score": (c["sc_base"][mk] * u(0.95, 1.05)),
            "tie": df_i.loc[mk, "abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
            "hold_d": np.int16(15), "exit_mode": "l52_trail",
        })
    return _fn


def _make_youzi_perturb_fn(fz_yz: dict[str, Any], b13_20: bool = True) -> Any:
    z_awh, z_elo, z_ex5, z_avm, _, z_rel, z_zs = fz_yz["z"]
    def _fn(df_y: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        u = lambda lo, hi: float(rng.uniform(lo, hi))
        yh1 = df_y["buyer_dna_tag"].isin(["YOUZI_DOMINANT", "HYBRID"]).to_numpy(bool)
        t12 = df_y["core_tier"].isin(["T1_双硬核核心", "T2_中军与新切活票"]).to_numpy(bool)
        elo1 = (df_y["miss_streak"].to_numpy() < 2) & (~df_y["defected_flag"].to_numpy(bool))
        ign = (df_y["daily_l2_r5_rank"].fillna(99) <= int(round(8 * u(0.9, 1.1)))) & (df_y["daily_l2_ex5"].fillna(-1.0) >= 0.015 * u(0.9, 1.1)) & (df_y["daily_l2_breadth_up"].fillna(0.0) >= 0.50 * u(0.9, 1.1))
        mv_ok = df_y["float_mv_yi"].between(35.0 * u(0.9, 1.1), 260.0 * u(0.9, 1.1)).to_numpy(bool) & (df_y["amt_yi"].to_numpy() >= 4.0 * u(0.9, 1.1))
        own = (df_y["hold_pct_float_full"].to_numpy() < 20.0 * u(0.9, 1.1)) & (df_y["hold_mv_yi_full"].to_numpy() < 40.0 * u(0.9, 1.1)) & (df_y["fund_full_cnt"].to_numpy() < 250.0 * u(0.9, 1.1))
        rt_ok = df_y["real_turn_20d"].between(2.5 * u(0.9, 1.1), 12.0 * u(0.9, 1.1)).to_numpy(bool) & (df_y["lhb_lasa_5d"].to_numpy() < 15.0 * u(0.9, 1.1))
        pb_ok = df_y["dist_ma20"].between(-0.03 * u(0.9, 1.1), 0.07 * u(0.9, 1.1)).to_numpy(bool) & (df_y["avm20"].to_numpy() <= 1.15 * u(0.9, 1.1)) & df_y["ret3"].between(-0.08 * u(0.9, 1.1), 0.08 * u(0.9, 1.1)).to_numpy(bool)
        mkt_v = df_y["mkt_amt_t1_yi"].fillna(0.0).to_numpy(np.float64)
        mkt_ok = (mkt_v >= 13000.0 * u(0.9, 1.1)) & ((mkt_v < 20000.0 * u(0.9, 1.1)) if b13_20 else True)
        gap_ok = df_y["t1_open_gap_pct"].between(-2.5 * u(0.9, 1.1), 3.5 * u(0.9, 1.1)).to_numpy(bool)
        beta_ok = df_y["beta_usable_flag"].fillna(False).to_numpy(bool)
        msk = yh1 & t12 & elo1 & ign.to_numpy(bool) & mv_ok & own & rt_ok & (df_y["zt_cnt_60d"].to_numpy() >= 1) & pb_ok & beta_ok & mkt_ok & gap_ok & (df_y["buyable_t1o"].to_numpy() == 1)
        sc_p = 0.25 * u(0.9, 1.1) * z_awh + 0.25 * u(0.9, 1.1) * z_elo + 0.20 * u(0.9, 1.1) * z_ex5 + 0.15 * u(0.9, 1.1) * z_avm - 0.15 * u(0.9, 1.1) * z_rel + 0.15 * u(0.9, 1.1) * z_zs
        return pd.DataFrame({
            "sig_date": df_y.loc[msk, "date"].astype(str).str[:10].to_numpy(),
            "code6": df_y.loc[msk, "code6"].astype(str).str.zfill(6).to_numpy(),
            "score": sc_p[msk], "tie": np.zeros(int(msk.sum()), dtype=np.float64),
            "hold_d": np.int16(5), "exit_mode": "fast_trail",
        })
    return _fn
def _make_awh_l53_perturb_fn(
    df_c: pd.DataFrame, bun53: dict[str, Any], px: dict[str, Any], mkt_map: dict[str, float],
) -> Any:
    awh = pd.read_parquet(
        bld.RD064_DIR / "anti_whitehorse_score_pit_5y.parquet",
        columns=["date", "code6", "anti_whitehorse_youzi_score"],
        filters=[("date", "<=", ev.FULL_END)],
    ).drop_duplicates(["date", "code6"])
    awh["date"] = awh["date"].astype(str).str[:10]
    awh["code6"] = awh["code6"].astype(str).str.zfill(6)
    idx_df = pd.DataFrame({"_row": np.arange(len(df_c)), "date": df_c["date"].astype(str).str[:10], "code6": df_c["code6"].astype(str).str.zfill(6)})
    m_a = idx_df.merge(awh, on=["date", "code6"], how="left").sort_values("_row").reset_index(drop=True)
    awh_sc = pd.to_numeric(m_a["anti_whitehorse_youzi_score"], errors="coerce").fillna(50.0).to_numpy(np.float64)
    u_awh = np.interp(awh_sc, [35.0, 52.0, 68.0, 82.0], [-0.8, 0.0, 0.6, 1.0])
    mkt = pd.Series(df_c["date"].astype(str).str[:10]).map(mkt_map).fillna(10000.0).to_numpy(np.float64)
    b52 = bun53["b52"]
    sc53h = bun53["sc53_pol_hyb"]
    br = b52["br"]
    m_act = (br != "ROT") & (br != "NONE") & (sc53h >= 95.0)

    def _fn(_unused: Any, rng: np.random.Generator) -> pd.DataFrame:
        lo_m = 13000.0 * float(rng.uniform(0.9, 1.1))
        hi_m = 20000.0 * float(rng.uniform(0.9, 1.1))
        w_m = 8.0 * float(rng.uniform(0.9, 1.1))
        dv = np.where((mkt >= lo_m) & (mkt < hi_m), u_awh * w_m, 0.0)
        sc_n = np.where(m_act, np.maximum(sc53h + dv, 95.01), sc53h)
        return bld.scores_to_l53_cands(df_c, px, mkt_map, sc_n, br, b52["hd"], b52["tr"], b52["tie"], b52["veto"], ev.FULL_END)
    return _fn


def _eval_and_log(
    results: list[dict[str, Any]], cdf: pd.DataFrame, px: dict[str, Any],
    l53_ctx: dict[str, Any], name: str, family: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    r, tdf, _ = ev.evaluate_candidate_v3(cdf, px, l53_ctx, name, family, ev.FULL_END)
    results.append(r)
    print(
        f"[{family:14s}] {name:30s} | nD={r.get('nDays',0):3d} "
        f"DEV_EW80={r.get('DEV25_EW80',1):5.2f}x O26_EW80={r.get('OOS26_EW80',1):4.2f}x "
        f"26H2_EW80={r.get('26H2_exJul_EW80',1):4.2f}x FU_EW80={r.get('FULL_EW80',1):6.2f}x "
        f"EW120={r.get('FULL_EW120',1):5.2f}x 2S80={r.get('FULL_2S80',1):5.2f}x "
        f"1S80={r.get('FULL_1S80',1):6.2f}x 1S26={r.get('OOS26_1S80',1):4.2f}x "
        f"Ex3={r.get('FULL_EW80_Ex3',1):5.2f}x WR={r.get('FULL_EW80_WR',0):4.1f}% "
        f"Ov={r.get('L53_Date_Overlap_Pct',0):4.1f}% EmptyCov={r.get('L53_Empty_Cov_Pct',0):4.1f}%",
        flush=True,
    )
    return r, tdf
def _comb_and_log(
    results: list[dict[str, Any]], px: dict[str, Any], l53_df: pd.DataFrame,
    fill_df: pd.DataFrame, name: str, family: str, yield_to_l53: bool,
) -> dict[str, Any]:
    r = ev.eval_l53_plus_filler(px, l53_df, fill_df, name, family, yield_to_l53, ev.FULL_END)
    results.append(r)
    print(
        f"[{family:14s}] {name:30s} | nD={r.get('nDays',0):3d} FillN={r.get('Comb_Fill_N',0):2d} Yld={r.get('Comb_Yield_N',0):2d} Miss={r.get('Comb_L53_Missed',0):2d} | "
        f"DEV_1S80={r.get('DEV25_1S80',1):6.2f}x O26_1S80={r.get('OOS26_1S80',1):4.2f}x 26H2_1S80={r.get('26H2_exJul_1S80',1):4.2f}x "
        f"FU_1S80={r.get('FULL_1S80',1):6.2f}x 1S120={r.get('FULL_1S120',1):6.2f}x "
        f"1S_Ex3={r.get('FULL_1S80_Ex3',1):6.2f}x 2S80={r.get('FULL_2S80',1):5.2f}x MDD={r.get('FULL_1S80_MDD',0):5.1f}%",
        flush=True,
    )
    return r


def main() -> None:
    t0 = time.time()
    RD068_DIR.mkdir(parents=True, exist_ok=True)
    mkt_map = bld.load_mkt_amt_map(ev.FULL_END)
    df_all, px = bld.load_mother_panel_full(ev.FULL_END)
    l53_ctx = bld.build_l53_baseline_ctx(df_all, px, mkt_map, ev.FULL_END)
    l53_df = l53_ctx["l53_df"]
    bun53 = l53_ctx["bun53"]

    results: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"full_window": [ev.IS_LO, ev.FULL_END], "dev_window": [ev.IS_LO, ev.DEV_END], "oos_window": [ev.OOS_LO, ev.FULL_END]}

    # 0. L5.3 Baseline
    _eval_and_log(results, l53_df, px, l53_ctx, "L53_POL_HYB_BASE", "0_BASELINE")

    # 1. RD067 L6_INST
    inst_specs, df_inst, comp_inst = bld.build_rd067_inst_specs(ev.FULL_END)
    for nm, cdf in inst_specs.items():
        _eval_and_log(results, cdf, px, l53_ctx, nm, "1_RD067_INST")
    paired_rows.extend(ev.eval_paired_exit_tree(
        inst_specs["L6_INST_ONLY_13T_NC_15L"], px, "L6_INST_ONLY_13T", (15, "l52_trail"),
        [(5, "close_n"), (10, "close_n"), (10, "l52_trail"), (15, "close_n"), (20, "close_n"), (20, "l52_trail")],
    ))
    paired_rows.extend(ev.eval_paired_exit_tree(
        inst_specs["L6_INST_ONLY_17T_NC_15L"], px, "L6_INST_ONLY_17T", (15, "l52_trail"),
        [(10, "l52_trail"), (15, "close_n"), (20, "close_n"), (20, "l52_trail")],
    ))
    for nm in ("L6_INST_ONLY_17T_NC_15L", "L6_INST_ONLY_13T_NC_15L", "L6_INST_DUAL_17T_BETA_15L"):
        _comb_and_log(results, px, l53_df, inst_specs[nm], f"L53+{nm}_NoY", "1_INST_FILL", False)
        _comb_and_log(results, px, l53_df, inst_specs[nm], f"L53+{nm}_Yld", "1_INST_FILL", True)
    # 2. RD067 L6_YOUZI + Yielding to L5.3
    yz_specs = bld.build_rd067_youzi_specs(ev.FULL_END)
    for nm, cdf in yz_specs.items():
        _eval_and_log(results, cdf, px, l53_ctx, nm, "2_RD067_YOUZI")
    paired_rows.extend(ev.eval_paired_exit_tree(
        yz_specs["L6_YOUZI_PBCORE_13_20T_FT5"], px, "L6_YOUZI_PBCORE_13_20T", (5, "fast_trail"),
        [(3, "close_n"), (5, "close_n"), (10, "close_n"), (5, "l52_trail"), (15, "l52_trail")],
    ))
    for nm in ("L6_YOUZI_PBCORE_13_20T_FT5", "L6_YOUZI_PBCORE_FT5", "L6_YOUZI_PBCORE_HPF15_13_20T", "L6_YOUZI_ONSET_13_20T_H5"):
        _comb_and_log(results, px, l53_df, yz_specs[nm], f"L53+{nm}_NoY", "2_YOUZI_FILL", False)
        _comb_and_log(results, px, l53_df, yz_specs[nm], f"L53+{nm}_Yld", "2_YOUZI_FILL", True)

    # 3. RD067 L6_SPILLOVER
    sp_specs = bld.build_rd067_spillover_specs(ev.FULL_END)
    for nm, cdf in sp_specs.items():
        _eval_and_log(results, cdf, px, l53_ctx, nm, "3_RD067_SPILL")
    paired_rows.extend(ev.eval_paired_exit_tree(
        sp_specs["L6_SPILL_A2_BG_13_17T"], px, "L6_SPILL_A2_13_17T", (5, "close_n"),
        [(3, "close_n"), (5, "fast_trail_sp"), (10, "l52_trail")],
    ))
    _comb_and_log(results, px, l53_df, sp_specs["L6_SPILL_A2_BG_13_17T"], "L53+SPILL_A2_13_17T_NoY", "3_SPILL_FILL", False)
    _comb_and_log(results, px, l53_df, sp_specs["L6_SPILL_A2_BG_13_17T"], "L53+SPILL_A2_13_17T_Yld", "3_SPILL_FILL", True)

    # 4. RD058 TrackB (wave2_reignite) & TrackC (trend_scarcity) + Rescues
    rd058_specs = bld.build_rd058_specs(mkt_map, ev.FULL_END)
    rd058_diag: dict[str, Any] = {}
    for nm, cdf in rd058_specs.items():
        _, tdf_58 = _eval_and_log(results, cdf, px, l53_ctx, nm, "4_RD058")
        if nm in ("RD058_TB_BASE", "RD058_TC_BASE") and not tdf_58.empty:
            s26 = tdf_58[tdf_58["entry_date"] >= "2026-01-01"].copy()
            s26["q"] = pd.to_datetime(s26["entry_date"]).dt.to_period("Q").astype(str)
            rd058_diag[nm] = {
                q: {"n": int(len(g)), "wr": round(float((g["ret"] > 0).mean() * 100.0), 1), "mean_pct": round(float(g["ret"].mean() * 100.0), 2)}
                for q, g in s26.groupby("q")
            }
    meta["rd058_oos26_quarterly"] = rd058_diag
    paired_rows.extend(ev.eval_paired_exit_tree(
        rd058_specs["RD058_TB_BASE"], px, "RD058_TB", (25, "wave_ma10_h25"),
        [(5, "close_n"), (10, "close_n"), (10, "l52_trail"), (15, "l52_trail")],
    ))
    paired_rows.extend(ev.eval_paired_exit_tree(
        rd058_specs["RD058_TC_BASE"], px, "RD058_TC", (30, "thick_20_10_h30"),
        [(5, "close_n"), (10, "close_n"), (10, "l52_trail"), (15, "l52_trail")],
    ))

    # 5. RD061 TGB Theme Overlay on L5.3
    tgb_specs = bld.build_rd061_tgb_l53_specs(df_all, bun53, px, mkt_map, ev.FULL_END)
    _, tdf_l53 = _eval_and_log(results, l53_df, px, l53_ctx, "L53_REF_CHECK", "5_RD061_TGB")
    tgb_25_diag: dict[str, Any] = {}
    for nm, cdf in tgb_specs.items():
        _, tdf_t = _eval_and_log(results, cdf, px, l53_ctx, nm, "5_RD061_TGB")
        for tag_w, lo_w, hi_w in [("VAL25_TGB", "2025-02-13", "2025-12-31"), ("OOS26", "2026-01-01", ev.FULL_END)]:
            b_w = tdf_l53[(tdf_l53["sig_date"] >= lo_w) & (tdf_l53["sig_date"] <= hi_w)]
            n_w = tdf_t[(tdf_t["sig_date"] >= lo_w) & (tdf_t["sig_date"] <= hi_w)]
            tgb_25_diag.setdefault(nm, {})[tag_w] = {
                "base_n": int(len(b_w)), "new_n": int(len(n_w)),
                "base_prod": round(float(np.prod(1.0 + b_w["ret"].to_numpy())) if len(b_w) else 1.0, 4),
                "new_prod": round(float(np.prod(1.0 + n_w["ret"].to_numpy())) if len(n_w) else 1.0, 4),
            }
    meta["rd061_active_window_check"] = tgb_25_diag
    # 6. L5.0 Orthogonal Bear-Gap Fillers
    f_specs = bld.build_l50_fillers_specs(df_all, px, mkt_map, ev.FULL_END)
    for nm, cdf in f_specs.items():
        _eval_and_log(results, cdf, px, l53_ctx, nm, "6_L50_FILLERS")
    for nm in ("F1_20CM_INST_D3_SWITCH", "F2_TAPE_PROMPT_D5", "F2_TAPE_EWDD20_D5", "F3_GROWTH_ROT_REBUILT", "F3_L48_ROT_NOBAN11", "F4_LOW_BASE_ZT_STRICT", "F4_PEAK2_ZT"):
        _comb_and_log(results, px, l53_df, f_specs[nm], f"L53+{nm}_NoY", "6_L50_COMB", False)
        _comb_and_log(results, px, l53_df, f_specs[nm], f"L53+{nm}_Yld", "6_L50_COMB", True)

    # 7. RD064 AWH Midcap Rerank on L5.3
    awh_specs = bld.build_rd064_awh_l53_specs(bun53, px, mkt_map, ev.FULL_END)
    for nm, cdf in awh_specs.items():
        _eval_and_log(results, cdf, px, l53_ctx, nm, "7_RD064_AWH")

    # 8. 2024-12-31 Physical Truncation Zero-Drift Check
    print("\n=== Running 2024-12-31 Truncation Zero-Drift Check ===", flush=True)
    trunc_res = verify_all_trunc24(df_all, px, mkt_map)
    meta["trunc24"] = trunc_res
    print("TRUNC24:", json.dumps(trunc_res), flush=True)
    assert trunc_res["all_zero_drift"], f"TRUNC24 DRIFT DETECTED: {trunc_res}"

    # 9. 50x +-10% Joint Perturbation Wide Plateau (Excl 924)
    print("\n=== Running 50x +-10% Joint Perturbation Plateau ===", flush=True)
    j50_list: list[dict[str, Any]] = []
    j50_list.append(run_joint50_cand(px, df_inst, _make_inst_perturb_fn(comp_inst, 13000.0), "L6_INST_ONLY_13T_NC_15L", 15, "l52_trail", 50))
    j50_list.append(run_joint50_cand(px, df_inst, _make_inst_perturb_fn(comp_inst, 17000.0), "L6_INST_ONLY_17T_NC_15L", 15, "l52_trail", 50))
    j50_list.append(run_joint50_cand(px, df_inst, _make_inst_perturb_fn(comp_inst, 17000.0), "L53+L6_INST_17T_NoY", 15, "l52_trail", 50, l53_df=l53_df, yield_to_l53=False))
    del df_inst, comp_inst
    gc.collect()

    yz03 = bld._load_mod("yz03_j50", bld.RD067_DIR / "03_l6_youzi_engine.py")
    df_yz, _ = yz03.build_youzi_pit_panel(ev.FULL_END)
    df_yz = yz03.merge_dna_and_radar(df_yz, ev.FULL_END)
    fz_yz = yz03.build_frozen_youzi_specs(df_yz)
    j50_list.append(run_joint50_cand(px, df_yz, _make_youzi_perturb_fn(fz_yz, True), "L6_YOUZI_PBCORE_13_20T", 5, "fast_trail", 50))
    j50_list.append(run_joint50_cand(px, df_yz, _make_youzi_perturb_fn(fz_yz, True), "L53+L6_YOUZI_13_20T_Yld", 5, "fast_trail", 50, l53_df=l53_df, yield_to_l53=True))
    j50_list.append(run_joint50_cand(px, df_yz, _make_youzi_perturb_fn(fz_yz, False), "L53+L6_YOUZI_FULL_Yld", 5, "fast_trail", 50, l53_df=l53_df, yield_to_l53=True))
    del df_yz, fz_yz
    gc.collect()

    j50_list.append(run_joint50_cand(px, bun53["df"], _make_awh_l53_perturb_fn(bun53["df"], bun53, px, mkt_map), "RD064_AWH_RE_W8_13_20T_ALL", 15, "l52_trail", 50))

    # F4_LOW_BASE_ZT_STRICT 50x +-10% joint perturbation
    def _f4_pfn(df_m: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        u = lambda lo, hi: float(rng.uniform(lo, hi))
        m_ok = (
            ((df_m["dist_ma20"].to_numpy() <= -0.017 * u(0.9, 1.1)) | (df_m["dist_ma60"].to_numpy() <= -0.02 * u(0.9, 1.1)))
            & (df_m["is_zt"].to_numpy() == 1) & (df_m["is_yizi"].to_numpy() == 0)
            & (df_m["amt_yi"].to_numpy() >= 6.0 * u(0.9, 1.1)) & (df_m["amt_yi"].to_numpy() <= 80.0 * u(0.9, 1.1))
            & ((df_m["fund_full_cnt"].to_numpy() >= 40.0 * u(0.9, 1.1)) | (df_m["lhb_inst_1d"].to_numpy() > 0.0))
            & (df_m["lhb_lasa_1d"].to_numpy() <= 12.0 * u(0.9, 1.1)) & (df_m["real_turn_20d"].to_numpy() <= 10.0 * u(0.9, 1.1))
            & (df_m["tox_90d_t1_0925"].to_numpy() == 0) & (df_m["reg_risk_10d"].to_numpy() == 0)
            & (df_m["buyable_t1o"].to_numpy() == 1) & df_m["t1_open_gap_pct"].between(-2.0 * u(0.9, 1.1), 4.5 * u(0.9, 1.1)).to_numpy(bool)
        )
        sc_v = (
            30.0 * u(0.9, 1.1) * np.clip(np.nan_to_num(-df_m["dist_ma20"].to_numpy(), nan=0.0) / 0.14, 0.0, 1.0)
            + 25.0 * u(0.9, 1.1) * np.clip(np.nan_to_num(-df_m["dist_ma60"].to_numpy(), nan=0.0) / 0.25, 0.0, 1.0)
            + 25.0 * u(0.9, 1.1) * np.clip((3.5 - np.nan_to_num(df_m["amt_vs_ma5"].to_numpy(), nan=3.5)) / 2.8, 0.0, 1.0)
            + 20.0 * u(0.9, 1.1) * np.clip((10.0 - np.nan_to_num(df_m["real_turn_20d"].to_numpy(), nan=10.0)) / 8.0, 0.0, 1.0)
        )
        mk = m_ok & (sc_v >= 55.0 * u(0.9, 1.1))
        return pd.DataFrame({
            "sig_date": df_m.loc[mk, "date"].astype(str).str[:10].to_numpy(),
            "code6": df_m.loc[mk, "code6"].astype(str).str.zfill(6).to_numpy(),
            "score": 95.0 + (sc_v[mk] - 55.0), "tie": np.zeros(int(mk.sum()), dtype=np.float64),
            "hold_d": np.int16(10), "exit_mode": "l52_trail",
        })
    j50_list.append(run_joint50_cand(px, df_all, _f4_pfn, "F4_LOW_BASE_ZT_STRICT", 10, "l52_trail", 50))
    meta["joint50"] = j50_list
    print("JOINT50:", json.dumps(j50_list, indent=2), flush=True)

    # Save outputs
    res_df = pd.DataFrame(results)
    res_df.to_csv(RD068_DIR / "w1c_candidates_results.csv", index=False, encoding="utf-8-sig")
    if paired_rows:
        pd.DataFrame(paired_rows).to_csv(RD068_DIR / "w1c_paired_exits.csv", index=False, encoding="utf-8-sig")
    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    meta["peak_rss_mb"] = rss_mb
    meta["elapsed_sec"] = round(time.time() - t0, 1)
    (RD068_DIR / "w1c_candidates_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[W1C DONE] rows={len(res_df)} paired={len(paired_rows)} rss={rss_mb}MB elapsed={meta['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
