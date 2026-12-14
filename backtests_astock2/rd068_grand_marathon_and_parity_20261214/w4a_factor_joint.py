#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w4a_factor_joint.py — RD068 Wave 4A: Joint Factor Ablation & L5.1 Wideband Retirement."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

import gc
import importlib.util
import json
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
V3_DIR = SIM / "backtests_astock/v3_long_term_strategy"
L50_DIR = SIM / "backtests_astock2/l50_ground_up_20261209"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = SIM / "backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
RD068_DIR = SIM / "backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(RD068_DIR), str(L50_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage4_l50_modules as s4a  # noqa: E402
import l50_referee as ref  # noqa: E402
import w1a_pol_us_lib as w1lib  # noqa: E402
import w1b_sg_pb_opt as w1b  # noqa: E402
import w2a_loo_ablation as w2a  # noqa: E402
import w3_unified_engine as eng  # noqa: E402

LOO6_FACTORS = [
    "G_L50_POL_KICK",
    "F_ATT_ZSXQ_SIL",
    "F_DM_LASA1",
    "F_DM_LASA5",
    "G_PF7B_PM0",
    "F_DM_CLIMAX",
]


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _eval_b1_l48_multi(pctx: dict[str, Any], drop_ids: set[str]) -> dict[str, np.ndarray]:
    n, pwl = pctx["n"], pctx["pwl"]
    dm_sum = sum(v for k, v in pctx["common_dm"].items() if k not in drop_ids)
    ib_sum = sum(v for k, v in pctx["common_inst"].items() if k not in drop_ids)
    p_sum = sum(v for k, v in pctx["pol_terms"].items() if k not in drop_ids)
    u_sum = sum(v for k, v in pctx["us_terms"].items() if k not in drop_ids)
    s_sum = sum(v for k, v in pctx["sg_terms"].items() if k not in drop_ids)
    b_sum = sum(v for k, v in pctx["pb_terms"].items() if k not in drop_ids) + (
        0.0 if "F_PB_DMA20_L52" in drop_ids else pctx["pb_old_dma20"]
    )

    sc_p = np.where(pctx["pol_elig"], p_sum + ib_sum * 0.5 + dm_sum - 22.0, -1e9)
    sc_u = np.where(pctx["us_elig"], u_sum + ib_sum * 0.5 + dm_sum - 10.0, -1e9)
    sc_s = np.where(pctx["sg_elig"], s_sum + ib_sum * 0.6 + dm_sum, -1e9)
    sc_b = np.where(pctx["pb_elig"], b_sum + ib_sum * 0.5 + dm_sum - 12.0, -1e9)

    stk = np.vstack([sc_p, sc_u, sc_s, sc_b])
    bi = np.argmax(stk, axis=0)
    sc0 = stk[bi, np.arange(n)]
    br = np.array(["POL", "US", "SG", "PB"], dtype=object)[bi]
    hd = np.array([15, 20, 10, 10], dtype=np.int16)[bi]
    br = np.where(sc0 > -1e8, br, "NONE")

    dim1 = ((stk >= 86.0).sum(axis=0) >= 2).astype(np.int16)
    dim2 = ((pctx["t4"] >= 58.0) | (pctx["sw_r20"] >= 0.80)).astype(np.int16)
    dim3 = ((pctx["b180"] >= 0.92) | (sc_s >= 86.0) | (sc_b >= 86.0)).astype(np.int16)
    dim4 = ((pctx["lasa"] <= 12.0) & ((pctx["inst1"] >= 0.02) | (pctx["inst10"] >= 0.05) | (pctx["fyl"] >= 0.30))).astype(np.int16)
    rcnt = dim1 + dim2 + dim3 + dim4
    if "F_RES_BONUS" not in drop_ids:
        bon = np.where((sc0 >= 92.0) & (rcnt >= 3), 6.0, np.where((sc0 >= 92.0) & (rcnt == 2), 3.0, 0.0))
        sc1 = np.where(sc0 > -1e8, sc0 + bon, -1e9)
    else:
        sc1 = sc0.copy()

    if "F_W5C_SGT4" not in drop_ids:
        t4_pwl = pwl(pctx["t4"], [20, 40, 60, 80], [-8, 2, 10, 16])
        m_t4 = (br == "SG") & (sc1 >= 88.0) & (sc1 < 95.0) & (rcnt >= 3) & (pctx["sw2_r20"] >= 0.12) & (pctx["t4"] < 40.0)
        sc1 = np.where(sc1 > -1e8, sc1 + np.where(m_t4, np.maximum(0.0, 2.0 - t4_pwl), 0.0), -1e9)

    if "G_M1_POL" not in drop_ids:
        m1_b = (br == "POL") & (sc1 >= 95.0) & pctx["mkt_strong_t4"] & (pctx["sw2_t4_row"] < 35.0) & (pctx["sw_r20"] < 0.50) & (rcnt < 1)
        sc1 = np.where(m1_b, -1e9, sc1)
    if "G_PF7B_PM0" not in drop_ids:
        pf_b = (br == "POL") & (sc1 >= 95.0) & (pctx["pm1_cnt"] == 0.0) & (~pctx["pf_ok"])
        sc1 = np.where(pf_b, -1e9, sc1)

    if "F_W2C_LAG" not in drop_ids:
        sc1 = np.where((sc1 >= 95.0) & (br != "POL"), sc1 + pctx["w2c_all"], sc1)
    if "F_W4A_SPREAD" not in drop_ids:
        sc1 = np.where((sc1 >= 95.0) & (br != "POL"), np.maximum(sc1 + pctx["w4a_all"], 95.01), sc1)
    if "G_ZSXQ_RISK5D" not in drop_ids:
        sc1 = np.where((sc1 >= 95.0) & (br != "POL") & pctx["z_risk_veto"], -1e9, sc1)

    d_sil = np.zeros(n) if "F_ATT_ZSXQ_SIL" in drop_ids else np.where(pctx["sil"], -3.0, 0.0)
    d_b0 = np.zeros(n) if "F_ATT_BROK0" in drop_ids else np.where((br != "SG") & pctx["b0"], -3.0, 0.0)
    d_bw = np.zeros(n) if "F_ATT_BROK_WARM" in drop_ids else np.where((br != "POL") & pctx["b30_o2"], 3.0, 0.0)
    d_pbl = np.zeros(n) if "F_ATT_PB_LHB60" in drop_ids else np.where((br == "PB") & (pctx["lhb_cnt60"] >= 1), 3.0, 0.0)
    d_cr = np.zeros(n) if "F_ATT_CROWD350" in drop_ids else (-3.5 * pctx["cr_pen"] * (br != "PB"))
    d_pm = np.zeros(n) if "F_ATT_PM_NH" in drop_ids else np.where(br != "POL", pctx["pm_bon"], 0.0)
    l48_d = d_sil + d_b0 + d_bw + d_pbl + d_cr + d_pm
    sc_clamp = np.where(sc1 >= 95.0, np.maximum(sc1 + l48_d, 95.01), sc1)
    if "G_ATT_PB_HN10" not in drop_ids:
        sc_clamp = np.where((br == "PB") & pctx["hn_veto"], -1e9, sc_clamp)
    return {"br": br, "hd": hd, "sc_clamp": sc_clamp}


def _apply_l50_to_l53_multi(
    pctx: dict[str, Any], sc48_in: np.ndarray, br_in: np.ndarray,
    hd_in: np.ndarray, tr_in: np.ndarray, drop_ids: set[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df, b52, bun53 = pctx["df"], pctx["b52"], pctx["bun53"]
    sc = np.where(br_in == "ROT", -1e9, sc48_in).copy()
    br = br_in.copy()
    hd = hd_in.copy()
    tr = np.ones(len(sc), dtype=np.int32) if "F_A1C_TIER" in drop_ids else tr_in.copy()

    wc = np.abs(sc - 95.01) < 1e-3
    if "F_ATT_ZSXQ_SIL" not in drop_ids:
        sc[wc & pctx["sil"]] -= 3.0
    if "F_ATT_BROK0" not in drop_ids:
        sc[wc & np.isin(br, ["US", "PB", "POL"]) & pctx["b0"]] -= 3.0
    if "F_ATT_CROWD350" not in drop_ids:
        m_cr = wc & (br != "PB") & (pctx["cr_pen"] > 0.3)
        sc[m_cr] -= 3.5 * pctx["cr_pen"][m_cr]

    if "G_L50_POL_KICK" not in drop_ids:
        sc = np.where((br == "POL") & pctx["strict_kick"], -1e9, sc)
    if "F_L50_POL_GT180" not in drop_ids:
        sc[(br == "POL") & (sc >= 95.0) & (pctx["amt_yi"] > 180.0)] -= 3.0
    if "F_L50_US_SV30" not in drop_ids:
        sc[(br == "US") & (sc >= 88.0) & pctx["sv30_hit"]] += 4.0
    if "F_L50_POL_BT60" not in drop_ids:
        sc[(br == "POL") & (sc >= 95.0) & pctx["bt60_hit"]] += 3.0
    if "F_ATT_ZSXQ_SIL" not in drop_ids:
        wc_ori = np.abs(sc48_in - 95.01) < 1e-3
        sc[wc_ori & pctx["sil"] & (sc > -1e8)] -= 2.0
    if "F_ATT_ZSXQ_HOT25" not in drop_ids:
        sc[pctx["zsxq_win"] & (sc >= 95.0) & (pctx["z_c30"] > 25.0)] += 2.0

    is_pb = br == "PB"
    if "F_PB_DMA20_L52" in drop_ids:
        sc = np.where(is_pb & (sc > -1e8), sc - pctx["pb_old_dma20"], sc)
    else:
        sc = np.where(is_pb & (sc > -1e8), sc - pctx["pb_old_dma20"] + pctx["pb_new_dma20"], sc)

    if "G_L51_VOL1D" not in drop_ids:
        c6_m = (br != "POL") & np.isfinite(b52["prev_avm20"]) & (b52["prev_avm20"] < 1.5) & (b52["avm20"] >= 1.8)
        sc = np.where((sc >= 95.0) & c6_m, -1e9, sc)

    if "G_L50_POL_N2" not in drop_ids:
        sc = s4a._apply_npol_ge2(df, sc, br)

    if "G_L53_MISS2" not in drop_ids:
        veto_d = bun53["veto_d"]
        i1_cut = int(np.searchsorted(pctx["px"]["dates"], eng.FULL_HI, side="right")) - 1
        ot1, *_ = ref._pick_and_sort_pool(df, sc, hd, None, None, -2.0, 4.5, 95.0, tr, b52["tie"], b52["veto"], i1_cut)
        ent_ti = df["sig_ti"].to_numpy(np.int32) + 1
        bad_ets = [et for et, r0 in ot1.items() if br[r0] not in ("POL", "ROT", "NONE") and veto_d[r0]]
        if bad_ets:
            sc[np.isin(ent_ti, bad_ets)] = -1e9

    if "F_L53_POL_T4" not in drop_ids:
        sc = np.where((br == "POL") & (sc >= 95.0), np.maximum(sc + np.where(bun53["is_t4"], -10.0, 0.0), 95.01), sc)
    return sc, br, hd, tr, b52["tie"]


def compute_multi_loo_arrays(
    pctx: dict[str, Any], drop_ids: set[str], force_recon: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pctx["df"]
    if (not force_recon) and drop_ids.issubset(w2a.POST_L48_IDS - {None}):
        sc48 = df["sc_l48"].to_numpy(np.float64).copy()
        br48 = df["br_l48"].to_numpy().copy()
        hd48 = df["hd_l48"].to_numpy(np.int16).copy()
        tr48 = df["tr_l48"].to_numpy(np.int32).copy()
        if "F_W5B_USREB" in drop_ids:
            sc48 = np.where(pctx["is_w5b"], -1e9, sc48)
        return _apply_l50_to_l53_multi(pctx, sc48, br48, hd48, tr48, drop_ids)

    rec = _eval_b1_l48_multi(pctx, drop_ids)
    sc48 = rec["sc_clamp"].copy()
    br48 = rec["br"].copy()
    hd48 = rec["hd"].copy()
    tr_base = df["tr_l48"].to_numpy(np.int32)
    sc_m, br_m = pctx["sc_m"], pctx["br_m"]

    sc48 = np.where(pctx["l47_ext_block"], -1e9, sc48)
    if "F_W4A_SPREAD" not in drop_ids:
        m_off = (sc48 > -1e8) & (pctx["w4a_hist_diff"] != 0.0)
        sc48 = np.where(m_off, np.where(sc_m >= 95.0, np.maximum(sc48 + pctx["w4a_hist_diff"], 95.01), sc48 + pctx["w4a_hist_diff"]), sc48)

    m_w5b = pctx["is_w5b"]
    sc48 = np.where(m_w5b, sc_m, sc48)
    br48 = np.where(m_w5b, "US", br48)
    hd48 = np.where(m_w5b, np.int16(10), hd48)

    m_anc = pctx["hist_anchor_mask"]
    if m_anc.any():
        delta_anc = np.zeros(len(sc48), dtype=np.float64)
        for did in drop_ids:
            for d_dict in (pctx["common_dm"], pctx["pol_terms"], pctx["us_terms"], pctx["sg_terms"], pctx["pb_terms"]):
                if did in d_dict:
                    delta_anc = delta_anc + d_dict[did]
            if did in pctx["common_inst"]:
                delta_anc = delta_anc + pctx["common_inst"][did] * np.where(br_m == "SG", 0.6, 0.5)
            if did == "F_RES_BONUS":
                delta_anc = delta_anc + pctx["base_rec"]["bon"]
        sc48 = np.where(m_anc, sc_m - delta_anc, sc48)
        br48 = np.where(m_anc, br_m, br48)
        hd48 = np.where(m_anc, df["hd_l48"].to_numpy(np.int16), hd48)

    tr48 = np.where((sc_m >= 95.0) & (br_m == br48), tr_base, np.where(br48 == "POL", 3, 1)).astype(np.int32)
    tr48 = np.where(m_w5b, 0, tr48).astype(np.int32)
    return _apply_l50_to_l53_multi(pctx, sc48, br48, hd48, tr48, drop_ids)


def build_eod_sig_tis(df: pd.DataFrame, sc_vec: np.ndarray, veto_vec: np.ndarray | None) -> set[int]:
    veto_arr = np.zeros(len(df), dtype=bool) if veto_vec is None else np.asarray(veto_vec, dtype=bool)
    ds = df["date"].astype(str).str[:10].to_numpy()
    m = np.isfinite(sc_vec) & (sc_vec >= 95.0) & (~veto_arr) & (ds <= eng.FULL_HI)
    return set(df.loc[m, "sig_ti"].to_numpy(np.int32).tolist())


def build_5m_0935_override(pools: list[pd.DataFrame], px: dict[str, Any]) -> tuple[dict[tuple[int, str], float], dict[str, Any]]:
    pairs: set[tuple[int, int, str, str]] = set()
    for p in pools:
        if p is None or p.empty:
            continue
        for r in p.itertuples(index=False):
            pairs.add((int(r.ent_ti), int(r.j), str(r.ent_date), str(r.code6).zfill(6)))
    need_dates = {x[2] for x in pairs}
    need_c6 = {x[3] for x in pairs}
    bars_5m = w1lib.load_5m_union_for_pairs(need_dates, need_c6) if pairs else {}
    ov: dict[tuple[int, str], float] = {}
    n_hit, n_miss = 0, 0
    for et, mj, dk, c6 in pairs:
        ao_ent = eng.lookup_open_px_strict(px, et, mj)
        b = bars_5m.get((dk, c6))
        if b is not None and float(b["open"][0]) > 0:
            ov[(et, c6)] = float(b["open"][1]) * (ao_ent / float(b["open"][0]))
            n_hit += 1
        else:
            ov[(et, c6)] = ao_ent * 1.003
            n_miss += 1
    return ov, {"n_pairs": len(pairs), "n_5m_hit": n_hit, "n_5m_fallback_30bps": n_miss}


def eval_spec_unified(
    main_pool: pd.DataFrame, px: dict[str, Any], label: str, group: str,
    filler_pool: pd.DataFrame | None = None, yield_mode: str = "none",
    eod_sig_tis: set[int] | None = None, ov_0935: dict[tuple[int, str], float] | None = None,
    base_1s_trades: pd.DataFrame | None = None, include_rerun_ex3: bool = True,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame], dict[str, Any]]:
    row, trs, st1 = eng.evaluate_full_report(
        main_pool, px, label, group, filler_pool=filler_pool, yield_mode=yield_mode,
        eod_main_sig_tis=eod_sig_tis, include_rerun_ex3=include_rerun_ex3,
    )
    dates, c300 = px["dates"], px["c300_c"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    dr_inc, t_inc, _ = eng.sim_1slot(
        main_pool, px, i0_f, i1_f, 80.0, filler_pool, yield_mode, eod_sig_tis,
        0.0, None, None, None, excl_924=False,
    )
    row["FULL_1S80_incl924"] = eng.slice_metrics_full(
        dates[i0_f : i1_f + 1], dr_inc, c300[i0_f : i1_f + 1], t_inc, eng.FULL_LO, eng.FULL_HI, excl_924=False,
    )["mult"]
    dec_chk = eng.verify_trades_decimal_parity(trs["s1_80_full"], px)
    row["Decimal_Viol"] = int(dec_chk["n_entry_violations"] + dec_chk["n_exit_violations"])
    if base_1s_trades is not None:
        dc = eng.decompose_1s_delta(base_1s_trades, trs["s1_80_full"], eng.FULL_LO, eng.FULL_HI, excl_924=True)
        row["Decomp_Ratio"] = dc["total_ratio"]
        row["Decomp_SameExit"] = dc["same_trade_exit_ratio"]
        row["Decomp_Fill"] = dc["filler_additive_ratio"]
        row["Decomp_Cascade"] = dc["clock_cascade_shift_ratio"]
        row["Decomp_ZeroCascade"] = dc["zero_clock_cascade"]

    if filler_pool is not None and ov_0935 is not None and yield_mode == "causal_eod_same0925":
        for bps in eng.FRICTIONS:
            bt = f"{int(bps)}"
            for wn, lo, hi in [("DEV25", eng.DEV_LO, eng.DEV_HI), ("OOS26", eng.OOS26_LO, eng.OOS26_HI),
                               ("26H2_exJul", eng.H2_EXJUL_LO, eng.H2_EXJUL_HI), ("FULL", eng.FULL_LO, eng.FULL_HI)]:
                i0_w = int(np.searchsorted(dates, lo, side="left"))
                i1_w = int(np.searchsorted(dates, hi, side="right")) - 1
                dr_r, t_r, st_r = eng.sim_1slot(
                    main_pool, px, i0_w, i1_w, bps, filler_pool, "causal_eod_0930_override",
                    eod_sig_tis, 0.0, ov_0935, None, None, excl_924=True, close_at_end=(hi == eng.FULL_HI),
                )
                mm = eng.slice_metrics_full(dates[i0_w : i1_w + 1], dr_r, c300[i0_w : i1_w + 1], t_r, lo, hi, excl_924=True)
                row[f"{wn}_1S{bt}_0935_mult"] = mm["mult"]
                if bps == 80.0 and wn in ("DEV25", "OOS26", "FULL"):
                    row[f"{wn}_1S80_0935_dEx1"] = mm["direct_ex1"]
                    row[f"{wn}_1S80_0935_dEx3"] = mm["direct_ex3"]
                    row[f"{wn}_1S80_0935_dEx5"] = mm["direct_ex5"]
                if bps == 80.0 and wn == "FULL":
                    trs["s1_80_0935_full"] = t_r
                    row["FULL_1S80_0935_mdd"] = mm["mdd_pct"]
                    row["FULL_1S80_0935_wr"] = mm["wr_pct"]
                    row["FULL_1S80_0935_mean"] = mm["mean_pct"]
                    row["FULL_1S80_0935_ex300"] = mm["ex300_pct"]
                    row["FULL_1S80_0935_n"] = mm["n"]
                    row["0935_Fill_N"] = st_r["n_fill"]
                    row["0935_Yield_Exec"] = st_r["n_yield_executed"]
                    row["0935_FalseAlarm"] = st_r["n_yield_false_alarm"]
                    row["0935_Main_Missed"] = st_r["n_main_missed"]
                    dec0935 = eng.verify_trades_decimal_parity(t_r, px)
                    row["0935_Decimal_Viol"] = int(dec0935["n_entry_violations"] + dec0935["n_exit_violations"])
                    if base_1s_trades is not None:
                        dc2 = eng.decompose_1s_delta(base_1s_trades, t_r, eng.FULL_LO, eng.FULL_HI, excl_924=True)
                        row["0935_Decomp_Ratio"] = dc2["total_ratio"]
                        row["0935_Decomp_Fill"] = dc2["filler_additive_ratio"]
                        row["0935_Decomp_Cascade"] = dc2["clock_cascade_shift_ratio"]
                        row["0935_ZeroCascade"] = dc2["zero_clock_cascade"]
    return row, trs, st1


def collect_v3_exact_line_deps(patterns: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    py_files = sorted(p for p in V3_DIR.glob("*.py") if p.is_file())
    out: dict[str, list[dict[str, Any]]] = {k: [] for k in patterns}
    compiled = {k: re.compile(pat) for k, pat in patterns.items()}
    for p in py_files:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        for ln, txt in enumerate(lines, 1):
            for k, rx in compiled.items():
                if rx.search(txt):
                    out[k].append({"file": p.name, "line": ln, "code": txt.strip()[:120]})
    return out


def inspect_leaked_rows(
    pctx: dict[str, Any], px: dict[str, Any],
    sc_base: np.ndarray, sc_new: np.ndarray, br_new: np.ndarray, hd_new: np.ndarray,
) -> dict[str, Any]:
    df = pctx["df"]
    m_b = np.isfinite(sc_base) & (sc_base >= 95.0)
    m_n = np.isfinite(sc_new) & (sc_new >= 95.0)
    added = np.flatnonzero((~m_b) & m_n)
    dropped = np.flatnonzero(m_b & (~m_n))
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)
    buy_ok = df["buyable_t1o"].to_numpy(np.int8) == 1
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    i1_cut = int(np.searchsorted(px["dates"], eng.FULL_HI, side="right")) - 1
    cb, cs = eng.calc_fee_rates(80.0)

    buyable_added: list[dict[str, Any]] = []
    for idx in added:
        et = int(sig_ti[idx]) + 1
        ds = str(df["date"].iat[idx])
        if et >= i1_cut or (eng.CUTOFF_924_LO <= ds <= eng.CUTOFF_924_HI):
            continue
        if buy_ok[idx] and np.isfinite(gap[idx]) and (-2.0 <= gap[idx] <= 4.5):
            mj, hb = int(jj[idx]), int(hd_new[idx])
            if px["buyable_open"][et, mj]:
                _, _, nr = eng.trace_trade(px, mj, et, i1_cut, hb, cb, cs)
                buyable_added.append({
                    "sig_date": ds, "code6": str(df["code6"].iat[idx]),
                    "name": str(df["name"].iat[idx]), "branch": str(br_new[idx]),
                    "abps": round(float(df["abps"].iat[idx]), 2),
                    "amt_yi": round(float(df["amt_yi"].iat[idx]), 2),
                    "ret80_pct": round(nr * 100.0, 2),
                })
    rets = [x["ret80_pct"] for x in buyable_added]
    return {
        "n_added_pass": int(len(added)),
        "n_dropped_pass": int(len(dropped)),
        "n_added_buyable": int(len(buyable_added)),
        "added_buyable_wr_pct": round(float(np.mean([r > 0 for r in rets]) * 100.0), 1) if rets else 0.0,
        "added_buyable_mean_pct": round(float(np.mean(rets)), 2) if rets else 0.0,
        "added_buyable_min_pct": round(float(np.min(rets)), 2) if rets else 0.0,
        "added_buyable_samples": buyable_added[:10],
    }


def mc50_1s_with_override(
    main_pool: pd.DataFrame, px: dict[str, Any], lo: str, hi: str, rt_bps: float,
    filler_pool: pd.DataFrame | None, yield_mode: str,
    eod_sig_tis: set[int] | None, ov_0935: dict[tuple[int, str], float] | None,
    ref_mults: list[float] | None = None,
) -> tuple[dict[str, Any], list[float]]:
    dates, c300 = px["dates"], px["c300_c"]
    i0 = int(np.searchsorted(dates, lo, side="left"))
    i1 = int(np.searchsorted(dates, hi, side="right")) - 1
    offs = np.linspace(0, min(99, max(i1 - i0 - 10, 1)), 50, dtype=int) if (i1 - i0) > 150 else np.arange(min(50, max(i1 - i0 - 5, 1)), dtype=int)
    mults: list[float] = []
    for off in offs:
        ts = min(i0 + int(off), i1 - 1)
        dr, tdf, _ = eng.sim_1slot(
            main_pool, px, ts, i1, rt_bps, filler_pool, yield_mode, eod_sig_tis,
            0.0, ov_0935, None, None, excl_924=True,
        )
        mults.append(eng.slice_metrics_full(dates[ts : i1 + 1], dr, c300[ts : i1 + 1], tdf, str(dates[ts]), str(dates[i1]), True)["mult"])
    arr = np.asarray(mults, dtype=np.float64)
    beat = float(np.mean(arr > np.asarray(ref_mults, dtype=np.float64)) * 100.0) if (ref_mults is not None and len(ref_mults) == len(arr)) else 0.0
    return {
        "MC50_Med": round(float(np.median(arr)), 2),
        "MC50_P10": round(float(np.percentile(arr, 10)), 2),
        "MC50_P90": round(float(np.percentile(arr, 90)), 2),
        "Beat_Ref_Pct": round(beat, 1),
    }, mults


def run_exp1_base_parity(
    ctx: dict[str, Any], pctx: dict[str, Any], pol_pool: pd.DataFrame,
    ov_0935: dict[tuple[int, str], float],
) -> dict[str, Any]:
    print("\n=== EXP 1: W4A_BASE_L53_PARITY ===", flush=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], bun53["sc53_pol_hyb"]

    c_base = eng.build_l53_cands_df(df, mkt_map, sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI)
    p_base = eng.prep_cands_pool(c_base, px, eng.FULL_HI, excl_924=True)
    eod_base = build_eod_sig_tis(df, sc53h, b52["veto"])

    sc_rec, br_rec, hd_rec, tr_rec, tie_rec = compute_multi_loo_arrays(pctx, set(), force_recon=True)
    c_rec = eng.build_l53_cands_df(df, mkt_map, sc_rec, br_rec, hd_rec, tr_rec, tie_rec, b52["veto"], eng.FULL_HI)
    p_rec = eng.prep_cands_pool(c_rec, px, eng.FULL_HI, excl_924=True)

    r_base, tr_base, _ = eval_spec_unified(p_base, px, "W4A_L53_BASE", "W4A_EXP1")
    r_rec, _, _ = eval_spec_unified(p_rec, px, "W4A_L53_RECON_ZERO_DROP", "W4A_EXP1", base_1s_trades=tr_base["s1_80_full"])

    check_keys = [
        "nDays", "DEV25_EW80_mult", "DEV25_2S80_mult", "DEV25_1S80_mult",
        "OOS26_EW80_mult", "OOS26_2S80_mult", "OOS26_1S80_mult",
        "FULL_EW80_mult", "FULL_2S80_mult", "FULL_1S80_mult",
        "FULL_EW80_dEx3", "FULL_1S80_dEx3", "FULL_1S80_dEx5",
        "FULL_1S120_mult", "FULL_1S150_mult", "FULL_1S200_mult",
    ]
    max_diff = max(abs(float(r_base[k]) - float(r_rec[k])) for k in check_keys)
    assert max_diff == 0.0, f"L53 RECON PARITY FAIL: max_diff={max_diff}"
    assert r_base["Decimal_Viol"] == 0 and r_base["1S_Px_Cov"] == 1.0
    assert abs(r_base["FULL_1S80_mult"] - 442.31) < 0.02

    r_pol, tr_pol, _ = eval_spec_unified(
        p_base, px, "W4A_L53_POLPURE_BASE", "W4A_EXP1",
        filler_pool=pol_pool, yield_mode="causal_eod_same0925",
        eod_sig_tis=eod_base, ov_0935=ov_0935, base_1s_trades=tr_base["s1_80_full"],
    )
    assert abs(r_pol["FULL_1S80_0935_mult"] - 648.66) < 0.05, r_pol
    assert abs(r_pol["FULL_1S120_0935_mult"] - 496.13) < 0.05, r_pol
    print(f"  [EXP1 PARITY PASS] max_diff={max_diff:.1f} L53_1S80={r_base['FULL_1S80_mult']}x | L53+POLPURE_0935_1S80={r_pol['FULL_1S80_0935_mult']}x (120bps={r_pol['FULL_1S120_0935_mult']}x)", flush=True)
    return {
        "l53_pool": p_base, "eod_base": eod_base, "sc_base": sc53h,
        "r_base": r_base, "r_rec": r_rec, "tr_base": tr_base,
        "r_pol_base": r_pol, "tr_pol_base": tr_pol, "max_recon_diff": max_diff,
    }


def run_exp2_loo6_individual(
    ctx: dict[str, Any], pctx: dict[str, Any], exp1: dict[str, Any],
) -> dict[str, Any]:
    print("\n=== EXP 2: W4A_LOO6_INDIVIDUAL_ON_L53 ===", flush=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52 = bun53["b52"]
    sc_base = exp1["sc_base"]
    tr_base = exp1["tr_base"]
    ew_base = tr_base["ew80"]

    trig_stats = w2a.compute_factor_trigger_stats(pctx, sc_base, b52["br"], ew_base)
    pat_sub = {fid: w2a.V3_GREP_PATTERNS[fid] for fid in LOO6_FACTORS}
    v3_deps = collect_v3_exact_line_deps(pat_sub)

    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = {}
    pools_cache: dict[str, tuple[pd.DataFrame, set[int]]] = {}

    for fid in LOO6_FACTORS:
        sc_l, br_l, hd_l, tr_l, tie_l = compute_multi_loo_arrays(pctx, {fid})
        c_l = eng.build_l53_cands_df(df, mkt_map, sc_l, br_l, hd_l, tr_l, tie_l, b52["veto"], eng.FULL_HI)
        p_l = eng.prep_cands_pool(c_l, px, eng.FULL_HI, excl_924=True)
        eod_l = build_eod_sig_tis(df, sc_l, b52["veto"])
        pools_cache[fid] = (p_l, eod_l)

        leak = inspect_leaked_rows(pctx, px, sc_base, sc_l, br_l, hd_l)
        r_l, tr_l_res, _ = eval_spec_unified(
            p_l, px, f"L53_DROP_{fid}", "W4A_EXP2_INDIV_L53",
            base_1s_trades=tr_base["s1_80_full"],
        )
        ts = trig_stats[fid]
        dep_list = v3_deps[fid]
        r_l["FactorID"] = fid
        r_l["RawTrig"] = ts["n_raw_trig"]
        r_l["PassTrig"] = ts["n_pass_trig"]
        r_l["Top1Trig"] = ts["n_top1_trig"]
        r_l["dPass"] = leak["n_added_pass"] - leak["n_dropped_pass"]
        r_l["AddBuyable"] = leak["n_added_buyable"]
        r_l["AddBuy_MeanPct"] = leak["added_buyable_mean_pct"]
        r_l["AddBuy_MinPct"] = leak["added_buyable_min_pct"]
        r_l["V3_Deps"] = len(dep_list)
        r_l["EW_ChgT1"] = w2a._diff_top1_trades(ew_base, tr_l_res["ew80"])[0]
        rows.append(r_l)
        details[fid] = {
            "trig_stats": ts, "leak": leak, "v3_deps": dep_list,
            "ew_diff": w2a._diff_top1_trades(ew_base, tr_l_res["ew80"]),
            "s1_decomp": {
                "ratio": r_l["Decomp_Ratio"], "zero_cascade": r_l["Decomp_ZeroCascade"],
            },
        }
        print(
            f"  [{fid:16s}] raw={ts['n_raw_trig']:5d} dPass={r_l['dPass']:+4d} addBuy={leak['n_added_buyable']:2d} "
            f"| FULL(EW={r_l['FULL_EW80_mult']:.2f} 2S={r_l['FULL_2S80_mult']:.2f} 1S={r_l['FULL_1S80_mult']:.2f} dEx3={r_l['FULL_1S80_dEx3']:.2f}) "
            f"O26_1S={r_l['OOS26_1S80_mult']:.2f} v3Deps={len(dep_list)}",
            flush=True,
        )
    return {"rows": rows, "details": details, "pools_cache": pools_cache}


BUNDLES_W4A: list[tuple[str, set[str]]] = [
    ("BUNDLE_ALL6", set(LOO6_FACTORS)),
    ("BUNDLE_5_ZERO_T1", {"G_L50_POL_KICK", "F_ATT_ZSXQ_SIL", "F_DM_LASA1", "F_DM_LASA5", "G_PF7B_PM0"}),
    ("BUNDLE_5_NO_KICK", {"F_ATT_ZSXQ_SIL", "F_DM_LASA1", "F_DM_LASA5", "G_PF7B_PM0", "F_DM_CLIMAX"}),
    ("BUNDLE_4_NO_KICK_CLIMAX", {"F_ATT_ZSXQ_SIL", "F_DM_LASA1", "F_DM_LASA5", "G_PF7B_PM0"}),
    ("BUNDLE_3_LASA_PF7B", {"F_DM_LASA1", "F_DM_LASA5", "G_PF7B_PM0"}),
    ("BUNDLE_2_LASA1_LASA5", {"F_DM_LASA1", "F_DM_LASA5"}),
    ("BUNDLE_2_KICK_SIL", {"G_L50_POL_KICK", "F_ATT_ZSXQ_SIL"}),
]


def run_exp3_loo6_joint_polpure(
    ctx: dict[str, Any], pctx: dict[str, Any], exp1: dict[str, Any], exp2: dict[str, Any],
    pol_pool: pd.DataFrame, syn04: Any, df_pit: pd.DataFrame, mkt_ctx: dict[str, Any],
) -> dict[str, Any]:
    print("\n=== EXP 3: W4A_LOO6_JOINT_ON_L53_AND_POLPURE ===", flush=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52 = bun53["b52"]
    sc_base = exp1["sc_base"]
    tr_base_s1 = exp1["tr_base"]["s1_80_full"]
    tr_pol_0935_base = exp1["tr_pol_base"]["s1_80_0935_full"]

    specs_to_build: list[tuple[str, set[str]]] = [(f"INDIV_{f}", {f}) for f in LOO6_FACTORS] + BUNDLES_W4A
    built: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, set[int]]] = {}
    all_pools: list[pd.DataFrame] = [exp1["l53_pool"]]

    for nm, drops in specs_to_build:
        sc_x, br_x, hd_x, tr_x, tie_x = compute_multi_loo_arrays(pctx, drops)
        c_x = eng.build_l53_cands_df(df, mkt_map, sc_x, br_x, hd_x, tr_x, tie_x, b52["veto"], eng.FULL_HI, sweet_lo=-2.25, sweet_hi=5.0)
        p_wide = eng.prep_cands_pool(c_x, px, eng.FULL_HI, excl_924=True)
        all_pools.append(p_wide)
        c_std = eng.build_l53_cands_df(df, mkt_map, sc_x, br_x, hd_x, tr_x, tie_x, b52["veto"], eng.FULL_HI)
        p_std = eng.prep_cands_pool(c_std, px, eng.FULL_HI, excl_924=True)
        eod_x = build_eod_sig_tis(df, sc_x, b52["veto"])
        built[nm] = (sc_x, br_x, hd_x, tr_x, tie_x, p_std, eod_x)

    ov_all, ov_meta = build_5m_0935_override(all_pools, px)
    print(f"  [5M OVERRIDE POOL] pairs={ov_meta['n_pairs']} hit={ov_meta['n_5m_hit']} fb30={ov_meta['n_5m_fallback_30bps']}", flush=True)

    rows_l53_b: list[dict[str, Any]] = []
    rows_pol: list[dict[str, Any]] = []
    landmine_notes: dict[str, Any] = {}

    for nm, drops in BUNDLES_W4A:
        sc_x, br_x, hd_x, _, _, p_std, _ = built[nm]
        leak = inspect_leaked_rows(pctx, px, sc_base, sc_x, br_x, hd_x)
        r_l53, tr_l53, _ = eval_spec_unified(p_std, px, f"L53_{nm}", "W4A_EXP3_BUNDLE_L53", base_1s_trades=tr_base_s1)
        r_l53["dPass"] = leak["n_added_pass"] - leak["n_dropped_pass"]
        r_l53["AddBuyable"] = leak["n_added_buyable"]
        r_l53["EW_ChgT1"] = w2a._diff_top1_trades(exp1["tr_base"]["ew80"], tr_l53["ew80"])[0]
        rows_l53_b.append(r_l53)

    for nm, drops in specs_to_build:
        sc_x, br_x, hd_x, _, _, p_std, eod_x = built[nm]
        leak = inspect_leaked_rows(pctx, px, sc_base, sc_x, br_x, hd_x)
        r_p, tr_p, _ = eval_spec_unified(
            p_std, px, f"POLPURE_{nm}", "W4A_EXP3_POLPURE",
            filler_pool=pol_pool, yield_mode="causal_eod_same0925",
            eod_sig_tis=eod_x, ov_0935=ov_all, base_1s_trades=tr_pol_0935_base,
        )
        r_p["dPass"] = leak["n_added_pass"] - leak["n_dropped_pass"]
        r_p["AddBuyable"] = leak["n_added_buyable"]
        r_p["EW_ChgT1"] = w2a._diff_top1_trades(exp1["tr_pol_base"]["ew80"], tr_p["ew80"])[0]
        rows_pol.append(r_p)

        t0935 = tr_p["s1_80_0935_full"]
        b_keys = {(str(r.entry_date), str(r.code6), str(r.src)): round(float(r.ret) * 100.0, 2) for r in tr_pol_0935_base.itertuples(index=False)}
        n_keys = {(str(r.entry_date), str(r.code6), str(r.src)): round(float(r.ret) * 100.0, 2) for r in t0935.itertuples(index=False)}
        landmine_notes[nm] = {
            "dPass": r_p["dPass"], "AddBuyable": r_p["AddBuyable"],
            "false_alarm": r_p["0935_FalseAlarm"], "main_missed": r_p["0935_Main_Missed"],
            "zero_cascade_vs_polpure": r_p["0935_ZeroCascade"],
            "only_in_new": [{ "k": k, "ret_pct": n_keys[k]} for k in sorted(set(n_keys) - set(b_keys))],
            "only_in_base": [{"k": k, "ret_pct": b_keys[k]} for k in sorted(set(b_keys) - set(n_keys))],
        }
        print(
            f"  [POLPURE {nm:24s}] dPass={r_p['dPass']:+4d} addBuy={r_p['AddBuyable']:2d} "
            f"1S80_0935={r_p['FULL_1S80_0935_mult']:6.2f}x (120={r_p['FULL_1S120_0935_mult']:5.1f}x dEx3={r_p['FULL_1S80_0935_dEx3']:5.1f}x) "
            f"O26={r_p['OOS26_1S80_0935_mult']:4.2f}x FA={r_p['0935_FalseAlarm']} miss={r_p['0935_Main_Missed']} zeroCasc={r_p['0935_ZeroCascade']}",
            flush=True,
        )

    mc_j50 = run_exp3_mc50_joint50(ctx, pctx, exp1, built, pol_pool, ov_all, syn04, df_pit, mkt_ctx)
    return {"rows_l53_bundles": rows_l53_b, "rows_polpure": rows_pol, "landmine_notes": landmine_notes, "ov_all": ov_all, "built": built, **mc_j50}


def run_exp3_mc50_joint50(
    ctx: dict[str, Any], pctx: dict[str, Any], exp1: dict[str, Any],
    built: dict[str, Any], pol_pool: pd.DataFrame, ov_all: dict[tuple[int, str], float],
    syn04: Any, df_pit: pd.DataFrame, mkt_ctx: dict[str, Any],
) -> dict[str, Any]:
    print("\n=== EXP 3B: MC50 & 10-PARAM JOINT50 ON L5.3 + L6_POL_PURE ===", flush=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52 = bun53["b52"]
    dates, c300 = px["dates"], px["c300_c"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    i0_o = int(np.searchsorted(dates, eng.OOS26_LO, side="left"))

    mc_targets = ["BASE", "BUNDLE_ALL6", "BUNDLE_5_ZERO_T1", "BUNDLE_4_NO_KICK_CLIMAX", "BUNDLE_3_LASA_PF7B", "BUNDLE_2_LASA1_LASA5"]
    mc_out: dict[str, Any] = {}
    ref_mults: list[float] | None = None
    for nm in mc_targets:
        if nm == "BASE":
            p_x, eod_x = exp1["l53_pool"], exp1["eod_base"]
        else:
            _, _, _, _, _, p_x, eod_x = built[nm]
        st, mults = mc50_1s_with_override(
            p_x, px, eng.FULL_LO, eng.FULL_HI, 80.0, pol_pool,
            "causal_eod_0930_override", eod_x, ov_all, ref_mults,
        )
        if nm == "BASE":
            ref_mults = mults
        mc_out[nm] = st
        print(f"  [MC50 {nm:24s}] Med={st['MC50_Med']}x P10={st['MC50_P10']}x P90={st['MC50_P90']}x BeatBase={st['Beat_Ref_Pct']}%", flush=True)

    # Extend 5m override down to sc >= 94.0 so Joint50 thr=94.5..95.5 never misses a key
    j50_targets = ["BASE", "BUNDLE_ALL6", "BUNDLE_4_NO_KICK_CLIMAX", "BUNDLE_3_LASA_PF7B"] + [f"INDIV_{f}" for f in LOO6_FACTORS]
    extra_pools: list[pd.DataFrame] = []
    for nm in j50_targets:
        sc_x = exp1["sc_base"] if nm == "BASE" else built[nm][0]
        br_x = b52["br"] if nm == "BASE" else built[nm][1]
        hd_x = b52["hd"] if nm == "BASE" else built[nm][2]
        tr_x = b52["tr"] if nm == "BASE" else built[nm][3]
        tie_x = b52["tie"] if nm == "BASE" else built[nm][4]
        c_ex = eng.build_l53_cands_df(df, mkt_map, sc_x, br_x, hd_x, tr_x, tie_x, b52["veto"], eng.FULL_HI, sweet_lo=-2.25, sweet_hi=5.0, thr=94.0)
        extra_pools.append(eng.prep_cands_pool(c_ex, px, eng.FULL_HI, excl_924=True))
    ov_j50, _ = build_5m_0935_override(extra_pools, px)

    base_params_10 = {
        "dd_abs": 0.08, "up_thr": 0.60, "ret20_abs": 0.10, "pos60_thr": 0.55, "hold_d": 15.0,
        "sweet_lo_abs": 2.0, "sweet_hi": 4.5, "hd_pol": 15.0, "hd_npol": 10.0, "pass_gap_thr": 5.0,
    }
    rng = np.random.default_rng(42)
    draws_10 = [base_params_10] + [
        {k: float(v) * float(rng.uniform(0.90, 1.10)) for k, v in base_params_10.items()}
        for _ in range(50)
    ]
    pp_cache: list[pd.DataFrame] = []
    for p in draws_10:
        pf, _, _ = syn04.build_l6_pol_pure_candidates(
            eng.FULL_HI, df_pit, px, mkt_ctx,
            dd_thr=-abs(p["dd_abs"]), up_thr=p["up_thr"], ret20_thr=-abs(p["ret20_abs"]),
            pos60_thr=p["pos60_thr"], hold_d=max(8, int(round(p["hold_d"]))),
        )
        cp = pd.DataFrame({
            "sig_date": pf["sig_date"].astype(str).to_numpy(),
            "code6": pf["code6"].astype(str).str.zfill(6).to_numpy(),
            "name": pf["name"].astype(str).to_numpy(),
            "score": pf["score"].to_numpy(np.float64) + 100.0,
            "tie": pf["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
            "hold_d": np.int16(max(8, int(round(p["hold_d"])))),
            "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
            "mkt_yi": pd.Series(pf["sig_date"].astype(str)).map(mkt_map).fillna(10000.0).to_numpy(np.float64),
        })
        pp_cache.append(eng.prep_cands_pool(cp, px, eng.FULL_HI, excl_924=True))

    j50_fixed_thr: dict[str, Any] = {}
    j50_vary_thr: dict[str, Any] = {}
    veto_arr = np.zeros(len(df), dtype=bool) if b52["veto"] is None else np.asarray(b52["veto"], dtype=bool)
    ds_arr = df["date"].astype(str).str[:10].to_numpy()
    for nm in j50_targets:
        sc_x = exp1["sc_base"] if nm == "BASE" else built[nm][0]
        br_x = b52["br"] if nm == "BASE" else built[nm][1]
        hd_orig = b52["hd"] if nm == "BASE" else built[nm][2]
        tr_x = b52["tr"] if nm == "BASE" else built[nm][3]
        tie_x = b52["tie"] if nm == "BASE" else built[nm][4]

        def _run_draws(fix_thr: bool) -> dict[str, Any]:
            res_list: list[dict[str, float]] = []
            for p, pp in zip(draws_10, pp_cache):
                thr_v = 95.0 if fix_thr else (90.0 + p["pass_gap_thr"])
                hd_p = max(12, int(round(p["hd_pol"])))
                hd_np = max(8, int(round(p["hd_npol"])))
                hd_vec = np.where(br_x == "POL", hd_p, np.where((br_x == "SG") | (br_x == "PB"), hd_np, hd_orig)).astype(np.int16)
                cm = eng.build_l53_cands_df(
                    df, mkt_map, sc_x, br_x, hd_vec, tr_x, tie_x, b52["veto"], eng.FULL_HI,
                    sweet_lo=-abs(p["sweet_lo_abs"]), sweet_hi=p["sweet_hi"], thr=thr_v,
                )
                pm = eng.prep_cands_pool(cm, px, eng.FULL_HI, excl_924=True)
                eod_j = set(df.loc[np.isfinite(sc_x) & (sc_x >= thr_v) & (~veto_arr) & (ds_arr <= eng.FULL_HI), "sig_ti"].to_numpy(np.int32).tolist())
                dr_f, t_f, _ = eng.sim_1slot(pm, px, i0_f, i1_f, 80.0, pp, "causal_eod_0930_override", eod_j, 0.0, ov_j50, None, None, True)
                dr_o, t_o, _ = eng.sim_1slot(pm, px, i0_o, i1_f, 80.0, pp, "causal_eod_0930_override", eod_j, 0.0, ov_j50, None, None, True)
                res_list.append({
                    "FULL_1S80": eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr_f, c300[i0_f : i1_f + 1], t_f, eng.FULL_LO, eng.FULL_HI, True)["mult"],
                    "OOS26_1S80": eng.slice_metrics_full(dates[i0_o : i1_f + 1], dr_o, c300[i0_o : i1_f + 1], t_o, eng.OOS26_LO, eng.OOS26_HI, True)["mult"],
                })
            b_res, d_res = res_list[0], res_list[1:]
            out_s: dict[str, Any] = {"base": b_res}
            for k in ("FULL_1S80", "OOS26_1S80"):
                vals = np.array([d[k] for d in d_res], dtype=np.float64)
                bv = float(b_res[k])
                out_s[k] = {
                    "base": round(bv, 2), "med": round(float(np.median(vals)), 2),
                    "p10": round(float(np.percentile(vals, 10)), 2), "p90": round(float(np.percentile(vals, 90)), 2),
                    "retention_pct": round(float(np.median(vals) / bv * 100.0), 1) if bv > 0 else 0.0,
                }
            return out_s

        j50_fixed_thr[nm] = _run_draws(True)
        j50_vary_thr[nm] = _run_draws(False)
        print(f"  [J50 {nm:24s}] FIX95_FULL={j50_fixed_thr[nm]['FULL_1S80']['med']}x (base={j50_fixed_thr[nm]['FULL_1S80']['base']}x) | VARY95_FULL={j50_vary_thr[nm]['FULL_1S80']['med']}x (p10={j50_vary_thr[nm]['FULL_1S80']['p10']}x)", flush=True)

    return {"mc50": mc_out, "joint50_fixed_thr": j50_fixed_thr, "joint50_vary_thr": j50_vary_thr}


def run_exp4_retire_l51_wideband(
    ctx: dict[str, Any], exp1: dict[str, Any], pol_pool: pd.DataFrame, ov_all: dict[tuple[int, str], float],
) -> dict[str, Any]:
    print("\n=== EXP 4: W4A_RETIRE_L51_WIDEBAND_PARITY ===", flush=True)
    df, px, bun53, mkt_map = ctx["df"], ctx["px"], ctx["bun53"], ctx["mkt_map"]
    b52, sc53h = bun53["b52"], exp1["sc_base"]
    hn_v = df["hn_clean"].to_numpy(np.float64)
    avm_p = b52["prev_avm20"]

    pe_base, sr_base = w1b._compute_custom_pb_raw(df)
    sc_pb_unvetoed = w1b._score_wide_pb(df, bun53, pe_base, sr_base, band_lo=-0.03, band_hi=0.08, hn_max=999.0)
    sc_pbhn_eff = sc_pb_unvetoed - np.clip((hn_v - 5.0) * 2.0, 0.0, 30.0)
    m_w_pbhn = pe_base & (sc53h < 95.0) & (~b52["c6_mask"]) & (~bun53["veto_d"]) & np.isfinite(hn_v) & (hn_v >= 10.0) & (hn_v < 15.0) & (sc_pb_unvetoed >= 105.0) & (sc_pbhn_eff >= 95.0)
    m_w_vprev = (b52["sc_pre_l52"] >= 95.0) & b52["c6_mask"] & np.isfinite(avm_p) & (avm_p >= 1.35) & (~bun53["veto_d"])

    sc_wb = np.where(m_w_pbhn, sc_pbhn_eff, np.where(m_w_vprev, b52["sc_pre_l52"], -1e9))
    br_wb = np.where(m_w_pbhn, "PB", b52["br"])
    hd_wb = np.where(m_w_pbhn, np.int16(10), b52["hd"]).astype(np.int16)
    tr_wb = np.where(m_w_pbhn, np.int32(1), b52["tr"]).astype(np.int32)

    c_wb = eng.build_l53_cands_df(df, mkt_map, sc_wb, br_wb, hd_wb, tr_wb, b52["tie"], b52["veto"], eng.FULL_HI)
    p_wb_sa = eng.prep_cands_pool(c_wb, px, eng.FULL_HI, excl_924=True)
    l53_ets = set(exp1["l53_pool"]["ent_ti"].tolist())
    p_wb_empty = p_wb_sa[~p_wb_sa["ent_ti"].isin(l53_ets)].copy() if not p_wb_sa.empty else p_wb_sa.copy()
    p_l53_plus_wb = pd.concat([exp1["l53_pool"], p_wb_empty], ignore_index=True).sort_values(
        ["ent_ti", "score", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort"
    ).reset_index(drop=True)
    eod_plus_wb = exp1["eod_base"] | set(p_wb_empty["sig_ti"].tolist())
    ov_wb, _ = build_5m_0935_override([p_l53_plus_wb], px)
    ov_merged = {**ov_all, **ov_wb}

    dates, c300 = px["dates"], px["c300_c"]
    i0_f = int(np.searchsorted(dates, eng.FULL_LO, side="left"))
    i1_f = int(np.searchsorted(dates, eng.FULL_HI, side="right")) - 1
    p_ew_wb, ew_wb_df, _ = eng.sim_ew(p_wb_sa, px, i1_f, 80.0, excl_924=True)
    dr2_wb, s2_wb_df, _ = eng.sim_2slot(p_wb_sa, px, i0_f, i1_f, 80.0, excl_924=True)
    dr1_wb, t1_wb_df, _ = eng.sim_1slot(p_wb_sa, px, i0_f, i1_f, 80.0, excl_924=True)
    m_ew_wb = eng.slice_metrics_full(dates[: i1_f + 1], p_ew_wb, c300[: i1_f + 1], ew_wb_df, eng.FULL_LO, eng.FULL_HI, True)
    m_2s_wb = eng.slice_metrics_full(dates[: i1_f + 1], dr2_wb, c300[: i1_f + 1], s2_wb_df, eng.FULL_LO, eng.FULL_HI, True)
    m_1s_wb = eng.slice_metrics_full(dates[i0_f : i1_f + 1], dr1_wb, c300[i0_f : i1_f + 1], t1_wb_df, eng.FULL_LO, eng.FULL_HI, True)
    r_wb_sa = {
        "Spec": "L51_WB_STANDALONE", "Group": "W4A_EXP4_WB", "nDays": len(ew_wb_df),
        "FULL_EW80_mult": m_ew_wb["mult"], "FULL_EW80_mean": m_ew_wb["mean_pct"], "FULL_EW80_wr": m_ew_wb["wr_pct"],
        "FULL_2S80_mult": m_2s_wb["mult"], "FULL_1S80_mult": m_1s_wb["mult"],
        "OOS26_EW80_mult": 1.0, "OOS26_2S80_mult": 1.0, "OOS26_1S80_mult": 1.0,
    }
    tr_wb_sa = {"ew80": ew_wb_df}
    r_l53_wb, _, _ = eval_spec_unified(p_l53_plus_wb, px, "L53_WITH_WB_BACKUP", "W4A_EXP4_WB", base_1s_trades=exp1["tr_base"]["s1_80_full"])
    r_pol_wb, _, _ = eval_spec_unified(
        p_l53_plus_wb, px, "POLPURE_WITH_WB_BACKUP", "W4A_EXP4_WB",
        filler_pool=pol_pool, yield_mode="causal_eod_same0925", eod_sig_tis=eod_plus_wb,
        ov_0935=ov_merged, base_1s_trades=exp1["tr_pol_base"]["s1_80_0935_full"],
    )

    wb_patterns = {
        "L51_WB_REFS": r"l51_wideband_helper|wb_h|wide_candidates|wide_cands|wide_codes|wide_cmap|wide_0925_hits|wb_line|wb_0925_line",
    }
    wb_v3_lines = collect_v3_exact_line_deps(wb_patterns)["L51_WB_REFS"]
    n_wb_25_26 = int((p_wb_sa["sig_date"] >= "2025-01-01").sum()) if not p_wb_sa.empty else 0
    print(f"  [EXP4 WB] SA n={len(p_wb_sa)} (2025-2026={n_wb_25_26}) | L53_BASE EW={exp1['r_base']['FULL_EW80_mult']}x vs WITH_WB={r_l53_wb['FULL_EW80_mult']}x (1S={r_l53_wb['FULL_1S80_mult']}x) | POLPURE_BASE 0935={exp1['r_pol_base']['FULL_1S80_0935_mult']}x vs WITH_WB={r_pol_wb['FULL_1S80_0935_mult']}x | V3_lines={len(wb_v3_lines)}", flush=True)
    return {
        "rows": [r_wb_sa, r_l53_wb, r_pol_wb],
        "wb_sa_trades": tr_wb_sa["ew80"].to_dict("records") if not tr_wb_sa["ew80"].empty else [],
        "wb_empty_trades": p_wb_empty[["sig_date", "ent_date", "code6", "name", "branch", "raw_score"]].to_dict("records") if not p_wb_empty.empty else [],
        "n_wb_2025_2026": n_wb_25_26,
        "v3_cleanup_lines": wb_v3_lines,
    }


def main() -> None:
    t0 = time.time()
    print("[W4A] Loading unified mother panel & building 68-factor context...", flush=True)
    ctx = eng.load_unified_mother_and_px(eng.FULL_HI, verify_trunc24=True, build_avm20=True)
    ctx["m3"] = s4a.build_m3_resid_pit(ctx["px"], eng.FULL_HI)
    ctx["sw2_t2"] = w2a._load_sw2_t2(ctx["px"], eng.FULL_HI)
    pctx = w2a.precompute_68_context(ctx)

    inst02 = _load_mod("inst02_w4a", RD067_DIR / "02_l6_inst_engine.py")
    syn04 = _load_mod("syn04_w4a", RD067_DIR / "04_l60_synthesizer.py")
    df_pit, _, mkt_ctx = inst02.load_all_pit_data(eng.FULL_HI)
    pol_full, _, _ = syn04.build_l6_pol_pure_candidates(eng.FULL_HI, df_pit, ctx["px"], mkt_ctx)
    c_pol = pd.DataFrame({
        "sig_date": pol_full["sig_date"].astype(str).to_numpy(),
        "code6": pol_full["code6"].astype(str).str.zfill(6).to_numpy(),
        "name": pol_full["name"].astype(str).to_numpy(),
        "score": pol_full["score"].to_numpy(np.float64) + 100.0,
        "tie": pol_full["abps"].fillna(0.0).to_numpy(np.float64) * 1e-4,
        "hold_d": np.int16(15), "exit_mode": "l52_trail", "branch": "L6_POL_PURE",
        "mkt_yi": pd.Series(pol_full["sig_date"].astype(str)).map(ctx["mkt_map"]).fillna(10000.0).to_numpy(np.float64),
    })
    pol_pool = eng.prep_cands_pool(c_pol, ctx["px"], eng.FULL_HI, excl_924=True)

    b52, sc53h = ctx["bun53"]["b52"], ctx["bun53"]["sc53_pol_hyb"]
    c0 = eng.build_l53_cands_df(ctx["df"], ctx["mkt_map"], sc53h, b52["br"], b52["hd"], b52["tr"], b52["tie"], b52["veto"], eng.FULL_HI)
    p0 = eng.prep_cands_pool(c0, ctx["px"], eng.FULL_HI, excl_924=True)
    ov0, _ = build_5m_0935_override([p0], ctx["px"])

    exp1 = run_exp1_base_parity(ctx, pctx, pol_pool, ov0)
    exp2 = run_exp2_loo6_individual(ctx, pctx, exp1)
    exp3 = run_exp3_loo6_joint_polpure(ctx, pctx, exp1, exp2, pol_pool, syn04, df_pit, mkt_ctx)
    exp4 = run_exp4_retire_l51_wideband(ctx, exp1, pol_pool, exp3["ov_all"])

    all_rows = [exp1["r_base"], exp1["r_rec"], exp1["r_pol_base"]] + exp2["rows"] + exp3["rows_l53_bundles"] + exp3["rows_polpure"] + exp4["rows"]
    res_df = pd.DataFrame(all_rows)
    res_csv = RD068_DIR / "w4a_results.csv"
    res_df.to_csv(res_csv, index=False, encoding="utf-8-sig")

    rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_rss_mb": rss_mb,
        "trunc24": ctx["trunc24"],
        "exp1_max_recon_diff": exp1["max_recon_diff"],
        "exp2_details": exp2["details"],
        "exp3_landmine_notes": exp3["landmine_notes"],
        "exp3_mc50": exp3["mc50"],
        "exp3_joint50_fixed_thr": exp3["joint50_fixed_thr"],
        "exp3_joint50_vary_thr": exp3["joint50_vary_thr"],
        "exp4_wb_sa_trades": exp4["wb_sa_trades"],
        "exp4_wb_empty_trades": exp4["wb_empty_trades"],
        "exp4_n_wb_2025_2026": exp4["n_wb_2025_2026"],
        "exp4_v3_cleanup_lines": exp4["v3_cleanup_lines"],
    }
    sum_json = RD068_DIR / "w4a_summary.json"
    sum_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"\n[W4A DONE] rows={len(res_df)} elapsed={summary['elapsed_sec']}s peak_rss={rss_mb}MB -> {res_csv.name}, {sum_json.name}", flush=True)


if __name__ == "__main__":
    main()
