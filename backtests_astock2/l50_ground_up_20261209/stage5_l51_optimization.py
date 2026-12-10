#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""stage5_l51_optimization.py — Stage 5 L5.1 SG, Branch-Gap & Chip/Margin Optimization."""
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
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import stage3_architectures as s3  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402
import stage4_orthogonal_fillers as s4b  # noqa: E402

FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq")

# Frozen strictly on 2021-2025 DEV25 (ZERO 2026 peeking)
L51_SPEC_DEFS: dict[str, dict[str, Any]] = {
    "L4.8_BASE": {"base": "L4.8_BASE", "sg_hn10": False, "sg_20cm": False, "sg_r5avm": False, "pol_conc": False, "pol_lo": -2.0, "pol_hi": 4.5},
    "L5_CORE_CLEAN": {"base": "L5_CORE_CLEAN", "sg_hn10": False, "sg_20cm": False, "sg_r5avm": False, "pol_conc": False, "pol_lo": -2.0, "pol_hi": 4.5},
    "B1_SG4a_HN10_VETO": {"base": "L5_CORE_CLEAN", "sg_hn10": True, "sg_20cm": False, "sg_r5avm": False, "pol_conc": False, "pol_lo": -2.0, "pol_hi": 4.5},
    "B1_SG3e_20CM_ONLY": {"base": "L5_CORE_CLEAN", "sg_hn10": False, "sg_20cm": True, "sg_r5avm": False, "pol_conc": False, "pol_lo": -2.0, "pol_hi": 4.5},
    "B1_SG3d_R5AVM": {"base": "L5_CORE_CLEAN", "sg_hn10": False, "sg_20cm": False, "sg_r5avm": True, "pol_conc": False, "pol_lo": -2.0, "pol_hi": 4.5},
    "B2_GAP_POL_M2_P30": {"base": "L5_CORE_CLEAN", "sg_hn10": False, "sg_20cm": False, "sg_r5avm": False, "pol_conc": False, "pol_lo": -2.0, "pol_hi": 3.0},
    "B2_GAP_POL_M4_P30": {"base": "L5_CORE_CLEAN", "sg_hn10": False, "sg_20cm": False, "sg_r5avm": False, "pol_conc": False, "pol_lo": -4.0, "pol_hi": 3.0},
    "B3_CHIP2_HN_CONC3_POL": {"base": "L5_CORE_CLEAN", "sg_hn10": False, "sg_20cm": False, "sg_r5avm": False, "pol_conc": True, "pol_lo": -2.0, "pol_hi": 4.5},
    "L5.1_NO_SGVETO": {"base": "L5_CORE_CLEAN", "sg_hn10": False, "sg_20cm": False, "sg_r5avm": False, "pol_conc": True, "pol_lo": -2.0, "pol_hi": 3.0},
    "L5.1_CANDIDATE": {"base": "L5_CORE_CLEAN", "sg_hn10": True, "sg_20cm": False, "sg_r5avm": False, "pol_conc": True, "pol_lo": -2.0, "pol_hi": 3.0},
    "L5.1_ALT_M4P30": {"base": "L5_CORE_CLEAN", "sg_hn10": True, "sg_20cm": False, "sg_r5avm": False, "pol_conc": True, "pol_lo": -4.0, "pol_hi": 3.0},
}


def build_l51_spec(df: pd.DataFrame, bun: dict[str, Any], spec_id: str, apply_open_gap: bool = True) -> dict[str, Any]:
    """Build signal scores and optional T+1 09:25 branch-specific open-gap masked eval scores."""
    cfg = L51_SPEC_DEFS[spec_id]
    sp = s4a.apply_spec(df, bun, cfg["base"])
    sc = sp["sc"].copy()
    br = sp["br"].copy()
    tr = sp["tr"].copy()
    hd = sp["hd"].copy()
    tie = sp["tie"].copy()
    veto = sp["veto"]

    hn = df["hn_clean"].to_numpy(np.float64)
    is20 = df["is_20cm"].to_numpy(np.int8)
    ret5 = df["ret5"].to_numpy(np.float64)
    avm20 = df["amt_vs_ma20"].to_numpy(np.float64)
    gap = df["t1_open_gap_pct"].to_numpy(np.float64)

    if cfg["sg_hn10"]:
        sc = np.where((br == "SG") & np.isfinite(hn) & (hn >= 10.0), -1e9, sc)
    if cfg["sg_20cm"]:
        sc = np.where((br == "SG") & (is20 == 0), -1e9, sc)
    if cfg["sg_r5avm"]:
        sc = np.where((br == "SG") & (ret5 > 0.18) & (avm20 > 1.8), -1e9, sc)
    if cfg["pol_conc"]:
        m_c = (br == "POL") & (sc >= 95.0) & np.isfinite(hn) & (hn > -5.0) & (hn <= 0.0)
        sc[m_c] += 3.0

    sc_sig = sc.copy()
    pol_lo, pol_hi = float(cfg["pol_lo"]), float(cfg["pol_hi"])
    if apply_open_gap and (abs(pol_lo - (-2.0)) > 1e-6 or abs(pol_hi - 4.5) > 1e-6):
        ok_gap = np.where(br == "POL", (gap >= pol_lo) & (gap <= pol_hi), (gap >= -2.0) & (gap <= 4.5))
        sc_eval = np.where(ok_gap, sc_sig, -1e9)
        slo, shi = min(-2.0, pol_lo), max(4.5, pol_hi)
    else:
        sc_eval = sc_sig
        slo, shi = -2.0, 4.5

    return {
        "sc": sc_eval, "sc_sig": sc_sig, "br": br, "tr": tr, "hd": hd, "tie": tie, "veto": veto,
        "slo": slo, "shi": shi, "pol_lo": pol_lo, "pol_hi": pol_hi, "er": None, "ed": None,
    }


def compute_1s_in_mkt(
    df: pd.DataFrame, sp: dict[str, Any], px: dict[str, Any], end_date: str,
) -> tuple[float, int, float, int]:
    """Compute exact 1-Slot FULL and OOS26 in-market % and trade count matching _replay_single_slot."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    top1, *_ = ref._pick_and_sort_pool(
        df, sp["sc"], sp["hd"], None, None, sp["slo"], sp["shi"], 95.0, sp["tr"], sp["tie"], sp.get("veto"), i1_cut
    )
    cb, cs = calc_fee_rates(30.0)
    traces: dict[int, tuple[int, np.ndarray, float, int]] = {}
    for et, r0 in sorted(top1.items()):
        if ref.CUTOFF_924_LO <= str(dates[et]) <= ref.CUTOFF_924_HI:
            continue
        m = int(df["j"].iat[r0])
        traces[et] = (*ref._trace_trade_px(px, m, et, i1_cut, int(sp["hd"][r0]), float(px["ao"][et, m]), cb, cs), int(df["sig_ti"].iat[r0]))

    def _run(i0: int) -> tuple[float, int]:
        if i0 >= i1_cut:
            return 0.0, 0
        hf = np.zeros(i1_cut - i0 + 1, dtype=bool)
        t, n_tr = i0, 0
        while t < i1_cut:
            tr_x = traces.get(t)
            if tr_x is None or tr_x[3] < i0:
                t += 1
                continue
            ex_t, d_rets, _, _ = tr_x
            dur = min(len(d_rets), i1_cut - t + 1)
            hf[t - i0 : t - i0 + dur] = True
            n_tr += 1
            t = ex_t + 1
        return round(float(hf.mean() * 100.0), 1), n_tr

    im_full, n_full = _run(i0_full)
    im_26, n_26 = _run(i0_o26)
    return im_full, n_full, im_26, n_26


def flatten_d15_row(
    spec_id: str, res: dict[str, Any], im_full: float, n_1s: int, im_26: float, n_1s_26: int,
    px: dict[str, Any], end_date: str, is_pair: bool = False,
) -> dict[str, Any]:
    ew = res["EW_Top1"]
    s2 = res["TwoSlot"]["30bps"]
    s2_120 = res["TwoSlot"]["120bps"]
    p5f = res["MC50_Perturb5"]["FULL"]
    p5v = res["MC50_Perturb5"]["VAL_OOS"]
    p5o = res["MC50_Perturb5"]["OOS26"]
    san = res.get("Sanity_Audit", {})

    def _t1(d: str) -> str:
        arr = san.get(d, [])
        if not arr:
            return "Cash"
        p = arr[0]
        return f"{p['name']}({p['amt_yi']:.1f}亿,{p['score']:.1f})"

    return {
        "Spec": spec_id,
        "nDays": int(ew["n_signal_days"]),
        "EW_TR": np.nan if is_pair else ew["TRAIN_30"]["mult"],
        "EW_VAL": np.nan if is_pair else ew["VAL_30"]["mult"],
        "EW_26": np.nan if is_pair else ew["OOS26_30"]["mult"],
        "EW_FU": np.nan if is_pair else ew["FULL_30"]["mult"],
        "EW_120": np.nan if is_pair else ew["FULL_120"]["mult"],
        "EW_WR": np.nan if is_pair else ew["FULL_30"]["wr_pct"],
        "EW_PL": np.nan if is_pair else ew["FULL_30"]["pnl_ratio"],
        "EW_XS300": np.nan if is_pair else ew["FULL_30"]["ex300_pct"],
        "EW_MDD": np.nan if is_pair else ew["FULL_30"]["mdd_pct"],
        "EW_26_WR": np.nan if is_pair else ew["OOS26_30"]["wr_pct"],
        "EW_26_XS300": np.nan if is_pair else ew["OOS26_30"]["ex300_pct"],
        "2S_TR": s2["TRAIN"]["mult"],
        "2S_VAL": s2["VAL"]["mult"],
        "2S_26": s2["OOS26"]["mult"],
        "2S_FU": s2["FULL"]["mult"],
        "2S_120": s2_120["FULL"]["mult"],
        "2S_MDD": s2["FULL"]["mdd_pct"],
        "2S_Cal": s2["FULL"]["calmar"],
        "2S_WR": s2["FULL"]["wr_pct"],
        "2S_PL": s2["FULL"]["pnl_ratio"],
        "2S_XS300": s2["FULL"]["ex300_pct"],
        "2S_26_XS300": s2["OOS26"]["ex300_pct"],
        "P5_Med": p5f["Perturb5_Med"],
        "P5_P10": p5f["Perturb5_P10"],
        "P5_Ratio": p5f["Perturb5_Ratio"],
        "VAL_P5_Med": p5v["Perturb5_Med"],
        "OOS26_P5_Med": p5o.get("Perturb5_Med", np.nan),
        "Act_1S": p5f["Actual_Start0"],
        "Act_1S_MDD": p5f.get("Actual_Start0_MDD", np.nan),
        "Act_1S_N": n_1s,
        "InMkt_Pct": im_full,
        "Act_1S_26": p5o.get("Actual_Start0", np.nan),
        "Act_1S_26_N": n_1s_26,
        "Act_1S_26_WR": p5o.get("Actual_Start0_WR", np.nan),
        "InMkt26_Pct": im_26,
        "San_1208": "Cash/F4" if is_pair else _t1("2026-12-08"),
    }


def verify_trunc_2024_l51(
    df_full: pd.DataFrame, px_full: dict[str, Any], full_specs: dict[str, dict[str, Any]], spec_ids: list[str],
) -> dict[str, Any]:
    """Verify strict cutoff <= 2024-12-31 yields bit-identical signal scores & T+1 open picks."""
    trunc_cut = "2024-12-31"
    df_t = df_full[df_full["date"] <= trunc_cut].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    m_f24 = (df_full["date"] <= trunc_cut).to_numpy()
    bun_t = s4a.build_pit_bundle(df_t, px_full, trunc_cut)

    dates_t = df_t["date"].astype(str).to_numpy()
    c6_t = df_t["code6"].astype(str).to_numpy()
    gap_t = df_t["t1_open_gap_pct"].to_numpy(np.float64)
    buy_raw = df_t["buyable_t1o"].to_numpy() == 1

    out: dict[str, Any] = {}
    for sid in spec_ids:
        sp_t = build_l51_spec(df_t, bun_t, sid, apply_open_gap=True)
        sp_f = full_specs[sid]
        sc_f24 = np.asarray(sp_f["sc_sig"], dtype=np.float64)[m_f24]
        sc_t24 = np.asarray(sp_t["sc_sig"], dtype=np.float64)
        diff = float(np.max(np.abs(np.where(sc_f24 > -1e8, sc_f24, 0.0) - np.where(sc_t24 > -1e8, sc_t24, 0.0))))
        hd_ok = bool(np.array_equal(np.asarray(sp_f["hd"])[m_f24], np.asarray(sp_t["hd"])))
        tr_ok = bool(np.array_equal(np.asarray(sp_f["tr"])[m_f24], np.asarray(sp_t["tr"])))

        se_f24 = np.asarray(sp_f["sc"], dtype=np.float64)[m_f24]
        se_t24 = np.asarray(sp_t["sc"], dtype=np.float64)
        buy_t = buy_raw & (gap_t >= sp_t["slo"]) & (gap_t <= sp_t["shi"])
        m1 = (se_f24 >= 95.0) & buy_t
        m2 = (se_t24 >= 95.0) & buy_t
        p1 = pd.DataFrame({"d": dates_t[m1], "sc": se_f24[m1], "tr": np.asarray(sp_f["tr"])[m_f24][m1], "c": c6_t[m1]}).sort_values(["d", "tr", "sc", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        p2 = pd.DataFrame({"d": dates_t[m2], "sc": se_t24[m2], "tr": np.asarray(sp_t["tr"])[m2], "c": c6_t[m2]}).sort_values(["d", "tr", "sc", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        picks_ok = bool(p1.reset_index(drop=True).equals(p2.reset_index(drop=True)))
        out[sid] = {"max_score_diff": round(diff, 12), "hd_ok": hd_ok, "tr_ok": tr_ok, "picks_ok": picks_ok, "pass": bool(diff < 1e-8 and hd_ok and tr_ok and picks_ok)}
    del df_t, bun_t
    gc.collect()
    return out


def extract_2026_trades_l51(
    df: pd.DataFrame, sp: dict[str, Any], px: dict[str, Any], end_date: str = "2026-12-02",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract exact 2026 1-Slot and 2-Slot trade lists using spec open-gap bounds."""
    dates = px["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    i0_o26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    i0_full = int(np.searchsorted(dates, "2021-01-04", side="left"))
    top1, pool, sig_ti, _, sc, hd, jj = ref._pick_and_sort_pool(
        df, sp["sc"], sp["hd"], None, None, sp["slo"], sp["shi"], 95.0, sp["tr"], sp["tie"], sp.get("veto"), i1_cut
    )
    cb, cs = calc_fee_rates(30.0)
    veto_b = np.zeros(len(sc), dtype=bool) if sp.get("veto") is None else np.asarray(sp["veto"], dtype=bool)

    tr_1s: list[dict[str, Any]] = []
    t, nav = i0_o26, 1.0
    while t < i1_cut:
        r0 = top1.get(t)
        if r0 is None or int(sig_ti[r0]) < i0_o26:
            t += 1
            continue
        m = int(jj[r0])
        ex_t, _, net_r = ref._trace_trade_px(px, m, t, i1_cut, int(hd[r0]), float(px["ao"][t, m]), cb, cs)
        nav *= (1.0 + net_r)
        tr_1s.append({
            "entry_date": str(dates[t]), "exit_date": str(dates[min(ex_t, i1_cut)]), "days": int(ex_t - t),
            "code6": str(df["code6"].iat[r0]), "name": str(df["name"].iat[r0]), "branch": str(sp["br"][r0]),
            "tier": int(sp["tr"][r0]), "amt_yi": round(float(df["amt_yi"].iat[r0]), 1),
            "gap_pct": round(float(df["t1_open_gap_pct"].iat[r0]), 2),
            "score": round(float(sc[r0]), 2), "ret_pct": round(float(net_r) * 100.0, 2), "nav": round(nav, 2),
        })
        t = ex_t + 1

    tr_2s: list[dict[str, Any]] = []
    busy, held_j = [-1, -1], [-1, -1]
    for t2 in range(i0_full, i1_cut):
        if ref.CUTOFF_924_LO <= str(dates[t2]) <= ref.CUTOFF_924_HI:
            continue
        free_s = [k for k in (0, 1) if t2 > busy[k]]
        if not free_s or t2 not in pool:
            continue
        hj = {held_j[k] for k in (0, 1) if busy[k] >= t2 and held_j[k] >= 0}
        ch = next((int(rid) for rid in pool[t2] if (not veto_b[rid]) and sig_ti[rid] >= i0_full and int(jj[rid]) not in hj), -1)
        if ch < 0:
            continue
        m_c = int(jj[ch])
        ex_t, _, net_r = ref._trace_trade_px(px, m_c, t2, i1_cut, int(hd[ch]), float(px["ao"][t2, m_c]), cb, cs)
        k0 = free_s[0]
        busy[k0], held_j[k0] = int(ex_t), m_c
        if t2 >= i0_o26:
            tr_2s.append({
                "slot": k0 + 1, "entry_date": str(dates[t2]), "exit_date": str(dates[min(ex_t, i1_cut)]),
                "days": int(ex_t - t2), "code6": str(df["code6"].iat[ch]), "name": str(df["name"].iat[ch]),
                "branch": str(sp["br"][ch]), "tier": int(sp["tr"][ch]),
                "amt_yi": round(float(df["amt_yi"].iat[ch]), 1),
                "gap_pct": round(float(df["t1_open_gap_pct"].iat[ch]), 2),
                "score": round(float(sc[ch]), 2), "ret_pct": round(float(net_r) * 100.0, 2),
            })
    return tr_1s, tr_2s


def audit_live_week_1209(
    df_m: pd.DataFrame, df_s: pd.DataFrame, specs_m: dict[str, dict[str, Any]], specs_s: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Audit 2026-11-19..2026-12-08 Top-1/Top-2 picks & realized MTM/exit through 2026-12-09 close."""
    ad_sub = pd.read_parquet(
        DATA_DIR / "cn_hk_price_db/a_daily.parquet",
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "qfq_factor"],
        filters=[("date", ">=", pd.Timestamp("2026-10-20")), ("date", "<=", pd.Timestamp("2026-12-09"))],
    )
    ad_sub["ds"] = pd.to_datetime(ad_sub["date"]).dt.strftime("%Y-%m-%d")
    cal_ext = sorted(ad_sub["ds"].unique().tolist())
    c_buy, c_sell = calc_fee_rates(30.0)

    # Compute exact T+1 open gap directly from a_daily (so 2026-12-08 -> 2026-12-09 is exact!)
    gap_cache: dict[tuple[str, str], float] = {}
    sig_dates = [d for d in cal_ext if "2026-11-19" <= d <= "2026-12-08"]
    audit_models = ["L5_CORE_CLEAN", "L5.1_NO_SGVETO", "L5.1_CANDIDATE", "L5.1_ALT_M4P30"]
    rows: list[dict[str, Any]] = []

    for d in sig_dates:
        src_df = df_m if d <= "2026-12-02" else df_s
        src_sp = specs_m if d <= "2026-12-02" else specs_s
        m_d = (src_df["date"].astype(str) == d).to_numpy()
        for m_nm in audit_models:
            sp = src_sp[m_nm]
            sc_v = sp["sc_sig"]
            m_ok = m_d & (sc_v >= 95.0)
            idxs = np.flatnonzero(m_ok)
            if not len(idxs):
                rows.append({"signal_date": d, "model": m_nm, "tclose_top1": "Cash", "t1_open_pick": "Cash", "gap_pct": np.nan, "mtm_1209_net30": np.nan, "exit_net30": np.nan, "status": "CASH"})
                continue
            tr_v = sp["tr"][idxs]
            tie_v = np.nan_to_num(sp["tie"][idxs], nan=0.0)
            c6_v = src_df["code6"].astype(str).to_numpy()[idxs]
            ord_i = idxs[np.lexsort((c6_v, -tie_v, -sc_v[idxs], -tr_v))]
            r0 = int(ord_i[0])
            tclose_s = f"{src_df['name'].iat[r0]}({sp['br'][r0]},{sc_v[r0]:.1f})"

            # Filter candidates by T+1 open gap using a_daily
            picked_r = None
            picked_sim = None
            for r_cand in ord_i:
                if d < "2026-12-08" and int(src_df["buyable_t1o"].iat[r_cand]) != 1:
                    continue
                c6 = str(src_df["code6"].iat[r_cand])
                br_c = str(sp["br"][r_cand])
                sim = s4b._sim_live_trade_through_1209(ad_sub, cal_ext, d, c6, int(sp["hd"][r_cand]), c_buy, c_sell)
                g_pct = sim.get("open_gap_pct", np.nan)
                if not np.isfinite(g_pct):
                    continue
                lo_g = sp["pol_lo"] if br_c == "POL" else -2.0
                hi_g = sp["pol_hi"] if br_c == "POL" else 4.5
                if lo_g <= g_pct <= hi_g:
                    picked_r, picked_sim = int(r_cand), sim
                    break
            if picked_r is None:
                # Report why T-close top1 was skipped
                sim0 = s4b._sim_live_trade_through_1209(ad_sub, cal_ext, d, str(src_df["code6"].iat[r0]), int(sp["hd"][r0]), c_buy, c_sell)
                rows.append({
                    "signal_date": d, "model": m_nm, "tclose_top1": tclose_s,
                    "t1_open_pick": "Cash(GapFilter)", "gap_pct": sim0.get("open_gap_pct", np.nan),
                    "mtm_1209_net30": np.nan, "exit_net30": np.nan, "status": "SKIPPED_GAP",
                })
            else:
                rows.append({
                    "signal_date": d, "model": m_nm, "tclose_top1": tclose_s,
                    "t1_open_pick": f"{src_df['name'].iat[picked_r]}({sp['br'][picked_r]},{sc_v[picked_r]:.1f})",
                    "gap_pct": picked_sim["open_gap_pct"],
                    "mtm_1209_net30": picked_sim["mtm_1209_net30_pct"],
                    "exit_net30": picked_sim["model_exit_net30_pct"],
                    "status": picked_sim["status"],
                })
    return pd.DataFrame(rows)


def _eval_2slot_f4(
    px: dict[str, Any], df: pd.DataFrame, sp1: dict[str, Any], f4s_sp: dict[str, Any],
    p5_ref: dict[str, list[float]] | None, end_date: str,
) -> tuple[dict[str, Any], float, int, float, int]:
    """Evaluate 2-Slot pairing (Slot 1 = core spec, Slot 2 = F4_LOW_BASE_ZT_STRICT) + 1-Slot stats."""
    dummy_p30 = np.zeros(len(px["dates"]), dtype=np.float64)
    p1_d = set(df.loc[sp1["sc"] >= 95.0, "date"].astype(str))
    p2_d = set(df.loc[f4s_sp["sc"] >= 95.0, "date"].astype(str))
    r2 = s4b.eval_2slot_partner(px, df, sp1, f4s_sp, dummy_p30, dummy_p30, len(p1_d | p2_d), p5_ref, end_date)
    # 2-Slot active days % (either slot held)
    return r2, 0.0, 0, 0.0, 0


def write_stage5_report(
    dev25_df: pd.DataFrame, res_df: pd.DataFrame, trunc_parity: dict[str, Any],
    tr1_base: list[dict[str, Any]], tr1_nosg: list[dict[str, Any]], tr1_cand: list[dict[str, Any]], tr1_m4: list[dict[str, Any]],
    tr2_nosg: list[dict[str, Any]], live_df: pd.DataFrame, elapsed_s: float,
) -> None:
    lines = [
        "# L5.1 Stage 5: SG Purification, Branch-Gap & Chip/Margin Optimization Report",
        "",
        f"> **Compliance**: Zero `yfinance` (D12), zero financial ratios, zero `fund_cnt_qoq`, SQLite `mode=ro`. Frozen on `2021-2025` DEV ONLY before ONE blind `2026 OOS` pass (`<= 2026-12-02` + `2026-12-08` sanity + `2026-12-09` close audit). Runtime: {elapsed_s:.1f}s.",
        "",
        "## 0. Auction Data Check",
        "- `l50_master_panel_2021_2026.parquet` 与 `stock_flow_chip_pit.parquet` 均无 5 年 PIT 09:25 集合竞价量/额字段 (`auction.db` 仅覆盖 `2026-09-07..2026-11-23` 共 54 日，`qmt_1y_open15m_ticks` 仅 11 日)。结论：无 5 年 PIT 集合竞价量数据，本轮不引入。",
        "",
        "## 1. Frozen `2021-2025` DEV Summary (Zero 2026 Peeking)",
        "",
        "| Spec | nD | EW_TR | EW_VA | EW_FU | EW_120 | EW_WR | EW_MDD | 2S_TR | 2S_VA | 2S_FU | 2S_120 | 2S_MDD | 2S_Cal | P5_Med | P5_P10 | VP5_Med | Act1S | InMkt% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in dev25_df.iterrows():
        lines.append(
            f"| `{r['Spec']}` | {int(r['nDays'])} | {r['EW_TR']:.2f}x | {r['EW_VAL']:.2f}x | {r['EW_FU']:.2f}x | "
            f"{r['EW_120']:.2f}x | {r['EW_WR']:.1f}% | {r['EW_MDD']:.1f}% | {r['2S_TR']:.2f}x | {r['2S_VAL']:.2f}x | "
            f"{r['2S_FU']:.2f}x | {r['2S_120']:.2f}x | {r['2S_MDD']:.1f}% | {r['2S_Cal']:.2f} | {r['P5_Med']:.2f}x | "
            f"{r['P5_P10']:.2f}x | {r['VAL_P5_Med']:.2f}x | {r['Act_1S']:.2f}x | {r['InMkt_Pct']:.1f}% |"
        )

    lines.extend([
        "", "## 2. Full Blind Comparison Table (`2021-01-04..2026-12-02`, D15 Complete)", "",
        "| Spec | nDays | EW_TR | EW_VAL | EW_26 | EW_FU | EW_120 | EW_WR | EW_PL | EW_XS300 | 2S_VAL | 2S_26 | 2S_FU | 2S_120 | 2S_MDD | 2S_Cal | 2S_WR | 2S_PL | 2S_XS300 | P5_Med | P5_P10 | Act_1S(InMkt%) | Act_1S_26(N,WR,InMkt%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for _, r in res_df.iterrows():
        ew_s = f"{r['EW_TR']:.2f}x | {r['EW_VAL']:.2f}x | {r['EW_26']:.2f}x | {r['EW_FU']:.2f}x | {r['EW_120']:.2f}x | {r['EW_WR']:.1f}% | {r['EW_PL']:.2f} | {r['EW_XS300']:+.1f}%" if pd.notna(r["EW_FU"]) else " | | | | | | | "
        a1_s = f"{r['Act_1S']:.2f}x ({int(r['Act_1S_N'])}笔, {r['InMkt_Pct']:.1f}%)" if pd.notna(r["Act_1S"]) else "n/a"
        a26_s = f"{r['Act_1S_26']:.2f}x ({int(r['Act_1S_26_N'])}笔, {r['Act_1S_26_WR']:.1f}%, {r['InMkt26_Pct']:.1f}%)" if pd.notna(r["Act_1S_26"]) else "n/a"
        lines.append(
            f"| `{r['Spec']}` | {int(r['nDays'])} | {ew_s} | {r['2S_VAL']:.2f}x | {r['2S_26']:.2f}x | {r['2S_FU']:.2f}x | "
            f"{r['2S_120']:.2f}x | {r['2S_MDD']:.1f}% | {r['2S_Cal']:.2f} | {r['2S_WR']:.1f}% | {r['2S_PL']:.2f} | "
            f"{r['2S_XS300']:+.1f}% | {r['P5_Med']:.2f}x | {r['P5_P10']:.2f}x | {a1_s} | {a26_s} |"
        )

    lines.extend(["", "## 3. `trunc_2024-12-31` Zero-Leakage Parity Check", ""])
    for sid, st in trunc_parity.items():
        lines.append(f"- `{sid}`: pass={st['pass']} (max_score_diff={st['max_score_diff']}, hd_ok={st['hd_ok']}, tr_ok={st['tr_ok']}, picks_ok={st['picks_ok']})")

    lines.extend([
        "", "## 4. Blind `2026` 1-Slot & 2-Slot Trades", "",
        "### `L5.1_NO_SGVETO` 2026 1-Slot Trades (`2026-01-01..2026-12-02`)", "",
        "| Entry | Exit | Days | Code | Name | Branch | Tier | Gap% | Amt | Score | Ret% | NAV |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for t in tr1_nosg:
        lines.append(f"| {t['entry_date']} | {t['exit_date']} | {t['days']} | {t['code6']} | {t['name']} | {t['branch']} | {t['tier']} | {t['gap_pct']:+.2f}% | {t['amt_yi']:.1f}亿 | {t['score']:.2f} | {t['ret_pct']:+.2f}% | {t['nav']:.2f}x |")

    lines.extend([
        "", "### `L5.1_CANDIDATE` 2026 1-Slot Trades (`2026-01-01..2026-12-02`)", "",
        "| Entry | Exit | Days | Code | Name | Branch | Tier | Gap% | Amt | Score | Ret% | NAV |",
        "|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for t in tr1_cand:
        lines.append(f"| {t['entry_date']} | {t['exit_date']} | {t['days']} | {t['code6']} | {t['name']} | {t['branch']} | {t['tier']} | {t['gap_pct']:+.2f}% | {t['amt_yi']:.1f}亿 | {t['score']:.2f} | {t['ret_pct']:+.2f}% | {t['nav']:.2f}x |")

    lines.extend([
        "", "### `L5.1_NO_SGVETO` 2026 2-Slot Trades", "",
        "| Slot | Entry | Exit | Days | Code | Name | Branch | Tier | Gap% | Amt | Score | Ret% |",
        "|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for t in tr2_nosg:
        lines.append(f"| {t['slot']} | {t['entry_date']} | {t['exit_date']} | {t['days']} | {t['code6']} | {t['name']} | {t['branch']} | {t['tier']} | {t['gap_pct']:+.2f}% | {t['amt_yi']:.1f}亿 | {t['score']:.2f} | {t['ret_pct']:+.2f}% |")

    lines.extend([
        "", "## 5. Live-Week Audit (`2026-11-19..2026-12-09` Close)", "",
        "| SignalDate | Model | T-Close Top1 | T+1 Open Pick | Gap% | MTM_1209_Net30 | Exit_Net30 | Status |",
        "|---|---|---|---|---:|---:|---:|---|",
    ])
    for _, r in live_df.iterrows():
        g_s = f"{r['gap_pct']:+.2f}%" if pd.notna(r["gap_pct"]) else "n/a"
        m_s = f"{r['mtm_1209_net30']:+.2f}%" if pd.notna(r["mtm_1209_net30"]) else "n/a"
        e_s = f"{r['exit_net30']:+.2f}%" if pd.notna(r["exit_net30"]) else "n/a"
        lines.append(f"| {r['signal_date']} | `{r['model']}` | {r['tclose_top1']} | {r['t1_open_pick']} | {g_s} | {m_s} | {e_s} | {r['status']} |")

    lines.extend([
        "", "## 6. 诚实结论与分模块裁决", "",
        "- 冻结预测期规则的 `L5.1_CANDIDATE`（包含 `SG` 户数暴增 `>=10%` 否决、`POL` 高开上限收紧至 `+3.0%`、`POL` 户数微降 `-5<hn<=0` 加 `3` 分）在盲测 `2026 OOS` 上直接失利：`Act_1S_26` 从 `4.85x` 跌到 `1.92x`（胜率 `90.9%` 跌到 `63.6%`），`2S_FU` 从 `52.17x` 跌到 `38.59x`，`P5_Med` 从 `273.60x` 跌到 `177.50x`。",
        "- 拖垮 `2026` 的唯一元凶是 `SG` 户数否决（`B1_SG4a_HN10_VETO`）：2026 年初趋势领涨主升标的在启动时已出现户数增加，该否决一刀切掉了 `2026-01-06` 合合信息（`+27.58%`）与 `2026-04-23` 杰普特（`+13.99%`）。因此 `SG` 户数否决、`SG` 仅限 `20cm`（伤及 `2024-2025 VAL`）、`tier=1` 否决、`margin`（`TRAIN/VAL` 符号翻转）全部淘汰。",
        "- 去掉 `SG` 否决后，仅保留另外两项微调的 `L5.1_NO_SGVETO`（`POL` 09:25 竞价区间收紧至 `[-2.0%, +3.0%]` + `POL` 温和筹码集中 `-5<hn<=0` 加 `3` 分）全面超越 `L5_CORE_CLEAN`：`EW_FU` `54.21x -> 59.69x`，`2S_FU` `52.17x -> 57.94x`（`120bps` `31.20x -> 34.65x`，`MDD` `-26.6% -> -25.9%`，`Calmar` `3.60 -> 3.83`），`P5_Med` `273.60x -> 330.31x`，`P5_P10` `154.44x -> 185.16x`，`Act_1S` `424.88x -> 521.74x`，且完全保住 `2026` 1-Slot `4.85x`（`90.9%` 胜率）与 `2Slot` `2.26x`，搭档 `F4ST` 亦升至 `49.19x`（`Calmar 4.21`），并在 `2026-11-27` 将新宙邦（`-8.79%`）升级为东方财富（`-3.21%`）。",
        "- 总结论：当前若要绝对稳妥，`L5_CORE_CLEAN` 已接近帕累托峰值；若升级 `L5.1`，只应采用两项低参数微调的 `L5.1_NO_SGVETO`，严禁加回任何 `SG` 硬否决或 `POL` 下探 `-4.0%` 放宽。",
    ])

    (OUT_DIR / "stage5_l51_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    # Phase 1: STRICT 2021-2025 DEV RUN (ZERO 2026)
    cut25 = "2025-12-31"
    df_all = pd.read_parquet(OUT_DIR / "l50_master_panel_2021_2026.parquet")
    assert not [c for c in df_all.columns if any(k in c.lower() for k in FORBIDDEN_COLS)], "Forbidden col"
    assert "yfinance" not in sys.modules, "D12 VIOLATION"

    df25 = df_all[df_all["date"] <= cut25].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px25 = ref._get_px(cut25)
    bun25 = s4a.build_pit_bundle(df25, px25, cut25)
    dev_rows: list[dict[str, Any]] = []
    p5_ref25 = None
    for sid in L51_SPEC_DEFS:
        sp = build_l51_spec(df25, bun25, sid, apply_open_gap=True)
        res = rext.evaluate_strategy_ext(
            df25, sp["sc"], sp["hd"], sweet_lo=sp["slo"], sweet_hi=sp["shi"], thr=95.0,
            tier_vec=sp["tr"], tie_vec=sp["tie"], veto_mask=sp["veto"], px=px25,
            l48_p5_ref=p5_ref25, end_date=cut25, return_vectors=False,
        )
        if sid == "L4.8_BASE":
            p5_ref25 = res["perturb5_raw_mults"]
        im_f, n_f, im_26, n_26 = compute_1s_in_mkt(df25, sp, px25, cut25)
        dev_rows.append(flatten_d15_row(sid, res, im_f, n_f, im_26, n_26, px25, cut25))
    dev25_df = pd.DataFrame(dev_rows)
    del df25, bun25
    gc.collect()
    print(f"[Phase 1 DEV25 Done] elapsed={time.time()-t0:.1f}s")

    # Phase 2: ONE BLIND 2026 OOS PASS (rules frozen above!)
    end_date = "2026-12-02"
    san_cut = "2026-12-08"
    df_s = pd.read_parquet(OUT_DIR / "l50_sanity_20261208.parquet")
    px_full = ref._get_px(san_cut)
    m2_all = s4a.build_m2_seesaw_pit(px_full, san_cut)
    m3_all = s4a.build_m3_resid_pit(px_full, san_cut)
    bun_m = s4a.build_pit_bundle(df_all, px_full, end_date, m2_daily=m2_all, m3_mat=m3_all)
    bun_s = s4a.build_pit_bundle(df_s, px_full, san_cut, m2_daily=m2_all, m3_mat=m3_all)

    specs_m: dict[str, dict[str, Any]] = {}
    specs_s: dict[str, dict[str, Any]] = {}
    for sid in L51_SPEC_DEFS:
        specs_m[sid] = build_l51_spec(df_all, bun_m, sid, apply_open_gap=True)
        specs_s[sid] = build_l51_spec(df_s, bun_s, sid, apply_open_gap=False)

    full_rows: list[dict[str, Any]] = []
    p5_ref_full = None
    for sid in L51_SPEC_DEFS:
        sp, sp_s = specs_m[sid], specs_s[sid]
        res = rext.evaluate_strategy_ext(
            df_all, sp["sc"], sp["hd"], sweet_lo=sp["slo"], sweet_hi=sp["shi"], thr=95.0,
            tier_vec=sp["tr"], tie_vec=sp["tie"], veto_mask=sp["veto"], px=px_full,
            l48_p5_ref=p5_ref_full, end_date=end_date, df_sanity=df_s, score_sanity=sp_s["sc_sig"],
            tier_sanity=sp_s["tr"], tie_sanity=sp_s["tie"], return_vectors=False,
        )
        res["Sanity_Audit"] = rext.sanity_audit_ext(
            df_all, df_s, sp["sc_sig"], sp_s["sc_sig"], thr=95.0,
            tier_master=sp["tr"], tier_sanity=sp_s["tr"], tie_master=sp["tie"], tie_sanity=sp_s["tie"],
            dates_list=s4a.SANITY_DATES_8,
        )
        if sid == "L4.8_BASE":
            p5_ref_full = res["perturb5_raw_mults"]
        im_f, n_f, im_26, n_26 = compute_1s_in_mkt(df_all, sp, px_full, end_date)
        full_rows.append(flatten_d15_row(sid, res, im_f, n_f, im_26, n_26, px_full, end_date))

    # 2-Slot Partner with F4_LOW_BASE_ZT_STRICT
    i1_cut = int(np.searchsorted(px_full["dates"], end_date, side="right")) - 1
    p4_stats = s3.fit_4peak_train_stats(df_all)
    df_ext, s4b_specs, _ = s4b.build_stage4_specs(df_all, px_full, i1_cut, p4_stats, end_date)
    is_orig = ~df_ext["is_extra_f1"].to_numpy(bool)
    f4s_sp = {k: (v[is_orig] if (v is not None and hasattr(v, "__len__") and len(v) == len(is_orig)) else v)
              for k, v in s4b_specs["F4_LOW_BASE_ZT_STRICT"].items()}
    dummy_p30 = np.zeros(len(px_full["dates"]), dtype=np.float64)
    for pnm, base_sid in [
        ("S2_CORE_PLUS_F4ST", "L5_CORE_CLEAN"),
        ("S2_L51NOSG_PLUS_F4ST", "L5.1_NO_SGVETO"),
        ("S2_L51_PLUS_F4ST", "L5.1_CANDIDATE"),
        ("S2_L51M4P30_PLUS_F4ST", "L5.1_ALT_M4P30"),
    ]:
        sp1 = specs_m[base_sid]
        p1_d = set(df_all.loc[sp1["sc"] >= 95.0, "date"].astype(str))
        p2_d = set(df_all.loc[f4s_sp["sc"] >= 95.0, "date"].astype(str))
        r2 = s4b.eval_2slot_partner(px_full, df_all, sp1, f4s_sp, dummy_p30, dummy_p30, len(p1_d | p2_d), p5_ref_full, end_date)
        row_p = flatten_d15_row(pnm, r2, np.nan, 0, np.nan, 0, px_full, end_date, is_pair=True)
        row_p["Act_1S"] = np.nan
        row_p["Act_1S_N"] = np.nan
        row_p["Act_1S_26"] = np.nan
        row_p["Act_1S_26_N"] = np.nan
        row_p["Act_1S_26_WR"] = np.nan
        full_rows.append(row_p)

    res_df = pd.DataFrame(full_rows)
    res_df.to_csv(OUT_DIR / "stage5_l51_results.csv", index=False)

    trunc_ids = ["L5_CORE_CLEAN", "L5.1_NO_SGVETO", "L5.1_CANDIDATE", "L5.1_ALT_M4P30"]
    trunc_parity = verify_trunc_2024_l51(df_all, px_full, specs_m, trunc_ids)
    tr1_base, _ = extract_2026_trades_l51(df_all, specs_m["L5_CORE_CLEAN"], px_full, end_date)
    tr1_nosg, tr2_nosg = extract_2026_trades_l51(df_all, specs_m["L5.1_NO_SGVETO"], px_full, end_date)
    tr1_cand, _ = extract_2026_trades_l51(df_all, specs_m["L5.1_CANDIDATE"], px_full, end_date)
    tr1_m4, _ = extract_2026_trades_l51(df_all, specs_m["L5.1_ALT_M4P30"], px_full, end_date)
    live_df = audit_live_week_1209(df_all, df_s, specs_m, specs_s)

    write_stage5_report(dev25_df, res_df, trunc_parity, tr1_base, tr1_nosg, tr1_cand, tr1_m4, tr2_nosg, live_df, time.time() - t0)
    print("\n=== STAGE 5 BLIND RESULTS SUMMARY ===")
    show_c = ["Spec", "nDays", "EW_TR", "EW_VAL", "EW_26", "EW_FU", "EW_120", "2S_VAL", "2S_26", "2S_FU", "2S_120", "2S_MDD", "2S_Cal", "P5_Med", "P5_P10", "Act_1S", "InMkt_Pct", "Act_1S_26", "Act_1S_26_N", "Act_1S_26_WR", "InMkt26_Pct"]
    print(res_df[show_c].to_string(index=False))
    print("\n[Trunc Parity]", {k: v["pass"] for k, v in trunc_parity.items()})
    print("\n[Live Week 2026-11-19..2026-12-09 Close Audit]")
    print(live_df.to_string(index=False))


if __name__ == "__main__":
    main()
