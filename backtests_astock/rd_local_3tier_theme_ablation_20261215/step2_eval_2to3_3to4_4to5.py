#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_eval_2to3_3to4_4to5.py — Local 3-tier theme ablation for s_2to3, s_3to4, s_4to5 & s_high p_elo."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches")
OUT_DIR = Path(__file__).resolve().parent
TAX_DIR = OUT_DIR / "_cache/tax_jsonls"
S7B_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
for _p in (S7B_DIR, S42_LAD_DIR, W2A_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s7b_common as c7  # noqa: E402
c7.REBUILD_PKL = QUAR / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/rebuild_assets_full.pkl"
c7.TRIB_PKL = QUAR / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/tribunal_precomp.pkl"

from _s7b_kpl_trackers import build_tracker_1to2_3to4, build_tracker_2to3, build_tracker_4to5  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s7b_eval_3to4 as e34  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import replay_helpers as rh  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402

EPOCHS = [
    ("P1_21_24", "2021-11-16", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P2b_25_2y", "2025-02-14", "2025-12-31"),
    ("P3_26_OOS", "2026-01-01", "2026-12-03"),
    ("P4_26_H2", "2026-07-01", "2026-12-03"),
    ("P5_5Y", "2021-11-16", "2026-12-03"),
]

ARMS = [
    ("0_Baseline_KPL", SIM / "data/kpl_plates_2018_2026_merged.jsonl"),
    ("1a_Coarse_SW1", TAX_DIR / "1a_Coarse_SW1.jsonl"),
    ("1b_Coarse_LocalChain", TAX_DIR / "1b_Coarse_LocalChain.jsonl"),
    ("2_Mid_SW2", TAX_DIR / "2_Mid_SW2.jsonl"),
    ("3a_Fine_SW3", TAX_DIR / "3a_Fine_SW3.jsonl"),
    ("3b_Fine_LocalPrimary", TAX_DIR / "3b_Fine_LocalPrimary.jsonl"),
    ("4a_Hybrid_KPL_SW2", TAX_DIR / "4a_Hybrid_KPL_SW2.jsonl"),
    ("4b_Hybrid_KPL_SW3", TAX_DIR / "4b_Hybrid_KPL_SW3.jsonl"),
]

def eval_ladder_metrics(sub: pd.DataFrame, strat: str, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    """D15 single-slot (30/80/120bps) + DEW + Top1 evaluator for 2to3, 3to4, and 4to5."""
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    cal_arr = np.array(cal, dtype="<U10")
    taken: list[dict[str, Any]] = []
    if not sub.empty:
        rows = sub.to_dict("records")
        if strat == "2to3":
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["sort_key_extra"][0], r["sort_key_extra"][1], r["c6"]))
        elif strat == "3to4":
            rows.sort(key=lambda r: (r["dt"], int(r["buy_hhmm"]), -(r["_sc_use"] * 10.0 + (r["sort_key_extra"][1] if len(r["sort_key_extra"]) > 1 else 0.0) * 0.1), r["c6"]))
        else:
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["c6"]))
        fdt, fhh = "", 0
        for r in rows:
            bd, bh = r["dt"], int(r["buy_hhmm"])
            can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh) if strat in ("2to3", "3to4") else ((not fdt) or (bd > fdt))
            if not can:
                continue
            taken.append(r)
            fdt, fhh = r["exit_dt"], int(r["exit_hhmm"])

    m30, m80, m120 = np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64)
    for r in taken:
        pairs = r["mtm_pairs_030"]
        r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
        r120 = float(r.get("net_ret_120", (1.0 + r80) / 0.992 * 0.988 - 1.0))
        rat80, rat120 = (1.0 + r80) / max(1e-8, 1.0 + r30), (1.0 + r120) / max(1e-8, 1.0 + r30)
        vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for ki, (ti, mv) in enumerate(vp):
            assert np.isfinite(mv), f"NaN mtm factor in {strat} {r['dt']} {r['c6']}: {vp}"
            is_last = (ki == len(vp) - 1)
            m30[ti] *= mv
            m80[ti] *= (mv * rat80 if is_last else mv)
            m120[ti] *= (mv * rat120 if is_last else mv)

    dr30, dr80, dr120 = m30 - 1.0, m80 - 1.0, m120 - 1.0
    tdf = pd.DataFrame(taken) if taken else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use"])
    if sub.empty:
        top1_df = pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080"])
    elif strat == "2to3":
        s2 = sub.copy()
        s2["_op"], s2["_pz"] = [x[0] for x in s2["sort_key_extra"]], [x[1] for x in s2["sort_key_extra"]]
        top1_df = s2.sort_values(["dt", "_sc_use", "_op", "_pz", "c6"], ascending=[True, False, True, True, True], kind="mergesort").drop_duplicates("dt")
    elif strat == "3to4":
        s2 = sub.copy()
        s2["_p34"] = [x * 10.0 + (sk[1] if len(sk) > 1 else 0.0) * 0.1 for x, sk in zip(s2["_sc_use"], s2["sort_key_extra"])]
        top1_df = s2.sort_values(["dt", "buy_hhmm", "_p34", "c6"], ascending=[True, True, False, True], kind="mergesort").drop_duplicates("dt")
    else:
        top1_df = sub.sort_values(["dt", "_sc_use", "c6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("dt")

    _mdd = lambda dr: float(np.max((np.maximum.accumulate(np.concatenate([[1.0], np.cumprod(1.0 + dr)]))[1:] - np.cumprod(1.0 + dr)) / np.maximum(np.maximum.accumulate(np.concatenate([[1.0], np.cumprod(1.0 + dr)]))[1:], 1e-12)) * 100.0) if len(dr) else 0.0
    _plr = lambda arr: float(arr[arr > 0].mean() / abs(arr[arr <= 0].mean())) if (arr > 0).any() and (arr <= 0).any() and arr[arr <= 0].mean() != 0 else (9.99 if (arr > 0).any() else 0.0)

    out: dict[str, Any] = {"_picked": tdf, "_pool": sub}
    for ep, lo, hi in EPOCHS:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s30, s80, s120, c3 = dr30[m], dr80[m], dr120[m], c300[m]
        nav30, nav80, nav120, c3_nav = float(np.prod(1.0 + s30)), float(np.prod(1.0 + s80)), float(np.prod(1.0 + s120)), float(np.prod(1.0 + c3))
        assert np.isfinite(nav30) and np.isfinite(nav80) and np.isfinite(nav120), f"Non-finite NAV in {strat} {ep}"
        mdd30, mdd80, mdd120 = _mdd(s30), _mdd(s80), _mdd(s120)
        yrs = max(len(s80) / 242.0, 0.1)
        cal80 = ((nav80 ** (1.0 / yrs) - 1.0) * 100.0) / max(mdd80, 1.0) if nav80 > 0 else 0.0

        st = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r80 = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([])
        sr80 = np.sort(r80)
        ex3_avg80 = float(np.mean(sr80[:-3]) * 100.0) if len(sr80) > 3 else (float(np.mean(sr80) * 100.0) if len(sr80) else 0.0)
        ex3_x80 = float(np.prod(1.0 + sr80[:-3])) if len(sr80) > 3 else 1.0

        pt = sub[(sub["dt"] >= lo) & (sub["dt"] <= hi)] if not sub.empty else sub
        pr80 = pt["net_ret_080"].to_numpy(float) if not pt.empty else np.array([])
        dew_s = pt.groupby("dt")["net_ret_080"].mean().to_numpy(float) if not pt.empty else np.array([])
        dew_nav80 = float(np.prod(1.0 + dew_s)) if len(dew_s) else 1.0
        tp = top1_df[(top1_df["dt"] >= lo) & (top1_df["dt"] <= hi)] if not top1_df.empty else top1_df
        tr80 = tp["net_ret_080"].to_numpy(float) if not tp.empty else np.array([])
        out[ep] = {
            "n": int(len(r80)), "wr80": round(float(np.mean(r80 > 0) * 100.0), 2) if len(r80) else 0.0,
            "plr80": round(_plr(r80), 2), "avg80": round(float(np.mean(r80) * 100.0), 3) if len(r80) else 0.0,
            "nav30": round(nav30, 4), "nav80": round(nav80, 4), "nav120": round(nav120, 4),
            "mdd80": round(mdd80, 2), "mdd120": round(mdd120, 2), "cal80": round(cal80, 2), "c300": round(c3_nav, 4),
            "ex300_30pp": round((nav30 - c3_nav) * 100.0, 2), "ex300_80pp": round((nav80 - c3_nav) * 100.0, 2), "ex300_120pp": round((nav120 - c3_nav) * 100.0, 2),
            "ex3_avg80": round(ex3_avg80, 3), "ex3_x80": round(ex3_x80, 4),
            "pool_n": int(len(pr80)), "pool_wr80": round(float(np.mean(pr80 > 0) * 100.0), 2) if len(pr80) else 0.0,
            "pool_plr80": round(_plr(pr80), 2), "pool_avg80": round(float(np.mean(pr80) * 100.0), 3) if len(pr80) else 0.0,
            "dew_days": int(len(dew_s)), "dew_wr80": round(float(np.mean(dew_s > 0) * 100.0), 2) if len(dew_s) else 0.0,
            "dew_avg80": round(float(np.mean(dew_s) * 100.0), 3) if len(dew_s) else 0.0,
            "dew_nav80": round(dew_nav80, 4), "dew_ex300_80pp": round((dew_nav80 - c3_nav) * 100.0, 2),
            "top1_n": int(len(tr80)), "top1_wr80": round(float(np.mean(tr80 > 0) * 100.0), 2) if len(tr80) else 0.0,
            "top1_x80": round(float(np.prod(1.0 + tr80)), 4) if len(tr80) else 1.0,
        }
    return out

def _prepare_2to3_ctx(df_d18: pd.DataFrame) -> dict[str, Any]:
    """Load w2a_2to3_data.pkl once and attach notice_hard & csrc_sec for U1 recomputation."""
    d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
    pref = e23.load_2to3_prefilter_hist(df_d18, "2026-11-11")
    df_h, df_tf = d23["df_h"].copy(), d23["df_tf"].copy()
    assert len(pref) == len(df_h)
    df_h["notice_hard"] = pref["notice_hard"].fillna(False).to_numpy(bool)
    df_h["csrc_sec"] = pref["csrc_sec"].fillna("UNK").astype(str).to_numpy()
    df_h["orig_raw_psz"] = pref["plate_sz"].fillna(0).to_numpy(int)

    sig = json.loads((e23.AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = e23.AUDIT_DIR / "_tmp_caches"
    nh_csrc = {}
    for d in sig:
        c23 = json.loads((tmp / f"day_{d['sig_date']}" / "2to3_premarket_cache.json").read_text(encoding="utf-8"))
        for rc in c23.get("candidates", []):
            nh_csrc[(d["buy_date"], str(rc["code"]).zfill(6))] = (bool(rc.get("notice_hard", False)), str(rc.get("csrc_ind", "") or "UNK")[:3])
    df_tf["notice_hard"] = [nh_csrc.get((dt, c6), (False, "UNK"))[0] for dt, c6 in zip(df_tf["dt"], df_tf["c6"])]
    df_tf["csrc_sec"] = [nh_csrc.get((dt, c6), (False, "UNK"))[1] for dt, c6 in zip(df_tf["dt"], df_tf["c6"])]
    df_tf["orig_raw_psz"] = df_tf["plate_sz"].to_numpy(int)
    d23["df_h"], d23["df_tf"], d23["_pref_raw"] = df_h, df_tf, pref
    return d23


def _score_2to3_plate_block(df: pd.DataFrame, tr23: dict[str, Any], is_baseline: bool, base_plates: np.ndarray | None = None) -> dict[str, np.ndarray]:
    b01_m, t1_m = tr23["rec_hhi"], tr23["rec_top1_sh"]
    pe_m, se_m = tr23["rec_p_elo"], tr23["rec_s_elo"]
    dy_m, ow_m = tr23["rec_dying"], tr23["rec_own"]
    pl_m, sz_m, rk_m, p3_m, ma_m = tr23["rec_stk_plate"], tr23["rec_plate_sz"], tr23["rec_plate_rk_noev"], tr23["rec_plate_3b_sd"], tr23["rec_stk_ma"]

    n = len(df)
    pl_arr, psz_arr, ppts = [], np.zeros(n, dtype=int), np.zeros(n, dtype=float)
    p11 = np.zeros(n); p21 = np.zeros(n); p22 = np.zeros(n); p24 = np.zeros(n)
    u1a = np.zeros(n); u2a = np.zeros(n); u3a = np.zeros(n)
    for i, r in enumerate(df.itertuples(index=False)):
        sd, d1, c6 = str(r.sig_date)[:10], str(r.d1_date)[:10], str(r.c6).zfill(6)
        pl = str(pl_m.get((sd, c6), "其他"))
        psz = int(sz_m.get((sd, c6), 0))
        if pl == "其他":
            if is_baseline or (base_plates is not None and base_plates[i] == "其他"):
                psz = int(r.orig_raw_psz)
            else:
                psz = 0
        rk_nv = int(rk_m.get((sd, c6), 99))
        b01 = int(b01_m.get(sd, 0))
        t1_sh = float(t1_m.get(sd, 0.0))
        p_elo = float(pe_m.get((sd, c6), (0, 100.0))[1])
        s_elo = float(se_m.get((sd, c6), 100.0))
        p3b = int(p3_m.get((sd, c6), 0))
        is_ma = bool(ma_m.get((sd, c6), False))
        nh = bool(r.notice_hard)
        cs3 = str(r.csrc_sec)[:3]
        u1 = bool(e23.HARD_TECH_23_RE.search(pl) and (cs3 in e23.CSRC_PURE_OUTSIDER) and not (nh or is_ma))
        u2 = bool(ow_m.get((sd, c6), False))
        u3 = bool(dy_m.get((d1, c6), False))

        v11 = 6.0 if b01 == 1 else (-10.0 if t1_sh >= 0.30 else 0.0)
        hot = ((rk_nv <= 2) and (psz >= 7)) or (psz >= 12)
        warm = (3 <= rk_nv <= 7) or (2 <= psz <= 6)
        v21 = -10.0 if hot else (5.0 if warm else 0.0)
        v22 = 8.0 if ((p_elo < 95.0) or (s_elo <= 95.0)) else 0.0
        v24 = -8.0 if p3b >= 1 else 0.0
        v_u1, v_u2, v_u3 = (4.0 if u1 else 0.0), (4.0 if u2 else 0.0), (-8.0 if u3 else 0.0)
        pl_arr.append(pl); psz_arr[i] = psz
        p11[i], p21[i], p22[i], p24[i], u1a[i], u2a[i], u3a[i] = v11, v21, v22, v24, v_u1, v_u2, v_u3
        ppts[i] = v11 + v21 + v22 + v24 + v_u1 + v_u2 + v_u3
    return {"plate": np.array(pl_arr, dtype=object), "psz": psz_arr, "ppts": ppts, "p11": p11, "p21": p21, "p22": p22, "p24": p24, "u1": u1a, "u2": u2a, "u3": u3a}

def _eval_2to3_arm(
    arm_name: str, tr23: dict[str, Any], d23: dict[str, Any], s42: dict[str, Any],
    ra_full: dict[str, Any], p_trib: dict[str, Any], df_fill: pd.DataFrame,
    base_blk_h: dict[str, np.ndarray] | None, base_blk_t: dict[str, np.ndarray] | None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, int]]:
    df_h, df_tf = d23["df_h"], d23["df_tf"]
    is_base = (arm_name == "0_Baseline_KPL")
    bh = _score_2to3_plate_block(df_h, tr23, is_base, None if is_base else base_blk_h["plate"])
    bt = _score_2to3_plate_block(df_tf, tr23, is_base, None if is_base else base_blk_t["plate"])
    if is_base:
        base_blk_h, base_blk_t = bh, bt

    sc_h = df_h["base_sc"].to_numpy(float) - base_blk_h["ppts"] + bh["ppts"]
    sc_t = df_tf["base_sc"].to_numpy(float) - base_blk_t["ppts"] + bt["ppts"]
    psz_h = df_h["plate_sz"].to_numpy(int) if is_base else bh["psz"]
    psz_t = df_tf["plate_sz"].to_numpy(int) if is_base else bt["psz"]

    mh = df_h["bmask"].to_numpy(bool) & (psz_h < 15) & (sc_h >= 90.0)
    mt = df_tf["nonpsz_ok"].to_numpy(bool) & (psz_t < 15) & (sc_t >= 90.0)

    funnel = {
        "h_total": int(len(df_h)), "h_bmask": int(df_h["bmask"].sum()),
        "h_psz_ge15_veto": int((df_h["bmask"].to_numpy(bool) & (psz_h >= 15)).sum()),
        "h_pass": int(mh.sum()), "t_pass": int(mt.sum()),
        "p21_hot_h": int((bh["p21"] == -10.0).sum()), "p21_warm_h": int((bh["p21"] == 5.0).sum()),
        "p24_sup_h": int((bh["p24"] == -8.0).sum()), "p11_disp_h": int((bh["p11"] == 6.0).sum()),
    }

    hist_lu, sim_hc = d23["hist_lu"], d23["hist_sim_cache"]
    need_h_idx = [i for i in np.flatnonzero(mh) if (df_h.at[i, "dt"], df_h.at[i, "c6"]) not in hist_lu and (df_h.at[i, "dt"], df_h.at[i, "c6"]) not in sim_hc]
    if need_h_idx:
        import _s8a_fast_eval as s8
        nd = d23["_pref_raw"].iloc[need_h_idx].copy()
        nd["sim_sc"] = sc_h[need_h_idx]
        s8._fill_missing_daily_by_code({"ra_full": ra_full, "df_d18": df_fill, "s42": s42}, set(nd["code"].astype(str).str.zfill(6)))
        sim_hc.update(e23._sim_new_hist_2to3_rows(nd, ra_full, s42["pools"]["1to2"]["cal_5y_v22"]))

    rows = []
    for i in np.flatnonzero(mh):
        bd, c6, sc_v = df_h.at[i, "dt"], df_h.at[i, "c6"], float(sc_h[i])
        pl_v, pz_v = str(bh["plate"][i]), int(psz_h[i])
        sk = (-float(df_h.at[i, "open_pct"]), -float(pz_v))
        if (bd, c6) in hist_lu:
            r = hist_lu[(bd, c6)]
            getf = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
            r30, r80 = float(getf("net_ret_030")), float(getf("net_ret_080"))
            rows.append({
                "dt": bd, "sig_date": str(df_h.at[i, "sig_date"]), "exit_dt": getf("exit_dt"),
                "buy_hhmm": int(getf("buy_hhmm")), "exit_hhmm": int(getf("exit_hhmm")), "c6": c6, "name": str(getf("name")),
                "plate": pl_v, "plate_sz": pz_v, "score": sc_v, "_sc_use": sc_v, "thr_eff": 90.0,
                "net_ret_030": r30, "net_ret_080": r80, "net_ret_120": (1.0 + r30) / 0.997 * 0.988 - 1.0,
                "mtm_pairs_030": getf("mtm_pairs_030"), "sort_key_extra": sk, "open_pct": float(df_h.at[i, "open_pct"]),
                "exit_at_open": bool(getf("exit_at_open")), "is_untrig": False,
            })
        elif (bd, c6) in sim_hc:
            sm = sim_hc[(bd, c6)]
            r30, r80 = float(sm["net_ret_030"]), float(sm["net_ret_080"])
            rows.append({
                "dt": bd, "sig_date": str(df_h.at[i, "sig_date"]), "exit_dt": sm["exit_dt"],
                "buy_hhmm": int(sm["buy_hhmm"]), "exit_hhmm": int(sm["exit_hhmm"]), "c6": c6, "name": str(df_h.at[i, "name"]),
                "plate": pl_v, "plate_sz": pz_v, "score": sc_v, "_sc_use": sc_v, "thr_eff": 90.0,
                "net_ret_030": r30, "net_ret_080": r80, "net_ret_120": (1.0 + r30) / 0.997 * 0.988 - 1.0,
                "mtm_pairs_030": sm["mtm_pairs_030"], "sort_key_extra": sk, "open_pct": float(df_h.at[i, "open_pct"]),
                "exit_at_open": False, "is_untrig": False,
            })

    tf30, tf80, tf_sc = d23["tf30_23"], d23["tf80_23"], d23["tf_sim_cache"]
    need_t = [i for i in np.flatnonzero(mt) if (df_tf.at[i, "dt"], df_tf.at[i, "c6"]) not in tf30 and (df_tf.at[i, "dt"], df_tf.at[i, "c6"]) not in tf_sc]
    if need_t:
        csim = spl._build_tf_sim_context(p_trib, set(df_tf.loc[need_t, "c6"]))
        cal_set = set(p_trib["tf_data_full"]["cal_w"])
        for i in need_t:
            r = df_tf.loc[i]
            s30, s80 = spl._sim_tf_one("2to3", r["dt"], r["c6"], r["name"], float(sc_t[i]), float(r["open_pct"]) * 100.0, 925, float(r["buy_px"]), 0.0, csim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            tf_sc[(r["dt"], r["c6"])] = {"exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
                                         "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30}
    for i in np.flatnonzero(mt):
        bd, c6, sc_v = df_tf.at[i, "dt"], df_tf.at[i, "c6"], float(sc_t[i])
        pl_v, pz_v = str(bt["plate"][i]), int(psz_t[i])
        sk = (-float(df_tf.at[i, "open_pct"]), -float(pz_v))
        if (bd, c6) in tf30:
            t3 = tf30[(bd, c6)]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"]); r80 = tf80.get((bd, c6), (1.0 + r30) / 0.997 * 0.992 - 1.0)
            sm_r = {"exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]), "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30}
        elif (bd, c6) in tf_sc:
            sm_r = tf_sc[(bd, c6)]
        else:
            continue
        rows.append({
            "dt": bd, "sig_date": str(df_tf.at[i, "sig_date"]), **sm_r,
            "c6": c6, "name": str(df_tf.at[i, "name"]), "plate": pl_v, "plate_sz": pz_v,
            "score": sc_v, "_sc_use": sc_v, "thr_eff": 90.0,
            "net_ret_120": (1.0 + float(sm_r["net_ret_030"])) / 0.997 * 0.988 - 1.0,
            "sort_key_extra": sk, "open_pct": float(df_tf.at[i, "open_pct"]), "exit_at_open": False, "is_untrig": False,
        })
    pool_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["dt", "c6", "name", "plate", "score", "_sc_use", "net_ret_030", "net_ret_080", "mtm_pairs_030", "buy_hhmm", "exit_dt", "exit_hhmm", "sort_key_extra"])
    ev = eval_ladder_metrics(pool_df, "2to3", s42["cal"], np.asarray(s42["c300"], dtype=float))
    return pool_df, ev, base_blk_h, base_blk_t, funnel

def _prepare_3to4_ctx(df_d18: pd.DataFrame) -> dict[str, Any]:
    """Load w2a_3to4_data + KPL-invariant 3to4 buyside/TF lookup assets once."""
    d34 = pickle.load(open(W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))["df_all"].copy().reset_index(drop=True)
    g_d = df_d18.groupby("c6", sort=False)
    prev_st = g_d["streak"].shift(1).fillna(0).astype(int)
    sig_dt = g_d["dt_str"].shift(1)
    nxt_op, nxt_open, nxt_zt = g_d["o_pct"].shift(-1), g_d["open"].shift(-1), g_d["zt_px"].shift(-1)
    nxt_map = {
        (c6, dt): (float(op) if pd.notna(op) else 0.0, bool(pd.notna(nop) and pd.notna(nzt) and nop >= nzt - 0.005))
        for c6, dt, op, nop, nzt in zip(df_d18["c6"], df_d18["dt_str"], nxt_op, nxt_open, nxt_zt) if dt >= "2021-11-01"
    }
    fb = pd.read_parquet(SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/cand_0to1_firstboard.parquet", columns=["code", "buy_date", "is_zt_today"])
    fb["c6"] = fb["code"].astype(str).str.zfill(6)
    fb["dt_str"] = fb["buy_date"].astype(str).str[:10]
    fb = fb[(fb["is_zt_today"] == True) & (fb["dt_str"] <= "2026-11-11")].copy()
    fb["d4_op"] = [nxt_map.get((c, d), (0.0, False))[0] for c, d in zip(fb["c6"], fb["dt_str"])]
    fb["d4_yz"] = [nxt_map.get((c, d), (0.0, False))[1] for c, d in zip(fb["c6"], fb["dt_str"])]
    ztp = df_d18.loc[(df_d18["dt_str"] >= "2021-11-15") & (df_d18["dt_str"] <= "2026-11-11") & (prev_st >= 1), ["c6", "dt_str", "o_pct"]].copy()
    ztp["sig_date"] = sig_dt.loc[ztp.index].values

    sig = json.loads((e34.AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])].copy()
    q_by_bdt = {d["buy_date"]: rh.build_q_map_for_date(pq[pq["date"] == d["buy_date"]], d["buy_date"]) for d in sig}
    fb_set_tf = {(r.dt_str, r.c6) for r in df_d18[(df_d18["dt_str"] >= "2026-11-01") & df_d18["is_first_board"]][["dt_str", "c6"]].itertuples(index=False)}
    del pq
    gc.collect()
    return {"df_all": d34, "fb": fb, "ztp": ztp, "q_by_bdt": q_by_bdt, "fb_set_tf": fb_set_tf}


def _score_3to4_plate_pts(ctx34: dict[str, Any], tr_buy: dict[str, Any], is_base: bool) -> tuple[np.ndarray, np.ndarray]:
    st_m, ps_m = tr_buy["stock_theme_5y"], tr_buy["plate_stocks_day"]
    fb, ztp = ctx34["fb"].copy(), ctx34["ztp"].copy()
    fb["pl"] = [st_m.get((d, c), {}).get("plate", "其他") for d, c in zip(fb["dt_str"], fb["c6"])]
    fb_v = fb[fb["pl"] != "其他"]
    fb_map = {(sd, pl): (int((g["d4_op"] >= 0.03).sum()), int(g["d4_yz"].sum())) for (sd, pl), g in fb_v.groupby(["dt_str", "pl"])}
    ztp["pl"] = [st_m.get((str(s)[:10], c), {}).get("plate", "其他") for s, c in zip(ztp["sig_date"], ztp["c6"])]
    pop_map = {(r.dt_str, r.pl): round(float(r.o_pct), 4) for r in ztp[ztp["pl"] != "其他"].groupby(["dt_str", "pl"], as_index=False)["o_pct"].mean().itertuples(index=False)}

    df = ctx34["df_all"]
    pts = np.zeros(len(df), dtype=float)
    plates = []
    for i, r in enumerate(df.itertuples(index=False)):
        sd, bd, c6 = str(r.sig_date)[:10], str(r.dt)[:10], str(r.c6).zfill(6)
        ti = st_m.get((sd, c6), {"plate": "其他", "p_elo": 100.0})
        pl, pelo = str(ti["plate"]), float(ti["p_elo"])
        plates.append(pl)
        if not bool(r.is_tf):
            ho, yz = fb_map.get((sd, pl), (0, 0)) if pl != "其他" else (0, 0)
            po = pop_map.get((bd, pl), 0.0) if pl != "其他" else 0.0
        else:
            q = ctx34["q_by_bdt"].get(bd, {})
            peers = [pc for pc in ps_m.get((sd, pl), []) if pc != c6] if pl != "其他" else []
            fb_c = [pc for pc in peers if (sd, pc) in ctx34["fb_set_tf"]]
            ho = sum(1 for fc in fb_c if fc in q and (not bool(q[fc].get("is_yizi", False))) and float(q[fc].get("opct", 0.0)) >= 0.03)
            yz = sum(1 for fc in fb_c if fc in q and bool(q[fc].get("is_yizi", False)))
            z_ops = [float(q[zc].get("opct", 0.0)) for zc in peers if zc in q]
            po = float(sum(z_ops) / len(z_ops)) if z_ops else 0.0
        pts[i] = (3.0 if pelo >= 115.0 else 0.0) + (4.0 if (ho >= 2 and yz == 0) else 0.0) + (-7.0 if yz >= 1 else 0.0) + (-10.0 if po < -0.015 else 0.0)
    return pts, np.array(plates, dtype=object)


def _eval_3to4_arm(
    arm_name: str, tr_buy: dict[str, Any], tr_ex: dict[str, Any], tr_ex_base: dict[str, Any],
    ctx34: dict[str, Any], s42: dict[str, Any], ra_full: dict[str, Any], base_pts: np.ndarray | None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    df = ctx34["df_all"].copy()
    is_base = (arm_name == "0_Baseline_KPL")
    pts, plates = _score_3to4_plate_pts(ctx34, tr_buy, is_base)
    if is_base:
        base_pts = pts
    delta = pts - base_pts
    sc_s42 = df["base_sc"].to_numpy(float) + delta
    sc_s6 = (df["base_sc"] - df["f_T17_to_out"] - df["f_U01_pos20"] + np.where(df["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float) + delta
    df["plate"] = plates
    df["score_s42"] = sc_s42
    df["score_s6"] = sc_s6

    ca = ra_full["c_assets_aug"]
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    d2i_v22, cal_set = {d: i for i, d in enumerate(cal_v22)}, set(ca["cal_5y"])
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik])) for c6, dc in ca["daily_by_code"].items() for dk, ik in dc["d2i"].items()}

    exit_diags = []
    if not is_base:
        st_eo, st_en = tr_ex_base["stock_theme_5y"], tr_ex["stock_theme_5y"]
        cand_mask = df["bmask"].to_numpy(bool) & df["can_buy"].to_numpy(bool) & ((sc_s42 >= 90.0) | (sc_s6 >= 90.0)) & (~df["is_tf"].to_numpy(bool))
        bpx_pe = ctx34["pe34_bpx"]
        for idx in np.flatnonzero(cand_mask):
            row = df.iloc[idx]
            bd_r, c6_r = str(row["dt"])[:10], str(row["c6"]).zfill(6)
            bpx_v = bpx_pe.get((bd_r, c6_r))
            if bpx_v is None or not np.isfinite(bpx_v) or bpx_v <= 0:
                raw_bp = row.get("buy_px", np.nan)
                dc_r = ca["daily_by_code"].get(c6_r)
                prs_r = row.get("mtm_pairs_030")
                if pd.notna(raw_bp) and np.isfinite(float(raw_bp)) and float(raw_bp) > 0:
                    bpx_v = float(raw_bp)
                elif dc_r and bd_r in dc_r["d2i"] and isinstance(prs_r, list) and prs_r and float(prs_r[0][1]) > 0:
                    bpx_v = float(dc_r["close_raw"][dc_r["d2i"][bd_r]]) / float(prs_r[0][1])
                elif dc_r and bd_r in dc_r["d2i"]:
                    bpx_v = float(dc_r["open_raw"][dc_r["d2i"][bd_r]]) if int(row["buy_hhmm"]) <= 925 else float(dc_r["close_raw"][dc_r["d2i"][bd_r]])
                else:
                    bpx_v = 0.0
            r_in = {"buy_date": bd_r, "code": c6_r, "name": row["name"], "orig_score": float(row["score_s42"]),
                    "buy_price": float(bpx_v), "open_pct": float(row["open_pct"]), "buy_hhmm": int(row["buy_hhmm"])}
            upd, diag = e34._eval_3to4_exit_replace(r_in, ca, cal_set, cal_v22, d2i_v22, adj_map, st_eo, st_en)
            if diag is not None:
                exit_diags.append(diag)
            if upd is not None:
                for k, v in upd.items():
                    df.at[idx, k] = v

    cal, c300 = s42["cal"], np.asarray(s42["c300"], dtype=float)
    def _build_sub(sc_arr: np.ndarray) -> pd.DataFrame:
        m = df["bmask"].to_numpy(bool) & df["can_buy"].to_numpy(bool) & (sc_arr >= 90.0)
        sub = df.loc[m].copy()
        if sub.empty:
            return pd.DataFrame(columns=["dt", "c6", "name", "plate", "score", "_sc_use", "net_ret_030", "net_ret_080", "mtm_pairs_030", "buy_hhmm", "exit_dt", "exit_hhmm", "sort_key_extra"])
        sub["score"] = sc_arr[m]
        sub["_sc_use"] = sc_arr[m]
        sub["thr_eff"] = 90.0
        sub["net_ret_120"] = (1.0 + sub["net_ret_030"].astype(float)) / 0.997 * 0.988 - 1.0
        sub["sort_key_extra"] = [(-int(bh), float(pt)) for bh, pt in zip(sub["buy_hhmm"], sub["prio_tie"])]
        sub["is_untrig"] = False
        return sub

    p42, p60 = _build_sub(sc_s42), _build_sub(sc_s6)
    return df, eval_ladder_metrics(p42, "3to4", cal, c300), eval_ladder_metrics(p60, "3to4", cal, c300), base_pts, exit_diags

def _prepare_4to5_ctx(all_dts: list[str]) -> dict[str, Any]:
    """Load w2a_4to5_data + exact sig_date mapping for Hist & TF."""
    d45 = pickle.load(open(W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))["df_all"].copy().reset_index(drop=True)
    prev_td = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    tf_sd = {}
    sig = json.loads((e34.AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = e34.AUDIT_DIR / "_tmp_caches"
    for d in sig:
        for c in (json.loads((tmp / f"day_{d['sig_date']}" / "4to5_premarket_cache.json").read_text(encoding="utf-8")).get("candidates") or []):
            tf_sd[(d["buy_date"], str(c["code"]).zfill(6))] = d["sig_date"]
    d45["sig_date"] = [tf_sd.get((r.dt, r.c6), prev_td.get(r.dt, "")) if bool(r.is_tf) else prev_td.get(r.dt, "") for r in d45.itertuples(index=False)]
    return {"df_all": d45, "prev_td": prev_td}


def _eval_4to5_arm(
    arm_name: str, tr45: dict[str, Any], tr45_base: dict[str, Any], ctx45: dict[str, Any],
    s42: dict[str, Any], ra_full: dict[str, Any], base_pen: np.ndarray | None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    df = ctx45["df_all"].copy()
    is_base = (arm_name == "0_Baseline_KPL")
    p3b = np.array([tr45["plate_3b_map"].get((r.sig_date, r.c6), 0) for r in df.itertuples(index=False)], dtype=int)
    pen = np.where(p3b >= 1, -6.0, 0.0)
    if is_base:
        base_pen = pen
    delta = pen - base_pen
    sc_s42 = df["base_sc"].to_numpy(float) + delta
    sc_s6 = (df["base_sc"] - (df["f45_lhb_lh3"] + df["f45_left_obc_turn"] + 0.5 * df["f45_lhb_quant_sell"])).to_numpy(float) + delta
    df["p3b_cnt"], df["score_s42"], df["score_s6"] = p3b, sc_s42, sc_s6

    ca = ra_full["c_assets_aug"]
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    d2i_v22, cal_set = {d: i for i, d in enumerate(cal_v22)}, set(ca["cal_5y"])
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik])) for c6, dc in ca["daily_by_code"].items() for dk, ik in dc["d2i"].items()}
    elo_flips = []
    if not is_base:
        from _s7b_eval_1to2 import _build_mtm_030
        elo_o, elo_n = tr45_base["kpl_stock_elo"], tr45["kpl_stock_elo"]
        prev_td = ctx45["prev_td"]
        for idx in np.flatnonzero((~df["is_tf"].to_numpy(bool)) & ((sc_s42 >= 108.0) | (sc_s6 >= 108.0))):
            r = df.iloc[idx]
            bd_r, c6_r = str(r["dt"])[:10], str(r["c6"]).zfill(6)
            st_map = ca["states_4to5"].get((bd_r, c6_r), {})
            new_smap, any_ge1, row_fl = {}, False, []
            for hdt, st_v in st_map.items():
                dp = prev_td.get(hdt, "")
                eo, en = float(elo_o.get((c6_r, dp), 100.0)), float(elo_n.get((c6_r, dp), 100.0))
                xo, xn = bool(st_v.get("xf21_135", False)), (en >= 135.0)
                r7o = int(st_v.get("risk7", 0))
                r7n = r7o - int(xo) + int(xn)
                d_cur = {**st_v, "xf21_135": xn, "risk7": r7n}
                new_smap[hdt] = d_cur
                if (eo >= 135.0) != xn or xo != xn:
                    fl_item = {"buy_date": bd_r, "c6": c6_r, "hold_dt": hdt, "elo_o": round(eo, 2), "elo_n": round(en, 2), "orig_r7": r7o, "new_r7": r7n, "orig_xf21": xo}
                    elo_flips.append(fl_item)
                    row_fl.append(fl_item)
                if (r7o >= 1) != (r7n >= 1):
                    any_ge1 = True
            if any_ge1:
                dc_r = ca["daily_by_code"].get(c6_r)
                prs_r = r.get("mtm_pairs_030")
                bpx_v = float(dc_r["close_raw"][dc_r["d2i"][bd_r]]) / float(prs_r[0][1]) if (dc_r and bd_r in dc_r["d2i"] and isinstance(prs_r, list) and prs_r and float(prs_r[0][1]) > 0) else float(dc_r["close_raw"][dc_r["d2i"][bd_r]])
                r_in = {"buy_date": bd_r, "code": c6_r, "name": r["name"], "score": float(sc_s42[idx]), "buy_price": bpx_v, "open_pct": float(r["open_pct"]), "buy_hhmm": int(r["buy_hhmm"])}
                so30 = ise.sim_trade_causal(r_in, "4to5", ca, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
                ca_n = {**ca, "states_4to5": {**ca["states_4to5"], (bd_r, c6_r): new_smap}}
                sn30 = ise.sim_trade_causal(r_in, "4to5", ca_n, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
                if (str(sn30["exit_date"])[:10], int(sn30["exit_hhmm"]), sn30["exit_reason"]) != (str(so30["exit_date"])[:10], int(so30["exit_hhmm"]), so30["exit_reason"]) or abs(float(sn30["net_ret"]) - float(so30["net_ret"])) >= 1e-6:
                    sn80 = ise.sim_trade_causal(r_in, "4to5", ca_n, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
                    p30 = _build_mtm_030(c6_r, bd_r, str(sn30["exit_date"])[:10], bpx_v, float(sn30["net_ret"]), adj_map, cal_v22, d2i_v22)
                    df.at[idx, "exit_dt"] = str(sn30["exit_date"])[:10]
                    df.at[idx, "exit_hhmm"] = int(sn30["exit_hhmm"])
                    df.at[idx, "net_ret_030"] = float(sn30["net_ret"])
                    df.at[idx, "net_ret_080"] = float(sn80["net_ret"])
                    df.at[idx, "mtm_pairs_030"] = p30
                    df.at[idx, "exit_at_open"] = bool(sn30["exit_hhmm"] == 925)
                    row_fl[-1]["exit_changed"] = True

    cal, c300 = s42["cal"], np.asarray(s42["c300"], dtype=float)
    def _build_sub(sc_arr: np.ndarray) -> pd.DataFrame:
        m = df["can_buy"].to_numpy(bool) & (sc_arr >= 114.0)
        sub = df.loc[m].copy()
        if sub.empty:
            return pd.DataFrame(columns=["dt", "c6", "name", "score", "_sc_use", "net_ret_030", "net_ret_080", "mtm_pairs_030", "buy_hhmm", "exit_dt", "exit_hhmm", "sort_key_extra"])
        sub["score"] = sc_arr[m]; sub["_sc_use"] = sc_arr[m]; sub["thr_eff"] = 114.0
        sub["net_ret_120"] = (1.0 + sub["net_ret_030"].astype(float)) / 0.997 * 0.988 - 1.0
        sub["sort_key_extra"] = [(0.0, 0.0)] * len(sub)
        sub["is_untrig"] = False
        return sub

    return df, eval_ladder_metrics(_build_sub(sc_s42), "4to5", cal, c300), eval_ladder_metrics(_build_sub(sc_s6), "4to5", cal, c300), base_pen, elo_flips


def _check_shigh_pelo(arm_name: str, tr_buy: dict[str, Any], hv_df: pd.DataFrame) -> dict[str, Any]:
    """Check how s_high's remaining KPL factor f_pelo_dom (pelo<135 & not dom) reacts to local taxonomies."""
    st_m = tr_buy["stock_theme_5y"]
    flips = []
    for r in hv_df.itertuples(index=False):
        d1, c6 = str(r.d1)[:10], str(r.code).zfill(6)
        old_pelo, dom = float(r.pelo), bool(r.dom)
        new_pelo = float(st_m.get((d1, c6), {}).get("p_elo", 100.0))
        old_f = 6 if (old_pelo < 135.0 and not dom) else 0
        new_f = 6 if (new_pelo < 135.0 and not dom) else 0
        if old_f != new_f:
            flips.append({"buy_date": str(r.buy_date)[:10], "c6": c6, "name": str(r.name), "old_pelo": round(old_pelo, 1), "new_pelo": round(new_pelo, 1), "old_f": old_f, "new_f": new_f})
    return {"arm": arm_name, "rows": len(hv_df), "f_pelo_dom_flips": len(flips), "sample": flips[:10]}

def _diff_trade_df(base_df: pd.DataFrame, arm_df: pd.DataFrame) -> dict[str, Any]:
    bm = {(str(r["dt"]), str(r["c6"]).zfill(6)): r for r in base_df.to_dict("records")} if not base_df.empty else {}
    am = {(str(r["dt"]), str(r["c6"]).zfill(6)): r for r in arm_df.to_dict("records")} if not arm_df.empty else {}
    bk, ak = set(bm.keys()), set(am.keys())
    _pack = lambda r: {"dt": str(r["dt"]), "c6": str(r["c6"]).zfill(6), "name": str(r["name"]), "plate": str(r.get("plate", "")), "score": round(float(r.get("_sc_use", r.get("score", 0.0))), 1), "ret80_pct": round(float(r.get("net_ret_080", 0.0)) * 100.0, 2)}
    return {
        "base_n": len(bk), "arm_n": len(ak), "kept_n": len(bk & ak),
        "jaccard_pct": round(len(bk & ak) / max(1, len(bk | ak)) * 100.0, 2),
        "dropped": [_pack(bm[k]) for k in sorted(bk - ak)[:15]],
        "added": [_pack(am[k]) for k in sorted(ak - bk)[:15]],
        "top_plates": Counter(str(r.get("plate", "")) for r in arm_df.to_dict("records")).most_common(10) if not arm_df.empty else [],
    }


def main() -> None:
    t0 = time.time()
    print("[Step2-Ladders] Loading S4.2, slim rebuild_assets & TF caches...", flush=True)
    s42_raw = pickle.load(open(c7.S42_BUNDLE_PKL, "rb"))
    s42 = {"cal": list(s42_raw["cal"]), "c300": np.asarray(s42_raw["c300"], dtype=float), "pools": {"1to2": {"cal_5y_v22": list(s42_raw["pools"]["1to2"]["cal_5y_v22"])}}}
    del s42_raw
    ra_raw = pickle.load(open(c7.REBUILD_PKL, "rb"))
    ra_full = {"c_assets_aug": ra_raw["c_assets_aug"]}
    pe34_bpx = {(str(r.buy_date)[:10], str(r.code).zfill(6)): float(r.buy_price) for r in ra_raw["c_v22"]["pools_ext"]["3to4"].itertuples(index=False) if pd.notna(r.buy_price) and float(r.buy_price) > 0}
    del ra_raw
    p_trib_raw = pickle.load(open(c7.TRIB_PKL, "rb"))
    p_trib = {"tf_data_full": p_trib_raw["tf_data_full"]}
    del p_trib_raw
    gc.collect()

    df_d18 = c7.load_daily_ashare("2018-01-01", "2026-12-03")
    all_dts = sorted(df_d18["dt_str"].unique().tolist())
    s3_by_dt = {dt: set(grp["c6"]) for dt, grp in df_d18[df_d18["streak"] == 3].groupby("dt_str")}
    df_d18_trk = df_d18[["dt_str", "c6", "is_zt", "touch_zt", "is_yizi", "pct", "mcap", "is_2b_plus", "streak"]].copy()
    df_fill = df_d18.loc[df_d18["dt_str"] >= "2021-01-01", ["dt_str", "c6", "open", "high", "low", "close", "volume", "adjf"]].copy()
    df_ex = e34._load_3to4_exit_daily("2026-12-03")[["dt_str", "c6", "is_zt", "touch_zt", "is_yizi", "pct", "mcap", "is_2b_plus"]].copy()

    ctx23 = _prepare_2to3_ctx(df_d18)
    ctx34 = _prepare_3to4_ctx(df_d18)
    ctx34["pe34_bpx"] = pe34_bpx
    ctx45 = _prepare_4to5_ctx(all_dts)
    hv_df = pickle.load(open(SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl", "rb"))["high_v5_119"].copy()
    del df_d18
    gc.collect()

    csv_rows, diffs_out, pools_save = [], {"2to3": {}, "3to4": {}, "4to5": {}, "s_high": {}}, {"2to3": {}, "3to4": {}, "4to5": {}}
    base_blk_h = base_blk_t = base_34_pts = base_45_pen = tr_ex_base = tr45_base = None
    base_ev23 = base_ev34 = base_ev45 = None

    for arm_name, jpath in ARMS:
        ta = time.time()
        tr23 = build_tracker_2to3(jpath, df_d18_trk, "2026-12-03")
        tr_buy = build_tracker_1to2_3to4(jpath, df_d18_trk, "2026-12-03", include_empty_holidays=True)
        tr_ex = build_tracker_1to2_3to4(jpath, df_ex, "2026-12-03", include_empty_holidays=True)
        tr45 = build_tracker_4to5(jpath, s3_by_dt, "2026-12-03")
        if arm_name == "0_Baseline_KPL":
            tr_ex_base, tr45_base = tr_ex, tr45

        p23, ev23, base_blk_h, base_blk_t, fn23 = _eval_2to3_arm(arm_name, tr23, ctx23, s42, ra_full, p_trib, df_fill, base_blk_h, base_blk_t)
        df34, ev34, ev34_s6, base_34_pts, ex34_d = _eval_3to4_arm(arm_name, tr_buy, tr_ex, tr_ex_base, ctx34, s42, ra_full, base_34_pts)
        df45, ev45, ev45_s6, base_45_pen, fl45 = _eval_4to5_arm(arm_name, tr45, tr45_base, ctx45, s42, ra_full, base_45_pen)
        sh_diag = _check_shigh_pelo(arm_name, tr_buy, hv_df)

        if arm_name == "0_Baseline_KPL":
            assert ev23["P5_5Y"]["n"] == 97 and abs(ev23["P5_5Y"]["nav30"] - 434.5648) < 1e-2, ev23["P5_5Y"]
            assert ev34["P5_5Y"]["n"] == 73 and abs(ev34["P5_5Y"]["nav30"] - 888.6693) < 1e-2, ev34["P5_5Y"]
            assert ev45["P5_5Y"]["n"] == 33 and abs(ev45["P5_5Y"]["nav30"] - 25.6005) < 1e-2, ev45["P5_5Y"]
            base_ev23, base_ev34, base_ev45 = ev23, ev34, ev45
            print(f"  [PARITY PASS] 0_Baseline_KPL | 2to3={ev23['P5_5Y']['n']}/{ev23['P5_5Y']['nav80']}x | 3to4={ev34['P5_5Y']['n']}/{ev34['P5_5Y']['nav80']}x | 4to5={ev45['P5_5Y']['n']}/{ev45['P5_5Y']['nav80']}x", flush=True)
        else:
            print(f"  {arm_name:20s} | 2to3:{ev23['P5_5Y']['n']:3d}t {ev23['P5_5Y']['nav80']:6.1f}x(26:{ev23['P3_26_OOS']['nav80']:4.2f}x) | 3to4:{ev34['P5_5Y']['n']:2d}t {ev34['P5_5Y']['nav80']:6.1f}x | 4to5:{ev45['P5_5Y']['n']:2d}t {ev45['P5_5Y']['nav80']:5.2f}x | shigh_pelo_flip={sh_diag['f_pelo_dom_flips']} ({time.time()-ta:.1f}s)", flush=True)

        diffs_out["2to3"][arm_name] = {"funnel": fn23, "pool_diff": _diff_trade_df(base_ev23["_pool"], ev23["_pool"]), "pick_diff": _diff_trade_df(base_ev23["_picked"], ev23["_picked"])}
        diffs_out["3to4"][arm_name] = {"exit_diags": ex34_d, "pool_diff": _diff_trade_df(base_ev34["_pool"], ev34["_pool"]), "pick_diff": _diff_trade_df(base_ev34["_picked"], ev34["_picked"])}
        diffs_out["4to5"][arm_name] = {"elo_flips": fl45, "pool_diff": _diff_trade_df(base_ev45["_pool"], ev45["_pool"]), "pick_diff": _diff_trade_df(base_ev45["_picked"], ev45["_picked"])}
        diffs_out["s_high"][arm_name] = sh_diag

        pools_save["2to3"][arm_name] = p23
        pools_save["3to4"][arm_name] = df34[["dt", "sig_date", "c6", "name", "plate", "bmask", "can_buy", "is_tf", "buy_hhmm", "exit_dt", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open", "open_pct", "prio_tie", "score_s42", "score_s6"]].copy()
        pools_save["4to5"][arm_name] = df45[["dt", "sig_date", "c6", "name", "can_buy", "is_tf", "buy_hhmm", "exit_dt", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open", "open_pct", "p3b_cnt", "score_s42", "score_s6"]].copy()

        for st_lbl, ev_obj in [("2to3", ev23), ("3to4", ev34), ("3to4_S6", ev34_s6), ("4to5", ev45), ("4to5_S6", ev45_s6)]:
            for ep, _, _ in EPOCHS:
                csv_rows.append({"strategy": st_lbl, "taxonomy": arm_name, "epoch": ep, **ev_obj[ep]})

        del tr23, tr_buy, tr45
        if arm_name != "0_Baseline_KPL":
            del tr_ex
        gc.collect()

    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "step2_ladder_summary.csv", index=False)
    (OUT_DIR / "step2_ladder_diffs.json").write_text(json.dumps(diffs_out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_DIR / "_cache/s2_ladder_pools.pkl", "wb") as f:
        pickle.dump({"pools": pools_save, "cal": s42["cal"], "c300": s42["c300"]}, f)
    print(f"[Step2-Ladders DONE in {time.time()-t0:.1f}s] Saved CSV, JSON, _cache/s2_ladder_pools.pkl", flush=True)


if __name__ == "__main__":
    main()
