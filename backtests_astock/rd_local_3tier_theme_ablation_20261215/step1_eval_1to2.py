#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_eval_1to2.py — Controlled-variable local 3-tier theme ablation for s_1to2 (5Y + TF)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import datetime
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
for _p in (S7B_DIR, S42_LAD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s7b_common as c7  # noqa: E402
c7.REBUILD_PKL = QUAR / "backtests_astock/rd_v25_redlight_rebuild_20261203/_cache/rebuild_assets_full.pkl"
c7.TRIB_PKL = QUAR / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203/_cache/tribunal_precomp.pkl"

from _s7b_kpl_trackers import PIONEER_RE, build_tracker_1to2_3to4, norm_term  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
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
    ("1a_Coarse_SW1_subSW2", TAX_DIR / "1a_Coarse_SW1_subSW2.jsonl"),
    ("2_Mid_SW2_noLg", TAX_DIR / "2_Mid_SW2_noLg.jsonl"),
    ("2_Mid_SW2_keepRsh", TAX_DIR / "2_Mid_SW2_keepRsh.jsonl"),
    ("2_Mid_SW2_KPLOnly", TAX_DIR / "2_Mid_SW2_KPLOnly.jsonl"),
]

def eval_1to2_metrics(pool_all: pd.DataFrame, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    """Compute exact S4.2 single-slot (30/80/120bps), Top1, and Daily Equal-Weight (DEW) across all epochs."""
    sub = pool_all[~pool_all["is_untrig"].astype(bool)].copy() if not pool_all.empty else pool_all.copy()
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    cal_arr = np.array(cal, dtype="<U10")
    taken: list[dict[str, Any]] = []
    if not sub.empty:
        rows = sub.to_dict("records")
        rows.sort(key=lambda r: (r["dt"], -(r["_sc_use"] + r["sort_key_extra"][0]), r["c6"]))
        fdt, fop = "", False
        for r in rows:
            bd = r["dt"]
            if (not fdt) or (bd > fdt) or (bd == fdt and fop):
                taken.append(r)
                fdt, fop = r["exit_dt"], bool(r.get("exit_at_open", False))

    m30 = np.ones(T, dtype=np.float64)
    m80 = np.ones(T, dtype=np.float64)
    m120 = np.ones(T, dtype=np.float64)
    for r in taken:
        pairs = r["mtm_pairs_030"]
        r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
        r120 = float(r.get("net_ret_120", (1.0 + r80) / 0.992 * 0.988 - 1.0))
        rat80 = (1.0 + r80) / max(1e-8, 1.0 + r30)
        rat120 = (1.0 + r120) / max(1e-8, 1.0 + r30)
        vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for ki, (ti, mv) in enumerate(vp):
            is_last = (ki == len(vp) - 1)
            m30[ti] *= mv
            m80[ti] *= (mv * rat80 if is_last else mv)
            m120[ti] *= (mv * rat120 if is_last else mv)

    dr30, dr80, dr120 = m30 - 1.0, m80 - 1.0, m120 - 1.0
    tdf = pd.DataFrame(taken) if taken else pd.DataFrame(columns=["dt", "c6", "name", "plate", "net_ret_030", "net_ret_080", "net_ret_120", "_sc_use"])
    if not sub.empty:
        s2 = sub.copy()
        s2["_rank_sv"] = s2["_sc_use"] + [x[0] for x in s2["sort_key_extra"]]
        top1_df = s2.sort_values(["dt", "_rank_sv", "c6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("dt", keep="first")
    else:
        top1_df = pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080"])

    def _mdd(dr: np.ndarray) -> float:
        if len(dr) == 0:
            return 0.0
        cv = np.cumprod(1.0 + dr)
        pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        return float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0)

    def _plr(arr: np.ndarray) -> float:
        w, l = arr[arr > 0], arr[arr <= 0]
        return float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else (9.99 if len(w) else 0.0)

    out: dict[str, Any] = {"_picked": tdf, "_top1": top1_df, "_trig_pool": sub}
    for ep, lo, hi in EPOCHS:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s30, s80, s120, c3 = dr30[m], dr80[m], dr120[m], c300[m]
        nav30 = float(np.prod(1.0 + s30)) if len(s30) else 1.0
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        nav120 = float(np.prod(1.0 + s120)) if len(s120) else 1.0
        c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        mdd30, mdd80, mdd120 = _mdd(s30), _mdd(s80), _mdd(s120)
        yrs = max(len(s80) / 242.0, 0.1)
        cal80 = ((nav80 ** (1.0 / yrs) - 1.0) * 100.0) / max(mdd80, 1.0) if nav80 > 0 else 0.0

        st = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r30 = st["net_ret_030"].to_numpy(float) if not st.empty else np.array([])
        r80 = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([])
        sr80 = np.sort(r80)
        ex3_avg80 = float(np.mean(sr80[:-3]) * 100.0) if len(sr80) > 3 else (float(np.mean(sr80) * 100.0) if len(sr80) else 0.0)
        ex3_x80 = float(np.prod(1.0 + sr80[:-3])) if len(sr80) > 3 else 1.0

        pt = sub[(sub["dt"] >= lo) & (sub["dt"] <= hi)] if not sub.empty else sub
        pr80 = pt["net_ret_080"].to_numpy(float) if not pt.empty else np.array([])
        dew_s = pt.groupby("dt")["net_ret_080"].mean().to_numpy(float) if not pt.empty else np.array([])
        un_cnt = int(((pool_all["is_untrig"].astype(bool)) & (pool_all["dt"] >= lo) & (pool_all["dt"] <= hi)).sum()) if not pool_all.empty else 0

        tp = top1_df[(top1_df["dt"] >= lo) & (top1_df["dt"] <= hi)] if not top1_df.empty else top1_df
        tr80 = tp["net_ret_080"].to_numpy(float) if not tp.empty else np.array([])
        dew_nav80 = float(np.prod(1.0 + dew_s)) if len(dew_s) else 1.0

        out[ep] = {
            "n": int(len(r80)), "wr80": round(float(np.mean(r80 > 0) * 100.0), 2) if len(r80) else 0.0,
            "plr80": round(_plr(r80), 2), "avg80": round(float(np.mean(r80) * 100.0), 3) if len(r80) else 0.0,
            "nav30": round(nav30, 4), "nav80": round(nav80, 4), "nav120": round(nav120, 4),
            "mdd30": round(mdd30, 2), "mdd80": round(mdd80, 2), "mdd120": round(mdd120, 2),
            "cal80": round(cal80, 2), "c300": round(c3_nav, 4),
            "ex300_30pp": round((nav30 - c3_nav) * 100.0, 2),
            "ex300_80pp": round((nav80 - c3_nav) * 100.0, 2),
            "ex300_120pp": round((nav120 - c3_nav) * 100.0, 2),
            "ex3_avg80": round(ex3_avg80, 3), "ex3_x80": round(ex3_x80, 4),
            "pool_n": int(len(pr80)), "untrig_n": un_cnt,
            "pool_wr80": round(float(np.mean(pr80 > 0) * 100.0), 2) if len(pr80) else 0.0,
            "pool_plr80": round(_plr(pr80), 2), "pool_avg80": round(float(np.mean(pr80) * 100.0), 3) if len(pr80) else 0.0,
            "dew_days": int(len(dew_s)), "dew_wr80": round(float(np.mean(dew_s > 0) * 100.0), 2) if len(dew_s) else 0.0,
            "dew_avg80": round(float(np.mean(dew_s) * 100.0), 3) if len(dew_s) else 0.0,
            "dew_plr80": round(_plr(dew_s), 2), "dew_nav80": round(dew_nav80, 4),
            "dew_ex300_80pp": round((dew_nav80 - c3_nav) * 100.0, 2),
            "top1_n": int(len(tr80)), "top1_wr80": round(float(np.mean(tr80 > 0) * 100.0), 2) if len(tr80) else 0.0,
            "top1_avg80": round(float(np.mean(tr80) * 100.0), 3) if len(tr80) else 0.0,
            "top1_x80": round(float(np.prod(1.0 + tr80)), 4) if len(tr80) else 1.0,
        }
    return out

def _precompute_inv_fb(inv: dict[str, Any]) -> pd.DataFrame:
    """Attach all KPL-invariant notice, static quant, tape, CSRC, IR, Xueqiu, LHB features to fb once."""
    end_dt = inv["end_dt"]
    fb = inv["fb"].copy()
    fb = fb[fb["d2_dt"].notna() & (fb["d2_dt"] <= end_dt)].copy().reset_index(drop=True)
    fb["c6"] = fb["ticker"].astype(str).str[:6]
    notice_by_c6 = inv["notice_by_c6"]
    seal_m, dt_m, zt_m, pr_m = inv["seal_rate_map"], inv["dt_cnt_map"], inv["zt_cnt_map"], inv["promo_ma5_map"]

    nh_arr, nma_arr, nearn_arr, nbad_arr = [], [], [], []
    cb60_arr, sq_arr, base_g_arr = [], [], []
    ztc_arr, dtc_arr, sr_arr, p5_arr, thr_arr = [], [], [], [], []

    cols = [
        "c6", "dt_str", "d2_dt", "mcap", "amount", "f_dd20_d0", "f_dd60_d0", "f_pos20_d0",
        "f_d0_pct", "f_ret_pre10", "to", "f_d1_vol_ratio", "f_zt_cnt_pre20", "f_break60", "close",
    ]
    for r in fb[cols].itertuples(index=False):
        c6, d1 = r.c6, r.dt_str
        d2 = r.d2_dt if (pd.notna(r.d2_dt) and r.d2_dt <= end_dt) else end_dt
        start_cut = (datetime.date.fromisoformat(d1) - datetime.timedelta(days=4)).isoformat()
        end_cut = f"{d2} 09:25:00"
        nh_c = n_ma = n_earn = n_bad = False
        nlist = notice_by_c6.get(c6)
        if nlist:
            lo = bisect.bisect_left(nlist, (start_cut, "", ()))
            for idx_n in range(lo, len(nlist)):
                pdt, adt, fl = nlist[idx_n]
                if pdt >= end_cut:
                    break
                if adt and adt > d2:
                    continue
                nh_c |= fl[1]; n_ma |= fl[2]; n_earn |= fl[3]; n_bad |= fl[4]
        if n_bad:
            nh_c = False; n_ma = False

        mcap = float(r.mcap) if pd.notna(r.mcap) else 50.0
        amt = float(r.amount) if pd.notna(r.amount) else 2e8
        dd20 = float(r.f_dd20_d0) if pd.notna(r.f_dd20_d0) else 0.90
        dd60 = float(r.f_dd60_d0) if pd.notna(r.f_dd60_d0) else 0.85
        pos20 = float(r.f_pos20_d0) if pd.notna(r.f_pos20_d0) else 0.50
        d0_p = float(r.f_d0_pct) if pd.notna(r.f_d0_pct) else 0.0
        r10 = float(r.f_ret_pre10) if pd.notna(r.f_ret_pre10) else 0.0
        to = float(r.to) if pd.notna(r.to) else 8.0
        vr = float(r.f_d1_vol_ratio) if pd.notna(r.f_d1_vol_ratio) else 1.5
        zt20 = int(r.f_zt_cnt_pre20) if pd.notna(r.f_zt_cnt_pre20) else 0
        brk60 = int(r.f_break60)
        sr, dtc, ztc, p5 = seal_m.get(d1, 0.55), dt_m.get(d1, 5), zt_m.get(d1, 50), pr_m.get(d1, 0.20)
        sc_o = (
            (28 if 60 <= mcap <= 155 else (10 if 40 <= mcap < 60 else (-20 if mcap < 35 else 0)))
            + (18 if 2.2e8 <= amt <= 15e8 else (-25 if amt < 1.8e8 else -10))
            + (42 if dd20 <= 0.82 else (32 if dd20 <= 0.86 else (18 if dd20 <= 0.90 else (-40 if dd20 > 0.95 else 0))))
            + (18 if dd60 <= 0.76 else (10 if dd60 <= 0.82 else (-15 if dd60 > 0.92 else 0)))
            + (22 if (zt20 >= 1 and dd20 <= 0.86) else (-20 if (zt20 >= 1 and dd20 > 0.92) else 0))
            + (25 if pos20 <= 0.30 else (12 if pos20 <= 0.45 else (-35 if pos20 > 0.75 else 0)))
            + (25 if d0_p <= -0.010 else (15 if d0_p <= 0.005 else (-35 if d0_p > 0.030 else 0)))
            + (15 if r10 <= 0.05 else (-35 if r10 > 0.18 else 0))
            + (15 if to <= 9.0 else (8 if to <= 15.0 else (-25 if to > 18.0 else 0)))
            + (15 if vr <= 1.75 else (-15 if vr > 2.3 else 0))
            + (18 if sr < 0.64 else (-25 if sr >= 0.72 else 0))
            + (12 if dtc <= 6 else (-15 if dtc >= 15 else 0)) + (12 if ztc >= 45 else (-18 if ztc < 35 else 0))
        )
        cb60 = (brk60 == 1) and (r10 <= 0.08) and (zt20 == 0) and (to <= 14.0)
        sq_d = (sc_o - (42 if dd20 <= 0.82 else (32 if dd20 <= 0.86 else (18 if dd20 <= 0.90 else (-40 if dd20 > 0.95 else 0))))
                - (18 if dd60 <= 0.76 else (10 if dd60 <= 0.82 else (-15 if dd60 > 0.92 else 0)))
                - (22 if (zt20 >= 1 and dd20 <= 0.86) else (-20 if (zt20 >= 1 and dd20 > 0.92) else 0))
                - (25 if pos20 <= 0.30 else (12 if pos20 <= 0.45 else (-35 if pos20 > 0.75 else 0))) + 24) if cb60 else sc_o
        bg = bool((not n_bad) and (18.0 <= mcap <= 220.0) and (to <= 20.0) and (not (zt20 >= 4 and pos20 > 0.38)) and (r.close <= 60.0))

        nh_arr.append(nh_c); nma_arr.append(n_ma); nearn_arr.append(n_earn); nbad_arr.append(n_bad)
        cb60_arr.append(int(cb60)); sq_arr.append(round(sq_d, 2)); base_g_arr.append(bg)
        ztc_arr.append(ztc); dtc_arr.append(dtc); sr_arr.append(sr); p5_arr.append(p5)
        thr_arr.append(255.0 if sr > 0.75 else 230.0)

    fb["notice_hard"] = nh_arr; fb["_n_ma"] = nma_arr; fb["_n_earn"] = nearn_arr; fb["notice_bad"] = nbad_arr
    fb["clean_brk60"] = cb60_arr; fb["s_q_base_dual"] = sq_arr; fb["_base_gate_ok"] = base_g_arr
    fb["mkt_zt_cnt"] = ztc_arr; fb["mkt_dt_cnt"] = dtc_arr; fb["mkt_seal_rate"] = sr_arr
    fb["mkt_promo_ma5"] = p5_arr; fb["tot_thr"] = thr_arr
    fb["gap_days"] = (pd.to_datetime(fb["d2_dt"]) - pd.to_datetime(fb["dt_str"])).dt.days
    return e12._attach_invariant_hist(fb, inv)

def _eval_hist_fast(
    fb_inv: pd.DataFrame,
    inv: dict[str, Any],
    tr12: dict[str, Any],
    cal_5y: list[str],
    s42_keys: set[tuple[str, str]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build tr12-dependent 1to2 features on precomputed fb_inv, score V20, and simulate Hist trades."""
    st5 = tr12["stock_theme_5y"]
    pwh = tr12["pioneer_word_history"]
    def_ti = e12._default_ti()

    rows_meta = []
    for c6, d1, nh_c, n_ma, n_earn, bg in zip(
        fb_inv["c6"], fb_inv["dt_str"], fb_inv["notice_hard"],
        fb_inv["_n_ma"], fb_inv["_n_earn"], fb_inv["_base_gate_ok"],
    ):
        ti = st5.get((d1, c6)) or def_ti
        is_st = ("ST" in ti["name"].upper()) or ("退" in ti["name"])
        is_ma_f = bool(ti["is_ma"] or n_ma)
        is_earn_f = bool(ti["is_earn"] or n_earn)
        rk_c, p_sz = ti["rk_c"], ti["p_sz"]
        sp_d = (
            (28 if rk_c == 1 else (16 if rk_c == 2 else (8 if rk_c == 3 else 0)))
            + (18 if p_sz >= 4 else (10 if p_sz >= 2 else -15))
            + (12 if ti["has_new"] else 0) + (8 if ti["own_new"] else 0) + (10 if ti["spark"] > 0 else 0)
            + (18 if nh_c else 0) + (18 if is_ma_f else 0) + (12 if ti["is_tech_c"] else 0)
            + (12 if ti["gap_c"] >= 20.0 else 0)
            + float(np.clip((ti["t_score_c"] - 100.0) * 0.25, 0.0, 25.0))
            + float(np.clip((ti["s_elo"] - 100.0) * 0.35, -10.0, 18.0))
        )
        is_pio = False
        for m in PIONEER_RE.finditer(f"{ti.get('r_short', '')} {ti.get('name', '')}"):
            w = norm_term(m.group(0))
            if w in pwh and (1 <= sum(1 for ds in pwh[w] if ds <= d1) <= 3):
                is_pio = True
                break
        rows_meta.append({
            "name": ti["name"], "plate": ti["plate"], "r_short": ti["r_short"],
            "p_elo": ti["p_elo"], "s_elo": ti["s_elo"], "p_sz": p_sz,
            "has_new_term": ti["has_new"], "own_new_term": ti["own_new"], "spark_bonus": ti["spark"],
            "is_ma": is_ma_f, "gate_ok": bool(bg and (not is_st) and (not is_earn_f)),
            "s_prior_dual": round(sp_d, 2), "has_2b_lead": ti.get("has_2b_lead", False),
            "is_pioneer_word": is_pio, "is_event_basket": ti["is_event_basket"],
            "is_broad_ind": ti["is_broad_ind"], "sub_cluster_cnt": ti["sub_cluster_cnt"],
            "is_dying_pulse": ti["is_dying_pulse"],
        })

    hf = pd.concat([fb_inv, pd.DataFrame(rows_meta, index=fb_inv.index)], axis=1)
    hf = e12.u12.compute_purifier_auction_scores_pit(hf)
    hf = e12._score_hist_v20(hf, tr12, inv["fb20_dates"])

    m5y = (hf["d2_dt"] >= "2021-11-15") & (hf["d2_dt"] <= inv["end_dt"])
    h5 = hf[m5y]
    funnel = {
        "fb_5y_n": int(len(h5)),
        "psz_1": int((h5["p_sz"] == 1).sum()),
        "psz_2_3": int(((h5["p_sz"] >= 2) & (h5["p_sz"] <= 3)).sum()),
        "psz_4_7": int(((h5["p_sz"] >= 4) & (h5["p_sz"] <= 7)).sum()),
        "psz_8_35": int(((h5["p_sz"] >= 8) & (h5["p_sz"] <= 35)).sum()),
        "psz_gt35": int((h5["p_sz"] > 35).sum()),
        "qita_n": int((h5["plate"] == "其他").sum()),
        "pass_l1_n": int(h5["pass_l1"].sum()),
        "pass_l2_n": int(h5["pass_l2"].sum()),
        "pass_l3_n": int(h5["pass_l3"].sum()),
        "pass_nd_n": int(h5["pass_nd"].sum()),
        "pass_ac_n": int(h5["pass_ac"].sum()),
        "pass_v20_n": int(h5["pass_v20"].sum()),
    }

    pass_df = hf[m5y & hf["pass_v20"]].copy().reset_index(drop=True)
    need_pairs = set()
    for r in pass_df.itertuples(index=False):
        if (str(r.d2_dt), str(r.c6).zfill(6)) not in s42_keys:
            idx2 = inv["dt_to_idx"].get(str(r.d2_dt), -1)
            if idx2 >= 0:
                for off in range(0, 6):
                    if idx2 + off < len(inv["all_dts"]):
                        need_pairs.add((str(r.c6).zfill(6), inv["all_dts"][idx2 + off]))
    if need_pairs:
        e12._load_extra_5m_into(inv["bars_5m_map"], need_pairs, inv["end_dt"])

    sim_fn = e12.u12.make_trade_sim(inv["ctx_sim"], use_m1_d3_exempt=True)
    by_c, dmap, adj_map = inv["by_c"], inv["dmap"], inv["adj_close_map"]
    d2i = {d: i for i, d in enumerate(cal_5y)}
    rows = []
    for row in pass_df.itertuples(index=False):
        rdict = row._asdict()
        d2, c6 = str(row.d2_dt), str(row.c6).zfill(6)
        sv_off = float(row.sv_v20) - float(row.score_active)
        tr = sim_fn(rdict)
        if tr is None:
            rows.append({
                "dt": d2, "exit_dt": d2, "buy_hhmm": 1130, "exit_hhmm": 1130, "c6": c6,
                "name": str(row.name), "plate": str(row.plate), "r_short": str(row.r_short),
                "p_sz": int(row.p_sz), "rk_theme": float(row.rk_theme) if pd.notna(row.rk_theme) else 99.0,
                "true_buy_rk": float(row.true_buy_rk), "sp_v": float(row.sp_v), "score": float(row.score_active),
                "_sc_use": float(row.score_active), "thr_eff": float(row.thr_vec),
                "net_ret_030": 0.0, "net_ret_080": 0.0, "net_ret_120": 0.0, "mtm_pairs_030": [[d2, 1.0]],
                "sort_key_extra": (sv_off, 0.0), "open_pct": float(row.d2_o_pct),
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": True,
                "buy_price": 0.0, "exit_price": 0.0, "xq_pre": int(row.xq_pre_d2),
            })
            continue
        e_dt, e_hhmm, b_px, e_px, e_open = str(tr["exit_date"]), int(tr["exit_hhmm"]), float(tr["buy_price"]), float(tr["exit_price"]), bool(tr["exit_at_open"])
        eb = dmap.get((c6, e_dt))
        if eb is not None and e_hhmm >= 1455 and bool(eb.is_dt_exact):
            gc_df = by_c[c6]
            hits = gc_df.index[gc_df["dt_str"] == e_dt]
            if len(hits) > 0:
                k = int(hits[0]) + 1
                while k < len(gc_df) - 1 and bool(gc_df.loc[k, "is_yz_dt_exact"]):
                    k += 1
                nb = gc_df.loc[k]
                e_dt, e_hhmm, e_px, e_open = str(nb.dt_str), 925, round(float(nb.open), 2), True
        bb, eb2 = dmap.get((c6, d2)), dmap.get((c6, e_dt))
        adj_r = (float(eb2.adjf) / float(bb.adjf)) if (bb is not None and eb2 is not None and bb.adjf > 0) else 1.0
        r20 = round((e_px / b_px) * adj_r * (1.0 - 0.0020) - 1.0, 4)
        r30 = (1.0 + r20) / 0.9980 * 0.9970 - 1.0
        r80 = (1.0 + r20) / 0.9980 * 0.9920 - 1.0
        r120 = (1.0 + r20) / 0.9980 * 0.9880 - 1.0
        pairs30 = e12._build_mtm_030(c6, d2, e_dt, b_px, r30, adj_map, cal_5y, d2i)
        rows.append({
            "dt": d2, "exit_dt": e_dt, "buy_hhmm": int(tr["buy_hhmm"]), "exit_hhmm": e_hhmm, "c6": c6,
            "name": str(row.name), "plate": str(row.plate), "r_short": str(row.r_short),
            "p_sz": int(row.p_sz), "rk_theme": float(row.rk_theme) if pd.notna(row.rk_theme) else 99.0,
            "true_buy_rk": float(row.true_buy_rk), "sp_v": float(row.sp_v), "score": float(row.score_active),
            "_sc_use": float(row.score_active), "thr_eff": float(row.thr_vec),
            "net_ret_030": float(r30), "net_ret_080": float(r80), "net_ret_120": float(r120),
            "mtm_pairs_030": pairs30, "sort_key_extra": (sv_off, 0.0), "open_pct": float(row.d2_o_pct),
            "exit_at_open": e_open, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
            "buy_price": float(b_px), "exit_price": float(e_px), "xq_pre": int(row.xq_pre_d2),
        })
    funnel["pass_trig_n"] = sum(1 for r in rows if not r["is_untrig"])
    return pd.DataFrame(rows), funnel

def _prepare_tf_ctx(p_trib: dict[str, Any], tf_030: dict, tf_080: dict) -> dict[str, Any]:
    """Load all KPL-invariant 16-day True Future (2026-11-12..12-03) raw caches once."""
    sig = json.loads((e12.AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = e12.AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])].copy()
    q_by_bdt = {d["buy_date"]: e12.rh.build_q_map_for_date(pq[pq["date"] == d["buy_date"]], d["buy_date"]) for d in sig}
    c1_by_sdt = {d["sig_date"]: json.loads((tmp / f"day_{d['sig_date']}" / "1to2_premarket_cache.json").read_text(encoding="utf-8")) for d in sig}
    all_codes = {str(c["c6"]).zfill(6) for c1 in c1_by_sdt.values() for c in c1.get("candidates", [])}
    ntf_map = e12._load_tf_notice_flags(all_codes, "2026-12-03")
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("1to2", [])}
    cache_sim = spl._build_tf_sim_context(p_trib, set())
    del pq
    gc.collect()
    return {
        "sig": sig, "q_by_bdt": q_by_bdt, "c1_by_sdt": c1_by_sdt, "ntf_map": ntf_map,
        "tf30_12": tf30_12, "tf80_12": tf80_12, "cache_sim": cache_sim,
        "cal_set": set(p_trib["tf_data_full"]["cal_w"]), "p_trib": p_trib,
    }


def _eval_tf_fast(tr12: dict[str, Any], tf_ctx: dict[str, Any]) -> pd.DataFrame:
    """Re-score all 16 TF days under tr12 using df1['passed_base'] (consistent with Hist & S4.2)."""
    rows_12, need_sim = [], set()
    tf30_12, tf80_12 = tf_ctx["tf30_12"], tf_ctx["tf80_12"]
    for d in tf_ctx["sig"]:
        bdt, sdt = d["buy_date"], d["sig_date"]
        c1 = e12._retag_1to2_tf_cache(tf_ctx["c1_by_sdt"][sdt], tr12, tf_ctx["ntf_map"])
        thr1 = float(c1.get("mkt_sentiment", {}).get("tot_thr", 304.8))
        df1, _ = e12.f12.evaluate_1to2_v19_df(c1, tf_ctx["q_by_bdt"][bdt], mock_map={})
        if df1.empty:
            continue
        for r in df1[df1["passed_base"].astype(bool)].to_dict("records"):
            c6 = str(r["c6"]).zfill(6)
            if (bdt, c6) not in tf30_12:
                need_sim.add(c6)
            rows_12.append({
                "dt": bdt, "c6": c6, "name": str(r.get("name", c6)), "plate": str(r.get("plate", "")),
                "r_short": str(r.get("r_short", "")), "p_sz": int(r.get("p_sz", 1)),
                "rk_theme": float(r.get("rk_theme", 99.0)), "true_buy_rk": float(r.get("true_buy_rk", 99.0)),
                "sp_v": float(r.get("s_prior_wk", 0.0)), "score": float(r["tot_v18"]), "thr_eff": thr1,
                "sv_off": float(r["rank_sv"]) - float(r["tot_v18"]), "open_pct": float(r["o_pct"]),
                "trig_p": float(r["trig_p"]), "is_direct": bool(r["is_direct_open"]),
                "xq_pre": float(r.get("xq_cnt_pre", 0.0) or 0.0),
            })
    if not rows_12:
        return pd.DataFrame()
    missing_c = need_sim - set(tf_ctx["cache_sim"]["daily_by_code"].keys())
    if missing_c:
        extra_ctx = spl._build_tf_sim_context(tf_ctx["p_trib"], missing_c)
        tf_ctx["cache_sim"]["daily_by_code"].update(extra_ctx["daily_by_code"])
        tf_ctx["cache_sim"]["b1m"].update(extra_ctx["b1m"])
        tf_ctx["cache_sim"]["b5m"].update(extra_ctx["b5m"])
    cache_sim = tf_ctx["cache_sim"]
    dc_map = cache_sim["daily_by_code"]
    out = []
    for r in rows_12:
        key = (r["dt"], r["c6"])
        if key in tf30_12:
            t3 = tf30_12[key]
            r30 = float(t3["net_ret"])
            r80 = tf80_12.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            r120 = (1.0 + r30) / 0.997 * 0.988 - 1.0
            pairs30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            un_f = bool(t3.get("is_untrig", False))
            out.append({
                "dt": r["dt"], "exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]),
                "exit_hhmm": int(t3["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "plate": r["plate"],
                "r_short": r["r_short"], "p_sz": r["p_sz"], "rk_theme": r["rk_theme"],
                "true_buy_rk": r["true_buy_rk"], "sp_v": r["sp_v"], "score": r["score"], "_sc_use": r["score"],
                "thr_eff": r["thr_eff"], "net_ret_030": r30, "net_ret_080": r80, "net_ret_120": r120,
                "mtm_pairs_030": pairs30, "sort_key_extra": (r["sv_off"], 0.0), "open_pct": r["open_pct"],
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": un_f,
                "buy_price": float(t3.get("buy_price", 0.0)), "exit_price": float(t3.get("exit_price", 0.0)),
                "xq_pre": int(r["xq_pre"]),
            })
        else:
            dc = dc_map.get(r["c6"])
            if dc is None or r["dt"] not in dc["d2i"]:
                continue
            b0 = dc["d2i"][r["dt"]]
            bh, bpx, untr = 925, float(dc["open_raw"][b0]), False
            if not r["is_direct"]:
                arr_b = cache_sim["b1m"].get(key) if key in cache_sim["b1m"] else cache_sim["b5m"].get(key)
                filled = False
                if arr_b is not None:
                    for rb in arr_b:
                        if int(rb[0]) > 1130:
                            break
                        if float(rb[2]) >= r["trig_p"] - 1e-4:
                            bh, bpx, filled = int(rb[0]), min(float(dc["zt_px"][b0]), max(float(rb[1]), r["trig_p"])), True
                            break
                if not filled:
                    untr = True
            if untr:
                out.append({
                    "dt": r["dt"], "exit_dt": r["dt"], "buy_hhmm": 1130, "exit_hhmm": 1130, "c6": r["c6"],
                    "name": r["name"], "plate": r["plate"], "r_short": r["r_short"], "p_sz": r["p_sz"],
                    "rk_theme": r["rk_theme"], "true_buy_rk": r["true_buy_rk"], "sp_v": r["sp_v"], "score": r["score"],
                    "_sc_use": r["score"], "thr_eff": r["thr_eff"], "net_ret_030": 0.0, "net_ret_080": 0.0,
                    "net_ret_120": 0.0, "mtm_pairs_030": [[r["dt"], 1.0]], "sort_key_extra": (r["sv_off"], 0.0),
                    "open_pct": r["open_pct"], "exit_at_open": False, "b_open_h": False, "is_cb_loss": False,
                    "is_untrig": True, "buy_price": 0.0, "exit_price": 0.0, "xq_pre": int(r["xq_pre"]),
                })
                continue
            s30, s80 = spl._sim_tf_one("1to2", r["dt"], r["c6"], r["name"], r["score"], r["open_pct"] * 100.0, bh, bpx, r["xq_pre"], cache_sim, tf_ctx["cal_set"])
            r30, r80 = float(s30["net_ret"]), float(s80["net_ret"])
            r120 = (1.0 + r30) / 0.997 * 0.988 - 1.0
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            out.append({
                "dt": r["dt"], "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]),
                "exit_hhmm": int(s30["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "plate": r["plate"],
                "r_short": r["r_short"], "p_sz": r["p_sz"], "rk_theme": r["rk_theme"],
                "true_buy_rk": r["true_buy_rk"], "sp_v": r["sp_v"], "score": r["score"], "_sc_use": r["score"],
                "thr_eff": r["thr_eff"], "net_ret_030": r30, "net_ret_080": r80, "net_ret_120": r120,
                "mtm_pairs_030": p30, "sort_key_extra": (r["sv_off"], 0.0), "open_pct": r["open_pct"],
                "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
                "buy_price": float(bpx), "exit_price": float(s30.get("exit_price", 0.0)), "xq_pre": int(r["xq_pre"]),
            })
    return pd.DataFrame(out)

def _compute_arm_diff(base_pool: pd.DataFrame, arm_pool: pd.DataFrame, base_pick: pd.DataFrame, arm_pick: pd.DataFrame) -> dict[str, Any]:
    def _to_map(df: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
        if df.empty:
            return {}
        return {(str(r["dt"]), str(r["c6"]).zfill(6)): r for r in df.to_dict("records")}

    def _pack(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "dt": str(r["dt"]), "c6": str(r["c6"]).zfill(6), "name": str(r["name"]),
            "plate": str(r.get("plate", "")), "p_sz": int(r.get("p_sz", 0)),
            "rk_theme": float(r.get("rk_theme", 99.0)), "score": round(float(r.get("score", 0.0)), 1),
            "ret80_pct": round(float(r.get("net_ret_080", 0.0)) * 100.0, 2),
        }

    bm, am = _to_map(base_pool), _to_map(arm_pool)
    bk, ak = set(bm.keys()), set(am.keys())
    pm, qm = _to_map(base_pick), _to_map(arm_pick)
    pk, qk = set(pm.keys()), set(qm.keys())

    b_by_dt = {str(r["dt"]): str(r["c6"]).zfill(6) for r in base_pick.to_dict("records")} if not base_pick.empty else {}
    a_by_dt = {str(r["dt"]): str(r["c6"]).zfill(6) for r in arm_pick.to_dict("records")} if not arm_pick.empty else {}
    same_dt_same_stk = sum(1 for d, c in b_by_dt.items() if a_by_dt.get(d) == c)

    dropped_pick = [_pack(pm[k]) for k in sorted(pk - qk)]
    added_pick = [_pack(qm[k]) for k in sorted(qk - pk)]
    plate_top = Counter(str(r.get("plate", "")) for r in arm_pick.to_dict("records")).most_common(12) if not arm_pick.empty else []

    return {
        "pool_base_n": len(bk), "pool_arm_n": len(ak), "pool_kept_n": len(bk & ak),
        "pool_jaccard_pct": round(len(bk & ak) / max(1, len(bk | ak)) * 100.0, 2),
        "pick_base_n": len(pk), "pick_arm_n": len(qk), "pick_kept_n": len(pk & qk),
        "pick_jaccard_pct": round(len(pk & qk) / max(1, len(pk | qk)) * 100.0, 2),
        "same_day_exact_pick_pct": round(same_dt_same_stk / max(1, len(b_by_dt)) * 100.0, 2),
        "dropped_pick_cnt": len(dropped_pick), "added_pick_cnt": len(added_pick),
        "dropped_pick_sample": dropped_pick[:15], "added_pick_sample": added_pick[:15],
        "top_plates_picked": plate_top,
    }


def main() -> None:
    t0 = time.time()
    print("[Step1-1to2] Loading S4.2 metadata & TF precomp...", flush=True)
    s42 = pickle.load(open(c7.S42_BUNDLE_PKL, "rb"))
    cal, c300 = list(s42["cal"]), np.asarray(s42["c300"], dtype=float)
    cal_5y_v22 = list(s42["pools"]["1to2"]["cal_5y_v22"])
    s42_keys = {(str(r.dt), str(r.c6).zfill(6)) for r in s42["pools"]["1to2"]["df_5y"][["dt", "c6"]].itertuples(index=False)}
    del s42
    gc.collect()

    p_trib = pickle.load(open(c7.TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf_ctx = _prepare_tf_ctx(p_trib, tf_030, tf_080)
    # Keep tf_data_full inside tf_ctx["p_trib"] slim so extra code lookups work cleanly
    for k in list(p_trib.keys()):
        if k != "tf_data_full":
            del p_trib[k]
    gc.collect()

    print("[Step1-1to2] Preparing KPL-invariant 1to2 prices, notices, tape, IR, XQ, LHB...", flush=True)
    inv12 = e12.prepare_1to2_invariant("2026-11-11", "2026-11-16")
    df_u12_full = e12.u12.load_full_prices_pit("2026-12-03")[0]
    df_u12_slim = df_u12_full[["dt_str", "c6", "is_zt", "touch_zt", "is_yizi", "pct", "mcap", "is_2b_plus"]].copy()
    del df_u12_full
    if "df_d_u12" in inv12:
        del inv12["df_d_u12"]
    gc.collect()

    inv12["ctx_sim"] = {
        "all_dts": inv12["all_dts"], "dt_to_idx": inv12["dt_to_idx"], "price_lookup": inv12["price_lookup"],
        "amt_lookup": inv12["amt_lookup"], "tape_map": inv12["tape_map"], "xq_by_c6": inv12["xq_by_c6"],
        "bars_5m_map": inv12["bars_5m_map"],
    }
    fb_inv = _precompute_inv_fb(inv12)
    print(f"[Step1-1to2] Shared invariant ready in {time.time()-t0:.1f}s (fb_inv={len(fb_inv)} rows).", flush=True)

    csv_rows, funnels, diffs, pools_save = [], {}, {}, {}
    base_ev = None
    for arm_name, jsonl_path in ARMS:
        ta = time.time()
        tr12 = build_tracker_1to2_3to4(jsonl_path, df_u12_slim, "2026-12-03", include_empty_holidays=True)
        h12, funnel = _eval_hist_fast(fb_inv, inv12, tr12, cal_5y_v22, s42_keys)
        t12 = _eval_tf_fast(tr12, tf_ctx)
        pool_all = pd.concat([h12, t12], ignore_index=True)
        ev = eval_1to2_metrics(pool_all, cal, c300)
        del tr12
        gc.collect()

        if arm_name == "0_Baseline_KPL":
            e5 = ev["P5_5Y"]
            assert e5["n"] == 97 and abs(e5["nav30"] - 411.8513) < 1e-3, f"1to2 parity fail: {e5}"
            base_ev = ev
            print(f"  [PARITY PASS] 0_Baseline_KPL: 5Y n={e5['n']} nav30={e5['nav30']}x nav80={e5['nav80']}x nav120={e5['nav120']}x WR80={e5['wr80']}% DEW_avg80={e5['dew_avg80']}%", flush=True)
        else:
            e5 = ev["P5_5Y"]
            e26 = ev["P3_26_OOS"]
            print(f"  {arm_name:22s}: 5Y n={e5['n']:3d} WR={e5['wr80']:5.2f}% PLR={e5['plr80']:4.2f} 80x={e5['nav80']:7.2f}x 120x={e5['nav120']:7.2f}x MDD={e5['mdd80']:5.2f}% DEW={e5['dew_avg80']:+5.2f}% | 26OOS n={e26['n']:2d} 80x={e26['nav80']:5.2f}x ({time.time()-ta:.1f}s)", flush=True)

        funnels[arm_name] = funnel
        diffs[arm_name] = _compute_arm_diff(base_ev["_trig_pool"], ev["_trig_pool"], base_ev["_picked"], ev["_picked"])
        pools_save[arm_name] = pool_all
        for ep, _, _ in EPOCHS:
            csv_rows.append({"strategy": "1to2", "taxonomy": arm_name, "epoch": ep, **ev[ep]})

    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "step1_1to2_summary.csv", index=False)
    (OUT_DIR / "step1_1to2_trade_diffs.json").write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "funnels": funnels, "diffs_vs_baseline": diffs}, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_DIR / "_cache/s1_1to2_pools.pkl", "wb") as f:
        pickle.dump({"pools": pools_save, "cal": cal, "c300": c300}, f)
    print(f"[Step1-1to2 DONE in {time.time()-t0:.1f}s] Saved CSV, JSON, and _cache/s1_1to2_pools.pkl", flush=True)


if __name__ == "__main__":
    main()
