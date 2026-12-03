#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_final_mutual_and_fusion.py
================================
Module 4 Comprehensive Evaluation + Mutual Feeding + Merged Single-Slot Gate:
  1. All 7 Active V23.1 Strategies Audit (20cm, 3to4, 1to2, 2to3, high, 4to5, fangong):
     - Multi-stock collision ranking + gate filters (IS <= 2024-12-31 & blind OOS 2025-2026 + Y2026)
     - Parameter perturbation grids (>= 70% IS & OOS survival required for PASS)
     - CSI300 benchmark net excess & formal PASS / REJECT verdict per strategy
  2. Mutual Feeding Direction 2: F1 (20cm sealed ZT + LHB Inst >= 0.8yi):
     - 5Y Reconstructed (2021-2026, exact daily MTM vs CSI300) IS vs OOS + perturbation
     - Official 2026 CSV (n=173 incl 9 mtm1202) EW / S1 / Oct-Dec regime / Monthly Jan-Dec breakdown (Mar/Jul/Sep toxic audit!)
  3. Merged Single-Slot Verification (V23.1 Orig Base & U5_Full Intraday Sell Deepening):
     - Overlay / Re-selection test of PASS mainline enhancements inside V23.1 & U5_Full
     - 30bps & 80bps (+swap30) slippage stress, CSI300 net excess, paired perm p
     - Physical 2024-12-31 end-to-end truncation_drift == 0.0 proof
Saves: _cache/step3_results.json
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
V231_DIR = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
RD038_DIR = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126"
E3_R1_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e3_human_consensus"
E3_500_DIR = SIM / "backtests_astock/rd_500vec_20261203/e3_20cm_500vec"
ISE_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
FG_DIR = SIM / "backtests_astock/v22_fangong_scorecard_20261201"

for _p in (OUT_DIR, TEN_DIR, V231_DIR, RD038_DIR, E3_R1_DIR, E3_500_DIR, ISE_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import e3v3_loader  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import step2_scorecard_and_ablation as s2  # noqa: E402
import step3_v231_merged_verification as ise_m  # noqa: E402
import step4_v231_fusion_sim as v231_sim  # noqa: E402

e3v3_loader.CACHE_DIR = E3_R1_DIR / "_cache"

RD038_PKL = RD038_DIR / "_cache/rd038_master_cache.pkl"
RA_FULL_PKL = ISE_DIR / "_cache/research_assets_full.pkl"
RA_TRUNC_PKL = ISE_DIR / "_cache/research_assets_trunc2024.pkl"
V231_FEAT_FULL_PKL = V231_DIR / "_cache/pit_features_full.pkl"
V231_FEAT_TRUNC_PKL = V231_DIR / "_cache/pit_features_trunc2024.pkl"
F1_CSV = SIM / "backtests_astock/rd_native_monster_archetypes_20261203/trades_F1_20cm_ZT_Inst08.csv"
A_DAILY_PQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"


class MainlineFeatureLookup:
    """Strictly PIT lookup of daily_mainline_reflexivity_pit onto (sig_date, c6)."""

    def __init__(self, cutoff: str = "2026-12-02") -> None:
        tag = cutoff.replace("-", "")
        npz = np.load(CACHE_DIR / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
        self.cal = list(npz["cal"])
        self.d2i = {d: i for i, d in enumerate(self.cal)}
        self.codes = list(npz["codes"])
        self.c2j = {c: j for j, c in enumerate(self.codes)}
        self.sw2_list = list(npz["sw2_list"])
        self.sub_ids = list(npz["sub_ids"])
        self.stock_sw2 = npz["stock_sw2"]
        self.sub_mask = npz["sub_mask"]

        if cutoff == "2024-12-31":
            p_tr = pd.read_parquet(CACHE_DIR / "panel_pit_trunc2024.parquet")
            df_sc = s2.score_panel_all_tracks(p_tr)
        else:
            df_sc = pd.read_parquet(OUT_DIR / "daily_mainline_reflexivity_pit.parquet")
            df_sc = df_sc[df_sc["trade_date"] <= cutoff].copy()

        self.sw2_lu: dict[tuple[str, str], dict[str, Any]] = {}
        self.sub_lu: dict[tuple[str, str], dict[str, Any]] = {}
        for r in df_sc.to_dict("records"):
            key = (str(r["trade_date"]), str(r["theme_id"]))
            if r["theme_layer"] == "SW2":
                self.sw2_lu[key] = r
            else:
                self.sub_lu[key] = r

    def attach(self, df: pd.DataFrame, code_col: str = "c6", sig_col: str | None = "sig_date", buy_col: str = "buy_date") -> pd.DataFrame:
        rows = []
        cal, d2i, c2j = self.cal, self.d2i, self.c2j
        for r in df.itertuples(index=False):
            c6 = str(getattr(r, code_col)).split("|")[0].zfill(6)
            bdt = str(getattr(r, buy_col))[:10]
            sdt = str(getattr(r, sig_col))[:10] if (sig_col and hasattr(r, sig_col) and getattr(r, sig_col)) else ""
            if (not sdt) or (sdt >= bdt) or (sdt not in d2i):
                bi = bisect.bisect_left(cal, bdt) - 1
                sdt = cal[bi] if bi >= 0 else ""
            ti = d2i.get(sdt)
            j = c2j.get(c6)
            if ti is None or j is None:
                rows.append({
                    "ml_ok": 0, "sw2_t4": 50.0, "sw2_t2": 50.0, "sw2_brk": 0, "sw2_q": "Q0_Neutral",
                    "best_sub_t4": 50.0, "best_sub_t4_nobrk": 50.0, "best_sub_t2": 50.0, "best_sub_sp": 0.0,
                    "best_sub_brk": 0, "best_sub_bcn08": 0, "best_sub_bcn05": 0, "best_sub_q": "Q0_Neutral",
                    "best_sub_name": "", "all_q3_noise": 0, "any_q1_res": 0, "any_q4_bleed": 0,
                    "any_brk": 0, "any_bcn08": 0, "any_bcn05": 0,
                    "dual_t4": 50.0, "dual_t4_nobrk": 50.0, "dual_t2": 50.0,
                })
                continue

            sw2_i = int(self.stock_sw2[ti, j])
            sw2_nm = self.sw2_list[sw2_i] if sw2_i >= 0 else ""
            sw_r = self.sw2_lu.get((sdt, sw2_nm), {})
            sw_t4 = float(sw_r.get("score_track4_reflex", 50.0))
            sw_t4_nb = float(sw_r.get("score_t4_no_brk_pen", sw_t4))
            sw_t2 = float(sw_r.get("score_track2_money", 50.0))
            sw_brk = int(sw_r.get("F_spiral_break_alert", 0))
            sw_b08 = int(sw_r.get("F_beacon_20cm_08_cnt_2d", 0))
            sw_b05 = int(sw_r.get("F_beacon_20cm_05_cnt_2d", 0))
            sw_q = str(sw_r.get("quadrant", "Q0_Neutral"))

            mval = int(self.sub_mask[ti, j])
            sub_recs = []
            for si, tid in enumerate(self.sub_ids):
                if (mval >> si) & 1:
                    sr = self.sub_lu.get((sdt, tid))
                    if sr:
                        sub_recs.append(sr)
            if sub_recs:
                best_sr = max(sub_recs, key=lambda x: float(x["score_track4_reflex"]))
                best_sr_nb = max(sub_recs, key=lambda x: float(x["score_t4_no_brk_pen"]))
                bs_t4 = float(best_sr["score_track4_reflex"])
                bs_t4_nb = float(best_sr_nb["score_t4_no_brk_pen"])
                bs_t2 = float(max(x["score_track2_money"] for x in sub_recs))
                bs_sp = float(max(x["F_news_to_flow_spiral"] for x in sub_recs))
                bs_brk = int(best_sr["F_spiral_break_alert"])
                bs_b08 = int(max(x["F_beacon_20cm_08_cnt_2d"] for x in sub_recs))
                bs_b05 = int(max(x["F_beacon_20cm_05_cnt_2d"] for x in sub_recs))
                bs_q = str(best_sr["quadrant"])
                bs_nm = str(best_sr["theme_name"])
                all_q3 = int(all(x["quadrant"] == "Q3_EmptyNoise" for x in sub_recs))
                any_q1 = int(any(x["quadrant"] == "Q1_Resonance" for x in sub_recs))
                any_q4 = int(any(x["quadrant"] == "Q4_BleedSource" for x in sub_recs))
                any_brk = int(any(x["F_spiral_break_alert"] == 1 for x in sub_recs) or sw_brk == 1)
                any_b08 = int(bs_b08 >= 1 or sw_b08 >= 1)
                any_b05 = int(bs_b05 >= 1 or sw_b05 >= 1)
                dual_t4 = 0.65 * bs_t4 + 0.35 * sw_t4
                dual_t4_nb = 0.65 * bs_t4_nb + 0.35 * sw_t4_nb
                dual_t2 = 0.65 * bs_t2 + 0.35 * sw_t2
            else:
                bs_t4, bs_t4_nb, bs_t2, bs_sp = sw_t4, sw_t4_nb, sw_t2, float(sw_r.get("F_news_to_flow_spiral", 0.0))
                bs_brk, bs_b08, bs_b05, bs_q, bs_nm = sw_brk, sw_b08, sw_b05, sw_q, sw2_nm
                all_q3 = int(sw_q == "Q3_EmptyNoise")
                any_q1 = int(sw_q == "Q1_Resonance")
                any_q4 = int(sw_q == "Q4_BleedSource")
                any_brk = sw_brk
                any_b08 = int(sw_b08 >= 1)
                any_b05 = int(sw_b05 >= 1)
                dual_t4, dual_t4_nb, dual_t2 = sw_t4, sw_t4_nb, sw_t2

            rows.append({
                "ml_ok": 1, "sw2_t4": round(sw_t4, 2), "sw2_t2": round(sw_t2, 2), "sw2_brk": sw_brk, "sw2_q": sw_q,
                "best_sub_t4": round(bs_t4, 2), "best_sub_t4_nobrk": round(bs_t4_nb, 2), "best_sub_t2": round(bs_t2, 2),
                "best_sub_sp": round(bs_sp, 2), "best_sub_brk": bs_brk, "best_sub_bcn08": bs_b08, "best_sub_bcn05": bs_b05,
                "best_sub_q": bs_q, "best_sub_name": bs_nm, "all_q3_noise": all_q3, "any_q1_res": any_q1,
                "any_q4_bleed": any_q4, "any_brk": any_brk, "any_bcn08": any_b08, "any_bcn05": any_b05,
                "dual_t4": round(dual_t4, 2), "dual_t4_nobrk": round(dual_t4_nb, 2), "dual_t2": round(dual_t2, 2),
            })
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def load_csi300_map() -> tuple[list[str], dict[str, float]]:
    idx_j = json.loads(IDX_CACHE_JSON.read_text())
    sh300 = idx_j["sh000300"]
    dts = sorted(sh300.keys())
    ret_map = {dts[i]: sh300[dts[i]] / sh300[dts[i - 1]] - 1.0 for i in range(1, len(dts))}
    return dts, ret_map


def csi_cum_ret(c3_map: dict[str, float], cal_list: list[str], lo: str, hi: str) -> float:
    m = 1.0
    for d in cal_list:
        if lo <= d <= hi:
            m *= (1.0 + c3_map.get(d, 0.0))
    return float(m - 1.0)


def eval_1slot_with_csi(
    df: pd.DataFrame,
    rank_col: str,
    c3_map: dict[str, float],
    cal_list: list[str],
    lo: str,
    hi: str,
    ret_col: str = "net_ret_030",
    tie_cols: list[str] | None = None,
    strict_gt_exit: bool = True,
) -> dict[str, Any]:
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    c3_ret = csi_cum_ret(c3_map, cal_list, lo, hi)
    if sub.empty:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "mult": 1.0, "mdd": 0.0, "csi300_ret_pct": round(c3_ret * 100.0, 2), "excess_csi300_pp": round(-c3_ret * 100.0, 2)}
    tcols = tie_cols or ["c6"]
    srt = sub.sort_values(["buy_date", rank_col] + tcols, ascending=[True, False] + [True] * len(tcols), kind="mergesort")
    kept, free_ex = [], ""
    for bdt, grp in srt.groupby("buy_date", sort=True):
        if free_ex and ((bdt <= free_ex) if strict_gt_exit else (bdt < free_ex)):
            continue
        row = grp.iloc[0]
        kept.append(row)
        free_ex = str(row["exit_date"])[:10]
    kdf = pd.DataFrame(kept)
    r = kdf[ret_col].to_numpy(float)
    eq = np.cumprod(1.0 + r)
    pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
    mdd = float(np.max((pk - eq) / pk) * 100.0) if len(eq) else 0.0
    mult = float(eq[-1]) if len(eq) else 1.0
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "mean": round(float(r.mean() * 100.0), 2),
        "mult": round(mult, 4),
        "mdd": round(mdd, 1),
        "csi300_ret_pct": round(c3_ret * 100.0, 2),
        "excess_csi300_pp": round((mult - 1.0 - c3_ret) * 100.0, 2),
    }


def eval_multi_days_full(df: pd.DataFrame, base_col: str, new_col: str, ret_col: str = "net_ret_030", tie_cols: list[str] | None = None) -> dict[str, Any]:
    vc = df["buy_date"].value_counts()
    mdts = set(vc[vc >= 2].index)
    sub = df[df["buy_date"].isin(mdts)].copy()
    if sub.empty:
        return {"n_days": 0, "diffs": 0}
    tcols = tie_cols or ["c6"]
    b_top = sub.sort_values(["buy_date", base_col] + tcols, ascending=[True, False] + [True] * len(tcols), kind="mergesort").groupby("buy_date").head(1)
    n_top = sub.sort_values(["buy_date", new_col] + tcols, ascending=[True, False] + [True] * len(tcols), kind="mergesort").groupby("buy_date").head(1)

    def _sm(g: pd.DataFrame, lo: str, hi: str) -> dict[str, Any]:
        w = g[(g["buy_date"] >= lo) & (g["buy_date"] <= hi)]
        r = w[ret_col].to_numpy(float)
        if not len(r):
            return {"n": 0, "wr": 0.0, "mean": 0.0, "mult": 1.0}
        return {"n": int(len(r)), "wr": round(float((r > 0).mean() * 100.0), 1), "mean": round(float(r.mean() * 100.0), 2), "mult": round(float(np.prod(1.0 + r)), 4)}

    changed_rows = []
    bm = b_top.set_index("buy_date")
    nm = n_top.set_index("buy_date")
    for dt in sorted(bm.index):
        rb = bm.loc[dt]
        rn = nm.loc[dt]
        if str(rb["c6"]) != str(rn["c6"]):
            changed_rows.append({
                "buy_date": dt,
                "base_code": str(rb["c6"]), "base_name": str(rb.get("name", "")), "base_sc": round(float(rb[base_col]), 2), "base_ret_pct": round(float(rb[ret_col]) * 100.0, 2),
                "new_code": str(rn["c6"]), "new_name": str(rn.get("name", "")), "new_sc": round(float(rn[new_col]), 2), "new_ret_pct": round(float(rn[ret_col]) * 100.0, 2),
                "new_bcn08": int(rn.get("any_bcn08", 0)), "new_dual_t4": round(float(rn.get("dual_t4", 50.0)), 2),
            })

    return {
        "n_days": len(mdts),
        "diffs": len(changed_rows),
        "changed_days": changed_rows,
        "base": {"FULL": _sm(b_top, "2021-01-01", "2026-12-02"), "IS": _sm(b_top, "2021-01-01", "2024-12-31"), "OOS": _sm(b_top, "2025-01-01", "2026-12-02"), "Y26": _sm(b_top, "2026-01-01", "2026-12-02")},
        "new": {"FULL": _sm(n_top, "2021-01-01", "2026-12-02"), "IS": _sm(n_top, "2021-01-01", "2024-12-31"), "OOS": _sm(n_top, "2025-01-01", "2026-12-02"), "Y26": _sm(n_top, "2026-01-01", "2026-12-02")},
    }


def build_5y_f1_20cm_zt_inst08(ml: MainlineFeatureLookup) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Reconstruct 5Y (2021-2026) F1: 20cm sealed ZT + LHB Inst >= 0.8yi, D4_Close exit, 30bps, with exact daily MTM curves."""
    npz = np.load(CACHE_DIR / "stock_theme_pit_20261202.npz", allow_pickle=True)
    cal = list(npz["cal"])
    d2i = {d: i for i, d in enumerate(cal)}
    codes = list(npz["codes"])
    is_20 = npz["is_20"]
    is_zt = npz["is_zt"]
    inst_net = npz["lhb_inst_net_yi"]

    sig_t, sig_j = np.where(is_20[None, :] & is_zt & (inst_net >= 0.8))
    need_c6 = {codes[j] for j in sig_j}

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]
    p1 = ds.dataset(A_DAILY_PQ).scanner(columns=cols).to_table().to_pandas()
    p2 = ds.dataset(A_DELISTED_PQ).scanner(columns=cols).to_table().to_pandas() if A_DELISTED_PQ.exists() else pd.DataFrame()
    px_df = pd.concat([p1, p2], ignore_index=True)
    px_df["c6"] = px_df["ticker"].astype(str).str[:6]
    px_df = px_df[px_df["c6"].isin(need_c6) & px_df["ticker"].str.endswith((".SH", ".SZ")) & (px_df["close"] > 0)].copy()
    px_df["dt"] = pd.to_datetime(px_df["date"]).dt.strftime("%Y-%m-%d")
    px_df = px_df.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="first")
    by_c = {c6: g.reset_index(drop=True) for c6, g in px_df.groupby("c6")}

    rows = []
    for t_s, j_s in zip(sig_t, sig_j):
        sdt = cal[t_s]
        c6 = codes[j_s]
        g = by_c.get(c6)
        if g is None:
            continue
        idxs = g.index[g["dt"] == sdt].tolist()
        if not idxs:
            continue
        si = idxs[0]
        if si + 1 >= len(g):
            continue
        ei = si + 1
        r_in = g.iloc[ei]
        if float(r_in["volume"]) <= 0 or float(r_in["open"]) <= 0:
            continue
        prev_c = float(g.iloc[si]["adj_close"])
        adj_f_in = float(r_in["adj_close"]) / float(r_in["close"])
        op_adj = float(r_in["open"]) * adj_f_in
        hi_adj = float(r_in["high"]) * adj_f_in
        lo_adj = float(r_in["low"]) * adj_f_in
        op_pct = op_adj / prev_c - 1.0
        if (abs(hi_adj - lo_adj) <= max(hi_adj * 1e-4, 1e-4)) and abs(op_pct) >= 0.195:
            continue
        tgt = ei + 3  # D4_Close (D1 = entry_date)
        if tgt >= len(g):
            # Mark-to-market at last available day if still open near 2026-12-02
            k = len(g) - 1
            if k <= ei:
                continue
            px_out = float(g.iloc[k]["adj_close"])
            ex_dt = str(g.iloc[k]["dt"])
        else:
            k = tgt
            while k < len(g):
                rk = g.iloc[k]
                pk = float(g.iloc[k - 1]["adj_close"])
                if float(rk["volume"]) > 0 and (float(rk["adj_close"]) / pk - 1.0 > -0.195):
                    px_out = float(rk["adj_close"])
                    ex_dt = str(rk["dt"])
                    break
                k += 1
            else:
                continue

        # Build exact daily MTM multiplier pairs (buy at entry open, sell at exit close)
        segs = []
        p_prev = op_adj
        for kk in range(ei, k + 1):
            p_cur = float(g.iloc[kk]["adj_close"]) if kk < k else px_out
            m = p_cur / p_prev
            if kk == ei:
                m *= (1.0 - 0.0015)
            if kk == k:
                m *= (1.0 - 0.0015)
            segs.append((str(g.iloc[kk]["dt"]), float(m)))
            p_prev = p_cur
        net030 = np.prod([m for _, m in segs]) - 1.0
        rows.append({
            "c6": c6, "sig_date": sdt, "buy_date": str(r_in["dt"]), "exit_date": ex_dt,
            "inst_net_yi": round(float(inst_net[t_s, j_s]), 3),
            "op_pct": round(op_pct, 4), "net_ret_030": round(float(net030), 6),
            "segs_json": json.dumps(segs),
        })
    f1_5y = pd.DataFrame(rows).sort_values(["buy_date", "inst_net_yi"], ascending=[True, False]).reset_index(drop=True)
    return ml.attach(f1_5y, code_col="c6", sig_col="sig_date", buy_col="buy_date"), {"cal": cal, "d2i": d2i}


def eval_f1_daily_1slot(df: pd.DataFrame, cal: list[str], c3_map: dict[str, float], rank_col: str, lo: str, hi: str) -> dict[str, Any]:
    sub = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
    cal_w = [d for d in cal if lo <= d <= hi]
    d2i_w = {d: i for i, d in enumerate(cal_w)}
    c3_arr = np.array([c3_map.get(d, 0.0) for d in cal_w], dtype=np.float64)
    c3_cum = float(np.prod(1.0 + c3_arr) - 1.0)
    if sub.empty or not cal_w:
        return {"n": 0, "wr": 0.0, "mean": 0.0, "mult": 1.0, "mdd": 0.0, "sharpe": 0.0, "calmar": 0.0, "csi300_ret_pct": round(c3_cum * 100.0, 2), "excess_csi300_pp": round(-c3_cum * 100.0, 2)}

    srt = sub.sort_values(["buy_date", rank_col, "c6"], ascending=[True, False, True], kind="mergesort")
    kept, free_ex = [], ""
    dr = np.zeros(len(cal_w), dtype=np.float64)
    for bdt, grp in srt.groupby("buy_date", sort=True):
        if free_ex and bdt <= free_ex:
            continue
        row = grp.iloc[0]
        kept.append(row)
        free_ex = str(row["exit_date"])[:10]
        if "segs_json" in row and pd.notna(row["segs_json"]):
            for dt_s, m in json.loads(row["segs_json"]):
                idx = d2i_w.get(dt_s)
                if idx is not None:
                    dr[idx] = (1.0 + dr[idx]) * float(m) - 1.0

    r = np.array([float(x["net_ret_030"]) for x in kept], dtype=np.float64)
    if "segs_json" in kept[0]:
        eq = np.cumprod(1.0 + dr)
        pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
        mdd = float(np.max((pk - eq) / pk) * 100.0)
        mult = float(eq[-1])
        ann_ret = mult ** (242.0 / max(len(dr), 1)) - 1.0
        sh = float(dr.mean() / max(dr.std(ddof=1), 1e-9) * np.sqrt(242.0))
        calmar = float((ann_ret * 100.0) / max(mdd, 0.1))
    else:
        eq = np.cumprod(1.0 + r)
        pk = np.maximum.accumulate(np.r_[1.0, eq])[1:]
        mdd = float(np.max((pk - eq) / pk) * 100.0)
        mult = float(eq[-1])
        sh = 0.0
        calmar = 0.0
    return {
        "n": int(len(r)),
        "wr": round(float((r > 0).mean() * 100.0), 1),
        "mean": round(float(r.mean() * 100.0), 2),
        "mult": round(mult, 4),
        "mdd": round(mdd, 1),
        "sharpe": round(sh, 2),
        "calmar": round(calmar, 2),
        "csi300_ret_pct": round(c3_cum * 100.0, 2),
        "excess_csi300_pp": round((mult - 1.0 - c3_cum) * 100.0, 2),
    }


def apply_20cm_score_mod_to_v231(
    c: dict[str, Any],
    vp_in: dict[str, Any],
    ml: MainlineFeatureLookup,
    bcn08_bonus: float = 5.0,
    use_u5_exit: bool = True,
    fees: tuple[str, ...] = ("030", "050", "080"),
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Re-select V23.1 20cm single-slot pool (on elig_pools['20cm'] with score_v231 >= 80)
    applying `bcn08_bonus * any_bcn08` tie-breaker on `orig/stack_c50` base score,
    with either V23.1 base exit or U5_Full trail_1315 exit, returning modified pools dict.
    """
    e20 = c["elig_pools"]["20cm"].copy()
    e20["c6"] = e20["code"].astype(str).str.zfill(6)
    e20["buy_date"] = e20["buy_date"].astype(str).str[:10]
    e20["sig_date"] = e20["sig_date"].astype(str).str[:10]
    e20 = e20[e20["score_v231"].astype(float) >= 80.0].copy()
    e20_ml = ml.attach(e20, code_col="c6", sig_col="sig_date", buy_col="buy_date")
    # Exact V23.1 sc_base: orig_score before 2023-01-03 else stack_c50
    e20_ml["sc_base_v231"] = np.where(
        e20_ml["buy_date"] < "2023-01-03",
        e20_ml["orig_score"].astype(float),
        e20_ml["stack_c50"].astype(float),
    )
    e20_ml["sc_sort"] = e20_ml["sc_base_v231"] + bcn08_bonus * e20_ml["any_bcn08"].astype(float)

    cal_set = set(c["cal_5y"])
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}} if use_u5_exit else {}

    pools_by_fee = {}
    sl_030 = pd.DataFrame()
    for fm in fees:
        fee_rt = float(fm) / 10000.0
        b_blk = vp_in["pools_by_fee"][fm]
        p6 = b_blk["pool6"].copy()
        p6_keep = p6[p6["strategy"] != "20cm"].copy()
        p6_cols = list(p6.columns)

        recs = []
        for src in e20_ml.to_dict("records"):
            res = ise.sim_trade_causal(src, "20cm", c, r_20_tr, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=True)
            res["tier"] = "20cm_S(>=82)"
            res["score"] = float(src["sc_sort"])
            res["is_untrig"] = False
            recs.append(res)
        raw_df = pd.DataFrame(recs)
        srt = raw_df.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True], kind="mergesort")
        taken, fd = [], ""
        for r_d in srt.to_dict("records"):
            if (not fd) or (str(r_d["buy_date"])[:10] > fd):
                taken.append(r_d)
                fd = str(r_d["exit_date"])[:10]
        sl_df = pd.DataFrame(taken)[p6_cols]
        if fm == "030":
            sl_030 = sl_df.copy()

        pools_by_fee[fm] = {
            "pool6": pd.concat([p6_keep, sl_df], ignore_index=True),
            "ut_df": b_blk["ut_df"].copy(),
            "ep45": b_blk["ep45"].copy(),
            "fangong": b_blk["fangong"].copy(),
        }
    return {"cal_5y": vp_in["cal_5y"], "pools_by_fee": pools_by_fee}, sl_030


def apply_fangong_mod_to_v231(
    c: dict[str, Any],
    vp_in: dict[str, Any],
    feat_fg: pd.DataFrame,
    d_e3: dict[str, Any],
    ml: MainlineFeatureLookup,
    k_fg: float = 0.05,
    fees: tuple[str, ...] = ("030", "050", "080"),
) -> dict[str, Any]:
    """Rebuild Tape17 fangong waves with `rk_score = M4 + delta_thm + k_fg * (dual_t4 - 50)`."""
    w2 = pd.read_parquet(FG_DIR / "data/w2_winner_scores.parquet")
    max_dt = c["cal_5y"][-1]
    sub = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_tape17"])].copy()
    sub["t0_date"] = sub["t0_date"].astype(str).str[:10]
    sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
    sub["c6"] = sub["code6"].astype(str).str.zfill(6)
    sub = sub[sub["buy_date"] <= max_dt].drop_duplicates(["t0_date", "c6"]).copy()

    f_sub = feat_fg[feat_fg["in_tape17"]][["t0_date", "c6", "delta_thm"]].drop_duplicates(["t0_date", "c6"])
    sub = sub.merge(f_sub, on=["t0_date", "c6"], how="left")
    sub["delta_thm"] = sub["delta_thm"].fillna(0.0)
    sub = ml.attach(sub, code_col="c6", sig_col="t0_date", buy_col="buy_date")
    sub["rk_score"] = sub["M4_PureTape_Integer"].astype(float) + sub["delta_thm"].astype(float) + k_fg * (sub["dual_t4"].astype(float) - 50.0)

    dates = [str(x)[:10] for x in d_e3["dates"]]
    d2i = d_e3["d2i"]
    c2j = d_e3["c2j"]
    max_ti = d2i[max_dt] if max_dt in d2i else (len(dates) - 1)

    pools_by_fee = {}
    for fm in fees:
        fee_rt = float(fm) / 10000.0
        b_blk = vp_in["pools_by_fee"][fm]
        rows = []
        for t0 in v231_sim.EXPECTED_TAPE17:
            g = sub[sub["t0_date"] == t0].copy()
            if g.empty:
                continue
            bdt = str(g["buy_date"].iloc[0])
            if bdt > max_dt or bdt not in d2i:
                continue
            i1 = d2i[bdt]
            g["j"] = g["c6"].map(c2j)
            g = g[g["j"].notna()].copy()
            if g.empty:
                continue
            jj = g["j"].astype(int).to_numpy()
            ao1, pac1 = d_e3["adj_open"][i1, jj], d_e3["prev_adj_c"][i1, jj]
            ah1, al1 = d_e3["adj_high"][i1, jj], d_e3["adj_low"][i1, jj]
            op_r = ao1 / pac1 - 1.0
            is20 = d_e3["is_20_mat"][i1, jj]
            is30 = d_e3["is_30_mat"][0, jj]
            st = d_e3["is_st"][i1, jj]
            lim = np.where(is30, 0.30, np.where(is20, 0.20, np.where(st, 0.05, 0.10)))
            one_zt = (np.abs(ah1 - al1) <= np.maximum(ah1 * 1e-4, 1e-4)) & (op_r >= lim - 0.003)
            ok = d_e3["has_trade"][i1, jj] & (~st) & (~one_zt) & np.isfinite(op_r) & (op_r < lim - 0.003) & (op_r >= -0.08) & (op_r <= 0.08) & (ao1 > 0)
            g = g[ok].sort_values(["rk_score", "ticker"], ascending=[False, True], kind="mergesort").head(3)
            if g.empty:
                continue

            legs = []
            for r in g.itertuples(index=False):
                j = int(r.j)
                c6 = str(r.c6).zfill(6)
                p_in = float(d_e3["adj_open"][i1, j])
                t_tgt = min(i1 + 5, max_ti)
                ei = None
                for tk in range(t_tgt, min(t_tgt + 10, max_ti + 1)):
                    if not d_e3["has_trade"][tk, j]:
                        continue
                    pac_tk = float(d_e3["prev_adj_c"][tk, j])
                    ac_tk = float(d_e3["adj_close"][tk, j])
                    lim_tk = 0.30 if d_e3["is_30_mat"][0, j] else (0.20 if d_e3["is_20_mat"][tk, j] else (0.05 if d_e3["is_st"][tk, j] else 0.10))
                    if pac_tk > 0 and ac_tk > 0 and (ac_tk / pac_tk - 1.0) > (-lim_tk + 0.0025):
                        ei = tk
                        break
                if ei is None:
                    for tk in range(max_ti, i1, -1):
                        if d_e3["has_trade"][tk, j] and np.isfinite(d_e3["adj_close"][tk, j]) and d_e3["adj_close"][tk, j] > 0:
                            ei = tk
                            break
                if ei is None:
                    ei = min(i1 + 1, max_ti)
                p_out = float(d_e3["adj_close"][ei, j])
                seg_px = []
                prev_p = p_in
                for tk in range(i1, ei + 1):
                    cp = float(d_e3["adj_close"][tk, j]) if (tk < ei and d_e3["has_trade"][tk, j] and np.isfinite(d_e3["adj_close"][tk, j]) and d_e3["adj_close"][tk, j] > 0) else (p_out if tk == ei else prev_p)
                    seg_px.append((dates[tk], cp / prev_p * ((1.0 - fee_rt) if tk == ei else 1.0)))
                    prev_p = cp
                legs.append({
                    "code6": c6, "name": str(r.name), "ei": int(ei), "exit_date": dates[ei],
                    "exit_hhmm": 1500, "p_in": p_in, "p_out": p_out,
                    "net_ret": float((p_out / p_in) * (1.0 - fee_rt) - 1.0),
                    "seg_px": seg_px,
                })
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
                "t0_date": t0, "buy_date": bdt, "buy_hhmm": 925,
                "exit_date": dates[max_ei], "exit_hhmm": 1500,
                "code6": "|".join(lg["code6"] for lg in legs),
                "name": "|".join(lg["name"] for lg in legs),
                "strategy": "jiushi", "tier": "jiushi",
                "score": float(g["rk_score"].mean()),
                "net_ret": float(p_prev - 1.0),
                "legs_json": json.dumps([{kk: vv for kk, vv in lg.items() if kk != "seg_px"} for lg in legs], ensure_ascii=False),
                "mtm_pairs_json": json.dumps(mtm_pairs),
            })
        pools_by_fee[fm] = {
            "pool6": b_blk["pool6"].copy(),
            "ut_df": b_blk["ut_df"].copy(),
            "ep45": b_blk["ep45"].copy(),
            "fangong": pd.DataFrame(rows),
        }
    return {"cal_5y": vp_in["cal_5y"], "pools_by_fee": pools_by_fee}


def main() -> None:
    t0 = time.time()
    print("[Step 3] Loading caches (Mainline PIT, research_assets, rd038, v231_feat)...", flush=True)
    ml = MainlineFeatureLookup("2026-12-02")
    ra = pickle.load(open(RA_FULL_PKL, "rb"))
    rd38 = pickle.load(open(RD038_PKL, "rb"))
    v231_f = pickle.load(open(V231_FEAT_FULL_PKL, "rb"))
    cal_sh300, c3_map = load_csi300_map()

    results: dict[str, Any] = {"seven_strategies": {}, "f1_mutual": {}, "merged_verification": {}}

    # =========================================================================
    # PART 1: ALL 7 MAIN STRATEGIES INDEPENDENT AUDIT + PERTURBATION
    # =========================================================================
    print("\n================ [PART 1] ALL 7 MAIN STRATEGIES AUDIT ================", flush=True)

    # 1A. 20cm (both V11>=80, V23_Stack>=80, V231_Pass>=80 in rd038 AND elig_pools['20cm'])
    d20 = rd38["pools_ext"]["20cm"].copy()
    d20["c6"] = d20["code"].astype(str).str.zfill(6)
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["sig_date"] = d20["sig_date"].astype(str).str[:10]
    d20["sc_v11"] = d20["orig_score"].astype(float)
    d20["sc_v23"] = np.where(d20["buy_date"] < "2023-01-03", np.where(d20["orig_score"] >= 82.0, d20["orig_score"], -999.0), rd38["sc20_aligned"]["stack_c50_avg"])
    d20_ml = ml.attach(d20, code_col="c6", sig_col="sig_date", buy_col="buy_date")
    d20_ml = d20_ml.merge(v231_f["20cm"][["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    d20_ml["delta_thm"] = d20_ml["delta_thm"].fillna(0.0)
    d20_ml["sc_v231_pass"] = d20_ml["sc_v23"] + d20_ml["delta_thm"]

    res_20: dict[str, Any] = {}
    for uname, umask, bcol in [
        ("V11>=80", d20_ml["sc_v11"] >= 80.0, "sc_v11"),
        ("V23_Stack>=80", d20_ml["sc_v23"] >= 80.0, "sc_v23"),
        ("V231_Pass>=80", d20_ml["sc_v231_pass"] >= 80.0, "sc_v23"),
    ]:
        sub = d20_ml[umask].copy()
        sub["rk_bcn08_5"] = sub[bcol] + 5.0 * sub["any_bcn08"]
        sub["rk_t4_k20"] = sub[bcol] + 0.20 * (sub["dual_t4"] - 50.0)
        md_bcn = eval_multi_days_full(sub, bcol, "rk_bcn08_5")
        md_t4 = eval_multi_days_full(sub, bcol, "rk_t4_k20")
        s_base_is = eval_1slot_with_csi(sub, bcol, c3_map, cal_sh300, "2021-11-16", "2024-12-31")
        s_base_oos = eval_1slot_with_csi(sub, bcol, c3_map, cal_sh300, "2025-01-01", "2026-11-16")
        s_bcn_is = eval_1slot_with_csi(sub, "rk_bcn08_5", c3_map, cal_sh300, "2021-11-16", "2024-12-31")
        s_bcn_oos = eval_1slot_with_csi(sub, "rk_bcn08_5", c3_map, cal_sh300, "2025-01-01", "2026-11-16")
        s_t4_is = eval_1slot_with_csi(sub, "rk_t4_k20", c3_map, cal_sh300, "2021-11-16", "2024-12-31")
        s_t4_oos = eval_1slot_with_csi(sub, "rk_t4_k20", c3_map, cal_sh300, "2025-01-01", "2026-11-16")

        # Perturbation sweep on bcn08 bonus: +2..+8 & bcn05 +2..+6
        pert_bcn = []
        for b_w in [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
            sub["_p"] = sub[bcol] + b_w * sub["any_bcn08"]
            mp = eval_multi_days_full(sub, bcol, "_p")
            p_is = eval_1slot_with_csi(sub, "_p", c3_map, cal_sh300, "2021-11-16", "2024-12-31")
            p_oos = eval_1slot_with_csi(sub, "_p", c3_map, cal_sh300, "2025-01-01", "2026-11-16")
            pert_bcn.append({
                "bonus": b_w,
                "multi_is_base": mp["base"]["IS"]["mult"], "multi_is_new": mp["new"]["IS"]["mult"],
                "multi_oos_base": mp["base"]["OOS"]["mult"], "multi_oos_new": mp["new"]["OOS"]["mult"],
                "slot_is_new": p_is["mult"], "slot_oos_new": p_oos["mult"],
                "beat_slot_is": p_is["mult"] > s_base_is["mult"],
                "beat_slot_oos": p_oos["mult"] > s_base_oos["mult"],
                "beat_multi_is": mp["new"]["IS"]["mult"] > mp["base"]["IS"]["mult"],
                "beat_multi_oos": mp["new"]["OOS"]["mult"] > mp["base"]["OOS"]["mult"],
            })

        res_20[uname] = {
            "n_total": int(len(sub)),
            "multi_bcn08_p5": md_bcn,
            "multi_dual_t4_k20": md_t4,
            "slot_base": {"IS": s_base_is, "OOS": s_base_oos},
            "slot_bcn08_p5": {"IS": s_bcn_is, "OOS": s_bcn_oos},
            "slot_dual_t4_k20": {"IS": s_t4_is, "OOS": s_t4_oos},
            "perturbation_bcn08": pert_bcn,
            "pert_survival": {
                "slot_is": f"{sum(x['beat_slot_is'] for x in pert_bcn)}/{len(pert_bcn)}",
                "slot_oos": f"{sum(x['beat_slot_oos'] for x in pert_bcn)}/{len(pert_bcn)}",
                "multi_is": f"{sum(x['beat_multi_is'] for x in pert_bcn)}/{len(pert_bcn)}",
                "multi_oos": f"{sum(x['beat_multi_oos'] for x in pert_bcn)}/{len(pert_bcn)}",
            },
        }
        print(f"  20cm [{uname:13s}] n={len(sub)} | multi({md_bcn['n_days']}d) bcn08+5: diffs={md_bcn['diffs']} IS {md_bcn['base']['IS']['mult']}->{md_bcn['new']['IS']['mult']} OOS {md_bcn['base']['OOS']['mult']}->{md_bcn['new']['OOS']['mult']} | 1slot: IS {s_base_is['mult']}->{s_bcn_is['mult']} OOS {s_base_oos['mult']}->{s_bcn_oos['mult']} | pert multi IS/OOS={res_20[uname]['pert_survival']['multi_is']},{res_20[uname]['pert_survival']['multi_oos']} slot IS/OOS={res_20[uname]['pert_survival']['slot_is']},{res_20[uname]['pert_survival']['slot_oos']}")
        if uname == "V231_Pass>=80":
            print("    V231_Pass flipped collision days:", md_bcn["changed_days"])

    # Also test 20cm inside exact ra["elig_pools"]["20cm"] (`2021-11-16..2026-11-16`)
    e20 = ra["elig_pools"]["20cm"].copy()
    e20["c6"] = e20["code"].astype(str).str.zfill(6)
    e20["buy_date"] = e20["buy_date"].astype(str).str[:10]
    e20["sig_date"] = e20["sig_date"].astype(str).str[:10]
    e20 = e20[e20["score_v231"].astype(float) >= 80.0].copy()
    e20 = ml.attach(e20, code_col="c6", sig_col="sig_date", buy_col="buy_date")
    e20["sc_base"] = np.where(e20["buy_date"] < "2023-01-03", e20["orig_score"].astype(float), e20["stack_c50"].astype(float))
    e20["rk_bcn08_5"] = e20["sc_base"] + 5.0 * e20["any_bcn08"]
    res_20["elig_V231_cal5y"] = {
        "multi_bcn08_p5": eval_multi_days_full(e20, "sc_base", "rk_bcn08_5"),
        "slot_base": {
            "IS": eval_1slot_with_csi(e20, "sc_base", c3_map, cal_sh300, "2021-11-16", "2024-12-31"),
            "OOS": eval_1slot_with_csi(e20, "sc_base", c3_map, cal_sh300, "2025-01-01", "2026-11-16"),
            "Y26": eval_1slot_with_csi(e20, "sc_base", c3_map, cal_sh300, "2026-01-01", "2026-11-16"),
        },
        "slot_bcn08_p5": {
            "IS": eval_1slot_with_csi(e20, "rk_bcn08_5", c3_map, cal_sh300, "2021-11-16", "2024-12-31"),
            "OOS": eval_1slot_with_csi(e20, "rk_bcn08_5", c3_map, cal_sh300, "2025-01-01", "2026-11-16"),
            "Y26": eval_1slot_with_csi(e20, "rk_bcn08_5", c3_map, cal_sh300, "2026-01-01", "2026-11-16"),
        },
    }
    print(f"  20cm [elig_cal5y] base->bcn08+5: IS {res_20['elig_V231_cal5y']['slot_base']['IS']['mult']}->{res_20['elig_V231_cal5y']['slot_bcn08_p5']['IS']['mult']}, OOS {res_20['elig_V231_cal5y']['slot_base']['OOS']['mult']}->{res_20['elig_V231_cal5y']['slot_bcn08_p5']['OOS']['mult']}, Y26 {res_20['elig_V231_cal5y']['slot_base']['Y26']['mult']}->{res_20['elig_V231_cal5y']['slot_bcn08_p5']['Y26']['mult']}")
    results["seven_strategies"]["20cm"] = res_20

    # 1B. Fangong (Tape17 & Union22) + k perturbation
    fg = v231_f["fangong"].copy()
    fg["sc_v231"] = fg["M4_PureTape_Integer"].astype(float) + fg["delta_thm"].astype(float)
    fg_ml = ml.attach(fg, code_col="c6", sig_col="t0_date", buy_col="buy_date")
    res_fg: dict[str, Any] = {}
    for c_nm, mask_c in [("Tape17", fg_ml["in_tape17"]), ("Union22", fg_ml["in_union22"])]:
        sub_fg = fg_ml[mask_c].copy()
        pert_fg = []
        for mult_k in [0.00, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15]:
            sub_fg["rk"] = sub_fg["sc_v231"] + mult_k * (sub_fg["dual_t4"] - 50.0)
            top3 = sub_fg.sort_values(["t0_date", "rk", "ticker"], ascending=[True, False, True], kind="mergesort").groupby("t0_date").head(3)
            w_ret = top3.groupby("t0_date")["ret_h5"].mean()
            w_dt = top3.groupby("t0_date")["buy_date"].first()
            w_is = w_ret[w_dt <= "2024-12-31"]
            w_oos = w_ret[w_dt >= "2025-01-01"]
            c3_is = csi_cum_ret(c3_map, cal_sh300, "2021-11-16", "2024-12-31")
            c3_oos = csi_cum_ret(c3_map, cal_sh300, "2025-01-01", "2026-11-16")
            m_is, m_oos = float(np.prod(1.0 + w_is)), float(np.prod(1.0 + w_oos))
            pert_fg.append({
                "k": mult_k,
                "is_n": int(len(w_is)), "is_mean_pct": round(float(w_is.mean() * 100.0), 2), "is_mult": round(m_is, 4), "is_xs300_pp": round((m_is - 1.0 - c3_is) * 100.0, 2),
                "oos_n": int(len(w_oos)), "oos_mean_pct": round(float(w_oos.mean() * 100.0), 2), "oos_mult": round(m_oos, 4), "oos_xs300_pp": round((m_oos - 1.0 - c3_oos) * 100.0, 2),
            })
        b_is_m = pert_fg[0]["is_mult"]
        b_oos_m = pert_fg[0]["oos_mult"]
        nz_grid = pert_fg[1:]
        res_fg[c_nm] = {
            "grid": pert_fg,
            "beat_is": f"{sum(x['is_mult'] > b_is_m for x in nz_grid)}/{len(nz_grid)}",
            "beat_oos": f"{sum(x['oos_mult'] > b_oos_m for x in nz_grid)}/{len(nz_grid)}",
        }
        print(f"  fangong [{c_nm:7s}] base IS={b_is_m:.3f}x OOS={b_oos_m:.3f}x | k=0.05 IS={pert_fg[4]['is_mult']:.3f}x OOS={pert_fg[4]['oos_mult']:.3f}x | pert beat IS={res_fg[c_nm]['beat_is']}, OOS={res_fg[c_nm]['beat_oos']}")
    results["seven_strategies"]["fangong"] = res_fg

    # 1C. Remaining 5 strategies: 3to4, 1to2, 2to3, high, 4to5
    for st in ["3to4", "1to2", "2to3", "high", "4to5"]:
        df_st = ra["elig_pools"][st].copy()
        df_st["c6"] = df_st["code"].astype(str).str.zfill(6)
        df_st["buy_date"] = df_st["buy_date"].astype(str).str[:10]
        sc_col = "score_v231" if "score_v231" in df_st.columns else ("score" if "score" in df_st.columns else "base_score")
        df_st["_sc"] = df_st[sc_col].astype(float)
        st_ml = ml.attach(df_st, code_col="c6", sig_col="sig_date" if "sig_date" in df_st.columns else None, buy_col="buy_date")
        # Also test multi-stock ranking on multi-stock days if any
        multi_res = {}
        if (st_ml["buy_date"].value_counts() >= 2).sum() >= 3:
            for nm_r, col_r in [("dual_t4_k20", st_ml["_sc"] + 0.20 * (st_ml["dual_t4"] - 50.0)), ("bcn08_p5", st_ml["_sc"] + 5.0 * st_ml["any_bcn08"]), ("bcn05_p5", st_ml["_sc"] + 5.0 * st_ml["any_bcn05"])]:
                st_ml[nm_r] = col_r
                multi_res[nm_r] = eval_multi_days_full(st_ml, "_sc", nm_r)
        gates = []
        for g_nm, gm in [
            ("Base", np.ones(len(st_ml), dtype=bool)),
            ("Drop_AllQ3Noise", st_ml["all_q3_noise"] == 0),
            ("Drop_Q4Bleed", st_ml["any_q4_bleed"] == 0),
            ("Drop_AnyBrk", st_ml["any_brk"] == 0),
            ("Keep_DualT4>=40", st_ml["dual_t4"] >= 40.0),
            ("Keep_DualT4>=50", st_ml["dual_t4"] >= 50.0),
            ("Keep_Q1_or_Q2", (st_ml["any_q1_res"] == 1) | (st_ml["best_sub_q"] == "Q2_StealthFlow")),
            ("Keep_Beacon05", st_ml["any_bcn05"] == 1),
        ]:
            s_is = eval_1slot_with_csi(st_ml[gm], "_sc", c3_map, cal_sh300, "2021-11-16", "2024-12-31")
            s_oos = eval_1slot_with_csi(st_ml[gm], "_sc", c3_map, cal_sh300, "2025-01-01", "2026-11-16")
            gates.append({"gate": g_nm, "IS": s_is, "OOS": s_oos})
        results["seven_strategies"][st] = {"elig_n": int(len(st_ml)), "multi_days": int((st_ml["buy_date"].value_counts() >= 2).sum()), "multi_sort": multi_res, "gates": gates}
        b_is, b_oos = gates[0]["IS"]["mult"], gates[0]["OOS"]["mult"]
        beat_both = [g["gate"] for g in gates[1:] if g["IS"]["mult"] > b_is and g["OOS"]["mult"] > b_oos]
        print(f"  {st:6s} (n={len(st_ml):3d}, multi={(st_ml['buy_date'].value_counts()>=2).sum():2d}) | Base IS={b_is:.2f}x OOS={b_oos:.2f}x | Gates beating BOTH IS&OOS: {beat_both}")
        for mk, mv in multi_res.items():
            print(f"    multi {mk:12s}: diffs={mv['diffs']}/{mv['n_days']} | IS {mv['base']['IS']['mult']}->{mv['new']['IS']['mult']} | OOS {mv['base']['OOS']['mult']}->{mv['new']['OOS']['mult']}")

    # =========================================================================
    # PART 2: MUTUAL FEEDING DIR 2 -> F1 (20cm ZT + LHB Inst >= 0.8yi)
    # =========================================================================
    print("\n================ [PART 2] F1 (20cm ZT + Inst >= 0.8yi) MUTUAL FEEDING ================", flush=True)
    f1_5y, f1_meta = build_5y_f1_20cm_zt_inst08(ml)
    f1_csv = pd.read_csv(F1_CSV, dtype={"code": str})
    f1_csv["c6"] = f1_csv["code"].str.zfill(6)
    f1_csv["buy_date"] = f1_csv["entry_date"].astype(str).str[:10]
    f1_csv["exit_date"] = f1_csv["exit_date"].fillna("2026-12-02").astype(str).str[:10]
    f1_csv["net_ret_030"] = f1_csv["net030"].fillna(f1_csv["mtm1202"]).astype(float) / 100.0
    f1_csv_ml = ml.attach(f1_csv, code_col="c6", sig_col="signal_date", buy_col="buy_date")
    f1_csv_ml["ym"] = f1_csv_ml["signal_date"].str[:7]

    cal_full = f1_meta["cal"]
    f1_5y_res = []
    for flt_nm, fm in [
        ("Base_All", np.ones(len(f1_5y), dtype=bool)),
        ("No_SpiralBreak", f1_5y["any_brk"] == 0),
        ("DualT4>=40", f1_5y["dual_t4"] >= 40.0),
        ("DualT4>=45", f1_5y["dual_t4"] >= 45.0),
        ("DualT4>=50", f1_5y["dual_t4"] >= 50.0),
        ("DualT4>=55", f1_5y["dual_t4"] >= 55.0),
        ("DualT4>=45_NoBrk", (f1_5y["dual_t4"] >= 45.0) & (f1_5y["any_brk"] == 0)),
        ("DualT4>=50_NoBrk", (f1_5y["dual_t4"] >= 50.0) & (f1_5y["any_brk"] == 0)),
        ("Q1_or_Q2_only", (f1_5y["any_q1_res"] == 1) | (f1_5y["best_sub_q"] == "Q2_StealthFlow")),
        ("Q1_or_Q2_NoBrk", ((f1_5y["any_q1_res"] == 1) | (f1_5y["best_sub_q"] == "Q2_StealthFlow")) & (f1_5y["any_brk"] == 0)),
        ("No_Q3Noise_No_Q4Bleed", (f1_5y["all_q3_noise"] == 0) & (f1_5y["any_q4_bleed"] == 0)),
    ]:
        sub_f = f1_5y[fm]
        r_is = eval_f1_daily_1slot(sub_f, cal_full, c3_map, "inst_net_yi", "2021-03-01", "2024-12-31")
        r_oos = eval_f1_daily_1slot(sub_f, cal_full, c3_map, "inst_net_yi", "2025-01-01", "2026-12-02")
        r_26 = eval_f1_daily_1slot(sub_f, cal_full, c3_map, "inst_net_yi", "2026-01-01", "2026-12-02")
        r_full = eval_f1_daily_1slot(sub_f, cal_full, c3_map, "inst_net_yi", "2021-03-01", "2026-12-02")
        f1_5y_res.append({"filter": flt_nm, "n_raw": int(len(sub_f)), "FULL": r_full, "IS": r_is, "OOS": r_oos, "Y26": r_26})
        print(f"  5Y-F1 {flt_nm:22s} | IS(n={r_is['n']:3d} wr={r_is['wr']:4.1f}% {r_is['mult']:5.2f}x xs={r_is['excess_csi300_pp']:+6.1f}pp) | OOS(n={r_oos['n']:3d} wr={r_oos['wr']:4.1f}% {r_oos['mult']:5.2f}x mdd={r_oos['mdd']:4.1f}% xs={r_oos['excess_csi300_pp']:+6.1f}pp) | Y26({r_26['mult']:4.2f}x)")

    c3_2026 = csi_cum_ret(c3_map, cal_sh300, "2026-01-01", "2026-12-02")
    c3_1012 = csi_cum_ret(c3_map, cal_sh300, "2026-10-01", "2026-12-02")
    f1_2026_res = []
    for flt_nm, fm in [
        ("Base_All", np.ones(len(f1_csv_ml), dtype=bool)),
        ("No_SpiralBreak", f1_csv_ml["any_brk"] == 0),
        ("DualT4>=40", f1_csv_ml["dual_t4"] >= 40.0),
        ("DualT4>=45", f1_csv_ml["dual_t4"] >= 45.0),
        ("DualT4>=50", f1_csv_ml["dual_t4"] >= 50.0),
        ("DualT4>=55", f1_csv_ml["dual_t4"] >= 55.0),
        ("DualT4>=45_NoBrk", (f1_csv_ml["dual_t4"] >= 45.0) & (f1_csv_ml["any_brk"] == 0)),
        ("DualT4>=50_NoBrk", (f1_csv_ml["dual_t4"] >= 50.0) & (f1_csv_ml["any_brk"] == 0)),
        ("Q1_or_Q2_only", (f1_csv_ml["any_q1_res"] == 1) | (f1_csv_ml["best_sub_q"] == "Q2_StealthFlow")),
        ("Q1_or_Q2_NoBrk", ((f1_csv_ml["any_q1_res"] == 1) | (f1_csv_ml["best_sub_q"] == "Q2_StealthFlow")) & (f1_csv_ml["any_brk"] == 0)),
        ("No_Q3Noise_No_Q4Bleed", (f1_csv_ml["all_q3_noise"] == 0) & (f1_csv_ml["any_q4_bleed"] == 0)),
    ]:
        sub_f = f1_csv_ml[fm]
        ew_d = sub_f.groupby("buy_date")["net_ret_030"].mean()
        ew_m = float(np.prod(1.0 + ew_d)) if len(ew_d) else 1.0
        s1_all = eval_1slot_with_csi(sub_f, "lhb_inst_net_yi", c3_map, cal_sh300, "2026-01-01", "2026-12-02")
        s1_1012 = eval_1slot_with_csi(sub_f[sub_f["signal_date"] >= "2026-10-01"], "lhb_inst_net_yi", c3_map, cal_sh300, "2026-10-01", "2026-12-02")
        monthly = {}
        for m in sorted(f1_csv_ml["ym"].unique()):
            gm = sub_f[sub_f["ym"] == m]
            ew_m_v = gm.groupby("buy_date")["net_ret_030"].mean()
            s1_m = eval_1slot_with_csi(gm, "lhb_inst_net_yi", c3_map, cal_sh300, f"{m}-01", f"{m}-31")
            monthly[m] = {
                "n": int(len(gm)),
                "wr": round(float((gm["net_ret_030"] > 0).mean() * 100.0), 1) if len(gm) else 0.0,
                "mean_pct": round(float(gm["net_ret_030"].mean() * 100.0), 2) if len(gm) else 0.0,
                "ew_ret_pct": round(float((np.prod(1.0 + ew_m_v) - 1.0) * 100.0), 2) if len(ew_m_v) else 0.0,
                "s1_ret_pct": round((s1_m["mult"] - 1.0) * 100.0, 2),
                "s1_n": s1_m["n"],
            }
        rec = {
            "filter": flt_nm, "n_trades": int(len(sub_f)),
            "trade_wr_pct": round(float((sub_f["net_ret_030"] > 0).mean() * 100.0), 1),
            "trade_mean_pct": round(float(sub_f["net_ret_030"].mean() * 100.0), 2),
            "ew_mult": round(ew_m, 4), "ew_xs300_pp": round((ew_m - 1.0 - c3_2026) * 100.0, 2),
            "s1_all": s1_all, "s1_1012": s1_1012, "monthly": monthly,
        }
        f1_2026_res.append(rec)
        print(f"  2026-F1 {flt_nm:22s} | n={len(sub_f):3d} EW={ew_m:5.3f}x(xs={rec['ew_xs300_pp']:+6.1f}pp) S1={s1_all['mult']:5.3f}x(xs={s1_all['excess_csi300_pp']:+6.1f}pp mdd={s1_all['mdd']:4.1f}%) | 10-12:n={s1_1012['n']:2d} {s1_1012['mult']:5.3f}x(xs={s1_1012['excess_csi300_pp']:+5.1f}pp) | M3={monthly.get('2026-03',{}).get('s1_ret_pct',0):+5.1f}% M7={monthly.get('2026-07',{}).get('s1_ret_pct',0):+5.1f}% M9={monthly.get('2026-09',{}).get('s1_ret_pct',0):+5.1f}%")

    results["f1_mutual"] = {
        "csi300_2026_pct": round(c3_2026 * 100.0, 2),
        "csi300_2026_10_12_pct": round(c3_1012 * 100.0, 2),
        "reconstructed_5y": f1_5y_res,
        "official_2026": f1_2026_res,
    }

    # =========================================================================
    # PART 3: MERGED SINGLE-SLOT FUSION (V23.1 BASE & U5_FULL) + TRUNC ZERO DRIFT
    # =========================================================================
    print("\n================ [PART 3] MERGED V23.1 & U5_FULL SINGLE-SLOT VERIFICATION ================", flush=True)
    cal_5y = ra["cal_5y"]
    cal_arr = np.array(cal_5y, dtype="<U10")
    c300, c1k, px_full = ra["c300_ret"], ra["c1k_ret"], ra["px"]
    elig_full = ise_m.build_elig_lookup(ra)

    d_full = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)

    # StrictT1 Base & U5_Full (exact reproduction from rd_intraday_sell_deepening_20261203)
    strict_base_cfgs = {"3to4": ({}, True), "2to3": ({}, True), "4to5": ({}, True)}
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    r_34_full = {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}
    r_23_combo = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}
    u5_cfgs = {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}

    vp_v231_orig = ra["vp_v231_base"]
    vp_strict_base = ise_m.build_upgraded_v231_pools(ra, elig_full, strict_base_cfgs, fees=("030", "050", "080"))
    vp_u5_full = ise_m.build_upgraded_v231_pools(ra, elig_full, u5_cfgs, fees=("030", "050", "080"))

    # Add Mainline Variants:
    # (A) 20cm bcn08_+5 on V23.1 Orig
    vp_v231_bcn08, sl20_bcn = apply_20cm_score_mod_to_v231(ra, vp_v231_orig, ml, bcn08_bonus=5.0, use_u5_exit=False, fees=("030", "050", "080"))
    # (B) Fangong k=0.05 on V23.1 Orig
    vp_v231_fg05 = apply_fangong_mod_to_v231(ra, vp_v231_orig, v231_f["fangong"], d_full, ml, k_fg=0.05, fees=("030", "050", "080"))
    # (C) V23.1 + Both (20cm bcn08_+5 + Fangong k=0.05)
    vp_v231_both = apply_fangong_mod_to_v231(ra, vp_v231_bcn08, v231_f["fangong"], d_full, ml, k_fg=0.05, fees=("030", "050", "080"))
    # (D) U5_Full + 20cm bcn08_+5
    vp_u5_bcn08, _ = apply_20cm_score_mod_to_v231(ra, vp_u5_full, ml, bcn08_bonus=5.0, use_u5_exit=True, fees=("030", "050", "080"))
    # (E) U5_Full + Fangong k=0.05
    vp_u5_fg05 = apply_fangong_mod_to_v231(ra, vp_u5_full, v231_f["fangong"], d_full, ml, k_fg=0.05, fees=("030", "050", "080"))
    # (F) U5_Full + Both
    vp_u5_both = apply_fangong_mod_to_v231(ra, vp_u5_bcn08, v231_f["fangong"], d_full, ml, k_fg=0.05, fees=("030", "050", "080"))

    sr_orig = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_v231_orig, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    sr_u5 = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_u5_full, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    dr_orig = sr_orig["dr"]
    dr_u5 = sr_u5["dr"]

    models_list = [
        ("V231_Orig", vp_v231_orig, dr_orig),
        ("V231_20cmBcn08", vp_v231_bcn08, dr_orig),
        ("V231_FgK05", vp_v231_fg05, dr_orig),
        ("V231_Both", vp_v231_both, dr_orig),
        ("U5_Full_Base", vp_u5_full, dr_u5),
        ("U5_20cmBcn08", vp_u5_bcn08, dr_u5),
        ("U5_FgK05", vp_u5_fg05, dr_u5),
        ("U5_Both", vp_u5_both, dr_u5),
    ]

    merged_comp = {}
    for mid, vp_m, ref_dr in models_list:
        sr_m = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_m, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        assert (sr_m["trades_df"]["exit_date"] > sr_m["trades_df"]["buy_date"]).all()
        sm = ise_m.summarize_merged(sr_m, cal_arr, c300, c1k, ref_dr)
        merged_comp[mid] = sm
        w5, wi, wo, w6 = sm["windows"]["FULL_5Y"], sm["windows"]["IS_21_24"], sm["windows"]["OOS_25_26"], sm["windows"]["Y2026"]
        print(f"  {mid:16s} (30bps) | n={w5['n']:3d} 5Y={w5['nav']:10.2e}x mdd={w5['mdd_pct']:4.1f}% cal={w5['calmar']:6.1f} xs300={w5['excess_csi300_pp']:.2e} | IS={wi['nav']:8.1f}x | OOS={wo['nav']:8.2f}x (xs300={wo['excess_csi300_pp']:.1f}pp, p={wo['perm_p_1s_ref']:.3f}) | 26={w6['nav']:5.2f}x")

    # 80bps (+swap30) check across models
    slip_list = []
    for fm, ex_sw in [("030", 0.0), ("080", 30.0)]:
        lbl = f"{fm}bps(+swap{int(ex_sw)})" if ex_sw > 0 else f"{fm}bps"
        sr_ref_o = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_v231_orig, allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fm, preempt_extra_bps=ex_sw)
        sr_ref_u = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_u5_full, allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fm, preempt_extra_bps=ex_sw)
        for mid, vp_m, _ in models_list:
            ref_d = sr_ref_u["dr"] if mid.startswith("U5_") else sr_ref_o["dr"]
            sr_m = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_m, allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fm, preempt_extra_bps=ex_sw)
            sm = ise_m.summarize_merged(sr_m, cal_arr, c300, c1k, ref_d)
            w5, wi, wo, w6 = sm["windows"]["FULL_5Y"], sm["windows"]["IS_21_24"], sm["windows"]["OOS_25_26"], sm["windows"]["Y2026"]
            slip_list.append({
                "fee": lbl, "model": mid, "n": w5["n"],
                "full_nav": w5["nav"], "is_nav": wi["nav"], "oos_nav": wo["nav"], "y26_nav": w6["nav"],
                "mdd_pct": w5["mdd_pct"], "sharpe": w5["sharpe"], "calmar": w5["calmar"],
                "xs300_full_pp": w5["excess_csi300_pp"], "xs300_oos_pp": wo["excess_csi300_pp"], "perm_p_oos": wo["perm_p_1s_ref"],
            })
            if ex_sw > 0:
                print(f"  {mid:16s} ({lbl}) | 5Y={w5['nav']:10.2e}x cal={w5['calmar']:6.1f} | IS={wi['nav']:8.1f}x | OOS={wo['nav']:8.2f}x | 26={w6['nav']:5.2f}x")

    # Physical 2024-12-31 Truncation Zero-Drift Proof on U5_Both & V231_Both
    print("\n================ [PART 4] PHYSICAL 2024-12-31 TRUNCATION ZERO-DRIFT PROOF ================", flush=True)
    ra_tr = pickle.load(open(RA_TRUNC_PKL, "rb"))
    v231_f_tr = pickle.load(open(V231_FEAT_TRUNC_PKL, "rb"))
    d_tr = e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2024-12-31", use_cache=True)
    ml_tr = MainlineFeatureLookup("2024-12-31")
    elig_tr = ise_m.build_elig_lookup(ra_tr)
    cal_tr = ra_tr["cal_5y"]
    safe_dt = "2024-12-16"
    safe_idx = cal_tr.index(safe_dt)

    vp_u5_tr = ise_m.build_upgraded_v231_pools(ra_tr, elig_tr, u5_cfgs, fees=("030",))
    vp_u5_bcn_tr, _ = apply_20cm_score_mod_to_v231(ra_tr, vp_u5_tr, ml_tr, bcn08_bonus=5.0, use_u5_exit=True, fees=("030",))
    vp_u5_both_tr = apply_fangong_mod_to_v231(ra_tr, vp_u5_bcn_tr, v231_f_tr["fangong"], d_tr, ml_tr, k_fg=0.05, fees=("030",))

    sr_tr = sim.run_ten_strategy_single_slot(cal_tr, ra_tr["px"], vp_u5_both_tr, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    sr_fl = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_u5_both, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    max_dr_diff = float(np.max(np.abs(sr_fl["dr"][: safe_idx + 1] - sr_tr["dr"][: safe_idx + 1])))
    tf = sr_fl["trades_df"][sr_fl["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
    tt = sr_tr["trades_df"][sr_tr["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
    assert len(tf) == len(tt), f"Trunc count diff: {len(tf)} vs {len(tt)}"
    max_tr_diff = float(np.max(np.abs(tf["net_ret"].to_numpy() - tt["net_ret"].to_numpy())))
    assert max_dr_diff == 0.0 and max_tr_diff == 0.0, f"Trunc diff: dr={max_dr_diff}, tr={max_tr_diff}"
    print(f"  [TRUNC PASS] U5_Both <= {safe_dt}: n_closed={len(tt)}, max_dr_diff={max_dr_diff:.1f}, max_tr_diff={max_tr_diff:.1f}", flush=True)

    results["merged_verification"] = {
        "models_30bps": merged_comp,
        "slippage_stress": slip_list,
        "truncation_proof": {"model": "U5_Both", "cutoff": "2024-12-31", "safe_horizon": safe_dt, "n_closed": int(len(tt)), "max_dr_diff": max_dr_diff, "max_tr_diff": max_tr_diff, "pass": True},
        "elapsed_sec": round(time.time() - t0, 2),
    }

    (CACHE_DIR / "step3_results.json").write_text(json.dumps(met.sanitize_json(results), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 3 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
