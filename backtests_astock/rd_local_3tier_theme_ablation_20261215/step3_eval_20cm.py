#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_eval_20cm.py — Local 3-tier theme ablation for 20cm legs (L4, L2, L1 & Prio L4>L2>L1)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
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

S7C_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
PB20_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
PWL_DIR = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204"
BW_DIR = SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
IND_DIR = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204"
W1B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1b_kol_regime_structure"
W2B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"

for _p in (S7C_DIR, PB20_DIR, U31_DIR, PWL_DIR, BW_DIR, W2_DIR, IND_DIR, W1B_DIR, W2B_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _step7c_pit_lib as s7p  # noqa: E402
import step7c_20cm_replace as s7c  # noqa: E402
import _pit_zsxq_lib as pzl  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _u31_sim_lib as sl_u  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import _us_tech_lib as utl  # noqa: E402
import step1_build_industry_macro_ts as s1_ind  # noqa: E402
import h6_mainline_height_and_guba_surge as h6m  # noqa: E402
from _unified_core import compute_unified_scores, pwl as u_pwl  # noqa: E402
from step2_s4_wave2_backtest import compute_a2_continuous_adj, score_20cm_continuous  # noqa: E402

MARKET_PANEL_PQ = QUAR / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet"
PANEL20_PQ = QUAR / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet"
POOL_BW_PQ = QUAR / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204/_cache/pool_buwen_20cm.parquet"
DAILY_IDX_PKL = QUAR / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl"
W2_DATA_PKL = QUAR / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204/_cache/w2_prepared_data.pkl"
W2B_PKL = QUAR / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

SD_L4, THR_L4 = 6.324420882616706, 76.0
SD_L2, THR_L2 = 5.979453827899261, 4.5
SD_L1, THR_L1 = 6.102494720850167, 20.21573693817147

EPOCHS = [
    ("P1_21_24", "2021-01-04", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P2b_25_2y", "2025-02-14", "2025-12-31"),
    ("P3_26_OOS", "2026-01-01", "2026-12-03"),
    ("P4_26_H2", "2026-07-01", "2026-12-03"),
    ("P5_5Y", "2021-01-04", "2026-12-03"),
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


def _load_mp_base() -> tuple[pd.DataFrame, list[str]]:
    mp = pd.read_parquet(
        MARKET_PANEL_PQ,
        columns=["dt", "c6", "ret", "intraday_ret", "amt_yi", "amt_ratio_20d", "adj_c", "adj_open"],
    ).sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    dts_all = sorted(mp["dt"].unique().tolist())
    nxt_cal = {dts_all[i]: dts_all[i + 1] for i in range(len(dts_all) - 1)}
    g = mp.groupby("c6", sort=False)
    _nxt_dt, _nxt_ac = g["dt"].shift(-1), g["adj_c"].shift(-1).to_numpy(np.float64)
    _exp_dt = mp["dt"].map(nxt_cal)
    mp["stk_t1_ret"] = np.where(
        (_nxt_dt == _exp_dt) & (mp["adj_open"].to_numpy(np.float64) > 0) & np.isfinite(_nxt_ac),
        _nxt_ac / np.maximum(mp["adj_open"].to_numpy(np.float64), 1e-9) - 1.0,
        np.nan,
    )
    return mp, dts_all


def _compute_w1_ts(jl_path: Path, mp_base: pd.DataFrame, dts_all: list[str], zday_stk: pd.DataFrame) -> pd.DataFrame:
    kmap = s7p.load_kpl_rolling_map_from_jl(jl_path, dts_all, min_dt="2024-12-01", win=20)
    mp = mp_base.merge(kmap, on=["dt", "c6"], how="left")
    ts = s1_ind.build_industry_ts_for_layer(mp, zday_stk, "kpl_plate", "KPL_THEME", dts_all)
    ts = ts.sort_values(["industry", "dt"]).reset_index(drop=True)
    ts["kpl_msg_20d_sum"] = ts.groupby("industry")["ind_msg_cnt"].rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
    return ts


def _build_tax_bundle(
    jl_path: Path, base: dict[str, Any], df10_slim: pd.DataFrame, p20_slim: pd.DataFrame,
    p20_ret_df: pd.DataFrame, cal_5y: list[str], us_df: pd.DataFrame, mp_base: pd.DataFrame, dts_mp: list[str],
) -> dict[str, Any]:
    w1_ts = _compute_w1_ts(jl_path, mp_base, dts_mp, base["zday_stk"])
    kmap_20d = s7p.load_kpl_rolling_map_from_jl(jl_path, cal_5y, min_dt="2024-12-01", win=20)
    p1_map, cb_map = s7p.build_p1_and_cb_from_jl(jl_path, df10_slim, cal_5y, w1_ts)
    p180_df, yest_top3 = s7p.build_kpl180_and_0925_for_jl(jl_path, base["df_all_slim"], p20_slim, cal_5y)
    corr_map = s7p.build_plate_dyn_corr(p20_ret_df, p180_df, cal_5y, base["csi300"], us_df)
    return {"w1_ts": w1_ts, "kmap_20d": kmap_20d, "p1_map": p1_map, "cb_map": cb_map, "p180_df": p180_df, "corr_map": corr_map, "yest_top3": yest_top3}


def _drop_old_new_cols(df: pd.DataFrame, keep: set[str]) -> pd.DataFrame:
    rm = [c for c in df.columns if (c.startswith("old_") or c.startswith("new_")) and c not in keep]
    return df.drop(columns=rm) if rm else df.copy()


def _attach_l2_amt_rk(l2_df: pd.DataFrame, bw_slim: pd.DataFrame, p180_df: pd.DataFrame) -> np.ndarray:
    m_p = bw_slim.merge(p180_df[["dt", "c6", "p1"]], on=["dt", "c6"], how="left")
    m_p["p1"] = m_p["p1"].fillna("").astype(str)
    rk = np.full(len(m_p), 99.0)
    hp = m_p["p1"] != ""
    rk[hp] = m_p.loc[hp].groupby(["dt", "p1"])["prev_amt_yi"].rank(ascending=False, method="min").to_numpy()
    rk_lu = dict(zip(zip(m_p["dt"], m_p["c6"]), rk))
    return np.array([rk_lu.get((d, c), 99.0) for d, c in zip(l2_df["dt"], l2_df["c6"])], dtype=float)


def _apply_l2_m30_df(df: pd.DataFrame, daily_idx: dict[str, Any]) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    for i in range(len(out)):
        bd, c6, ed = str(out.at[i, "dt"])[:10], str(out.at[i, "c6"]).zfill(6), str(out.at[i, "ed_use"])[:10]
        dc = daily_idx.get(c6)
        if dc is None or bd not in dc["d2i"] or ed not in dc["d2i"]:
            continue
        b0, e_nat = dc["d2i"][bd], dc["d2i"][ed]
        if bool(dc["is_zt"][b0]) or b0 + 1 > e_nat:
            continue
        k1 = b0 + 1
        pc1 = float(dc["close"][k1 - 1])
        o1 = float(dc["open"][k1])
        dt1 = round(pc1 * 0.80, 2)
        if pc1 > 0 and (o1 / pc1 - 1.0) < -0.03 and o1 > dt1 + 0.005:
            b_adj = float(dc["ao"][b0])
            s_adj = o1 * float(dc["adjf"][k1])
            if b_adj > 0:
                out.at[i, "ret_use"] = (s_adj / b_adj) * 0.997 - 1.0
                out.at[i, "ed_use"] = str(dc["dates"][k1])[:10]
    return out


def _eval_cands_20cm(cands: pd.DataFrame, leg: str, all_dts: list[str], adjc: dict, csi300: dict, csi1000: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    _plr = lambda a: float(a[a > 0].mean() / abs(a[a <= 0].mean())) if (a > 0).any() and (a <= 0).any() and a[a <= 0].mean() != 0 else (9.99 if (a > 0).any() else 0.0)
    for ep, lo, hi in EPOCHS:
        cal = [d for d in all_dts if lo <= d <= hi]
        cs = cands[(cands["dt"] >= lo) & (cands["dt"] <= hi)].copy() if not cands.empty else cands
        r30 = sl_u.simulate_unified_slots(cs, cal, adjc, csi300, csi1000, n_slots=1, fee_bps=30.0, mode="fifo")
        r80 = sl_u.simulate_unified_slots(cs, cal, adjc, csi300, csi1000, n_slots=1, fee_bps=80.0, mode="fifo")
        r120 = sl_u.simulate_unified_slots(cs, cal, adjc, csi300, csi1000, n_slots=1, fee_bps=120.0, mode="fifo")
        ew80 = sl_u.calc_daily_ew_stats(cs, fee_bps=80.0)
        if not cs.empty and np.isfinite(cs["ret_gross"]).any():
            _cs_v = cs.loc[np.isfinite(cs["ret_gross"])]
            _dm80 = ((1.0 + _cs_v["ret_gross"].to_numpy(float)) * 0.992 - 1.0)
            _dew_nav80 = float(np.prod(1.0 + pd.Series(_dm80).groupby(_cs_v["dt"].to_numpy()).mean().to_numpy(float)))
        else:
            _dew_nav80 = 1.0
        pk80 = r80["picked_df"]
        arr80 = pk80["net_ret"].to_numpy(float) if not pk80.empty else np.array([], float)
        ex3_x80 = float(np.prod(1.0 + np.sort(arr80)[:-3])) if len(arr80) > 3 else 1.0
        ex3_avg80 = float(np.mean(np.sort(arr80)[:-3]) * 100.0) if len(arr80) > 3 else (float(np.mean(arr80) * 100.0) if len(arr80) else 0.0)
        out[ep] = {
            "n": int(r80["n"]), "wr80": round(float(r80["wr_pct"]), 2), "plr80": round(_plr(arr80), 2),
            "avg80": round(float(r80["mean_pct"]), 3), "avg30": round(float(r30["mean_pct"]), 3),
            "nav30": round(float(r30["nav"]), 4), "nav80": round(float(r80["nav"]), 4), "nav120": round(float(r120["nav"]), 4),
            "mdd80": round(float(r80["mdd_pct"]), 2), "mdd120": round(float(r120["mdd_pct"]), 2), "cal80": round(float(r80["calmar"]), 2),
            "ex300_80pp": round(float(r80["csi300_excess_pp"]), 2), "ex300_120pp": round(float(r120["csi300_excess_pp"]), 2),
            "ex3_x80": round(ex3_x80, 4), "ex3_avg80": round(ex3_avg80, 3),
            "pool_n": int(ew80["n"]),
            "dew_days": int(ew80["days"]), "dew_avg80": round(float(ew80["mean_pct"]), 3),
            "dew_wr80": round(float(ew80["wr_pct"]), 2), "dew_ex3_80": round(float(ew80["ex3_pct"]), 3),
            "dew_nav80": round(_dew_nav80, 4),
            "_picked80": pk80,
        }
    return out


def _make_cands_df(df: pd.DataFrame, sc: np.ndarray, km: np.ndarray, leg: str, thr: float = 70.0, rank_offset: float = 0.0) -> pd.DataFrame:
    m = km & (sc >= thr) & df["ret_use"].notna()
    sub = df.loc[m].copy()
    if sub.empty:
        return pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "plate", "ret_gross", "score", "score_raw", "tie_bps", "buy_ao", "leg"])
    sc_v = sc[m].astype(float)
    cands = pd.DataFrame({
        "dt": sub["dt"].astype(str).str[:10], "exit_dt": sub["ed_use"].astype(str).str[:10],
        "hhmm": 925, "c6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
        "plate": sub["arm_kp_eff"].astype(str) if "arm_kp_eff" in sub.columns else "",
        "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
        "score": sc_v + rank_offset, "score_raw": sc_v,
        "tie_bps": sub["tie_bps"].fillna(0.0).astype(float), "buy_ao": sub["adj_open"].astype(float), "leg": leg,
    }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    return cands.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)


def _diff_20cm(base_pk: pd.DataFrame, arm_pk: pd.DataFrame, cands_arm: pd.DataFrame) -> dict[str, Any]:
    bm = {(str(r["dt"]), str(r["c6"]).zfill(6)): r for r in base_pk.to_dict("records")} if not base_pk.empty else {}
    am = {(str(r["dt"]), str(r["c6"]).zfill(6)): r for r in arm_pk.to_dict("records")} if not arm_pk.empty else {}
    pl_m = {(str(r["dt"]), str(r["c6"]).zfill(6)): str(r.get("plate", "")) for r in cands_arm.to_dict("records")} if not cands_arm.empty else {}
    bk, ak = set(bm.keys()), set(am.keys())
    _pk = lambda k, r: {"dt": k[0], "c6": k[1], "name": str(r["name"]), "plate": pl_m.get(k, ""), "score": round(float(r["score"]), 2), "ret80_pct": round(float(r["net_ret"]) * 100.0, 2)}
    return {
        "base_n": len(bk), "arm_n": len(ak), "kept_n": len(bk & ak),
        "jaccard_pct": round(len(bk & ak) / max(1, len(bk | ak)) * 100.0, 2),
        "dropped": [_pk(k, bm[k]) for k in sorted(bk - ak)[:15]],
        "added": [_pk(k, am[k]) for k in sorted(ak - bk)[:15]],
        "top_plates": Counter(pl_m.get(k, "") for k in ak).most_common(10),
    }


def _prepare_l1_base(
    p20_hyg: pd.DataFrame, l1_w2b: pd.DataFrame, base: dict[str, Any], cal_5y: list[str],
) -> tuple[pd.DataFrame, dict[tuple[str, str], tuple[str, float, str, float]]]:
    w2d = pickle.load(open(W2_DATA_PKL, "rb"))
    tbl, ev_df = w2d["tables"], w2d["ev_df"]
    prev_5y = {cal_5y[i]: cal_5y[i - 1] for i in range(1, len(cal_5y))}
    df = p20_hyg.copy().reset_index(drop=True)
    df["sig_date"] = df["dt"].map(prev_5y).fillna(df["prev_dt"].astype(str).str[:10])
    df = df.merge(tbl["stk_plate"][["dt", "c6", "sw2"]].drop_duplicates(["dt", "c6"]), on=["dt", "c6"], how="left")
    ev_cols = [c for c in ev_df.columns if c.startswith("ev_")]
    df = df.merge(ev_df, on=["dt", "c6"], how="left")
    for c in ev_cols:
        df[c] = df[c].fillna(0.0).astype(np.float32)
    df = df.merge(tbl["a2_macro"], on="dt", how="left")
    df = df.merge(tbl["a2_sw2_state"], on=["dt", "sw2"], how="left")

    lut = pzl.ZsxqPitLookup()
    df["c1k_below"] = df["dt"].map(base["c1k_below_pit"]).fillna(False).astype(bool)
    df["old_ov"] = df["c6"].isin(lut.old_overseas)

    sw_lu = {(str(r.dt), str(r.c6)): float(r.sw2_max_stk) for r in l1_w2b[["dt", "c6", "sw2_max_stk"]].itertuples(index=False)}
    miss_m = [((r.dt, r.c6) not in sw_lu) for r in df[["dt", "c6"]].itertuples(index=False)]
    if any(miss_m):
        pair_u = df.loc[miss_m, ["sig_date", "c6"]].rename(columns={"sig_date": "sig_date", "c6": "code6"}).drop_duplicates()
        h6_ext = h6m.attach_h6a_sector_height(pair_u, cal_5y)
        ext_lu = {(str(r.sig_date), str(r.code6)): float(r.sw2_max_stk) for r in h6_ext.itertuples(index=False)}
        for r in df.loc[miss_m, ["dt", "sig_date", "c6"]].itertuples(index=False):
            sw_lu[(r.dt, r.c6)] = ext_lu.get((r.sig_date, r.c6), np.nan)
    df["sw2_max_stk"] = [sw_lu.get((d, c), np.nan) for d, c in zip(df["dt"], df["c6"])]
    df["tie_bps"] = df["stk_amt_mkt_bps"].fillna(0.0)

    ex_lu = {
        (str(r.dt), str(r.c6)): (str(r.v11_4b_exit_date), float(r.v11_4b_ret_030), str(r.simp_exit_date), float(r.simp_ret_030))
        for r in l1_w2b[["dt", "c6", "v11_4b_exit_date", "v11_4b_ret_030", "simp_exit_date", "simp_ret_030"]].itertuples(index=False)
    }
    abn_cols = [c for c in ("space_10d100_t1", "space_30d200_t1", "zdjk_active", "reg_letter_10d", "mkt_ice_3d_max", "z_role", "z_w1", "z_w_ov") if c in l1_w2b.columns]
    if abn_cols:
        df = df.merge(l1_w2b[["dt", "c6"] + abn_cols].drop_duplicates(["dt", "c6"]), on=["dt", "c6"], how="left")
    del w2d
    gc.collect()
    return df, ex_lu


def _ensure_l1_exits(
    df: pd.DataFrame, mask: np.ndarray, ex_lu: dict[tuple[str, str], tuple[str, float, str, float]],
    daily_idx: dict[str, Any], base: dict[str, Any],
) -> pd.DataFrame:
    for i in np.flatnonzero(mask):
        dt_s, c6 = str(df.at[i, "dt"])[:10], str(df.at[i, "c6"]).zfill(6)
        if (dt_s, c6) not in ex_lu:
            dc = daily_idx.get(c6)
            ved, vr = pdl_u.sim_v11_4branch_exit(dc, dt_s, base["mkt_risk_5y"], base["stk_inst_5y"], c6, fee=0.0030, tp_buf=0.0030)
            if dc is not None and dt_s in dc["d2i"]:
                rs = sel.sim_20cm_exit(dc, dt_s, mode="simple2", fee=0.0030, entry_type="open")
                sed, sr = str(rs["exit_date"])[:10], float(rs["net_ret"])
            else:
                sed, sr = dt_s, np.nan
            ex_lu[(dt_s, c6)] = (str(ved)[:10], float(vr), sed, sr)
    ret_use, ed_use = np.full(len(df), np.nan), np.empty(len(df), dtype=object)
    ed_use[:] = ""
    op_arr = df["open_ret"].to_numpy(float)
    for i in np.flatnonzero(mask):
        dt_s, c6 = str(df.at[i, "dt"])[:10], str(df.at[i, "c6"]).zfill(6)
        ved, vr, sed, sr = ex_lu[(dt_s, c6)]
        if -0.10 <= op_arr[i] <= -0.03:
            ret_use[i], ed_use[i] = vr, ved
        else:
            ret_use[i], ed_use[i] = sr, sed
    out = df.copy()
    out["ret_use"] = ret_use
    out["ed_use"] = ed_use
    return out


def main() -> None:
    t0 = time.time()
    print("[Step3-20cm] Loading shared W2B, panel20, daily_idx & base 5Y assets...", flush=True)
    base = s7p.build_base_assets_5y()
    w2b = pickle.load(open(W2B_PKL, "rb"))
    all_dts, adjc, csi300, csi1000 = w2b["all_dts"], w2b["adjc"], w2b["csi300"], w2b["csi1000"]

    l4_base = _drop_old_new_cols(w2b["l4"], {"old_ov", "old_p1_d", "old_score_uni"})
    if "margin_elig" in l4_base.columns:
        l4_base = l4_base.drop(columns=["margin_elig"])
    l4_base["sig_date"] = l4_base["sig_date"].astype(str).str[:10]
    l4_base["c6"] = l4_base["c6"].astype(str).str.zfill(6)
    sfc_m = pd.read_parquet(SFC_PQ, columns=["date", "code6", "margin_elig"])
    sfc_m["date"], sfc_m["code6"] = sfc_m["date"].astype(str).str[:10], sfc_m["code6"].astype(str).str.zfill(6)
    l4_base = l4_base.merge(sfc_m.rename(columns={"date": "sig_date", "code6": "c6"}), on=["sig_date", "c6"], how="left")
    del sfc_m

    l2_base = _drop_old_new_cols(w2b["l2"], {"old_ov", "old_score_uni", "old_d_p1", "old_d_p2", "score_l2_old_full"})
    l1_keep_cols = ["dt", "c6", "sw2_max_stk", "v11_4b_exit_date", "v11_4b_ret_030", "simp_exit_date", "simp_ret_030", "old_score_uni", "old_elig_a", "old_elig_b",
                    "space_10d100_t1", "space_30d200_t1", "zdjk_active", "reg_letter_10d", "mkt_ice_3d_max", "z_role", "z_w1", "z_w_ov"]
    l1_w2b = w2b["l1"][[c for c in l1_keep_cols if c in w2b["l1"].columns]].copy()
    del w2b
    gc.collect()

    p20_cols = [
        "dt", "c6", "name", "ret", "open_ret", "adj_open", "adj_c", "ret_5d", "is_st",
        "prev_dt", "prev_ret", "prev_ret_3d", "prev_amt_yi", "prev_real_free_mcap_yi",
        "prev_float_mv_yi", "prev_seal_ratio", "prev_lhb_inst_net_yi", "prev_zt_cnt_60d",
        "prev_zt_cnt_120d", "prev_zt_cnt_20d", "prev_is_zt", "prev_is_yizi", "prev_streak",
        "prev_is_st", "prev_listed_days", "is_yizi_open", "prev_zdjk_active", "prev_halt_10d",
        "prev_reg_letter_10d", "reg_pre", "prev_tox_90d", "tox_pre", "prev_mkt10_zt",
        "prev_mkt20_zt", "mkt20_yz0925", "prev_mkt_amt_yi", "stk_amt_mkt_bps",
        "stk_amt20_mkt_bps", "stk_amt_vs_ma20", "d10_open_ret", "d10_lead_lag_5d",
        "hygiene_std", "kpl180_hit", "d10_plate", "cli_plate",
    ]
    p20 = pd.read_parquet(PANEL20_PQ, columns=p20_cols)
    cal_5y = sorted(p20["dt"].unique().tolist())
    df10_slim = base["df_all_slim"][~base["df_all_slim"]["is_20cm"]].copy()
    p20_slim = p20[~p20["is_st"].eq(True)][["dt", "c6", "ret_5d"]].copy()
    p20_ret_df = p20[["dt", "c6", "ret"]].copy()
    p20_hyg = p20[p20["hygiene_std"].eq(True)].copy().reset_index(drop=True)
    del p20
    gc.collect()

    l1_base, l1_ex_lu = _prepare_l1_base(p20_hyg, l1_w2b, base, cal_5y)
    del p20_hyg
    bw_slim = pd.read_parquet(POOL_BW_PQ, columns=["dt", "c6", "prev_amt_yi"])
    bw_slim["dt"], bw_slim["c6"] = bw_slim["dt"].astype(str).str[:10], bw_slim["c6"].astype(str).str.zfill(6)
    mp_base, dts_mp = _load_mp_base()
    us_df = utl.build_us_tech_for_ashare(cal_5y)
    daily_idx = pickle.load(open(DAILY_IDX_PKL, "rb"))
    gc.collect()

    # Precompute invariant L4 S4.5 deltas & mask (fillna(0.0) matches _u31_data_lib & S6.0 L4_F05_sr)
    sr4 = l4_base["prev_seal_ratio"].fillna(0.0).to_numpy(float)
    yz4 = l4_base["mkt20_yz0925"].fillna(0.0).to_numpy(float)
    d_s45_l4 = ((np.where(sr4 < 0.10, 0.0, np.interp(sr4, [0.10, 0.15], [-2.5, -5.0])) - np.where(sr4 >= 0.10, -5.0, 0.0))
                + (np.where(yz4 == 1.0, -3.0, np.where(yz4 >= 2.0, -5.0, 0.0)) - np.where(yz4 >= 1.0, -5.0, 0.0))) / SD_L4 * 10.0
    km_l4_inv = ((~(l4_base["c1k_below"].fillna(False) & l4_base["old_ov"].fillna(False))).to_numpy(bool)
                 & l4_base["margin_elig"].fillna(False).to_numpy(bool)
                 & (l4_base["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
                 & (l4_base["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3))

    # L2 invariant C2 flags
    fs2 = l2_base["fund_same_chg"].fillna(0.0).to_numpy(float)
    hn2 = l2_base["hn_chg_pct"].fillna(0.0).to_numpy(float)
    br2 = l2_base["brok_orgs90"].fillna(0.0).to_numpy(float)
    km_l2_inv = fs2 < 8.0
    c2_el2 = (hn2 >= 10.0) | (br2 >= 2.0)
    _apply_c2 = lambda scv: np.where(c2_el2, np.where(scv >= 70.0, np.maximum(70.01, scv - 5.0), scv - 5.0), scv)

    # L1 invariant mask
    km_l1_inv = (~(l1_base["c1k_below"].fillna(False) & l1_base["old_ov"].fillna(False))).to_numpy(bool) & (l1_base["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
    l1_w2b_sc = l1_base.merge(l1_w2b[["dt", "c6", "old_score_uni"]], on=["dt", "c6"], how="left")["old_score_uni"].to_numpy(float)

    l2_old_full = None
    csv_rows, diffs_out, pools_save = [], {}, {}
    base_pk: dict[str, pd.DataFrame] = {}

    for arm_name, jpath in ARMS:
        ta = time.time()
        tx = _build_tax_bundle(jpath, base, df10_slim, p20_slim, p20_ret_df, cal_5y, us_df, mp_base, dts_mp)

        # 1. L4 scoring
        l4_a = s7c._attach_kpl_and_w1(l4_base, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], "arm")
        arm_p1_d = s7c._p1_delta(l4_a["arm_act5"].to_numpy(), l4_a["arm_mon5"].to_numpy(), mult=0.5)
        sc_l4 = l4_base["base_score"].to_numpy(float) + arm_p1_d - l4_base["b1_pen"].to_numpy(float) + d_s45_l4

        # 2. L2 scoring (W2B + S6 RkSlope + S6 L2_M30 exit)
        l2_a = s7c._attach_kpl_and_w1(l2_base, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], "arm")
        arm_rk = _attach_l2_amt_rk(l2_a, bw_slim, tx["p180_df"])
        tmp2 = l2_a.copy()
        tmp2["plate_prev_zt_cnt"] = l2_a["arm_plate_prev_zt_cnt"]
        tmp2["plate_amt_rank_20cm"] = arm_rk
        tmp2["kpl_ind_money_confirm_5d"] = l2_a["arm_w1_mon5"]
        tmp2["kpl_flaky_ratio_5d"] = l2_a["arm_w1_flk5"]
        tmp2["kpl_spiral_break_flag"] = l2_a["arm_w1_spb"]
        tmp2["kpl_msg_20d_sum"] = l2_a["arm_w1_msg20"]
        tmp2["theme_us_corr_60d"] = l2_a["arm_us_corr"]
        tmp2["theme_csi_corr_20d"] = l2_a["arm_csi_corr"]
        sc_l2_arm_full = bs.compute_buwen_scores(tmp2)["total"]
        if arm_name == "0_Baseline_KPL":
            l2_old_full = sc_l2_arm_full.copy()
        arm_dp1 = s7c._p1_delta(l2_a["arm_act5"].to_numpy(), l2_a["arm_mon5"].to_numpy(), mult=1.0)
        arm_dp2 = s7c._l2_p2(l2_a["arm_c2p"].to_numpy(), l2_a["arm_seal"].to_numpy())
        sc_l2_pre_w2b = (
            l2_base["old_score_uni"].to_numpy(float)
            + (sc_l2_arm_full - l2_old_full) / SD_L2 * 10.0
            - (l2_base["old_d_p1"].to_numpy(float) + l2_base["old_d_p2"].to_numpy(float))
            + (arm_dp1 + arm_dp2)
        )
        rk_old_w = np.where(arm_rk == 1, 1.0, np.where(arm_rk == 2, 0.4, 0.0))
        rk_new_w = np.where(arm_rk == 1, 1.0, np.where(arm_rk == 2, 0.6, 0.3))
        pz_arm = l2_a["arm_plate_prev_zt_cnt"].fillna(0.0).to_numpy(float)
        d_rk_s6 = 3.0 * s7p.pwl(pz_arm, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new_w - rk_old_w) / SD_L2 * 10.0
        sc_l2_w2b = _apply_c2(sc_l2_pre_w2b)
        sc_l2_s6 = _apply_c2(sc_l2_pre_w2b + d_rk_s6)
        l2_m30_df = _apply_l2_m30_df(l2_a, daily_idx)

        # 3. L1 scoring across FULL p20_hyg
        arm_pwl = s7c._compute_l1_pwl_cols(l1_base, tx["p180_df"])
        el_a, el_b = arm_pwl["elig_a"].to_numpy(bool), arm_pwl["elig_b"].to_numpy(bool)
        el_u = el_a | el_b
        l1_sub = l1_base.loc[el_u].copy().reset_index(drop=True)
        l1_sub["pwl_elig_a"] = el_a[el_u]
        l1_sub["pwl_elig_b"] = el_b[el_u]
        l1_sub["pwl_raw_b"] = arm_pwl["raw_b"].to_numpy(float)[el_u]
        l1_sub = s7c._attach_kpl_and_w1(l1_sub, tx["p180_df"], tx["p1_map"], tx["cb_map"], tx["w1_ts"], tx["corr_map"], tx["yest_top3"], "arm")
        km20 = tx["kmap_20d"].rename(columns={"kpl_plate": "arm_kp20"})
        l1_sub = l1_sub.merge(km20, on=["dt", "c6"], how="left")
        w1_sub = tx["w1_ts"][["dt", "industry", "solid_ewma_7d", "ind_money_confirm_5d", "flaky_ratio_5d", "spiral_break_flag"]].rename(
            columns={"industry": "arm_kp20", "solid_ewma_7d": "kpl_solid_ewma_7d", "ind_money_confirm_5d": "kpl_ind_money_confirm_5d",
                     "flaky_ratio_5d": "kpl_flaky_ratio_5d", "spiral_break_flag": "kpl_spiral_break_flag"}
        ).drop_duplicates(["dt", "arm_kp20"])
        l1_sub = l1_sub.merge(w1_sub, on=["dt", "arm_kp20"], how="left")
        sc_no_a2 = score_20cm_continuous(l1_sub, use_kpl=True, use_a2=False)
        a2_adj = np.where((l1_sub["dt"] >= "2025-02-13").to_numpy(bool), compute_a2_continuous_adj(l1_sub), 0.0)
        sc_l1_raw = sc_no_a2 + a2_adj
        l1_dp1 = s7c._p1_delta(l1_sub["arm_act5"].to_numpy(), l1_sub["arm_mon5"].to_numpy(), mult=1.0)
        l1_dp2 = s7c._l1_p2_siph(l1_sub["arm_yz09"].to_numpy())
        sc_l1_w2b = 70.0 + (sc_l1_raw - THR_L1) / SD_L1 * 10.0 + l1_dp1 + l1_dp2
        spb_hit = l1_sub["kpl_solid_ewma_7d"].notna().to_numpy(bool) & l1_sub["kpl_spiral_break_flag"].fillna(False).to_numpy(bool)
        sc_l1_s6 = sc_l1_w2b + np.where(spb_hit, 4.0, 0.0) / SD_L1 * 10.0
        km_l1_sub = km_l1_inv[el_u]
        need_ex = km_l1_sub & ((sc_l1_w2b >= 68.5) | (sc_l1_s6 >= 68.5))
        l1_sub = _ensure_l1_exits(l1_sub, need_ex, l1_ex_lu, daily_idx, base)

        if arm_name == "0_Baseline_KPL":
            assert float(np.max(np.abs(sc_l4 - d_s45_l4 - l4_base["old_score_uni"].to_numpy(float)))) < 1e-9
            assert float(np.max(np.abs(sc_l2_pre_w2b - l2_base["old_score_uni"].to_numpy(float)))) < 1e-9
            ov_m = pd.Series(l1_w2b_sc[el_u]).notna().to_numpy(bool)
            assert float(np.max(np.abs(sc_l1_w2b[ov_m] - l1_w2b_sc[el_u][ov_m]))) < 1e-9

        # Build leg & merged candidates
        c_l4 = _make_cands_df(l4_a, sc_l4, km_l4_inv, "L4_V11_DeepOpen", 70.0)
        c_l2_w = _make_cands_df(l2_a, sc_l2_w2b, km_l2_inv, "L2_Inst", 70.0)
        c_l2_s = _make_cands_df(l2_m30_df.assign(arm_kp_eff=l2_a["arm_kp_eff"]), sc_l2_s6, km_l2_inv, "L2_Inst", 70.0)
        c_l1_w = _make_cands_df(l1_sub, sc_l1_w2b, km_l1_sub, "L1_LowOpen", 70.0)
        c_l1_s = _make_cands_df(l1_sub, sc_l1_s6, km_l1_sub, "L1_LowOpen", 70.0)

        def _merge_prio(df4: pd.DataFrame, df2: pd.DataFrame, df1: pd.DataFrame) -> pd.DataFrame:
            parts = [df4.assign(leg_rank=1, score=df4["score"] + 3000.0), df2.assign(leg_rank=2, score=df2["score"] + 2000.0), df1.assign(leg_rank=3, score=df1["score"] + 1000.0)]
            m = pd.concat(parts, ignore_index=True)
            if m.empty:
                return m
            m = m.sort_values(["dt", "c6", "leg_rank", "score", "tie_bps"], ascending=[True, True, True, False, False], kind="mergesort")
            return m.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

        c_m_w = _merge_prio(c_l4, c_l2_w, c_l1_w)
        c_m_s = _merge_prio(c_l4, c_l2_s, c_l1_s)

        leg_runs = [("L4", c_l4), ("L2_W2B", c_l2_w), ("L2_S6", c_l2_s), ("L1_W2B", c_l1_w), ("L1_S6", c_l1_s), ("MERGED_W2B", c_m_w), ("MERGED_S6", c_m_s)]
        diffs_out[arm_name] = {
            "l1_elig_b_n": int(el_b.sum()), "l1_kpl180_hit_n": int((l1_sub["arm_kpl180_hit"] == 1).sum()),
            "l4_cand_n": len(c_l4), "l2_cand_n": len(c_l2_w), "l1_cand_n": len(c_l1_w),
        }
        for lg, cdf in leg_runs:
            ev = _eval_cands_20cm(cdf, lg, all_dts, adjc, csi300, csi1000)
            pk5 = ev["P5_5Y"]["_picked80"]
            if arm_name == "0_Baseline_KPL":
                base_pk[lg] = pk5
            diffs_out[arm_name][lg] = _diff_20cm(base_pk[lg], pk5, cdf)
            for ep, _, _ in EPOCHS:
                rec = {k: v for k, v in ev[ep].items() if k != "_picked80"}
                csv_rows.append({"leg": lg, "taxonomy": arm_name, "epoch": ep, **rec})

        # Save Step 4 S6.0 pools (preserve all near/passing candidates for S6.0 A4_18/E02/T9a/Abn)
        def _pack_s6(df_src: pd.DataFrame, sc_w: np.ndarray, sc_s: np.ndarray, km_v: np.ndarray, leg_nm: str, thr_save: float = 68.5) -> pd.DataFrame:
            m = km_v & ((sc_w >= thr_save) | (sc_s >= thr_save)) & df_src["ret_use"].notna()
            s = df_src.loc[m].copy()
            if s.empty:
                return pd.DataFrame()
            s["sc_w2b"] = sc_w[m]
            s["sc_s6"] = sc_s[m]
            s["leg_nm"] = leg_nm
            keep_c = [c for c in ("dt", "sig_date", "c6", "name", "arm_kp_eff", "leg_nm", "sc_w2b", "sc_s6", "ret_use", "ed_use",
                                  "tie_bps", "adj_open", "open_ret", "prev_amt_yi", "sw2_max_stk", "mkt_ice_3d_max", "c1k_below", "old_ov",
                                  "space_10d100_t1", "space_30d200_t1", "zdjk_active", "reg_letter_10d", "z_role", "z_w1", "z_w_ov") if c in s.columns]
            return s[keep_c].reset_index(drop=True)

        pools_save[arm_name] = {
            "L4": _pack_s6(l4_a, sc_l4, sc_l4, km_l4_inv, "s_20cm_l4_v11"),
            "L2": _pack_s6(l2_m30_df.assign(arm_kp_eff=l2_a["arm_kp_eff"]), sc_l2_w2b, sc_l2_s6, km_l2_inv, "s_20cm_l2_inst"),
            "L1": _pack_s6(l1_sub, sc_l1_w2b, sc_l1_s6, km_l1_sub, "s_20cm_l1_lowopen"),
        }

        m_r = [r for r in csv_rows if r["taxonomy"] == arm_name and r["epoch"] == "P5_5Y"]
        by_lg = {r["leg"]: r for r in m_r}
        print(
            f"  {arm_name:20s} | L4:{by_lg['L4']['n']:3d}t {by_lg['L4']['nav80']:5.2f}x | "
            f"L2:{by_lg['L2_W2B']['n']:3d}t {by_lg['L2_W2B']['nav80']:5.2f}x(S6:{by_lg['L2_S6']['nav80']:5.2f}x) | "
            f"L1:{by_lg['L1_W2B']['n']:3d}t {by_lg['L1_W2B']['nav80']:5.2f}x(eligB={diffs_out[arm_name]['l1_elig_b_n']}) | "
            f"MrgS6:{by_lg['MERGED_S6']['n']:3d}t {by_lg['MERGED_S6']['nav80']:6.2f}x ({time.time()-ta:.1f}s)",
            flush=True,
        )
        del tx, l4_a, l2_a, l2_m30_df, l1_sub, arm_pwl
        gc.collect()

    pd.DataFrame(csv_rows).to_csv(OUT_DIR / "step3_20cm_summary.csv", index=False)
    (OUT_DIR / "step3_20cm_diffs.json").write_text(json.dumps(diffs_out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(OUT_DIR / "_cache/s3_20cm_pools.pkl", "wb") as f:
        pickle.dump(pools_save, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step3-20cm DONE in {time.time()-t0:.1f}s] Saved summary, diffs, _cache/s3_20cm_pools.pkl", flush=True)


if __name__ == "__main__":
    main()
