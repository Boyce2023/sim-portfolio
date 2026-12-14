#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD068 Wave 0: Forensics script for live vs offline L5.2/L5.3 parity & silent fault audit."""
from __future__ import annotations

import os
import sys

for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
sys.dont_write_bytecode = True

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

import csv
import gc
import importlib.util
import json
import resource
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
V3_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
L51_DIR = ROOT / "sim-portfolio/l51_factor_lab"
RD062_DIR = ROOT / "sim-portfolio/backtests_astock2/rd062_mainline_master_l52_20261214"
RD064_DIR = ROOT / "sim-portfolio/backtests_astock2/rd064_wave_leader_engine_20261214"
RD067_DIR = ROOT / "sim-portfolio/backtests_astock2/rd067_l60_ground_up_rebuild_20261214"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/rd068_grand_marathon_and_parity_20261214"

for _p in (str(V3_DIR), str(L50_DIR), str(L51_DIR), str(RD062_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l41_live_engine as l41
import l46_rules as l46
import l48_attention_rules as l48
import l50_referee as ref
import l53_track_guard as l53
import stage1_experiments as exp_lib
import stage4_l50_modules as s4m

assert "yfinance" not in sys.modules, "D12 VIOLATION"

MASTER_PQ = L50_DIR / "l50_master_panel_2021_2026.parquet"
SANITY_PQ = L50_DIR / "l50_sanity_20261208.parquet"
CUTOFF = "2026-12-08"

# 30 cross-year multi-branch sample dates (2021-2026):
# POL, US, SG, PB, L5.3 veto, POL T4 penalty, VOL1D, and full 2026-11-25..2026-12-08 live week
SAMPLE_DATES = [
    "2021-04-28", "2021-06-21", "2021-06-25",
    "2022-03-16",
    "2024-09-26", "2024-10-30",
    "2025-02-20", "2025-04-01", "2025-04-11", "2025-06-05",
    "2025-09-05", "2025-11-10", "2025-11-20", "2025-11-28",
    "2026-01-15", "2026-01-28", "2026-04-01", "2026-04-02",
    "2026-05-28", "2026-06-09", "2026-06-30", "2026-07-31",
    "2026-08-05", "2026-11-10",
    "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30",
    "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08",
]


def _load_offline_truth(dates: list[str]) -> pd.DataFrame:
    """Load offline L5.2 / L5.3 / L53_POL_HYB truth for `dates` from master + sanity parquets."""
    import pyarrow.parquet as pq

    all_cols = [c for c in pq.ParquetFile(MASTER_PQ).schema_arrow.names if not c.startswith("fwd_")]
    m_dates = [d for d in dates if d <= "2026-12-02"]
    s_dates = [d for d in dates if d > "2026-12-02"]
    m_df = pd.read_parquet(MASTER_PQ, columns=all_cols, filters=[("date", "in", m_dates)]) if m_dates else pd.DataFrame()
    s_df = pd.read_parquet(SANITY_PQ, columns=all_cols, filters=[("date", "in", s_dates)]) if s_dates else pd.DataFrame()
    df = pd.concat([m_df, s_df], ignore_index=True).sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del m_df, s_df

    px = ref._get_px(CUTOFF)
    sp_w04 = importlib.util.spec_from_file_location("w04", RD064_DIR / "04_wave_elo_strategy_backtest.py")
    w04 = importlib.util.module_from_spec(sp_w04)
    sp_w04.loader.exec_module(w04)

    # 1) Master dates (<= 2026-12-02): exact RD062/RD067 build_exact_l52_base
    is_m = df["date"].astype(str).to_numpy() <= "2026-12-02"
    df_m = df.loc[is_m].reset_index(drop=True)
    b52_m = exp_lib.build_exact_l52_base(df_m, px, "2026-12-02")

    # 2) Sanity dates (> 2026-12-02): exact stage4_l50_modules reconstruction + L5.2 PB/VOL1D
    is_s = ~is_m
    df_s = df.loc[is_s].reset_index(drop=True)
    bun_s = s4m.build_pit_bundle(df_s, px, CUTOFF) if len(df_s) else None
    out_s = s4m.apply_spec(df_s, bun_s, "L5_CORE_CLEAN") if len(df_s) else None

    mr = pd.read_parquet(
        ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
    ).drop_duplicates("trade_date")
    amt_map = dict(zip(mr["trade_date"].astype(str).str[:10], mr["mkt_amt_yi"].astype(float)))
    elo_d, awh_d, _ = w04.load_pit_upstream(CUTOFF)
    mm = pd.read_parquet(
        ROOT / "sim-portfolio/data/mainline_master/all_a_mainline_pit_5y.parquet",
        columns=["as_of_date", "code6", "stock_ml_rank", "l1_id", "l2_id", "core_tier"],
        filters=[("as_of_date", "<=", CUTOFF)],
    )
    mm = mm[(mm["stock_ml_rank"] == 1) & (mm["as_of_date"].astype(str).str[:10] <= CUTOFF)].drop_duplicates(["as_of_date", "code6"]).copy()
    mm["asof_ns"] = pd.to_datetime(mm["as_of_date"]).astype("int64")
    mm = mm.sort_values(["asof_ns", "code6"])

    def _finish_block(sub_df: pd.DataFrame, sc52: np.ndarray, br: np.ndarray, tr: np.ndarray, hd: np.ndarray, tie: np.ndarray, veto: np.ndarray | None, orig_top1: dict[int, int]) -> pd.DataFrame:
        ta = w04.build_track_a_features(sub_df, elo_d, awh_d, amt_map)
        veto_m2 = (ta["mkt"] >= 13000.0) & (ta["miss_s"] >= 2.0)
        sc53 = sc52.copy()
        ent_ti = sub_df["sig_ti"].to_numpy(np.int32) + 1
        bad_ets = [et for et, r0 in orig_top1.items() if br[r0] != "POL" and br[r0] != "ROT" and br[r0] != "NONE" and veto_m2[r0]]
        if bad_ets:
            sc53[np.isin(ent_ti, bad_ets)] = -1e9
        dk = pd.DataFrame({"_i": np.arange(len(sub_df), dtype=np.int32), "dt_ns": pd.to_datetime(sub_df["date"]).astype("int64"), "code6": sub_df["code6"].astype(str).str.zfill(6)}).sort_values(["dt_ns", "code6"])
        al = pd.merge_asof(dk, mm[["asof_ns", "code6", "l1_id", "l2_id", "core_tier"]], left_on="dt_ns", right_on="asof_ns", by="code6", direction="backward").sort_values("_i").reset_index(drop=True)
        ct = al["core_tier"].fillna("NONE").astype(str).to_numpy()
        is_pol_t4 = (br == "POL") & (sc53 >= 95.0) & (ct == "T4_边缘观察")
        sc53h = np.where(is_pol_t4, np.maximum(sc53 - 10.0, 95.01), sc53)
        sub_out = sub_df.copy()
        sub_out["off_sc52"] = sc52
        sub_out["off_sc53"] = sc53
        sub_out["off_sc53h"] = sc53h
        sub_out["off_br"] = br
        sub_out["off_tr"] = tr
        sub_out["off_hd"] = hd
        sub_out["off_tie"] = tie
        sub_out["off_veto_m2"] = veto_m2
        sub_out["off_miss_s"] = ta["miss_s"]
        sub_out["off_mkt_yi"] = ta["mkt"]
        sub_out["off_core_tier"] = ct
        sub_out["off_sv_org30"] = np.nan
        sub_out["off_bt_rfm60"] = np.nan
        return sub_out

    res_parts = []
    if len(df_m):
        res_m = _finish_block(df_m, b52_m["sc_l52"], b52_m["br"], b52_m["tr"], b52_m["hd"], b52_m["tie"], b52_m["veto"], b52_m["orig_top1"])
        res_m["off_sv_org30"] = b52_m["bun"]["sv_org_30d"]
        res_m["off_bt_rfm60"] = b52_m["bun"]["bt_inst_rfm_pct_60d"]
        res_parts.append(res_m)
    if len(df_s):
        sc_s = out_s["sc"].copy()
        br_s = out_s["br"]
        dma20_s = df_s["dist_ma20"].fillna(0.0).to_numpy(np.float64)
        old_pb = np.interp(dma20_s, [-0.015, 0.04, 0.12, 0.20], [14.0, 16.0, 8.0, 0.0])
        new_pb = np.where((dma20_s >= -0.03) & (dma20_s <= 0.08), 15.0, 0.0)
        sc_s = np.where((br_s == "PB") & (sc_s > -1e8), sc_s - old_pb + new_pb, sc_s)
        import l51_lab_core as core_l51
        avm_c, avm_p = core_l51.compute_exact_avm_pair(df_s, px)
        v1d_s = (br_s != "POL") & np.isfinite(avm_p) & (avm_p < 1.5) & (avm_c >= 1.8)
        sc_s[(sc_s >= 95.0) & v1d_s] = -1e9
        i1_s = int(np.searchsorted(px["dates"], CUTOFF, side="right")) - 1
        ot1_s, *_ = ref._pick_and_sort_pool(df_s, sc_s, out_s["hd"], None, None, -2.0, 4.5, 95.0, out_s["tr"], out_s["tie"], out_s["veto"], i1_s)
        res_s = _finish_block(df_s, sc_s, br_s, out_s["tr"], out_s["hd"], out_s["tie"], out_s["veto"], ot1_s)
        res_s["off_sv_org30"] = bun_s["sv_org_30d"]
        res_s["off_bt_rfm60"] = bun_s["bt_inst_rfm_pct_60d"]
        res_parts.append(res_s)

    out_df = pd.concat(res_parts, ignore_index=True)
    ref._PX_CACHE.clear()
    gc.collect()
    return out_df


def run_parity_forensics() -> None:
    off_df = _load_offline_truth(SAMPLE_DATES)
    off_df["date_s"] = off_df["date"].astype(str).str[:10]
    off_df["code6"] = off_df["code6"].astype(str).str.zfill(6)

    env = l41.build_l41_env(as_of_date=CUTOFF, eval_dates=SAMPLE_DATES, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env, CUTOFF)
    l48_ctx = l48.build_l48_ctx(CUTOFF)
    l53_ctx = l53.build_l53_ctx(CUTOFF, use_live_master_from="2026-12-14")

    diff_rows: list[dict[str, Any]] = []
    day_summary: list[dict[str, Any]] = []

    for dt in SAMPLE_DATES:
        sub_off = off_df[off_df["date_s"] == dt].copy()
        res52_eod = l46.score_l46_date(env, dt, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L52_SPEC, overlay_pq=None, l48_ctx=l48_ctx)
        res53_eod = l46.score_l46_date(env, dt, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L53_SPEC, overlay_pq=None, l48_ctx=l48_ctx, l53_ctx=l53_ctx)
        res53_t1o = l46.score_l46_date(env, dt, apply_t1_open_filter=True, aux=aux, spec=l46.FROZEN_L53_SPEC, overlay_pq=None, l48_ctx=l48_ctx, l53_ctx=l53_ctx)

        # Offline passed pools: (A) all sc>=95, (B) buyable + sweet [-2.0, +4.5]
        off_all = sub_off[sub_off["off_sc53h"] >= 95.0].copy()
        off_buy = sub_off[
            (sub_off["off_sc53h"] >= 95.0)
            & (sub_off["buyable_t1o"].to_numpy() == 1)
            & (sub_off["t1_open_gap_pct"].to_numpy() >= -2.0)
            & (sub_off["t1_open_gap_pct"].to_numpy() <= 4.5)
        ].copy()
        off_buy = off_buy.sort_values(["off_tr", "off_sc53h", "off_tie", "code6"], ascending=[False, False, False, True])
        off_all_map = {r.code6: r for r in off_all.itertuples(index=False)}
        off_all_full_map = {r.code6: r for r in sub_off.itertuples(index=False)}
        off_buy_codes = off_buy["code6"].tolist()

        # Live EOD L5.3 passed
        lp_eod = {str(r["code"]).zfill(6): r for r in res53_eod["passed"]}
        lp_eod_all = {str(r["code"]).zfill(6): r for r in res53_eod["candidates"]}
        lp_t1o = {str(r["code"]).zfill(6): r for r in res53_t1o["passed"]}
        lp52_eod = {str(r["code"]).zfill(6): r for r in res52_eod["passed"]}

        all_codes = sorted(set(lp_eod.keys()) | set(off_all_map.keys()) | set(lp_t1o.keys()))
        max_abs_diff_53 = 0.0
        max_abs_diff_52 = 0.0
        for c6 in all_codes:
            r_live = lp_eod.get(c6) or lp_eod_all.get(c6)
            r_t1o = lp_t1o.get(c6)
            r_52 = lp52_eod.get(c6)
            r_off = off_all_full_map.get(c6)

            l53_sc = float(r_live["score"]) if (r_live and float(r_live["score"]) > -1e8) else np.nan
            l52_sc = float(r_52["score"]) if (r_52 and float(r_52["score"]) > -1e8) else np.nan
            o53_sc = float(r_off.off_sc53h) if (r_off is not None and float(r_off.off_sc53h) > -1e8) else np.nan
            o52_sc = float(r_off.off_sc52) if (r_off is not None and float(r_off.off_sc52) > -1e8) else np.nan

            abs_d53 = abs(l53_sc - o53_sc) if (np.isfinite(l53_sc) and np.isfinite(o53_sc)) else np.nan
            abs_d52 = abs(l52_sc - o52_sc) if (np.isfinite(l52_sc) and np.isfinite(o52_sc)) else np.nan
            if np.isfinite(abs_d53):
                max_abs_diff_53 = max(max_abs_diff_53, abs_d53)
            if np.isfinite(abs_d52):
                max_abs_diff_52 = max(max_abs_diff_52, abs_d52)

            bd = (r_live.get("breakdown") or {}) if r_live else {}
            l50d = (r_live.get("l50_detail") or {}) if r_live else {}
            in_live_pass = c6 in lp_eod
            in_off_pass = c6 in off_all_map
            in_t1o_pass = c6 in lp_t1o
            in_off_buy = c6 in off_buy_codes

            diff_rows.append({
                "date": dt,
                "code6": c6,
                "name": str(r_live["name"]) if r_live else (str(r_off.name) if r_off is not None else ""),
                "in_live_eod_pass": in_live_pass,
                "in_live_t1o_pass": in_t1o_pass,
                "in_off_all_pass": in_off_pass,
                "in_off_buy_pass": in_off_buy,
                "live_br": str(r_live.get("branch", "")) if r_live else "",
                "off_br": str(r_off.off_br) if r_off is not None else "",
                "live_sc53": round(l53_sc, 6) if np.isfinite(l53_sc) else np.nan,
                "off_sc53h": round(o53_sc, 6) if np.isfinite(o53_sc) else np.nan,
                "abs_diff_sc53": round(abs_d53, 6) if np.isfinite(abs_d53) else np.nan,
                "live_sc52": round(l52_sc, 6) if np.isfinite(l52_sc) else np.nan,
                "off_sc52": round(o52_sc, 6) if np.isfinite(o52_sc) else np.nan,
                "abs_diff_sc52": round(abs_d52, 6) if np.isfinite(abs_d52) else np.nan,
                "live_sc_b1": bd.get("sc_b1"),
                "live_w4a": bd.get("w4a_adj"),
                "off_fine_sub": round(float(r_off.fine_sub_buw), 4) if r_off is not None else np.nan,
                "live_fine_sub": bd.get("fine_sub_buw"),
                "live_l50_delta": r_live.get("l50_delta") if r_live else np.nan,
                "live_t4": bd.get("t2_dual_t4"),
                "off_t4": round(float(r_off.t2_dual_t4), 2) if r_off is not None else np.nan,
                "live_miss_s": r_live.get("wave_elo_miss_streak") if r_live else np.nan,
                "off_miss_s": int(r_off.off_miss_s) if r_off is not None else np.nan,
                "live_ct": r_live.get("mainline_core_tier") if r_live else "",
                "off_ct": str(r_off.off_core_tier) if r_off is not None else "",
                "live_t1o_tier": r_t1o.get("tier") if r_t1o else np.nan,
                "off_tr": int(r_off.off_tr) if r_off is not None else np.nan,
                "buyable_t1o": int(r_off.buyable_t1o) if r_off is not None else np.nan,
                "t1_gap": round(float(r_off.t1_open_gap_pct), 2) if r_off is not None else np.nan,
                "live_sv30": l50d.get("sv_org_30d"),
                "off_sv30": int(r_off.off_sv_org30) if (r_off is not None and np.isfinite(r_off.off_sv_org30)) else np.nan,
                "live_bt60": l50d.get("bt_inst_rfm_pct_60d"),
                "off_bt60": round(float(r_off.off_bt_rfm60), 4) if (r_off is not None and np.isfinite(r_off.off_bt_rfm60)) else np.nan,
                "live_blocked_reason": str(r_live.get("blocked_reason") or ("L53_VETO" if r_live.get("l53_vetoed") else "")) if r_live else "",
            })

        eod_top1 = str(res53_eod["passed"][0]["code"]).zfill(6) if res53_eod["passed"] else "CASH"
        t1o_top1 = str(res53_t1o["passed"][0]["code"]).zfill(6) if res53_t1o["passed"] else "CASH"
        off_top1 = off_buy_codes[0] if off_buy_codes else "CASH"
        eod_set_eq = set(lp_eod.keys()) == set(off_all_map.keys())
        m53 = res53_eod.get("l53_meta") or {}
        day_summary.append({
            "date": dt,
            "live_eod_n": len(lp_eod),
            "off_all_n": len(off_all_map),
            "set_eq": eod_set_eq,
            "eod_top1": eod_top1,
            "t1o_top1": t1o_top1,
            "off_buy_top1": off_top1,
            "t1o_eq_off_top1": (t1o_top1 == off_top1),
            "max_abs_diff_53": round(max_abs_diff_53, 5),
            "max_abs_diff_52": round(max_abs_diff_52, 5),
            "live_m2_veto": bool(m53.get("nonpol_miss2_veto")),
            "live_t4_pen_n": len(m53.get("pol_t4_penalized") or []),
            "only_live": sorted(set(lp_eod.keys()) - set(off_all_map.keys())),
            "only_off": sorted(set(off_all_map.keys()) - set(lp_eod.keys())),
        })

    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(OUT_DIR / "w0_parity_diff_table.csv", index=False, encoding="utf-8-sig")
    sum_df = pd.DataFrame(day_summary)
    print("\n=== PARITY SUMMARY (34 DATES) ===")
    print(sum_df.to_string(index=False))
    print(f"\nGlobal max_abs_diff_53={sum_df['max_abs_diff_53'].max():.6f} | max_abs_diff_52={sum_df['max_abs_diff_52'].max():.6f}")
    print(f"Days with set mismatch: {(~sum_df['set_eq']).sum()}/{len(sum_df)}")
    print(f"Days with T1O top1 != Off buy top1: {(~sum_df['t1o_eq_off_top1']).sum()}/{len(sum_df)}")
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"Peak RSS: {rss_mb:.1f} MB")


if __name__ == "__main__":
    run_parity_forensics()
