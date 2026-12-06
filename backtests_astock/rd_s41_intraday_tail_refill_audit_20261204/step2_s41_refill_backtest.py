#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s41_refill_backtest.py — Exact Pure S4.1 intraday & tail empty-slot refill showdown + D15 & per-leg audit."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
I5M_DIR = SIM / "backtests_astock/rd_20cm_intraday_5m_amp_20261204"

for _p in (OUT_DIR, YF_DIR, U31_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s41_refill_lib as s41  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_metrics_lib as yml  # noqa: E402
import _u31_scorers as sc31  # noqa: E402


def _build_l3_refill_records(
    assets: dict[str, Any],
    exit_mode: str = "v11_4b_hybrid",
    select_mode: str = "batch_1125_1400",
    hhmm_min: int = 0,
    hhmm_max: int = 1405,
    thr_uni: float = 70.0,
    p_mult: np.ndarray | None = None,
    refill_prio: float = 10.0,
) -> dict[str, list[dict[str, Any]]]:
    """Build exact 030 & 080 L3_Intraday5m refill records with exact intraday buy_ao MTM."""
    uf = assets["u_full"]
    d20 = assets["d20"]
    ns = sc31.compute_dev_norm_stats(uf)
    u = sc31.build_unified_candidates(
        uf, ns, {"thr_uni": thr_uni}, ydl.FINAL_4_ACT, exit_mode, "fifo_all", True, p_mult=p_mult,
    )
    l3 = u[(u["leg"] == "L3_Intraday5m") & (u["hhmm"] >= hhmm_min) & (u["hhmm"] <= hhmm_max) & u["ret_gross"].notna()].copy()
    if select_mode == "batch_1125_1400":
        l3["_batch"] = np.where(l3["hhmm"] <= 1125, 1125, np.where(l3["hhmm"] <= 1405, 1400, 1445))
        l3 = l3.sort_values(["dt", "_batch", "score", "tie_bps"], ascending=[True, True, False, False]).drop_duplicates(["dt", "_batch"], keep="first")
    elif select_mode == "daily_top1":
        l3 = l3.sort_values(["dt", "score", "tie_bps"], ascending=[True, False, False]).drop_duplicates("dt", keep="first")

    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in l3.itertuples(index=False):
            c6, bd, ed = str(r.c6).zfill(6), str(r.dt)[:10], str(r.exit_dt)[:10]
            dc = d20.get(c6)
            nr, pairs = s41._build_mtm_from_buy_ao(dc, bd, ed, float(r.buy_ao), fee)
            if not np.isfinite(nr) or not pairs:
                continue
            bh = int(r.hhmm)
            bh_norm = 1125 if bh <= 1125 else (1400 if bh <= 1405 else bh)
            recs.append({
                "buy_date": bd, "buy_hhmm": bh_norm, "orig_bar_hhmm": bh,
                "exit_date": ed, "exit_hhmm": 1500,
                "code6": c6, "name": c6,
                "strategy": "20cm_refill", "tier": "L3_Intraday5m", "leg": "L3_Intraday5m",
                "score": float(r.score), "net_ret": float(nr), "is_untrig": False,
                "mtm_pairs_json": json.dumps(pairs),
                "tie_amt_bps": float(r.tie_bps), "buy_ao": float(r.buy_ao),
                "v11_branch": f"L3_{exit_mode}", "is_b2_multiday": False,
                "refill_prio": refill_prio,
            })
        out[fm] = recs
    return out


def _build_tail1445_records(
    assets: dict[str, Any],
    mode: str = "l3_ge73",  # "l3_ge73" | "fund5"
    refill_prio: float = 20.0,
) -> dict[str, list[dict[str, Any]]]:
    """Build exact 14:45 tail-session 20cm refill records (buy at 14:50 bar open, T+1 ZTRide/close)."""
    uf = assets["u_full"]
    d20 = assets["d20"]
    ns = sc31.compute_dev_norm_stats(uf)
    u = sc31.build_unified_candidates(uf, ns, {"thr_uni": 70.0}, ydl.FINAL_4_ACT, "v11_4b_hybrid", "fifo_all", True, return_all_scored=True)
    l3_sc = u[u["leg"] == "L3_Intraday5m"][["dt", "c6", "score", "tie_bps", "exit_dt"]].rename(
        columns={"score": "l3_score", "exit_dt": "l3_exit_dt"}
    )
    raw = pd.read_parquet(OUT_DIR / "_cache/path_anatomy_raw.parquet")
    sc20 = pd.read_parquet(I5M_DIR / "_cache/scored_20cm_pool.parquet")
    b5 = pd.read_parquet(I5M_DIR / "_cache/intraday_5m_20cm_full.parquet")
    b5["c6"] = b5["c6"].astype(str).str.zfill(6)
    b5["dt"] = b5["dt"].astype(str).str[:10]
    b1450 = b5[b5["hhmm_int"] == 1450][["c6", "dt", "open"]].rename(columns={"open": "open_1450"})

    r1445 = raw[(raw["board"] == "20cm") & (raw["cp_hhmm"] == 1445)].merge(
        sc20[["dt", "c6", "prev_fund_cnt", "prev_stk_amt_mkt_bps", "exit_dt_ztride", "exit_dt_t1"]], on=["dt", "c6"], how="left"
    ).merge(l3_sc, on=["dt", "c6"], how="left").merge(b1450, on=["dt", "c6"], how="left")

    if mode == "l3_ge73":
        sub = r1445[r1445["l3_score"].fillna(0) >= 73.0].copy()
        sub["rank_sc"] = sub["l3_score"]
    else:
        sub = r1445[
            (r1445["prev_fund_cnt"].fillna(0) >= 5)
            & (r1445["ret_now"].between(0.04, 0.12))
            & (r1445["dist_vwap"].between(-0.005, 0.02))
            & (r1445["day_pos"] >= 0.55)
        ].copy()
        sub["rank_sc"] = sub["prev_fund_cnt"].fillna(0) * 10.0 + sub["ret_now"] * 100.0

    sub["tie_bps"] = sub["prev_stk_amt_mkt_bps"].fillna(0.0)
    sub = sub.sort_values(["dt", "rank_sc", "tie_bps"], ascending=[True, False, False]).drop_duplicates("dt", keep="first")

    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in sub.itertuples(index=False):
            c6, bd = str(r.c6).zfill(6), str(r.dt)[:10]
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            # Rescale open_1450 consistently with daily open if split-adjusted
            op_1450 = float(r.open_1450) if np.isfinite(r.open_1450) and r.open_1450 > 0 else np.nan
            if not np.isfinite(op_1450):
                continue
            d_op = float(dc["open"][b0])
            # Estimate buy_ao via pre_c * (1 + ret_1450) or direct op_1450 * adjf if aligned
            # Better: use raw net30/net80 -> infer exact buy_ao from exit close!
            ed = str(r.exit_dt_ztride) if isinstance(r.exit_dt_ztride, str) and r.exit_dt_ztride in dc["d2i"] else (
                dc["dates"][b0 + 1] if b0 + 1 < len(dc["dates"]) else ""
            )
            if not ed or ed not in dc["d2i"]:
                continue
            # Use exact buy_ao from net30 if T+1 close matches, else op_1450 * adjf
            ed_t1 = str(r.exit_dt_t1) if isinstance(r.exit_dt_t1, str) and r.exit_dt_t1 in dc["d2i"] else dc["dates"][min(b0 + 1, len(dc["dates"]) - 1)]
            gross_t1 = (1.0 + float(r.net30)) / (1.0 - 0.0030)
            buy_ao = float(dc["ac"][dc["d2i"][ed_t1]]) / gross_t1
            nr, pairs = s41._build_mtm_from_buy_ao(dc, bd, ed, buy_ao, fee)
            if not np.isfinite(nr) or not pairs:
                continue
            recs.append({
                "buy_date": bd, "buy_hhmm": 1445, "orig_bar_hhmm": 1450,
                "exit_date": ed, "exit_hhmm": 1500,
                "code6": c6, "name": c6,
                "strategy": "20cm_refill", "tier": f"Tail1445_{mode}", "leg": f"Tail1445_{mode}",
                "score": float(r.rank_sc), "net_ret": float(nr), "is_untrig": False,
                "mtm_pairs_json": json.dumps(pairs),
                "tie_amt_bps": float(r.tie_bps), "buy_ao": float(buy_ao),
                "v11_branch": f"Tail_{mode}", "is_b2_multiday": False,
                "refill_prio": refill_prio,
            })
        out[fm] = recs
    return out


def _build_missed_open_20cm_records(
    assets: dict[str, Any],
    clean_path_only: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Re-enter missed morning 20cm (L1/L2/L4 pass70) at 11:25 or 14:00 if slot opened mid-day."""
    raw = pd.read_parquet(OUT_DIR / "_cache/path_anatomy_raw.parquet")
    sub = raw[(raw["pool_tag"] == "20cm_morn_pass70") & (raw["cp_hhmm"].isin([1125, 1400]))].copy()
    if clean_path_only:
        sub = sub[~sub["arch"].isin(["HitZT_Broke", "HighOpen_FadeBelowVWAP", "AllDay_Weak_BelowVWAP"])].copy()
    d20 = assets["d20"]
    out: dict[str, list[dict[str, Any]]] = {"030": [], "080": []}
    for fm, fee in [("030", 0.0030), ("080", 0.0080)]:
        recs = []
        for r in sub.itertuples(index=False):
            c6, bd = str(r.c6).zfill(6), str(r.dt)[:10]
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                continue
            b0 = dc["d2i"][bd]
            # Find T+1 (with dt deferment)
            ei = b0 + 1
            if ei >= len(dc["dates"]):
                continue
            while ei + 1 < len(dc["dates"]) and bool(dc["is_dt_exact"][ei]):
                ei += 1
            ed = dc["dates"][ei]
            gross_t1 = (1.0 + float(r.net30)) / (1.0 - 0.0030)
            buy_ao = float(dc["ac"][ei]) / gross_t1
            nr, pairs = s41._build_mtm_from_buy_ao(dc, bd, ed, buy_ao, fee)
            if not np.isfinite(nr) or not pairs:
                continue
            recs.append({
                "buy_date": bd, "buy_hhmm": int(r.cp_hhmm), "orig_bar_hhmm": int(r.buy_hhmm),
                "exit_date": ed, "exit_hhmm": 1500,
                "code6": c6, "name": c6,
                "strategy": "20cm_refill", "tier": "R4_MissedOpen20cm", "leg": "R4_MissedOpen20cm",
                "score": 80.0, "net_ret": float(nr), "is_untrig": False,
                "mtm_pairs_json": json.dumps(pairs),
                "tie_amt_bps": float(assets["bps_lu"].get((bd, c6), 0.0)), "buy_ao": float(buy_ao),
                "v11_branch": str(r.arch), "is_b2_multiday": False,
                "refill_prio": 15.0,
            })
        out[fm] = recs
    return out


def _eval_and_print(name: str, r30: dict[str, Any], r80: dict[str, Any], ac30: pd.DataFrame) -> dict[str, Any]:
    ev = yml.eval_sim_dual_epochs(name, r30, r80, ac30)
    d25, o26 = ev["DEV_2025"]["slot"], ev["OOS_2026"]["slot"]
    t30 = r30["tdf"]
    ref_dev = t30[(t30["strategy"] == "20cm_refill") & (t30["buy_date"] <= ydl.DEV_HI)] if not t30.empty else pd.DataFrame()
    ref_oos = t30[(t30["strategy"] == "20cm_refill") & (t30["buy_date"] >= ydl.OOS_LO)] if not t30.empty else pd.DataFrame()
    ev["refill_dev"] = yml.vec_stats(ref_dev["net_ret"].to_numpy(float)) if not ref_dev.empty else {"n": 0, "wr_pct": 0, "mean_pct": 0, "ex3_pct": 0}
    ev["refill_oos"] = yml.vec_stats(ref_oos["net_ret"].to_numpy(float)) if not ref_oos.empty else {"n": 0, "wr_pct": 0, "mean_pct": 0, "ex3_pct": 0}
    print(
        f"  {name:34s} | DEV: n={d25['n']:3d}(rf={ev['refill_dev']['n']:2d}) nav={d25['nav']:6.2f}x (80b {d25['nav_80bps']:6.2f}x) mdd={d25['mdd_pct']:5.2f}% cal={d25['calmar']:6.1f}"
        f" | OOS: n={o26['n']:3d}(rf={ev['refill_oos']['n']:2d}) wr={o26['wr_pct']:5.1f}% m={o26['mean_pct']:5.2f}% ex3={o26['ex3_pct']:5.2f}% nav={o26['nav']:6.2f}x (80b {o26['nav_80bps']:6.2f}x) mdd={o26['mdd_pct']:5.2f}% cal={o26['calmar']:6.1f}",
        flush=True,
    )
    return ev


def main() -> None:
    t0 = time.time()
    print("[Step2] Loading Pure S4.1 assets (retired 20cm stripped)...", flush=True)
    assets = s41.load_pure_s41_assets()
    morn_124 = ydl.build_20cm_morning_records(
        assets["u_full"], assets["d20"], assets["mkt_risk_full"], assets["stk_inst_full"],
        {"L1_LowOpen", "L2_Inst", "L4_V11_DeepOpen"}, "v11_4b_hybrid",
    )

    l3_1125_1400_zt = _build_l3_refill_records(assets, "v11_4b_hybrid", "batch_1125_1400", 0, 1405, 70.0)
    l3_1125_1400_t1 = _build_l3_refill_records(assets, "t1_close", "batch_1125_1400", 0, 1405, 70.0)
    l3_1400_zt = _build_l3_refill_records(assets, "v11_4b_hybrid", "batch_1125_1400", 1131, 1405, 70.0)
    l3_1125_zt = _build_l3_refill_records(assets, "v11_4b_hybrid", "batch_1125_1400", 0, 1125, 70.0)
    l3_1445_zt = _build_l3_refill_records(assets, "v11_4b_hybrid", "daily_top1", 1406, 1500, 70.0, refill_prio=20.0)
    tail_l3_73 = _build_tail1445_records(assets, "l3_ge73", refill_prio=20.0)
    tail_fund5 = _build_tail1445_records(assets, "fund5", refill_prio=20.0)
    r4_all = _build_missed_open_20cm_records(assets, clean_path_only=False)
    r4_clean = _build_missed_open_20cm_records(assets, clean_path_only=True)

    # Combined R1 + Tail1445_L3ge73
    comb_r1_t73 = {
        fm: l3_1125_1400_zt[fm] + tail_l3_73[fm]
        for fm in ("030", "080")
    }

    blk30 = assets["ra_full"]["vp_v232"]["pools_by_fee"]["030"]
    active6 = {"3to4", "high", "2to3", "1to2", "4to5", "jiushi"}
    base_cands = pd.concat([
        blk30["pool6"][(blk30["pool6"]["buy_date"] >= ydl.DEV_LO) & (blk30["pool6"]["buy_date"] <= "2026-11-11") & blk30["pool6"]["strategy"].isin(active6)][["buy_date", "net_ret"]],
        blk30["ep45"][(blk30["ep45"]["buy_date"] >= ydl.DEV_LO) & (blk30["ep45"]["buy_date"] <= "2026-11-11")][["buy_date", "net_ret"]],
        blk30["fangong"][(blk30["fangong"]["buy_date"] >= ydl.DEV_LO) & (blk30["fangong"]["buy_date"] <= "2026-11-11")][["buy_date", "net_ret"]],
        pd.DataFrame([r for sk in active6 for r in assets["tf_base_030"].get(sk, []) if not r.get("is_untrig", False) and str(r["buy_date"])[:10] >= "2026-11-12"])[["buy_date", "net_ret"]],
        pd.DataFrame(morn_124["030"])[["buy_date", "net_ret"]],
    ], ignore_index=True)

    specs = [
        ("M0_PureS41", None, "keep_zt"),
        ("R1a_L3_1125_1400_KeepZT", l3_1125_1400_zt, "keep_zt"),
        ("R1b_L3_1125_1400_NoYield", l3_1125_1400_zt, "none"),
        ("R1c_L3_1125_1400_FixedT1_KeepZT", l3_1125_1400_t1, "keep_zt"),
        ("R2a_L3_1400Only_KeepZT", l3_1400_zt, "keep_zt"),
        ("R2b_L3_1125Only_KeepZT", l3_1125_zt, "keep_zt"),
        ("R3a_Tail1445_L3ge73_KeepZT", tail_l3_73, "keep_zt"),
        ("R3b_Tail1445_Fund5_KeepZT", tail_fund5, "keep_zt"),
        ("R3c_Tail1445_L3Late_KeepZT", l3_1445_zt, "keep_zt"),
        ("R4a_MissedOpen20cm_All_KeepZT", r4_all, "keep_zt"),
        ("R4b_MissedOpen20cm_Clean_KeepZT", r4_clean, "keep_zt"),
        ("R12_L3_1125_1400_plus_Tail73", comb_r1_t73, "keep_zt"),
    ]

    print("\n=== PURE S4.1 INTRADAY & TAIL REFILL SHOWDOWN ===", flush=True)
    results, sim_cache = {}, {}
    for nm, ref_d, ry_pol in specs:
        r30 = s41.run_s41_causal_sim(assets, "030", morn_124["030"], ref_d["030"] if ref_d else None, "keep_zt", ry_pol)
        r80 = s41.run_s41_causal_sim(assets, "080", morn_124["080"], ref_d["080"] if ref_d else None, "keep_zt", ry_pol)
        ac30 = pd.concat([base_cands, pd.DataFrame(ref_d["030"])[["buy_date", "net_ret"]]], ignore_index=True) if ref_d and ref_d["030"] else base_cands
        ev = _eval_and_print(nm, r30, r80, ac30)
        results[nm] = ev
        sim_cache[nm] = (r30, r80)

    # Check refill sleeve standalone stats inside each variant
    print("\n=== REFILL SLEEVE STANDALONE PERFORMANCE INSIDE S4.1 ===", flush=True)
    for nm, _, _ in specs[1:]:
        ev = results[nm]
        rd, ro = ev["refill_dev"], ev["refill_oos"]
        print(
            f"  {nm:34s} | DEV_rf: n={rd['n']:2d} wr={rd['wr_pct']:5.1f}% m={rd['mean_pct']:5.2f}% ex3={rd['ex3_pct']:5.2f}%"
            f" | OOS_rf: n={ro['n']:2d} wr={ro['wr_pct']:5.1f}% m={ro['mean_pct']:5.2f}% ex3={ro['ex3_pct']:5.2f}% | yields={ev['yield_cnt']}",
            flush=True,
        )

    print(f"\n[Step2 DONE] elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
