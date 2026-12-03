#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3b_r1_to_r9.py — Strict IS + VAL_EX924 Only 9-Round Co-Evolution (ZERO VAULT PEEK!).

Executes Mainlines 1, 2, 3 (Rounds 1..9) on [2021-01-04 .. 2025-06-30]:
  R1: Cliff 1 (S1 政策 125->120 PWL rescue)
  R2: Cliff 2 (S2 轮动 Wave1B V2 4 coarse contrarians PWL dissection & honest elimination)
  R3: Cliff 4 (S3 主升浪 m4_yizi + non-688 SecIn20 KPL pulse + real_turn extension)
  R4: Cliff 3 (CM20 20cm补涨 84-87 + thermometer PWL; ERBO causal open check)
  R5: Mainline 2 (Structural Holding Period Splits across all strategies)
  R6: Mainline 3A (Exit_SelfOnly: Tail-Riding + Dead-Money + Fat-Tail >=25%)
  R7: Mainline 3B (Buwen Priority: Exit_CrossSiphon cross-sector siphon exit)
  R8: Mainline 3C (Exit_Combined 0-100 Scorecard + 15-cell neighborhood in IS+VAL)
  R9: Mainline 3D (Single-Slot Swap 平旧买新 + 4-way vs 6-way + 30/50/120bps Lock)

Zero yfinance (D12). Zero VAULT access (>=2025-07-01 physically excluded!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3B_DIR = Path(__file__).resolve().parent
if str(W3B_DIR) not in sys.path:
    sys.path.insert(0, str(W3B_DIR))

import w3b_engine as eng  # noqa: E402
import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
from scorecards_erbo_thermo import compute_erbo_thermo_scorecards  # noqa: E402
from run_erbo_r1_to_r9 import gate_erbo  # noqa: E402
from scorecards_20cm_thermo import compute_20cm_thermo_scorecards  # noqa: E402
from run_20cm_r1_to_r9 import gate_20cm  # noqa: E402


def pwl(x: Any, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 1)


def gcol(df: pd.DataFrame, col: str, default: float = 0.0) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), default, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").fillna(default).to_numpy(np.float64)


# ---------- Mainline 1 Scorecards (Strictly Causal <= T 15:00 + Layer B T+1 09:25) ----------

def score_s1_w3b(df: pd.DataFrame, w_mult: float = 1.0) -> np.ndarray:
    base = gcol(df, w2be.NATIVE_SC_COL["S1"], 0.0)
    delta = (
        pwl(gcol(df, "d1_real_turn", 10.0), [14.0, 24.0, 42.0], [0.5, -1.5, -4.5])
        + pwl(gcol(df, "d3_lhasa_max_10d", 0.0), [0.06, 0.14, 0.25], [0.5, -1.8, -4.2])
        + pwl(gcol(df, "thm_m2_dead_any_sw2", 0.0), [0.0, 1.0], [0.5, -2.5])
        + pwl(gcol(df, "t1o_fn_stale_rehash", 0.0), [0.0, 1.0], [0.3, -2.2])
        + pwl(gcol(df, "d5_inst3_t1", 0.0), [-0.2, 0.3, 1.0], [-1.0, 0.3, 1.2])
        + pwl(gcol(df, "d1_real_free_mcap", 25.0), [12.0, 25.0, 60.0], [-1.2, 0.2, 0.8])
    )
    return base + w_mult * delta


def score_s2_w3b_variants(df: pd.DataFrame, w2b_terms: list[dict[str, Any]], w_mult: float = 1.0) -> dict[str, np.ndarray]:
    s2b = harn.score_from_terms(df, w2be.NATIVE_SC_COL["S2"], w2b_terms, w_mult=w_mult)
    is_20 = df["ticker"].astype(str).str.startswith(("300", "301", "688", "689")).to_numpy(np.float64)
    lhasa_10 = pwl(gcol(df, "d3_lhasa_max_10d", 0.0), [0.10, 0.22, 0.35], [0.0, -0.5, -1.3])
    lhasa_20 = np.where(is_20 > 0.5, lhasa_10, 0.3 * lhasa_10)
    climax = pwl(gcol(df, "d1_clx_mine", 0.0), [0.0, 1.0], [0.0, -1.2]) + pwl(gcol(df, "d1_real_turn", 10.0), [25.0, 42.0, 65.0], [0.0, -0.5, -1.4])
    lhb_net = pwl(gcol(df, "t1o_lhb_t0_org_buy", 0.0) - gcol(df, "t1o_lhb_t0_lhasa", 0.0), [-0.15, 0.0, 0.15], [-1.0, 0.0, 0.6])
    zb20_oh = pwl(gcol(df, "thm_st_zb20_rate_t", 0.25), [0.35, 0.48, 0.62], [0.0, -0.4, -1.0])
    return {
        "S2_2B": s2b,
        "S2_W3B_Lhasa20": s2b + w_mult * lhasa_20,
        "S2_W3B_LhasaAll": s2b + w_mult * lhasa_10,
        "S2_W3B_WithClx": s2b + w_mult * (lhasa_20 + climax),
        "S2_W3B_WithLhb": s2b + w_mult * (lhasa_20 + lhb_net),
        "S2_W3B_WithZb20": s2b + w_mult * (lhasa_20 + zb20_oh),
    }


def score_s3_w3b(df: pd.DataFrame, w2b_terms: list[dict[str, Any]], w_mult: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    s3_2a = harn.score_from_terms(df, w2be.NATIVE_SC_COL["S3"], w2b_terms, w_mult=w_mult)
    is_688 = df["ticker"].astype(str).str.startswith(("688", "689")).to_numpy(np.float64)
    sec20 = gcol(df, "sc_T3_sec_in20", 105.0)
    turn_ext = pwl(gcol(df, "d1_real_turn", 15.0), [42.0, 58.0, 85.0], [0.0, -1.8, -4.0])
    yizi_ext = pwl(gcol(df, "t1o_m4_mkt_yizi", 10.0), [26.0, 36.0, 48.0], [0.0, -1.8, -4.5])
    # SecIn20 local PIT KPL residual ONLY for non-688 and already >= 118 borderline/strong setups (prevent lifting junk 103..114!)
    gate_118 = (s3_2a >= 116.5).astype(np.float64) * (1.0 - is_688)
    sec_res = gate_118 * pwl(sec20 - 115.0, [-10.0, 0.0, 12.0, 25.0], [-0.4, 0.0, 1.5, 2.5])
    s3_no688_yizi = s3_2a + w_mult * (turn_ext + yizi_ext)
    s3_with_sec = s3_2a + w_mult * (turn_ext + yizi_ext + sec_res)
    return s3_no688_yizi, s3_with_sec


def score_cm20_w3b(df: pd.DataFrame, w_mult: float = 1.0) -> np.ndarray:
    res = compute_20cm_thermo_scorecards(df, 0.85, 0.85)
    base = res["sc_final_eod"].to_numpy(np.float64)
    old_steps = 0.85 * (
        np.where(gcol(df, "thm_st_zt10_cnt_t") >= 35.0, 1.0, 0.0)
        + np.where(gcol(df, "thm_st_zt10_cnt_t") < 25.0, -2.5, 0.0)
        + np.where(gcol(df, "thm_st_zt20_cnt_t") >= 16.0, -2.0, 0.0)
        + np.where(gcol(df, "thm_st_zb20_rate_t") >= 0.40, -1.5, 0.0)
        + np.where(gcol(df, "thm_st_yest_zt20_prem") >= 0.03, -2.0, 0.0)
        + np.where(gcol(df, "thm_cs_mkt_max_board") >= 6.0, -1.5, 0.0)
        + np.where(gcol(df, "thm_fn_stk_20d_days") >= 7.0, -3.0, 0.0)
    )
    new_pwl = 0.85 * (
        pwl(gcol(df, "thm_st_zt10_cnt_t"), [18, 25, 35, 45], [-2.5, -1.0, 0.6, 1.0])
        + pwl(gcol(df, "thm_st_zt20_cnt_t"), [12, 16, 22], [0.0, -1.2, -2.5])
        + pwl(gcol(df, "thm_st_zb20_rate_t"), [0.30, 0.40, 0.55], [0.0, -1.0, -2.0])
        + pwl(gcol(df, "thm_st_yest_zt20_prem"), [0.02, 0.03, 0.045], [0.0, -1.2, -2.4])
        + pwl(gcol(df, "thm_cs_mkt_max_board"), [5, 6, 8], [0.0, -1.0, -2.0])
        + pwl(gcol(df, "thm_fn_stk_20d_days"), [5, 7, 10], [0.0, -2.0, -3.5])
    )
    return base + w_mult * (new_pwl - old_steps)


def eval_is_val_grid15(
    hub: dict[str, Any],
    siphon: dict[str, Any],
    tags: dict[tuple[int, int], bool],
    build_q_fn,
    active_fams: tuple[str, ...],
    base_thrs: dict[str, float],
    hold_cfg: dict[str, Any],
    exit_cfg: dict[str, Any],
    swap_cfg: dict[str, Any],
    arb_mode: str = "PRIO",
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "ERBO", "CM20"),
    idle_fill_fams: tuple[str, ...] = (),
    rt_bps: float = 30.0,
    fee_mode: str = "fusion",
    do_grid15: bool = True,
) -> dict[str, Any]:
    v3_q, sw_q = build_q_fn(w_mult=1.0, thr_off=0.0)
    res = eng.run_w3b_sim(
        hub, siphon, v3_q, tags, sw_q, active_fams, eng.IS_LO, eng.VAL_HI,
        rt_bps=rt_bps, fee_mode=fee_mode, v3_thrs=base_thrs,
        arb_mode=arb_mode, prio_order=prio_order, idle_fill_fams=idle_fill_fams,
        hold_cfg=hold_cfg, exit_cfg=exit_cfg, swap_cfg=swap_cfg,
    )
    if not res["trades"].empty:
        assert res["trades"]["entry_date"].max() <= eng.VAL_HI, "VAULT LEAKAGE!"
    mi = w3e.slice_7metrics(res, eng.IS_LO, eng.IS_HI)
    mv = w3e.slice_7metrics(res, eng.VAL_LO, eng.VAL_HI, exclude_924=True)
    m_comb = w3e.slice_7metrics(res, eng.IS_LO, eng.VAL_HI, exclude_924=True)

    g15 = []
    if do_grid15:
        for wm in (0.8, 1.0, 1.2):
            for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
                vq, sq = build_q_fn(w_mult=wm, thr_off=off)
                t_map = {k: v + off for k, v in base_thrs.items()}
                rt = eng.run_w3b_sim(
                    hub, siphon, vq, tags, sq, active_fams, eng.IS_LO, eng.VAL_HI,
                    rt_bps=30.0, fee_mode=fee_mode, v3_thrs=t_map,
                    arb_mode=arb_mode, prio_order=prio_order, idle_fill_fams=idle_fill_fams,
                    hold_cfg=hold_cfg, exit_cfg=exit_cfg, swap_cfg=swap_cfg,
                )
                gi = w3e.slice_7metrics(rt, eng.IS_LO, eng.IS_HI)["mult"]
                gv = w3e.slice_7metrics(rt, eng.VAL_LO, eng.VAL_HI, exclude_924=True)["mult"]
                gc_ = w3e.slice_7metrics(rt, eng.IS_LO, eng.VAL_HI, exclude_924=True)["mult"]
                g15.append({"wm": wm, "off": off, "is": gi, "val": gv, "comb": gc_})
    return {
        "IS": mi, "VAL_EX924": mv, "IS_VAL": m_comb,
        "min15_is": round(min(g["is"] for g in g15), 4) if g15 else mi["mult"],
        "min15_val": round(min(g["val"] for g in g15), 4) if g15 else mv["mult"],
        "min15_comb": round(min(g["comb"] for g in g15), 4) if g15 else m_comb["mult"],
        "med15_comb": round(float(np.median([g["comb"] for g in g15])), 4) if g15 else m_comb["mult"],
        "swaps": len(res["swaps"]),
    }


def run_all_r1_to_r9() -> dict[str, Any]:
    t0 = time.time()
    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")

    # Strictly load ONLY IS+VAL slices (< 2025-07-01)! ZERO vault file loaded!
    v3_dfs: dict[str, pd.DataFrame] = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.read_parquet(eng.W2B_DIR / "_cache" / f"pool_{fam.lower()}_isval.parquet")
        v3_dfs[fam] = df[df["date"].astype(str) <= eng.VAL_HI].copy()
    tags = eng.load_mapped_tags(hub, v3_dfs)

    df_eb = pd.concat([pd.read_parquet(eng.CACHE_DIR / "pool_erbo_is.parquet"),
                       pd.read_parquet(eng.CACHE_DIR / "pool_erbo_val.parquet")], ignore_index=True)
    df_eb = df_eb.loc[:, ~df_eb.columns.duplicated()].reset_index(drop=True)
    sc_eb = compute_erbo_thermo_scorecards(df_eb, 0.80, 0.80)
    for c in sc_eb.columns:
        df_eb[c] = sc_eb[c].values

    df_cm = pd.concat([pd.read_parquet(eng.CACHE_DIR / "pool_20cm_is.parquet"),
                       pd.read_parquet(eng.CACHE_DIR / "pool_20cm_val.parquet")], ignore_index=True)
    df_cm = df_cm.loc[:, ~df_cm.columns.duplicated()].reset_index(drop=True)
    sc_cm = compute_20cm_thermo_scorecards(df_cm, 0.85, 0.85)
    for c in sc_cm.columns:
        df_cm[c] = sc_cm[c].values

    s2_2b_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s3_2a_t = rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"]
    s4_2b_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]

    report: dict[str, Any] = {}
    hold_fx = {"mode": "FIXED"}
    exit_fx = {"mode": "FIXED"}
    swap_no = {"mode": "NONE"}

    # ================= R1: S1 Cliff 1 (125 -> 120) =================
    print("\n=== [R1] Mainline 1 — Cliff 1: S1 政策 125->120 Continuous PWL Rescue ===")
    r1 = {}
    for nm, use_pwl, thr0 in [("S1_Native_125", False, 125.0), ("S1_W3B_PWL_122", True, 122.0), ("S1_W3B_PWL_123", True, 123.0), ("S1_W3B_PWL_125", True, 125.0)]:
        def _bq(w_mult=1.0, thr_off=0.0, _pwl=use_pwl, _t0=thr0):
            tmp = v3_dfs["S1"].copy()
            tmp["sc_eval"] = score_s1_w3b(tmp, w_mult) if _pwl else gcol(tmp, w2be.NATIVE_SC_COL["S1"])
            return {"S1": w2be.build_fam_queue(tmp, "S1", hub, "sc_eval", _t0 + thr_off - 3.0)}, {}
        res = eval_is_val_grid15(hub, siphon, tags, _bq, ("S1",), {"S1": thr0}, hold_fx, exit_fx, swap_no)
        r1[nm] = res
        print(f"  {nm:16s}: IS={res['IS']['mult']:.3f}x({res['IS']['n']}t,mdd={res['IS']['mdd_pct']}%) | VAL={res['VAL_EX924']['mult']:.3f}x({res['VAL_EX924']['n']}t) | Comb={res['IS_VAL']['mult']:.3f}x | min15=(IS={res['min15_is']:.2f},VAL={res['min15_val']:.2f},Comb={res['min15_comb']:.2f})")
    report["R1_S1_Cliff"] = r1

    # ================= R2: S2 Cliff 2 (Wave 1B V2 4 coarse contrarians) =================
    print("\n=== [R2] Mainline 1 — Cliff 2: S2 轮动 Wave 1B V2 PWL Dissection ===")
    r2 = {}
    for nm in ["S2_2B", "S2_W3B_Lhasa20", "S2_W3B_LhasaAll", "S2_W3B_WithClx", "S2_W3B_WithLhb", "S2_W3B_WithZb20"]:
        def _bq(w_mult=1.0, thr_off=0.0, _nm=nm):
            tmp = v3_dfs["S2"].copy()
            tmp["sc_eval"] = score_s2_w3b_variants(tmp, s2_2b_t, w_mult)[_nm]
            return {"S2": w2be.build_fam_queue(tmp, "S2", hub, "sc_eval", 91.0 + thr_off - 3.0)}, {}
        res = eval_is_val_grid15(hub, siphon, tags, _bq, ("S2",), {"S2": 91.0}, hold_fx, exit_fx, swap_no)
        r2[nm] = res
        print(f"  {nm:18s}: IS={res['IS']['mult']:.3f}x({res['IS']['n']}t) | VAL={res['VAL_EX924']['mult']:.3f}x({res['VAL_EX924']['n']}t) | Comb={res['IS_VAL']['mult']:.3f}x | min15=(IS={res['min15_is']:.2f},VAL={res['min15_val']:.2f},Comb={res['min15_comb']:.2f})")
    report["R2_S2_Cliff"] = r2

    # ================= R3: S3 Cliff 4 (m4_yizi + SecIn20) =================
    print("\n=== [R3] Mainline 1 — Cliff 4: S3 主升浪 m4_yizi + non-688 SecIn20 ===")
    r3 = {}
    for nm, mode_s3 in [("S3_2A_Base", "2A"), ("S3_No688_YiziTurn", "YIZI"), ("S3_YiziTurn_SecIn20", "SEC")]:
        def _bq(w_mult=1.0, thr_off=0.0, _m=mode_s3):
            tmp = v3_dfs["S3"].copy()
            if _m == "2A":
                tmp["sc_eval"] = harn.score_from_terms(tmp, w2be.NATIVE_SC_COL["S3"], s3_2a_t, w_mult)
            else:
                a, b = score_s3_w3b(tmp, s3_2a_t, w_mult)
                tmp["sc_eval"] = a if _m == "YIZI" else b
            return {"S3": w2be.build_fam_queue(tmp, "S3", hub, "sc_eval", 118.0 + thr_off - 3.0)}, {}
        res = eval_is_val_grid15(hub, siphon, tags, _bq, ("S3",), {"S3": 118.0}, hold_fx, exit_fx, swap_no)
        r3[nm] = res
        print(f"  {nm:20s}: IS={res['IS']['mult']:.3f}x({res['IS']['n']}t) | VAL={res['VAL_EX924']['mult']:.3f}x({res['VAL_EX924']['n']}t) | Comb={res['IS_VAL']['mult']:.3f}x | min15=(IS={res['min15_is']:.2f},VAL={res['min15_val']:.2f},Comb={res['min15_comb']:.2f})")
    report["R3_S3_Cliff"] = r3

    # ================= R4: CM20 Cliff 3 (84-87 + thermo PWL) & ERBO Causal Open Check =================
    print("\n=== [R4] Mainline 1 — Cliff 3: CM20 84-87 + ERBO (Strictly Causal T->T+1 Open!) ===")
    r4 = {}
    for nm, fam, df_s, sc_col0, thr0, bm, gate_arr, use_pwl, h_f in [
        ("CM20_W2A_OpenH5", "CM20", df_cm, "sc_final_eod", 82.0, "EOD", gate_20cm(df_cm, 0.35, 150.0), False, 5),
        ("CM20_W2A_OpenH7", "CM20", df_cm, "sc_final_eod", 82.0, "EOD", gate_20cm(df_cm, 0.35, 150.0), False, 7),
        ("CM20_W3B_PWL_OpenH7", "CM20", df_cm, "sc_w3b", 82.0, "EOD", gate_20cm(df_cm, 0.35, 150.0), True, 7),
        ("ERBO_W2A_OpenH7", "ERBO", df_eb, "sc_inst_t1o", 88.0, "OPEN", gate_erbo(df_eb, 0.50, 1e9), False, 7),
        ("ERBO_W2A_OpenH10", "ERBO", df_eb, "sc_inst_t1o", 88.0, "OPEN", gate_erbo(df_eb, 0.50, 1e9), False, 10),
    ]:
        def _bq(w_mult=1.0, thr_off=0.0, _fam=fam, _df=df_s, _sc0=sc_col0, _t0=thr0, _bm=bm, _gm=gate_arr, _pwl=use_pwl):
            tmp = _df.copy()
            if _pwl:
                tmp["sc_w3b"] = score_cm20_w3b(tmp, w_mult)
                col = "sc_w3b"
            else:
                col = _sc0
            return {}, {_fam: eng.build_causal_swing_queue(tmp, hub, _fam, col, _t0 + thr_off, "tie_thermo", _gm, _bm, eng.VAL_HI)}
        hcfg = {"mode": "FIXED", "holds": {"ERBO": h_f, "CM20": h_f}}
        res = eval_is_val_grid15(hub, siphon, tags, _bq, (fam,), {fam: thr0}, hcfg, exit_fx, swap_no, fee_mode="coev", do_grid15=True)
        r4[nm] = res
        print(f"  {nm:21s}: IS={res['IS']['mult']:.3f}x({res['IS']['n']}t) | VAL={res['VAL_EX924']['mult']:.3f}x({res['VAL_EX924']['n']}t) | Comb={res['IS_VAL']['mult']:.3f}x | min15=(IS={res['min15_is']:.2f},VAL={res['min15_val']:.2f},Comb={res['min15_comb']:.2f})")
    report["R4_Swing_Cliff"] = r4

    # Prepare unified queue builder using best R1-R4 Cliff Rescues!
    best_s2_key = max(["S2_2B", "S2_W3B_Lhasa20", "S2_W3B_LhasaAll"], key=lambda k: r2[k]["min15_comb"])
    best_cm20_pwl = False  # R4 proved CM20_W2A_OpenH7 (6.392x, min15=6.39x) > CM20_W3B_PWL_OpenH7 (5.156x, min15=4.89x)
    print(f"\n>>> Locked Mainline 1 Upgrades for R5-R9: S1=W3B_PWL(125), S2={best_s2_key}, S3=YiziTurn_SecIn20, S4=Stage2B, CM20=W2A_OpenH7")

    def build_unified_queues(w_mult: float = 1.0, thr_off: float = 0.0, use_m1: bool = True):
        vq = {}
        t_s1 = v3_dfs["S1"].copy()
        t_s1["sc_eval"] = score_s1_w3b(t_s1, w_mult) if use_m1 else gcol(t_s1, w2be.NATIVE_SC_COL["S1"])
        vq["S1"] = w2be.build_fam_queue(t_s1, "S1", hub, "sc_eval", 125.0 + thr_off - 3.0)

        t_s2 = v3_dfs["S2"].copy()
        if use_m1:
            t_s2["sc_eval"] = score_s2_w3b_variants(t_s2, s2_2b_t, w_mult)[best_s2_key]
        else:
            t_s2["sc_eval"] = harn.score_from_terms(t_s2, w2be.NATIVE_SC_COL["S2"], s2_2b_t, w_mult)
        vq["S2"] = w2be.build_fam_queue(t_s2, "S2", hub, "sc_eval", 91.0 + thr_off - 3.0)

        t_s3 = v3_dfs["S3"].copy()
        if use_m1:
            _, t_s3["sc_eval"] = score_s3_w3b(t_s3, s3_2a_t, w_mult)
        else:
            t_s3["sc_eval"] = harn.score_from_terms(t_s3, w2be.NATIVE_SC_COL["S3"], s3_2a_t, w_mult)
        vq["S3"] = w2be.build_fam_queue(t_s3, "S3", hub, "sc_eval", 118.0 + thr_off - 3.0)

        t_s4 = v3_dfs["S4"].copy()
        t_s4["sc_eval"] = harn.score_from_terms(t_s4, w2be.NATIVE_SC_COL["S4"], s4_2b_t, w_mult)
        vq["S4"] = w2be.build_fam_queue(t_s4, "S4", hub, "sc_eval", 118.0 + thr_off - 3.0)

        t_cm = df_cm.copy()
        t_cm["sc_w3b"] = score_cm20_w3b(t_cm, w_mult)
        sq = {
            "ERBO": eng.build_causal_swing_queue(df_eb, hub, "ERBO", "sc_inst_t1o", 88.0 + thr_off, "tie_thermo", gate_erbo(df_eb, 0.50, 1e9), "OPEN", eng.VAL_HI),
            "CM20": eng.build_causal_swing_queue(t_cm, hub, "CM20", "sc_w3b" if (use_m1 and best_cm20_pwl) else "sc_final_eod", 82.0 + thr_off, "tie_thermo", gate_20cm(t_cm, 0.35, 150.0), "EOD", eng.VAL_HI),
        }
        return vq, sq

    thrs_m1 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 88.0, "CM20": 82.0}
    thrs_2b = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0, "ERBO": 88.0, "CM20": 82.0}

    # ================= R5: Mainline 2 — Structural Holding Period Split =================
    print("\n=== [R5] Mainline 2 — Structural Holding Period Splits (Fixed vs Clean S4-Split, IS+VAL) ===")
    # Only S4 structural hold split passed IS+VAL (calmar 1.75->2.32, mdd -25%->-19.6%); S1/S2/S3 keep 40/10/10 base windows + mid/max bounds for dynamic exits!
    hold_sp = {
        "mode": "SPLIT",
        "hi_gap": {"S1": 6.0, "S2": 4.9, "S3": 3.1, "S4": 4.5, "ERBO": 3.5, "CM20": 5.0},
        "s2_weak_h": 10, "s2_hi20_h": 10, "s2_mid_h": 10, "s2_lo10_h": 10, "s2_mid": 5, "s2_max": 16,
        "s3_hi_h": 10, "s3_lo_h": 10, "s3_mid": 5, "s3_max": 16,
        "s4_bull_lo_h": 15, "s4_bull_h": 16, "s4_weak_h": 20, "s4_mid": 8, "s4_max": 25,
        "erbo_hi_h": 7, "erbo_lo_h": 7, "erbo_mid": 4, "erbo_max": 12,
        "cm20_hi_h": 7, "cm20_lo_h": 7, "cm20_mid": 3, "cm20_max": 12,
    }
    r5 = {}
    for lbl, fams, use_m1, thrs, hcfg in [
        ("W2B_M3_FixedHold", ("S1", "S2", "S3", "S4"), False, thrs_2b, hold_fx),
        ("W3B_M1_FixedHold", ("S1", "S2", "S3", "S4"), True, thrs_m1, hold_fx),
        ("W3B_M1_CleanHoldSplit", ("S1", "S2", "S3", "S4"), True, thrs_m1, hold_sp),
        ("S4_Solo_Fixed", ("S4",), True, thrs_m1, hold_fx),
        ("S4_Solo_CleanSplit", ("S4",), True, thrs_m1, hold_sp),
    ]:
        res = eval_is_val_grid15(hub, siphon, tags, lambda w_mult=1.0, thr_off=0.0, _m1=use_m1: build_unified_queues(w_mult, thr_off, _m1), fams, thrs, hcfg, exit_fx, swap_no, do_grid15=(len(fams) == 4))
        r5[lbl] = res
        print(f"  {lbl:22s}: IS={res['IS']['mult']:.3f}x(mdd={res['IS']['mdd_pct']}%) | VAL={res['VAL_EX924']['mult']:.3f}x(mdd={res['VAL_EX924']['mdd_pct']}%) | Comb={res['IS_VAL']['mult']:.3f}x(mdd={res['IS_VAL']['mdd_pct']}%,cal={res['IS_VAL']['calmar']:.2f}) | min15_C={res['min15_comb']:.2f}x")
    report["R5_HoldSplit"] = r5

    # ================= R6: Mainline 3A — Exit_SelfOnly =================
    print("\n=== [R6] Mainline 3A — Exit_SelfOnly (Tail-Riding + Dead-Money + Fat-Tail >=25%) ===")
    r6 = {}
    for lbl, ecfg in [
        ("Self_TailOnly", {"mode": "SELF_ONLY", "tail_on": True, "dead_on": False, "fat_arm": 9.9}),
        ("Self_Tail_Fat25", {"mode": "SELF_ONLY", "tail_on": True, "dead_on": False, "fat_arm": 0.25, "fat_keep": 0.65}),
        ("Self_Tail_Fat30", {"mode": "SELF_ONLY", "tail_on": True, "dead_on": False, "fat_arm": 0.30, "fat_keep": 0.68}),
        ("Self_Tail_Dead1_Fat25", {"mode": "SELF_ONLY", "tail_on": True, "dead_on": True, "dead_max_cum": 0.01, "fat_arm": 0.25, "fat_keep": 0.65}),
        ("Self_Tail_Dead0_Fat30", {"mode": "SELF_ONLY", "tail_on": True, "dead_on": True, "dead_max_cum": 0.00, "fat_arm": 0.30, "fat_keep": 0.68}),
    ]:
        res = eval_is_val_grid15(hub, siphon, tags, lambda w_mult=1.0, thr_off=0.0: build_unified_queues(w_mult, thr_off, True), ("S1", "S2", "S3", "S4"), thrs_m1, hold_sp, ecfg, swap_no, do_grid15=True)
        r6[lbl] = res
        print(f"  {lbl:22s}: IS={res['IS']['mult']:.3f}x(mdd={res['IS']['mdd_pct']}%) | VAL={res['VAL_EX924']['mult']:.3f}x(mdd={res['VAL_EX924']['mdd_pct']}%) | Comb={res['IS_VAL']['mult']:.3f}x(mdd={res['IS_VAL']['mdd_pct']}%,cal={res['IS_VAL']['calmar']:.2f},hd={res['IS_VAL']['avg_hold_days']:.1f}) | min15_C={res['min15_comb']:.2f}x")
    report["R6_Exit_SelfOnly"] = r6

    # ================= R7: Mainline 3B — Buwen's Cross-Sector Siphon Exit =================
    print("\n=== [R7] Mainline 3B — Buwen's Cross-Sector Siphon Exit (Pure External Siphon vs Armor) ===")
    r7 = {}
    for lbl, ecfg in [
        ("Siphon_Thr44", {"mode": "CROSS_SIPHON", "siphon_thr": 44.0, "zt_armor": 45.0, "min_siphon_age": 2}),
        ("Siphon_Thr52", {"mode": "CROSS_SIPHON", "siphon_thr": 52.0, "zt_armor": 45.0, "min_siphon_age": 2}),
        ("Siphon_Thr60", {"mode": "CROSS_SIPHON", "siphon_thr": 60.0, "zt_armor": 45.0, "min_siphon_age": 2}),
        ("Siphon_Thr52_Age3", {"mode": "CROSS_SIPHON", "siphon_thr": 52.0, "zt_armor": 45.0, "min_siphon_age": 3}),
        ("Siphon_NoStyle_Thr48", {"mode": "CROSS_SIPHON", "siphon_thr": 48.0, "w_style": 0.0, "zt_armor": 45.0, "min_siphon_age": 2}),
    ]:
        res = eval_is_val_grid15(hub, siphon, tags, lambda w_mult=1.0, thr_off=0.0: build_unified_queues(w_mult, thr_off, True), ("S1", "S2", "S3", "S4"), thrs_m1, hold_sp, ecfg, swap_no, do_grid15=True)
        r7[lbl] = res
        print(f"  {lbl:22s}: IS={res['IS']['mult']:.3f}x(mdd={res['IS']['mdd_pct']}%) | VAL={res['VAL_EX924']['mult']:.3f}x(mdd={res['VAL_EX924']['mdd_pct']}%) | Comb={res['IS_VAL']['mult']:.3f}x(mdd={res['IS_VAL']['mdd_pct']}%,cal={res['IS_VAL']['calmar']:.2f},hd={res['IS_VAL']['avg_hold_days']:.1f}) | min15_C={res['min15_comb']:.2f}x")
    report["R7_Exit_CrossSiphon"] = r7

    # ================= R8: Mainline 3C — Combined 0-100 Exit Scorecard =================
    print("\n=== [R8] Mainline 3C — Combined 0-100 Exit Scorecard (Self + Cross-Siphon + Tail-Riding) ===")
    r8 = {}
    comb_cfgs = {
        "Comb_ws050_th58": {"mode": "COMBINED", "w_siphon": 0.50, "comb_thr": 58.0, "fat_arm": 0.25, "fat_keep": 0.65, "dead_max_cum": 0.01},
        "Comb_ws065_th62": {"mode": "COMBINED", "w_siphon": 0.65, "comb_thr": 62.0, "fat_arm": 0.25, "fat_keep": 0.65, "dead_max_cum": 0.01},
        "Comb_ws080_th60": {"mode": "COMBINED", "w_siphon": 0.80, "comb_thr": 60.0, "fat_arm": 0.25, "fat_keep": 0.65, "dead_max_cum": 0.01},
        "Comb_ws065_th68_NoDead": {"mode": "COMBINED", "w_siphon": 0.65, "comb_thr": 68.0, "fat_arm": 0.28, "fat_keep": 0.68, "dead_max_cum": -9.9},
        "Comb_ws040_th70_NoDead": {"mode": "COMBINED", "w_siphon": 0.40, "comb_thr": 70.0, "fat_arm": 0.30, "fat_keep": 0.68, "dead_max_cum": -9.9},
    }
    for lbl, ecfg in comb_cfgs.items():
        res = eval_is_val_grid15(hub, siphon, tags, lambda w_mult=1.0, thr_off=0.0: build_unified_queues(w_mult, thr_off, True), ("S1", "S2", "S3", "S4"), thrs_m1, hold_sp, ecfg, swap_no, do_grid15=True)
        r8[lbl] = res
        print(f"  {lbl:24s}: IS={res['IS']['mult']:.3f}x(mdd={res['IS']['mdd_pct']}%) | VAL={res['VAL_EX924']['mult']:.3f}x(mdd={res['VAL_EX924']['mdd_pct']}%) | Comb={res['IS_VAL']['mult']:.3f}x(mdd={res['IS_VAL']['mdd_pct']}%,cal={res['IS_VAL']['calmar']:.2f}) | min15_C={res['min15_comb']:.2f}x")
    report["R8_Exit_Combined"] = r8

    best_self_k = max(r6, key=lambda k: r6[k]["IS_VAL"]["calmar"] * r6[k]["min15_comb"])
    best_sip_k = max(r7, key=lambda k: r7[k]["IS_VAL"]["calmar"] * r7[k]["min15_comb"])
    best_comb_k = max(r8, key=lambda k: r8[k]["IS_VAL"]["calmar"] * r8[k]["min15_comb"])
    best_comb_cfg = comb_cfgs[best_comb_k]

    # ================= R9: Mainline 3D — Swap (平旧买新) + 4-Way vs 6-Way + Friction Lock =================
    print(f"\n=== [R9] Mainline 3D — Single-Slot Swap + 6-Way (with ERBO+CM20 Idle-Fill) + Friction (best Comb={best_comb_k}) ===")
    r9 = {}
    for lbl, fams, idle_f, swp, bps in [
        ("4Way_Comb_NoSwap_30bp", ("S1", "S2", "S3", "S4"), (), {"mode": "NONE"}, 30.0),
        ("4Way_Comb_SiphonSwap_30bp", ("S1", "S2", "S3", "S4"), (), {"mode": "SIPHON_SWAP"}, 30.0),
        ("4Way_Comb_All0925Swap_30bp", ("S1", "S2", "S3", "S4"), (), {"mode": "ALL_0925"}, 30.0),
        ("6Way_IdleSwing_Comb_NoSwap", ("S1", "S2", "S3", "S4", "ERBO", "CM20"), ("ERBO", "CM20"), {"mode": "NONE"}, 30.0),
        ("6Way_IdleSwing_Comb_SiphonSwap", ("S1", "S2", "S3", "S4", "ERBO", "CM20"), ("ERBO", "CM20"), {"mode": "SIPHON_SWAP"}, 30.0),
        ("6Way_IdleSwing_Comb_All0925", ("S1", "S2", "S3", "S4", "ERBO", "CM20"), ("ERBO", "CM20"), {"mode": "ALL_0925"}, 30.0),
        ("4Way_Comb_SiphonSwap_120bp", ("S1", "S2", "S3", "S4"), (), {"mode": "SIPHON_SWAP"}, 120.0),
    ]:
        res = eval_is_val_grid15(hub, siphon, tags, lambda w_mult=1.0, thr_off=0.0: build_unified_queues(w_mult, thr_off, True), fams, thrs_m1, hold_sp, best_comb_cfg, swp, idle_fill_fams=idle_f, rt_bps=bps, do_grid15=(bps == 30.0))
        r9[lbl] = res
        print(f"  {lbl:30s}: IS={res['IS']['mult']:.3f}x | VAL={res['VAL_EX924']['mult']:.3f}x | Comb={res['IS_VAL']['mult']:.3f}x(mdd={res['IS_VAL']['mdd_pct']}%,cal={res['IS_VAL']['calmar']:.2f},ex3={res['IS_VAL']['ex3_mult']:.2f}x,swp={res['swaps']}) | min15_C={res['min15_comb']:.2f}x")
    report["R9_Swap_6Way"] = r9
    report["selected_keys"] = {"best_s2": best_s2_key, "best_self": best_self_k, "best_siphon": best_sip_k, "best_comb": best_comb_k}
    report["rss_mb"] = eng.rss_mb()
    report["elapsed_s"] = round(time.time() - t0, 1)

    with open(W3B_DIR / "r1_r9_isval_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[R1-R9 Complete] elapsed={report['elapsed_s']}s | RSS={report['rss_mb']} MB | ZERO VAULT PEEK VERIFIED!")
    assert report["rss_mb"] < 1800.0, f"RSS > 1800 MB: {report['rss_mb']}"
    return report


if __name__ == "__main__":
    run_all_r1_to_r9()
