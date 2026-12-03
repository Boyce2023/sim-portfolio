#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4b_s4_is_anatomy.py
1. Verify 100% parity of s4_elig_trunc/full vs BD_TRUNC["sigs"]["S4_BEAR_V2"] & < 2024-12-31 split.
2. Enrich IS (2021-2024) S4 universe with strict PIT theme dual-track US chain mapping (KPL_ONLY vs KPL_IR).
3. Run IS-only anatomy & sim_v32 calibration (Standalone S4 H=20 + Merged V3.3).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import resource
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S1_LIB_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
for _p in (
    str(DIR), str(S1_LIB_DIR),
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pit_theme_panel as ptp  # noqa: E402
import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _us_chain_pts(ur20: float, ux20: float, ur60: float, r20: float, r60: float) -> tuple[bool, int, float]:
    s20 = ur20 - r20
    s60 = ur60 - r60
    ok = bool(np.isfinite(ur20) and ur20 >= 0.04 and np.isfinite(ux20) and ux20 >= 0.01 and s20 >= 0.05)
    if not ok:
        return False, -999, s20
    b_sc20 = 16 if s20 >= 0.22 else (10 if s20 >= 0.12 else 4)
    b_ux20 = 8 if (np.isfinite(ux20) and ux20 >= 0.06) else (4 if (np.isfinite(ux20) and ux20 >= 0.02) else 0)
    b_us60 = 6 if (np.isfinite(ur60) and ur60 >= 0.15 and np.isfinite(s60) and s60 >= 0.10) else 0
    return True, int(b_sc20 + b_ux20 + b_us60), s20


def _sw_tail_pts(i3v: float, d20v: float, in20v: float, sh5v: float) -> int:
    b_i3 = (12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))) if np.isfinite(i3v) else 0
    b_s2d = ((8 if d20v >= 0.70 else (4 if d20v >= 0.55 else -6)) if np.isfinite(d20v) else 0) + (4 if (np.isfinite(in20v) and in20v >= 0.65) else 0)
    b_sh5 = -8 if (np.isfinite(sh5v) and sh5v >= 0.042) else 0
    return int(b_i3 + b_s2d + b_sh5)


def enrich_s4_with_pit_themes(df: pd.DataFrame, panels: dict, include_ir: bool) -> pd.DataFrame:
    """
    For each S4 candidate row, attach PIT theme features & Dual-Track US chain scoring.
    Zero lookahead; deterministic tie-breaking.
    """
    n = len(df)
    has_any_thm = np.zeros(n, dtype=bool)
    has_match_sw_thm = np.zeros(n, dtype=bool)
    match_thm_in20 = np.zeros(n, dtype=bool)
    k1_stk = np.zeros(n, dtype=np.int16)
    k5_stk = np.zeros(n, dtype=np.int16)
    k20_stk = np.zeros(n, dtype=np.int16)

    thm_us_fire = np.zeros(n, dtype=bool)
    thm_best_cid = np.full(n, -1, dtype=np.int8)
    thm_best_name = [""] * n
    thm_best_us_pts = np.full(n, -999, dtype=np.int32)
    thm_best_inst_aw = np.full(n, np.nan, dtype=np.float64)
    thm_best_rk20 = np.full(n, np.nan, dtype=np.float64)
    thm_best_pab20 = np.full(n, np.nan, dtype=np.float64)
    thm_best_k5 = np.zeros(n, dtype=np.int32)
    thm_best_in20 = np.zeros(n, dtype=np.int8)

    # Also best overall US-mapped theme even if trigger didn't fire (for anatomy)
    any_thm_inst = np.full(n, np.nan, dtype=np.float64)
    any_thm_name = [""] * n

    # Pre-extract arrays for fast row loop
    j_arr = df["j"].to_numpy(np.int32)
    cid_sw_arr = df["cid_sw"].to_numpy(np.int8)
    r20_arr = df["r20"].to_numpy(np.float64)
    r60_arr = df["r60"].to_numpy(np.float64)
    stk_base_arr = df["stk_base"].to_numpy(np.int32)
    i3_arr = df["sw2_inst_l3"].to_numpy(np.float64)
    d20_arr = df["sw2_d20"].to_numpy(np.float64)
    in20_arr = df["sw2_in20"].to_numpy(np.float64)
    sh5_arr = df["sw2_sh5"].to_numpy(np.float64)

    us_r20 = np.column_stack([df[f"us_r20_{c}"].to_numpy(np.float64) for c in range(7)])
    us_ex20 = np.column_stack([df[f"us_ex20_{c}"].to_numpy(np.float64) for c in range(7)])
    us_r60 = np.column_stack([df[f"us_r60_{c}"].to_numpy(np.float64) for c in range(7)])

    sc_sw_base = np.full(n, -999, dtype=np.int32)
    sc_thm_swtail = np.full(n, -999, dtype=np.int32)
    sc_dual_unmap_only = np.full(n, -999, dtype=np.int32)
    sc_dual_max = np.full(n, -999, dtype=np.int32)
    sc_dual_inst_guard = np.full(n, -999, dtype=np.int32)
    sc_dual_strict_thm = np.full(n, -999, dtype=np.int32)
    sc_sw_kpl_adj = np.full(n, -999, dtype=np.int32)

    for ds, idxs in df.groupby("date", sort=False).groups.items():
        pan = panels[str(ds)]
        tstats = pan["theme_stats"]
        stk_ent = pan["stk_entries"]
        k1m = pan["kpl_1d_stk"]
        k5m = pan["kpl_5d_stk"]
        k20m = pan["kpl_20d_stk"]

        for r_idx in idxs:
            j = int(j_arr[r_idx])
            k1_stk[r_idx] = min(int(k1m.get(j, 0)), 10)
            k5_stk[r_idx] = min(int(k5m.get(j, 0)), 5)
            k20_stk[r_idx] = min(int(k20m.get(j, 0)), 20)

            cid_sw = int(cid_sw_arr[r_idx])
            r20v = float(r20_arr[r_idx])
            r60v = float(r60_arr[r_idx])
            tail_sw = _sw_tail_pts(float(i3_arr[r_idx]), float(d20_arr[r_idx]), float(in20_arr[r_idx]), float(sh5_arr[r_idx]))

            sw_ok = False
            sw_sc = -999
            if cid_sw >= 0:
                sw_ok, sw_upts, _ = _us_chain_pts(us_r20[r_idx, cid_sw], us_ex20[r_idx, cid_sw], us_r60[r_idx, cid_sw], r20v, r60v)
                if sw_ok:
                    sw_sc = int(stk_base_arr[r_idx] + sw_upts + tail_sw)
            sc_sw_base[r_idx] = sw_sc

            ents = stk_ent.get(j, ())
            best_any_key = None
            best_fire_key = None
            best_fire_tpl = None

            for pn, rk1, rk5, rk20, rk60, in1, in20, c1 in ents:
                st = tstats.get(pn)
                if st is None:
                    continue
                if (not include_ir) and st["src"] == "PIT_IR":
                    continue
                has_any_thm[r_idx] = True
                ins_aw = float(st["inst_aw"]) if np.isfinite(st["inst_aw"]) else np.nan
                ucid = int(st["us_cid"])
                ak = (1 if ucid >= 0 else 0, float(ins_aw) if np.isfinite(ins_aw) else -9.0, float(rk20), pn)
                if best_any_key is None or ak > best_any_key:
                    best_any_key = ak
                    any_thm_inst[r_idx] = ins_aw
                    any_thm_name[r_idx] = pn

                if ucid < 0:
                    continue
                if cid_sw >= 0 and ucid == cid_sw:
                    has_match_sw_thm[r_idx] = True
                    if in20 > 0:
                        match_thm_in20[r_idx] = True

                ok_u, upts, s20v = _us_chain_pts(us_r20[r_idx, ucid], us_ex20[r_idx, ucid], us_r60[r_idx, ucid], r20v, r60v)
                if ok_u:
                    # Rank triggered theme chains by (us_pts, inst_aw, thm_kpl_5d, -n_liq, pn)
                    fk = (upts, 1 if (np.isfinite(ins_aw) and ins_aw >= 0) else 0, float(ins_aw) if np.isfinite(ins_aw) else -9.0, int(st["kpl_5d"]), -int(st["n_liq"]), pn)
                    if best_fire_key is None or fk > best_fire_key:
                        best_fire_key = fk
                        best_fire_tpl = (ucid, pn, upts, ins_aw, float(rk20), float(st["pab20"]) if np.isfinite(st["pab20"]) else np.nan, int(st["kpl_5d"]), int(in20))

            if best_fire_tpl is not None:
                ucid, pn, upts, ins_aw, rk20_v, pab20_v, tk5, tin20 = best_fire_tpl
                thm_us_fire[r_idx] = True
                thm_best_cid[r_idx] = ucid
                thm_best_name[r_idx] = pn
                thm_best_us_pts[r_idx] = upts
                thm_best_inst_aw[r_idx] = ins_aw
                thm_best_rk20[r_idx] = rk20_v
                thm_best_pab20[r_idx] = pab20_v
                thm_best_k5[r_idx] = tk5
                thm_best_in20[r_idx] = tin20

                # Theme-track score replacing missing sw2 i3/in20 when sw2 is unknown or using theme inst if better
                i3_use = float(i3_arr[r_idx]) if np.isfinite(i3_arr[r_idx]) else ins_aw
                d20_use = float(d20_arr[r_idx])
                in20_use = float(in20_arr[r_idx]) if np.isfinite(in20_arr[r_idx]) else rk20_v
                tail_thm = _sw_tail_pts(i3_use, d20_use, in20_use, float(sh5_arr[r_idx]))
                # Bounded cross-chain rescue score using stock's own SW2 tail + triggered US theme chain
                sc_t = int(stk_base_arr[r_idx] + upts + tail_thm)
                sc_thm_swtail[r_idx] = sc_t
            else:
                sc_t = -999

            # Dual variants:
            sc_dual_unmap_only[r_idx] = sw_sc if cid_sw >= 0 else sc_t
            sc_dual_max[r_idx] = max(sw_sc, sc_t)

            # Theme quality guard for rescues & KPL-confirmed SW2
            adj_sw = sw_sc
            if sw_sc > -900:
                if has_match_sw_thm[r_idx] and np.isfinite(any_thm_inst[r_idx]) and any_thm_inst[r_idx] >= 0:
                    adj_sw += 4
                elif not has_any_thm[r_idx]:
                    adj_sw -= 4
                if k5_stk[r_idx] >= 2:
                    adj_sw -= 4
            sc_sw_kpl_adj[r_idx] = adj_sw

            sc_strict_t = -999
            if sc_t > -900:
                ins_ok = np.isfinite(thm_best_inst_aw[r_idx]) and thm_best_inst_aw[r_idx] >= 0.0
                if ins_ok and k5_stk[r_idx] <= 1:
                    sc_strict_t = sc_t
            sc_dual_inst_guard[r_idx] = max(adj_sw, sc_strict_t)

            # Very strict rescue: only when sw_sc failed AND theme has inst_aw>=0 & thm_rk20>=0.35 & k5_stk<=1
            sc_very_strict = -999
            if sc_t > -900:
                ins_ok = np.isfinite(thm_best_inst_aw[r_idx]) and thm_best_inst_aw[r_idx] >= 0.0
                if ins_ok and thm_best_rk20[r_idx] >= 0.35 and k5_stk[r_idx] <= 1:
                    sc_very_strict = sc_t
            sc_dual_strict_thm[r_idx] = sw_sc if sw_sc > -900 else sc_very_strict

    out = df.copy()
    out["has_any_thm"] = has_any_thm
    out["has_match_sw_thm"] = has_match_sw_thm
    out["match_thm_in20"] = match_thm_in20
    out["k1_stk"] = k1_stk
    out["k5_stk"] = k5_stk
    out["k20_stk"] = k20_stk
    out["thm_us_fire"] = thm_us_fire
    out["thm_best_cid"] = thm_best_cid
    out["thm_best_name"] = thm_best_name
    out["thm_best_us_pts"] = thm_best_us_pts
    out["thm_best_inst_aw"] = thm_best_inst_aw
    out["thm_best_rk20"] = thm_best_rk20
    out["thm_best_pab20"] = thm_best_pab20
    out["thm_best_k5"] = thm_best_k5
    out["thm_best_in20"] = thm_best_in20
    out["any_thm_inst"] = any_thm_inst
    out["any_thm_name"] = any_thm_name
    out["sc_sw_base"] = sc_sw_base
    out["sc_thm_swtail"] = sc_thm_swtail
    out["sc_dual_unmap_only"] = sc_dual_unmap_only
    out["sc_dual_max"] = sc_dual_max
    out["sc_sw_kpl_adj"] = sc_sw_kpl_adj
    out["sc_dual_inst_guard"] = sc_dual_inst_guard
    out["sc_dual_strict_thm"] = sc_dual_strict_thm
    # Anti-speculative KPL guard on SW2 S4: penalize hot KPL 20d repeat & negative theme inst_aw
    out["sc_sw_anti_kpl"] = np.where(
        sc_sw_base > -900,
        sc_sw_base - np.where(k20_stk > 0, 8, 0) - np.where(np.isfinite(any_thm_inst) & (any_thm_inst < 0.0), 6, 0),
        -999,
    )
    return out


def build_s4_sigs_from_df(ctx: dict, df: pd.DataFrame, score_col: str, thr: int, top_k: int = 3) -> dict:
    env = ctx["env"]
    d2t = {str(d): int(i) for i, d in enumerate(env.dates)}
    t2m = {str(tk): int(m) for m, tk in enumerate(env.tickers)}
    sub = df[df[score_col] >= thr].copy()
    if len(sub) == 0:
        return {}
    sub["t_idx"] = sub["date"].astype(str).map(d2t)
    sub["m_idx"] = sub["ticker"].astype(str).map(t2m)
    sub = sub[sub["t_idx"].notna() & sub["m_idx"].notna()].copy()
    sub["t_idx"] = sub["t_idx"].astype(int)
    sub["m_idx"] = sub["m_idx"].astype(int)
    sub = sub.sort_values(by=["t_idx", score_col, "j"], ascending=[True, False, True])
    sigs: dict[int, list[dict]] = {}
    for t_val, grp in sub.groupby("t_idx", sort=True):
        lst = []
        for rk, r in enumerate(grp.head(top_k).itertuples(index=False), 1):
            lst.append({
                "m": int(r.m_idx),
                "score": int(getattr(r, score_col)),
                "rank": rk,
                "buyable_next": bool(r.buyable_next),
                "gap_pct": float(r.gap_pct),
                "name": str(r.name),
                "sw2": str(r.sw2),
            })
        if lst:
            sigs[int(t_val)] = lst
    return sigs


def _stat_line(sub: pd.DataFrame, lbl: str) -> None:
    s = sub[sub["buyable_next"] & sub["fwd_20d_net"].notna()]
    n = len(s)
    if n == 0:
        print(f"  {lbl:34s}: n=  0")
        return
    wr = (s["fwd_20d_net"] > 0).mean() * 100.0
    m20 = s["fwd_20d_net"].mean()
    med20 = s["fwd_20d_net"].median()
    print(f"  {lbl:34s}: n={n:4d} (all={len(sub):4d}) wr20={wr:5.1f}% m20={m20:+6.2f}% med20={med20:+6.2f}%")


def print_anatomy(df: pd.DataFrame, tag: str, thr: int = 118) -> None:
    print(f"\n=== IS S4 Anatomy [{tag} | thr={thr}] ===")
    orig = df[df["orig_pass_gate"] & (df["orig_sc"] >= thr)]
    _stat_line(orig, f"ORIG S4 >= {thr} (all)")
    _stat_line(orig[orig["has_any_thm"]], "  has_any_thm == True")
    _stat_line(orig[~orig["has_any_thm"]], "  has_any_thm == False")
    _stat_line(orig[orig["has_match_sw_thm"]], "  has_match_sw_thm == True")
    _stat_line(orig[~orig["has_match_sw_thm"]], "  has_match_sw_thm == False")
    _stat_line(orig[orig["k5_stk"] > 0], "  k5_stk > 0 (hot 5d)")
    _stat_line(orig[orig["k5_stk"] == 0], "  k5_stk == 0")
    _stat_line(orig[orig["k20_stk"] > 0], "  k20_stk > 0")
    _stat_line(orig[orig["k20_stk"] == 0], "  k20_stk == 0")
    _stat_line(orig[orig["any_thm_inst"] >= 0], "  any_thm_inst >= 0")
    _stat_line(orig[orig["any_thm_inst"] < 0], "  any_thm_inst < 0")

    resc = df[(~df["orig_pass_gate"] | (df["orig_sc"] < thr)) & (df["sc_thm_swtail"] >= thr)]
    _stat_line(resc, f"RESCUED (sc_thm >= {thr})")
    _stat_line(resc[resc["cid_sw"] < 0], "  cid_sw == -1 (unmapped)")
    _stat_line(resc[resc["cid_sw"] >= 0], "  cid_sw >= 0 (chain switch)")
    _stat_line(resc[resc["thm_best_inst_aw"] >= 0], "  thm_inst_aw >= 0")
    _stat_line(resc[resc["thm_best_inst_aw"] < 0], "  thm_inst_aw < 0")
    _stat_line(resc[resc["k5_stk"] == 0], "  k5_stk == 0 (un-overheated)")
    _stat_line(resc[resc["k5_stk"] > 0], "  k5_stk > 0 (hot)")
    _stat_line(resc[resc["thm_best_rk20"] >= 0.50], "  thm_rk20 >= 0.50")
    _stat_line(resc[resc["thm_best_rk20"] < 0.50], "  thm_rk20 < 0.50")


def main() -> None:
    t0 = time.time()
    # Step 1: Verify trunc vs full < 2024-12-31 exact parity
    df_full = pd.read_parquet(DIR / "s4_elig_full.parquet")
    df_trunc = pd.read_parquet(DIR / "s4_elig_trunc.parquet")
    f_sub = df_full[(df_full["date"] < "2024-12-31") & df_full["orig_pass_gate"] & (df_full["orig_sc"] >= 110)].sort_values(["date", "ticker"]).reset_index(drop=True)
    t_sub = df_trunc[(df_trunc["date"] < "2024-12-31") & df_trunc["orig_pass_gate"] & (df_trunc["orig_sc"] >= 110)].sort_values(["date", "ticker"]).reset_index(drop=True)
    assert len(f_sub) == len(t_sub), f"Trunc len mismatch {len(f_sub)} vs {len(t_sub)}"
    assert (f_sub["ticker"] == t_sub["ticker"]).all()
    assert (f_sub["orig_sc"] == t_sub["orig_sc"]).all()
    assert np.allclose(f_sub["fwd_20d_net"].fillna(-999), t_sub["fwd_20d_net"].fillna(-999))
    print(f"[Parity 1] full vs trunc <2024-12-31 S4>=110 exact match: n={len(t_sub)} (0 diffs)")
    del df_full, f_sub, t_sub
    gc.collect()

    # Step 2: Enrich IS s4_elig_trunc with KPL_ONLY and KPL_IR
    is_dates = set(df_trunc["date"].astype(str).unique())
    pan_kpl = ptp.compute_pit_theme_day_panels(lib.NF_TRUNC, "2024-12-31", is_dates, include_ir=False)
    df_kpl = enrich_s4_with_pit_themes(df_trunc, pan_kpl, include_ir=False)
    del pan_kpl
    gc.collect()

    pan_ir = ptp.compute_pit_theme_day_panels(lib.NF_TRUNC, "2024-12-31", is_dates, include_ir=True)
    df_ir = enrich_s4_with_pit_themes(df_trunc, pan_ir, include_ir=True)
    del pan_ir, df_trunc
    gc.collect()

    print_anatomy(df_kpl, "KPL_ONLY", thr=118)
    print_anatomy(df_ir, "KPL_IR", thr=118)

    # Slim down DataFrames (threshold >= 110) before loading sim_v32 context to keep Peak RSS < 1500 MB
    cols_chk = ["orig_sc", "sc_dual_unmap_only", "sc_dual_max", "sc_sw_kpl_adj", "sc_dual_inst_guard", "sc_dual_strict_thm", "sc_sw_anti_kpl"]
    cols_keep = ["date", "ticker", "j", "name", "sw2", "r20", "buyable_next", "gap_pct", "orig_pass_gate"] + cols_chk
    df_kpl = df_kpl.loc[df_kpl[cols_chk].max(axis=1) >= 110, cols_keep].copy().reset_index(drop=True)
    df_ir = df_ir.loc[df_ir[cols_chk].max(axis=1) >= 110, cols_keep].copy().reset_index(drop=True)
    gc.collect()

    # Load V3.3 S1 C_sec_lead_125 IS candidates too
    df_s1_is = pd.read_parquet(S1_LIB_DIR / "s1_policy_candidates.parquet")
    df_s1_is = lib.compute_candidate_scores(df_s1_is[df_s1_is["date"] <= "2024-12-31"].copy().reset_index(drop=True))
    s1_keep = df_s1_is[df_s1_is["sc_C_sector_leader"] >= 125][["date", "ticker"]].copy()

    # Step 3: Load IS context (BD_TRUNC + NF_TRUNC) and verify BD_TRUNC S4_BEAR_V2 exact parity
    ctx_t = vs.load_v32_context(lib.NF_TRUNC, lib.BD_TRUNC, cutoff_str="2024-12-31")
    cand_union = pd.concat([df_kpl[["date", "ticker"]], df_ir[["date", "ticker"]], s1_keep]).drop_duplicates().reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx_t, lib.NF_TRUNC, cand_union, cutoff_str="2024-12-31")
    del cand_union, s1_keep
    gc.collect()
    env = ctx_t["env"]

    s1_c125_sigs = lib.build_s1_sigs_from_df(ctx_t, df_s1_is, "sc_C_sector_leader", 125, top_k=5)
    del df_s1_is
    gc.collect()

    # Check exact parity vs ctx_t["sigs"]["S4_BEAR_V2"]
    df_orig_sig = df_kpl[df_kpl["orig_pass_gate"] & (df_kpl["orig_sc"] >= 110)].copy()
    s4_built = build_s4_sigs_from_df(ctx_t, df_orig_sig, "orig_sc", 110, top_k=5)
    s4_ctx = ctx_t["sigs"]["S4_BEAR_V2"]
    assert set(s4_built.keys()) == set(s4_ctx.keys()), f"Day mismatch: {len(s4_built)} vs {len(s4_ctx)}"
    sig_diff = 0
    for tk in sorted(s4_ctx.keys()):
        b_set = sorted((x["m"], x["score"]) for x in s4_built[tk])
        c_set = sorted((x["m"], x["score"]) for x in s4_ctx[tk])
        if b_set != c_set:
            sig_diff += 1
            print("  DIFF day", env.dates[tk], b_set, "vs", c_set)
    assert sig_diff == 0, f"S4 signal diff={sig_diff}"
    print(f"[Parity 2] df_orig_sig vs BD_TRUNC['S4_BEAR_V2'] exact match: days={len(s4_ctx)}, mismatches=0")

    # Baseline IS run around production V3.3 S4 threshold=118 (and V3.3 S1 C_sec_lead_125)
    print(f"\n=== IS (2021-2024) S4 Calibration around V3.3 thr=118 (30 bps) | RSS={rss_mb()} MB ===")
    runs = [
        ("BASE_S4_118", df_orig_sig, "orig_sc", [118]),
        ("KPL_UNMAP_ONLY", df_kpl, "sc_dual_unmap_only", [116, 118, 120]),
        ("KPL_DUAL_MAX", df_kpl, "sc_dual_max", [116, 118, 120]),
        ("KPL_SW_ADJ", df_kpl, "sc_sw_kpl_adj", [114, 118, 120]),
        ("KPL_ANTI_SPEC", df_kpl, "sc_sw_anti_kpl", [112, 114, 116, 118]),
        ("KPL_DUAL_GUARD", df_kpl, "sc_dual_inst_guard", [116, 118, 120]),
        ("KPL_DUAL_STRICT", df_kpl, "sc_dual_strict_thm", [116, 118, 120]),
        ("IR_UNMAP_ONLY", df_ir, "sc_dual_unmap_only", [116, 118, 120]),
        ("IR_DUAL_GUARD", df_ir, "sc_dual_inst_guard", [116, 118, 120]),
        ("IR_DUAL_STRICT", df_ir, "sc_dual_strict_thm", [116, 118, 120]),
    ]

    v33_base_spec = {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}
    for nm, sub_df, col, thrs in runs:
        for thr in thrs:
            ovr = dict(ctx_t["sigs"])
            ovr["S1"] = s1_c125_sigs
            ovr["S4_BEAR_V2"] = build_s4_sigs_from_df(ctx_t, sub_df, col, thr, top_k=5)
            sp_s4 = {"S4": ("S4_BEAR_V2", thr, 20)}
            sp_v33 = dict(v33_base_spec); sp_v33["S4"] = ("S4_BEAR_V2", thr, 20)
            rs4_b, _ = vs.sim_v32(ctx_t, strat_spec=sp_s4, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            rs4_a, _ = vs.sim_v32(ctx_t, strat_spec=sp_s4, mode="PEAK_IN_WINDOW", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            rv_b, _ = vs.sim_v32(ctx_t, strat_spec=sp_v33, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            es4 = lib.eval_windows(env, rs4_b, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            es4_a = lib.eval_windows(env, rs4_a, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            ev = lib.eval_windows(env, rv_b, windows=(("IS", "2021-01-04", "2024-12-31"),))["IS"]
            print(f"  {nm:16s} thr={thr:3d} | S4_B: n={es4['n_trades']:2d} wr={es4['win_rate_pct']:5.1f}% mult={es4['mult']:6.3f}x ex3={es4['ex_top3_mult']:5.3f}x mdd={es4['mdd_pct']:6.2f}% cal={es4['calmar']:.2f} | S4_A={es4_a['mult']:7.2f}x | V33_B: mult={ev['mult']:6.3f}x (S4={ev['n_S4']:2d}) mdd={ev['mdd_pct']:6.2f}% cal={ev['calmar']:.2f}")

    # Inspect IS trades in top variants vs BASE_S4_118
    for nm, sub_df, col, thr in [
        ("BASE_S4_118", df_orig_sig, "orig_sc", 118),
        ("KPL_ANTI_SPEC_116", df_kpl, "sc_sw_anti_kpl", 116),
        ("KPL_DUAL_STRICT_118", df_kpl, "sc_dual_strict_thm", 118),
        ("IR_DUAL_STRICT_118", df_ir, "sc_dual_strict_thm", 118),
    ]:
        ovr = dict(ctx_t["sigs"])
        ovr["S4_BEAR_V2"] = build_s4_sigs_from_df(ctx_t, sub_df, col, thr, top_k=5)
        rs4_b, _ = vs.sim_v32(ctx_t, strat_spec={"S4": ("S4_BEAR_V2", thr, 20)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
        print(f"\n--- IS Trades: {nm} ---")
        for tr in rs4_b["trades"].itertuples(index=False):
            print(f"  {tr.signal_date}->{tr.exit_date} {tr.ticker} {tr.name:6s} {tr.sw2:8s} sc={tr.score} ret={tr.ret_pct:+6.2f}%")

    print(f"\nDone in {round(time.time()-t0, 1)}s | Peak RSS={rss_mb()} MB")


if __name__ == "__main__":
    main()
