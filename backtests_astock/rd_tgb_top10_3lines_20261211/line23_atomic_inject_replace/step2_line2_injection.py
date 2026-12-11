#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_line2_injection.py — Stage 2 (Line 2): Inject atomic Top10 PIT factors into S4.5 joint portfolio."""
from __future__ import annotations

import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _atomic_common import OUT_DIR
from _atomic_joint_engine import eval_s45_variant, init_s45_context


def _s12_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(df_h, p12h, df_tf, p12t):
        kw = {}
        dh = delta_fn(p12h) if delta_fn else None
        dt = delta_fn(p12t) if delta_fn else None
        if dh is not None or dt is not None:
            kw["sc_h_delta"] = np.zeros(len(df_h)) if dh is None else dh
            kw["sc_t_delta"] = np.zeros(len(df_tf)) if dt is None else dt
        if mask_fn is not None:
            kw["extra_h"] = mask_fn(p12h)
            kw["extra_t"] = mask_fn(p12t)
        return kw
    return {"s12": _hook}


def _s23_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(df_h, p23h, df_tf, p23t):
        sh = df_h["base_sc"].to_numpy(float).copy()
        st = df_tf["base_sc"].to_numpy(float).copy()
        if delta_fn is not None:
            sh = sh + delta_fn(p23h)
            st = st + delta_fn(p23t)
        eh = mask_fn(p23h) if mask_fn else None
        et = mask_fn(p23t) if mask_fn else None
        return sh, st, eh, et
    return {"s23": _hook}


def _s34_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(df34, p34):
        sc = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        if delta_fn is not None:
            sc = sc + delta_fn(p34)
        em = mask_fn(p34) if mask_fn else None
        return sc, em
    return {"s34": _hook}


def _s45_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(df45, p45):
        sc = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
        if delta_fn is not None:
            sc = sc + delta_fn(p45)
        em = mask_fn(p45) if mask_fn else None
        return sc, em
    return {"s45": _hook}


def _sh_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(hv, psh):
        sd = delta_fn(psh) if delta_fn else None
        em = mask_fn(psh) if mask_fn else None
        return sd, em
    return {"shigh": _hook}


def _l4_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(df, psub, is_live, km, sc):
        sc2 = sc + (0.0 if delta_fn is None else delta_fn(psub))
        km2 = (
            (sc2 >= 70.0)
            & df["open_ret"].to_numpy(float).__ge__(-0.10 - 1e-9)
            & df["open_ret"].to_numpy(float).__le__(-0.03 + 1e-9)
            & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
            & (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
            & (~df["is_ov_veto"].fillna(False).to_numpy(bool))
        )
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        return km2, sc2
    return {"l4": _hook}


def _l2_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(df, psub, is_live, km, sc):
        sc_pre = df["score_pre_c2"].to_numpy(float).copy()
        rk_new = np.where(df["amt_rk"] == 1, 1.0, np.where(df["amt_rk"] == 2, 0.6, 0.3))
        old_rk = df["rk_wt"].to_numpy(float)
        pz = df["p_zt_cnt"].to_numpy(float)
        d_core = 3.0 * np.interp(pz, [1.0, 3.0, 6.0], [0.0, 0.7, 1.0]) * (rk_new - old_rk)
        sc_pre += d_core / 5.979453827899261 * 10.0
        if delta_fn is not None:
            sc_pre += delta_fn(psub)
        fs = df["fund_same_chg"].fillna(0.0).to_numpy(float)
        c2_ok = (df["l2_c2_ok"].to_numpy(bool) if (not is_live) else (fs < 8.0))
        km2 = (sc_pre >= 70.0) & c2_ok
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        c2_el = df["l2_c2_yield_elig"].fillna(False).to_numpy(bool)
        sc_out = np.where((sc_pre >= 70.0) & c2_el, np.maximum(70.01, sc_pre - 5.0), sc_pre)
        return km2, sc_out
    return {"l2": _hook}


def _l1_mod(delta_fn: Any, mask_fn: Any = None):
    def _hook(df, psub, is_live, km, sc):
        sc2 = sc + (0.0 if delta_fn is None else delta_fn(psub))
        km2 = (sc2 >= 70.0) & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
        if is_live:
            km2 &= ~df["is_ov_veto"].to_numpy(bool)
        if mask_fn is not None:
            km2 &= mask_fn(psub)
        return km2, sc2
    return {"l1": _hook}


def _rerank_hook(ctx: dict[str, Any], fcol: str, ascending: bool = False, leg_only: str | None = None):
    """Pure within-day rerank among ALREADY passing rows (zero pass/fail threshold change!)."""
    pit = ctx["pit"]
    t1_lu: dict[tuple[str, str], float] = {}
    for k_p in ("12h", "12t", "23h", "23t", "34", "45", "sh", "21", "25"):
        p_df = pit[k_p]
        for bd, c6, val in zip(p_df["buy_date"], p_df["code6"], p_df[fcol]):
            if pd.notna(val):
                t1_lu[(str(bd)[:10], str(c6).zfill(6))] = float(val)

    def _post(v2: pd.DataFrame, v3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        out = []
        for df in (v2, v3):
            d = df.copy()
            vals = np.array([t1_lu.get((str(r.buy_date)[:10], str(r.code6).zfill(6)), np.nan) for r in d.itertuples(index=False)], dtype=float)
            fin = np.isfinite(vals)
            if leg_only:
                fin &= (d["sid"].to_numpy() == leg_only)
            # Rank within (buy_date, sid) so higher preferred gets +0.01..+0.99 tie-break without crossing tiers
            d["_fv"] = np.where(fin, -vals if not ascending else vals, 1e12)
            d["_rk"] = d.groupby(["buy_date", "sid"])["_fv"].rank(ascending=True, method="min")
            n_g = d.groupby(["buy_date", "sid"])["_fv"].transform("count")
            # Override score tie-break slightly: preserve tier (>=102, >=96, >=90) while reordering ties
            d["tie_amt_bps"] = np.where(fin & (n_g >= 2), 1e6 - d["_rk"] * 100.0, d["tie_amt_bps"].to_numpy(float))
            # Also adjust score within +0.01*(max_rk - rk) when safe (only when score doesn't cross tier boundary)
            d["score"] = np.where(fin & (n_g >= 2), np.floor(d["score"]) + (100.0 - d["_rk"]) * 0.005, d["score"])
            out.append(d.drop(columns=["_fv", "_rk"]))
        return out[0], out[1]
    return {"post_pool": _post}


def _merge_hooks(*hook_dicts: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for hd in hook_dicts:
        out.update(hd)
    return out


def _build_cases(ctx: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    cases: list[tuple[str, str, dict[str, Any]]] = [("00_List1_Narrow_BASE", "BASE", {})]

    # A. Margin Eligibility (t1_margin_elig) across L4 / S23 / S12 / S45 / SH + Multi + Rerank
    cases += [
        ("L2_L4_margin_add4", "Score+/-", _l4_mod(lambda p: np.where(p["t1_margin_elig"] > 0.5, 4.0, 0.0))),
        ("L2_L4_margin_pen5", "Score+/-", _l4_mod(lambda p: np.where(p["t1_margin_elig"] < 0.5, -5.0, 0.0))),
        ("L2_L4_margin_pm4", "Score+/-", _l4_mod(lambda p: np.where(p["t1_margin_elig"] > 0.5, 4.0, -4.0))),
        ("L2_L4_margin_hard", "HardFilter", _l4_mod(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool))),
        ("L2_S23_margin_add6", "Score+/-", _s23_mod(lambda p: np.where(p["t1_margin_elig"] > 0.5, 6.0, 0.0))),
        ("L2_S23_margin_pen6", "Score+/-", _s23_mod(lambda p: np.where(p["t1_margin_elig"] < 0.5, -6.0, 0.0))),
        ("L2_S23_margin_hard", "HardFilter", _s23_mod(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool))),
        ("L2_S12_margin_add10", "Score+/-", _s12_mod(lambda p: np.where(p["t1_margin_elig"] > 0.5, 10.0, 0.0))),
        ("L2_S12_margin_pen15", "Score+/-", _s12_mod(lambda p: np.where(p["t1_margin_elig"] < 0.5, -15.0, 0.0))),
        ("L2_S45_margin_add5", "Score+/-", _s45_mod(lambda p: np.where(p["t1_margin_elig"] > 0.5, 5.0, 0.0))),
        ("L2_S45_margin_hard", "HardFilter", _s45_mod(None, lambda p: (p["t1_margin_elig"] > 0.5).to_numpy(bool))),
        ("L2_RERANK_ALL_margin", "Rerank", _rerank_hook(ctx, "t1_margin_elig", ascending=False)),
    ]

    # B. Risk / Institutional / LHB filters & penalties
    cases += [
        ("L2_S12_tox90_hard", "HardFilter", _s12_mod(None, lambda p: (p["t1_tox_90d"] < 0.5).to_numpy(bool))),
        ("L2_S12_tox90_pen20", "Score+/-", _s12_mod(lambda p: np.where(p["t1_tox_90d"] > 0.5, -20.0, 0.0))),
        ("L2_S34_inst5d_pen6", "Score+/-", _s34_mod(lambda p: np.where(p["t1_lhb_5d_inst_yi"] > 0.0, -6.0, 0.0))),
        ("L2_S34_inst5d_hard", "HardFilter", _s34_mod(None, lambda p: (p["t1_lhb_5d_inst_yi"] <= 0.0).to_numpy(bool))),
        ("L2_S34_lasa15_pen5", "Score+/-", _s34_mod(lambda p: np.where(p["t1_lhb_lasa_buy_pct"] >= 15.0, -5.0, 0.0))),
        ("L2_L2_top50pm_add4", "Score+/-", _l2_mod(lambda p: np.where(p["t1_top50_pm_curr_yr_cnt"] >= 1.0, 4.0, 0.0))),
        ("L2_S34_fund5_add4", "Score+/-", _s34_mod(lambda p: np.where(p["t1_fund_cnt_strict_pit"] >= 5.0, 4.0, 0.0))),
    ]

    # C. Volume / Turnover structure (amt_ratio20, turn_ratio20, turn_pct)
    cases += [
        ("L2_S12_amtr20_ge1_add10", "Score+/-", _s12_mod(lambda p: np.where(p["t1_amt_ratio20"] >= 1.0, 10.0, 0.0))),
        ("L2_S12_amtr20_lt1_pen12", "Score+/-", _s12_mod(lambda p: np.where(p["t1_amt_ratio20"] < 1.0, -12.0, 0.0))),
        ("L2_S12_amtr20_ge1_hard", "HardFilter", _s12_mod(None, lambda p: (p["t1_amt_ratio20"] >= 1.0).to_numpy(bool))),
        ("L2_S23_turnr20_lt15_pen8", "Score+/-", _s23_mod(lambda p: np.where(p["t1_turn_ratio20"] < 1.5, -8.0, 0.0))),
        ("L2_S23_turnr20_ge15_hard", "HardFilter", _s23_mod(None, lambda p: (p["t1_turn_ratio20"] >= 1.5).to_numpy(bool))),
        ("L2_L4_turnr20_ge3_pen4", "Score+/-", _l4_mod(lambda p: np.where(p["t1_turn_ratio20"] >= 3.0, -4.0, 0.0))),
        ("L2_L4_turnr20_lt15_add4", "Score+/-", _l4_mod(lambda p: np.where(p["t1_turn_ratio20"] < 1.5, 4.0, 0.0))),
        ("L2_S34_turn_lt8_pen6", "Score+/-", _s34_mod(lambda p: np.where(p["t1_turn_pct"] < 8.0, -6.0, 0.0))),
        ("L2_L1_turn20m_ge4_add4", "Score+/-", _l1_mod(lambda p: np.where(p["t1_turn_20d_mean"] >= 4.0, 4.0, 0.0))),
    ]

    # D. Stock Age / Lockup / MA Extension / Momentum / Table 2 Mainline / Breadth
    cases += [
        ("L2_L4_listed_gt1000_pen4", "Score+/-", _l4_mod(lambda p: np.where(p["t1_listed_days"] > 1000.0, -4.0, 0.0))),
        ("L2_L4_listed_le1000_add3", "Score+/-", _l4_mod(lambda p: np.where(p["t1_listed_days"] <= 1000.0, 3.0, 0.0))),
        ("L2_L4_distma20_ge25_pen4", "Score+/-", _l4_mod(lambda p: np.where(p["t1_dist_ma20"] >= 0.25, -4.0, 0.0))),
        ("L2_L4_zt60_ge2_add3", "Score+/-", _l4_mod(lambda p: np.where(p["t1_zt_cnt_60d"] >= 2.0, 3.0, 0.0))),
        ("L2_S12_lock_ge30_add10", "Score+/-", _s12_mod(lambda p: np.where(p["t1_lock_top10_pct"] >= 30.0, 10.0, 0.0))),
        ("L2_S23_ret20_ge40_add5", "Score+/-", _s23_mod(lambda p: np.where(p["t1_ret_20d"] >= 0.40, 5.0, 0.0))),
        ("L2_S12_t2_rk10_add10", "Score+/-", _s12_mod(lambda p: np.where(p["t1_t2_rk_s4"] <= 10.0, 10.0, 0.0))),
        ("L2_S23_t2_rk10_add5", "Score+/-", _s23_mod(lambda p: np.where(p["t1_t2_rk_s4"] <= 10.0, 5.0, 0.0))),
        ("L2_S45_adv35_hard", "HardFilter", _s45_mod(None, lambda p: (p["t1_adv_pct"] >= 35.0).to_numpy(bool))),
        ("L2_S12_adv55_pen12", "Score+/-", _s12_mod(lambda p: np.where(p["t1_adv_pct"] >= 55.0, -12.0, 0.0))),
        ("L2_RERANK_ALL_lock", "Rerank", _rerank_hook(ctx, "t1_lock_top10_pct", ascending=False)),
        ("L2_RERANK_ALL_zt60", "Rerank", _rerank_hook(ctx, "t1_zt_cnt_60d", ascending=False)),
        ("L2_RERANK_L4_rfm_lo", "Rerank", _rerank_hook(ctx, "t1_real_free_mcap_yi", ascending=True, leg_only="s_20cm_l4_v11")),
        ("L2_RERANK_S23_tr20_lo", "Rerank", _rerank_hook(ctx, "t1_turn_ratio20", ascending=True, leg_only="s_2to3")),
    ]

    # E. Promising Multi-Leg Combos
    cases += [
        ("L2_COMBO_margin_L4_S23", "Combo", _merge_hooks(
            _l4_mod(lambda p: np.where(p["t1_margin_elig"] > 0.5, 4.0, -4.0)),
            _s23_mod(lambda p: np.where(p["t1_margin_elig"] > 0.5, 6.0, 0.0)),
        )),
        ("L2_COMBO_S12_tox_amtr", "Combo", _s12_mod(
            lambda p: np.where(p["t1_amt_ratio20"] >= 1.0, 10.0, 0.0),
            lambda p: (p["t1_tox_90d"] < 0.5).to_numpy(bool),
        )),
    ]
    return cases


def main() -> None:
    t0 = time.time()
    ctx = init_s45_context()
    cases = _build_cases(ctx)
    rows, diffs = [], []
    for tag, kind, hooks in cases:
        r, df_d, _ = eval_s45_variant(ctx, tag, hooks, collect_diffs=True)
        rows.append({"kind": kind, **r})
        diffs.extend(df_d)
        print(f"[{tag:26s}] M2={r['m2_80x']:8.2f}x(stC {r['m2_stCasc_80x']:8.2f}|120 {r['m2_120x']:7.2f}) M3={r['m3_80x']:9.2f}x(stC {r['m3_stCasc_80x']:9.2f}) 26OOS={r['oos26_80x']:6.2f}x(stC {r['oos26_stCasc_80x']:6.2f}) IS={r['is21_23_80x']:6.2f} VAL={r['val24_25_80x']:6.2f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "stage2_line2_joint_results.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT_DIR / "stage2_line2_trade_diffs.csv", index=False)
    print(f"[Step 2 DONE in {time.time()-t0:.1f}s] cases={len(rows)} diffs={len(diffs)}")


if __name__ == "__main__":
    main()
