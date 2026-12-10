#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_wave5b_lib.py — Fast exact Wave 5B full-portfolio evaluator & luck stripper for Track 3."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

import _fm_daybyday_engine as fe  # noqa: E402
import _t3_bucket_lib as tbl  # noqa: E402
import run_wave5b_audit as w5  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402

LegFn = Callable[[pd.DataFrame], tuple[np.ndarray, np.ndarray]]


def select_20cm_pool(
    df_all: pd.DataFrame,
    is_2526: bool,
    fn_l1: LegFn | None = None,
    fn_l4: LegFn | None = None,
    fn_l2: LegFn | None = None,
    apply_l1_ov_in_2124: bool = False,
    l2_thr_floor: float = 70.0,
) -> pd.DataFrame:
    """Apply Track 3 leg filters & score transforms cleanly on 21-24 or 25-26 20cm pool."""
    parts = []
    for sid, fn in [("s_20cm_l4_v11", fn_l4), ("s_20cm_l2_inst", fn_l2), ("s_20cm_l1_lowopen", fn_l1)]:
        sub = df_all[df_all["sid"] == sid].copy().reset_index(drop=True)
        if sub.empty:
            continue
        if fn is not None:
            km, sc_new = fn(sub)
        else:
            sc_new = sub["score"].to_numpy(float)
            km = sc_new >= 70.0
            if sid == "s_20cm_l4_v11":
                km &= sub["l4_open_ok"].to_numpy(bool)
                km &= ~sub["is_ov_veto"].to_numpy(bool)
                km &= sub["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
                km &= sub["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3
            elif sid == "s_20cm_l1_lowopen":
                if is_2526 or apply_l1_ov_in_2124:
                    km &= ~sub["is_ov_veto"].to_numpy(bool)
                km &= sub["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0
            elif sid == "s_20cm_l2_inst":
                if not is_2526:
                    km &= sub["l2_c2_ok"].to_numpy(bool)
                else:
                    km &= sub["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0
        km &= tbl.w1_ok_mask(sub)
        sub["score"] = sc_new
        sel = sub[km].copy()
        if sel.empty:
            continue
        if is_2526 and sid == "s_20cm_l2_inst":
            if fn is None:
                m_c2 = sel["l2_c2_yield_elig"].eq(True) & (sel["c2_yield_pen"] == 0.0)
                if m_c2.any():
                    sel.loc[m_c2, "score"] = np.maximum(l2_thr_floor + 0.01, sel.loc[m_c2, "score"] - 5.0)
            else:
                sel["l2_tiebreak_bonus"] = np.where(sel["l2_tiebreak_hit"].fillna(False), 4.0, 0.0)
        parts.append(sel)
    if not parts:
        return df_all.iloc[0:0].copy()
    out = pd.concat(parts, ignore_index=True)
    if is_2526:
        out["_ls"] = out["score"] + np.where(out["sid"] == "s_20cm_l2_inst", out["l2_tiebreak_bonus"].fillna(0.0), 0.0)
        out = out.sort_values(["buy_date", "sid", "_ls", "tie_amt_bps"], ascending=[True, True, False, False], kind="mergesort")
        out = out.drop_duplicates(["buy_date", "sid"], keep="first").drop(columns=["_ls"]).reset_index(drop=True)
    return out


def eval_variant(
    tag: str,
    cache: dict[str, Any],
    assets: dict[str, Any],
    zdjk_fn: Any,
    fn_l1: LegFn | None = None,
    fn_l4: LegFn | None = None,
    fn_l2: LegFn | None = None,
    apply_l1_ov_2124: bool = False,
    l2_thr_floor: float = 70.0,
    use_l4_ext_2124: bool = False,
    diff_out: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    raw_pit = cache["raw_pit"]
    d21_30 = pd.concat([cache["d21"]["sim30"], cache["d21"]["ext30"]], ignore_index=True) if (use_l4_ext_2124 and not cache["d21"]["ext30"].empty) else cache["d21"]["sim30"]
    d21_80 = pd.concat([cache["d21"]["sim80"], cache["d21"]["ext80"]], ignore_index=True) if (use_l4_ext_2124 and not cache["d21"]["ext80"].empty) else cache["d21"]["sim80"]
    res_rows = []
    for ep, is_live, cal_use, lo, hi, non20_30, non20_80, d20_30, d20_80, pm, sp, b80, rb80 in [
        ("M2_Hist9S", False, cache["cal_h"], "2021-11-16", "2024-12-31", cache["non20_h30"], cache["non20_h80"], d21_30, d21_80, cache["pm_h"], cache["sp_h"], cache["b_h80"], cache["rb_h80"]),
        ("M3_Live2Y", True, cache["cal_l"], "2025-02-13", "2026-12-03", cache["non20_l30"], cache["non20_l80"], cache["d25_30"], cache["d25_80"], cache["pm_l"], cache["sp_l"], cache["b_l80"], cache["rb_l80"]),
    ]:
        s30 = select_20cm_pool(d20_30, is_live, fn_l1, fn_l4, fn_l2, apply_l1_ov_2124, l2_thr_floor)
        s80 = select_20cm_pool(d20_80, is_live, fn_l1, fn_l4, fn_l2, apply_l1_ov_2124, l2_thr_floor)
        v30 = pd.concat([non20_30, s30], ignore_index=True)
        v80 = pd.concat([non20_80, s80], ignore_index=True)
        rk = s2b.make_custom_rank_key(pm, "s4_default", sp)
        kw = dict(zdjk_fn=zdjk_fn, apply_u1_zdjk=is_live, apply_u6_5ban_amt=is_live, mkt_amt_map=raw_pit["mkt_amt_t"], ice_3d_map=raw_pit["ice_3d_max"])
        rv80 = fe.run_daybyday_forward_mirror(assets, v80, rk, cal_use, cache["prev_all"], raw_pit["hs300_map"], "080", **kw)
        met = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], lo, hi)
        met25 = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], "2025-02-13", "2025-12-31") if is_live else {}
        met26 = fe.calc_full_d15_metrics(rv80["dr"], rv80["dr"], rv80["c300"], rv80["tdf"], rv80["cal"], "2026-01-01", "2026-12-03") if is_live else {}
        bk = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in rb80["tdf"].itertuples(index=False)}
        vk = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in rv80["tdf"].itertuples(index=False)}
        bpool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in b80[~b80["is_untrig"].fillna(False)].itertuples(index=False)}
        dr, ad = sorted(set(bk) - set(vk)), sorted(set(vk) - set(bk))
        dr_dts = {k[0] for k in dr}
        swaps = [k for k in ad if k[0] in dr_dts]
        unlocks = [k for k in ad if k[0] not in dr_dts and k not in bpool]
        cascs = [k for k in ad if k[0] not in dr_dts and k in bpool]
        if diff_out is not None:
            for k in dr:
                diff_out.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": bk[k][0], "ret80%": round(bk[k][1] * 100, 2)})
            for kd, lst in [("SWAP", swaps), ("UNLOCK", unlocks), ("CASCADE", cascs)]:
                for k in lst:
                    diff_out.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": vk[k][0], "ret80%": round(vk[k][1] * 100, 2)})
        lk = w5._strip_luck_forward(assets, b80, rb80["tdf"], v30, v80, rv80["tdf"], pm, sp, cal_use, cache["prev_all"], raw_pit["hs300_map"], zdjk_fn, is_live, is_live, raw_pit["mkt_amt_t"])
        sc26, sc_mdd = met26.get("nav_80x", np.nan), met["mdd%"]
        if cascs:
            bset = set(cascs)
            m8 = pd.Series(list(zip(v80["buy_date"].astype(str), v80["sid"].astype(str), v80["code6"].astype(str)))).isin(bset).to_numpy(bool)
            rs80 = fe.run_daybyday_forward_mirror(assets, v80[~m8], rk, cal_use, cache["prev_all"], raw_pit["hs300_map"], "080", **kw)
            sc_mdd = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], lo, hi)["mdd%"]
            if is_live:
                sc26 = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], "2026-01-01", "2026-12-03")["nav_80x"]
        dr_r = [bk[k][1] for k in dr]; dir_r = [vk[k][1] for k in (swaps + unlocks)]
        res_rows.append({
            "tag": tag, "epoch": ep, "n": met["n"], "wr%": met["wr%"], "nav80x": met["nav_80x"], "mdd%": met["mdd%"],
            "calmar": met["calmar"], "bl7%": met["big_loss_lt7%"], "y25_80x": met25.get("nav_80x", np.nan),
            "oos26_n": met26.get("n", np.nan), "oos26_80x": met26.get("nav_80x", np.nan), "oos26_mdd%": met26.get("mdd%", np.nan),
            "drop_n": len(dr), "drop_avg%": round(float(np.mean(dr_r) * 100), 2) if dr_r else np.nan,
            "add_n": len(ad), "swap_n": len(swaps), "unlock_n": len(unlocks), "casc_n": len(cascs),
            "dir_add_n": len(dir_r), "dir_add_avg%": round(float(np.mean(dir_r) * 100), 2) if dir_r else np.nan,
            "stripCasc_80x": lk["stripCascade_80x"], "stripCasc_mdd%": sc_mdd, "stripCasc_26x": sc26,
            "stripTop1_80x": lk["stripTop1_80x"], "stripAllNonSame_80x": lk["stripAllNonSameDt_80x"],
        })
    return res_rows
