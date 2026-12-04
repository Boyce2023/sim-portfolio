#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w7a_strategies.py — Reconstruct/simulate all 8 canonical strategies + V3.4 P1 on unified hub (<1400MB RSS)."""
from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from _w7a_common import (
    IS_LO, VLT_HI, W2B_DIR, W3_DIR, W4B_DIR, W6A_DIR, W6B_DIR,
    assert_no_fwd, slice_d15_metrics,
)


def _collect_cols(terms: list[dict[str, Any]]) -> set[str]:
    cols: set[str] = set()
    for t in terms:
        if t.get("kind") == "inter_mul":
            cols |= _collect_cols([t["a"], t["b"]])
        elif "col" in t:
            cols.add(str(t["col"]))
    return cols


def build_daily_curve_from_trades(
    trades_df: pd.DataFrame,
    hub: dict[str, Any],
    siphon: dict[str, Any],
    strat_name: str,
    rt_bps: float = 30.0,
    start_date: str = IS_LO,
    end_date: str = VLT_HI,
) -> dict[str, Any]:
    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_full = len(dates)
    d2i, t2m, c2m = hub["d2i"], hub["t2m"], hub["c2m"]
    ac_ff, ao = hub["ac_ff"], hub["ao"]
    sw2_vocab = siphon.get("sw2_vocab", [])
    sw2_mat = hub.get("sw2")
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)

    tr = trades_df.copy()
    if "signal_date" not in tr.columns and "sig_date" in tr.columns:
        tr["signal_date"] = tr["sig_date"]
    if "ret" not in tr.columns and "net_ret" in tr.columns:
        tr["ret"] = tr["net_ret"]
    tr["code"] = tr["code"].astype(str).str.zfill(6)

    daily_ret = np.zeros(T_full, dtype=np.float64)
    held_vec = np.zeros(T_full, dtype=bool)
    sw2_list = []

    for r in tr.itertuples(index=False):
        ed, xd, sd = str(r.entry_date), str(r.exit_date), str(r.signal_date)
        et, xt, st = d2i.get(ed, -1), d2i.get(xd, -1), d2i.get(sd, -1)
        if st < 0:
            st = max(0, et - 1)
        c6 = str(r.code).zfill(6)
        tk = str(getattr(r, "ticker", c6))
        m = t2m.get(tk, c2m.get(c6, -1))
        sw2_val = str(getattr(r, "sw2", "")) if hasattr(r, "sw2") and pd.notna(getattr(r, "sw2", None)) else ""
        if (not sw2_val or sw2_val in ("未知", "nan", "")) and m >= 0 and sw2_mat is not None and 0 <= st < T_full and m < sw2_mat.shape[1]:
            si = int(sw2_mat[st, m])
            if 0 <= si < len(sw2_vocab):
                sw2_val = str(sw2_vocab[si])
        if not sw2_val and hasattr(r, "best_theme"):
            sw2_val = str(r.best_theme)
        sw2_list.append(sw2_val)

        if et < 0 or xt <= et or m < 0:
            continue
        p_in = float(getattr(r, "p_in", np.nan) if hasattr(r, "p_in") else getattr(r, "entry_adj_px", ao[et, m]))
        p_ex = float(getattr(r, "p_ex", np.nan) if hasattr(r, "p_ex") else getattr(r, "exit_adj_px", ao[xt, m]))
        if not np.isfinite(p_in) or p_in <= 0:
            p_in = float(ao[et, m])
        if not np.isfinite(p_ex) or p_ex <= 0:
            p_ex = float(ao[xt, m])
        prev_eq = 1.0
        sh = (1.0 / (1.0 + c_buy)) / p_in
        last_ac = p_in
        for t in range(et, xt):
            held_vec[t] = True
            cur_ac = float(ac_ff[t, m]) if (hub["ht"][t, m] and np.isfinite(ac_ff[t, m]) and ac_ff[t, m] > 0) else last_ac
            last_ac = cur_ac
            end_eq = sh * cur_ac
            daily_ret[t] = end_eq / prev_eq - 1.0
            prev_eq = end_eq
        held_vec[xt] = True
        proc = sh * p_ex * (1.0 - c_sell)
        rep_r = float(r.ret)
        daily_ret[xt] = ((1.0 + rep_r) / prev_eq - 1.0) if abs((proc - 1.0) - rep_r) < 0.005 else (proc / prev_eq - 1.0)

    tr["sw2"] = sw2_list
    tr["strat"] = strat_name
    return {
        "dates": dates_w,
        "daily_ret": daily_ret[i0 : i1 + 1],
        "held_frac": held_vec[i0 : i1 + 1].astype(float),
        "trades": tr,
        "c300": hub["c300_c"][i0 : i1 + 1],
    }


def run_all_8_canonical_and_p1(hub: dict[str, Any], siphon: dict[str, Any], cutoff: str = "2026-12-02") -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, pd.DataFrame]]:
    """Run P1_V34_Base (158.43x) + all 8 standalone strategies & extract eligible signal pools."""
    import w6_audit_and_report as war
    import wave2b_engine as w2be
    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2
    import run_s4_wave2b_10rounds as rs4
    import w5_sim_engine as sim_e
    from _w7a_common import CACHE_DIR

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    base_need = {"date", "ticker", "code", "name", "sw2", "buyable_next", "gap_pct", "pol_sc", "r1", "amt20_yi", "j",
                 "tie_orig", "orig_pass_gate", "sc_C_sector_leader", "sc_orig", "score", "orig_sc", "s5a_strict", "d6_s5a_strict"}
    need_cols = base_need | _collect_cols(s2_t) | _collect_cols(s4_t)

    dfs: dict[str, pd.DataFrame] = {}
    for f in ("S1", "S2", "S3", "S4"):
        p_iv = W2B_DIR / f"_cache/pool_{f.lower()}_isval.parquet"
        p_vl = W2B_DIR / f"_cache/pool_{f.lower()}_vault.parquet"
        avail = set(pq.ParquetFile(p_iv).schema_arrow.names)
        cols = sorted(need_cols & avail)
        d = pd.concat([pd.read_parquet(p_iv, columns=cols), pd.read_parquet(p_vl, columns=cols)], ignore_index=True)
        assert_no_fwd(d)
        dfs[f] = d[d["date"].astype(str) <= cutoff].copy()
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tp = pd.read_parquet(CACHE_DIR / "v33_ref_tag_pairs.parquet")
    tags = war.build_tags_from_pairs(list(zip(tp["date"].astype(str), tp["ticker"].astype(str))), hub, dfs)
    del tp

    dfs["S1"]["sc_eval"] = pd.to_numeric(dfs["S1"]["sc_C_sector_leader"], errors="coerce")
    dfs["S2"]["sc_eval"] = harn.score_from_terms(dfs["S2"], "sc_orig", s2_t, 1.0)
    dfs["S3"]["sc_eval"] = pd.to_numeric(dfs["S3"]["score"], errors="coerce")
    dfs["S4"]["sc_eval"] = harn.score_from_terms(dfs["S4"], "orig_sc", s4_t, 1.0)

    th_p1 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    q_p1 = {f: sim_e.build_fam_queue_w5(dfs[f], f, hub, "sc_eval", th_p1[f], end_cutoff=cutoff) for f in ("S1", "S2", "S3", "S4")}
    hc_p1 = {"mode": "FIXED", "holds": {"S1": 15, "S2": 10, "S3": 10, "S4": 20}}

    p1_res = sim_e.run_w5_sim(hub, siphon, q_p1, tags, None, ("S1", "S2", "S3", "S4"), IS_LO, cutoff, 30.0, "fusion", th_p1, hc_p1, {"mode": "FIXED"}, None)
    p1_m = slice_d15_metrics(p1_res, IS_LO, cutoff)["mult"]
    assert abs(p1_m - 158.4283) < 0.05, f"P1 drift: {p1_m}"

    strats: dict[str, dict[str, Any]] = {}
    elig_pools: dict[str, pd.DataFrame] = {}
    for fam, nm in [("S1", "S1_Policy"), ("S2", "S2_Rotation"), ("S3", "S3_Mainwave"), ("S4", "S4_USMap")]:
        r = sim_e.run_w5_sim(hub, siphon, {fam: q_p1[fam]}, tags, None, (fam,), IS_LO, cutoff, 30.0, "fusion", th_p1, hc_p1, {"mode": "FIXED"}, None)
        tr = r["trades"].copy() if not r["trades"].empty else r["trades"]
        if not tr.empty:
            tr["strat"] = nm
            r["trades"] = tr
        strats[nm] = r
        m_el = dfs[fam]["sc_eval"] >= th_p1[fam]
        if fam == "S4" and "orig_pass_gate" in dfs[fam].columns:
            m_el &= dfs[fam]["orig_pass_gate"].astype(bool)
        sub = dfs[fam].loc[m_el, ["date", "ticker", "sw2"]].copy()
        sub["code"] = sub["ticker"].astype(str).str[:6].str.zfill(6)
        elig_pools[nm] = sub.rename(columns={"date": "signal_date"})

    del dfs
    gc.collect()

    for nm, path in [
        ("E2_ERBO", W4B_DIR / "trades_erbo_best.csv"),
        ("E3_CM20", W4B_DIR / "trades_20cm_best.csv"),
        ("W6A_Spiral", W6A_DIR / "trades_standalone_best.csv"),
        ("W6B_FirstBoard", W6B_DIR / "trades_standalone_best.csv"),
    ]:
        tdf = pd.read_csv(path)
        strats[nm] = build_daily_curve_from_trades(tdf, hub, siphon, nm, 30.0, IS_LO, cutoff)

    return strats, p1_res, elig_pools
