#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_single.py — Single-strategy REORDER vs strict NO_PROMOTE evaluator with Buwen universality metrics."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from _s5_common import compute_universal_trade_stats
from _s5_metrics import apply_3tier_switch, eval_marginal_universality
from _s5_specs import _eval_rule_vec

SINGLE_WINDOWS = [
    ("P1a", "2021-11-16", "2024-09-23"),
    ("P1b", "2024-09-24", "2024-12-31"),
    ("Y3", "2024-01-01", "2026-12-03"),
    ("P2", "2025-01-01", "2025-12-31"),
    ("P3", "2026-01-01", "2026-12-03"),
    ("P4", "2026-07-01", "2026-12-03"),
    ("M3", "2025-01-01", "2026-12-03"),
]


def _single_dr80_from_10cm_pk(pk: pd.DataFrame, cal_arr: np.ndarray) -> np.ndarray:
    d2i = {str(d): i for i, d in enumerate(cal_arr)}
    m80 = np.ones(len(cal_arr), dtype=np.float64)
    if pk is None or pk.empty:
        return m80 - 1.0
    for r in pk.itertuples(index=False):
        pairs = r.mtm_pairs_030
        r30, r80 = float(r.net_ret_030), float(r.net_ret_080)
        rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
        vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for ki, (ti, mv) in enumerate(vp):
            m80[ti] *= (mv * rat if ki == len(vp) - 1 else mv)
    return m80 - 1.0


def _summarize_single_df(
    pk: pd.DataFrame, dr80: np.ndarray, base_pk: pd.DataFrame,
    dt_col: str, c6_col: str, ret_col: str, cal_arr: np.ndarray,
    eng: Any | None = None,
) -> dict[str, Any]:
    def _extract_exit(df: pd.DataFrame) -> list[str]:
        if df is None or df.empty:
            return []
        has_ed1 = "exit_dt" in df.columns
        has_ed2 = "exit_date" in df.columns
        has_mp = "mtm_pairs_030" in df.columns
        out_ed: list[str] = []
        for idx, row in df.iterrows():
            val = ""
            if has_ed1 and pd.notna(row["exit_dt"]):
                s = str(row["exit_dt"])[:10]
                if len(s) == 10 and s[:4].isdigit():
                    val = s
            if not val and has_ed2 and pd.notna(row["exit_date"]):
                s = str(row["exit_date"])[:10]
                if len(s) == 10 and s[:4].isdigit():
                    val = s
            if not val and has_mp and isinstance(row["mtm_pairs_030"], list) and row["mtm_pairs_030"]:
                val = str(row["mtm_pairs_030"][-1][0])[:10]
            if not val:
                val = str(row[dt_col])[:10]
            out_ed.append(val)
        return out_ed

    def _norm(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["buy_date", "sid", "code6", "net_ret", "exit_date"])
        return pd.DataFrame({
            "buy_date": df[dt_col].astype(str).str[:10],
            "sid": "single",
            "code6": df[c6_col].astype(str).str.zfill(6),
            "net_ret": df[ret_col].astype(float),
            "exit_date": _extract_exit(df),
        })

    nb, nv = _norm(base_pk), _norm(pk)
    d2i = {str(d): i for i, d in enumerate(cal_arr)}
    dm120_full = 1.0 + np.asarray(dr80, dtype=float)
    scale_120 = 0.988 / 0.992
    for ed in nv["exit_date"]:
        ii = d2i.get(str(ed)[:10])
        if ii is not None:
            dm120_full[ii] *= scale_120

    bm_all = {(r.buy_date, r.code6): float(r.net_ret) for r in nb.itertuples(index=False)}
    vm_all = {(r.buy_date, r.code6): float(r.net_ret) for r in nv.itertuples(index=False)}
    drop_dts_all = {k[0] for k in (set(bm_all) - set(vm_all))}
    casc_keys_all = [k for k in (set(vm_all) - set(bm_all)) if k[0] not in drop_dts_all]

    out: dict[str, Any] = {}
    for wname, lo, hi in SINGLE_WINDOWS:
        sub = nv[(nv["buy_date"] >= lo) & (nv["buy_date"] <= hi)].copy()
        u = compute_universal_trade_stats(sub)
        mc = (cal_arr >= lo) & (cal_arr <= hi)
        s80 = dr80[mc]
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        cv = np.cumprod(1.0 + s80) if len(s80) else np.array([1.0])
        pk_c = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd80 = float(np.min(cv / pk_c - 1.0) * 100.0) if len(cv) else 0.0
        dm120_w = dm120_full[mc]
        nav120 = float(np.prod(dm120_w)) if len(dm120_w) else 1.0
        cv120 = np.cumprod(dm120_w) if len(dm120_w) else np.array([1.0])
        pk120 = np.maximum.accumulate(np.concatenate([[1.0], cv120]))[1:]
        mdd120 = float(np.min(cv120 / pk120 - 1.0) * 100.0) if len(cv120) else 0.0

        rets = sub["net_ret"].to_numpy(float) if not sub.empty else np.array([], float)
        st1_80 = float(nav80 / (1.0 + np.max(rets))) if (len(rets) and np.max(rets) > 0) else nav80
        casc_w = [vm_all[k] for k in casc_keys_all if lo <= k[0] <= hi]
        casc_prod = float(np.prod([1.0 + r for r in casc_w])) if casc_w else 1.0
        st_casc_80 = float(nav80 / max(1e-9, casc_prod))
        mg = eval_marginal_universality(nb, nv, lo, hi)
        out[wname] = {
            **u,
            "nav_80x": round(nav80, 3),
            "nav_120x": round(nav120, 3),
            "stCasc_80x": round(st_casc_80, 3),
            "stTop1_80x": round(st1_80, 3),
            "mdd_80%": round(mdd80, 2),
            "mdd_120%": round(mdd120, 2),
            **mg,
        }
    return out


def _get_1to2_thr_map(base_s45: dict[str, Any]) -> dict[tuple[str, str], float]:
    d12 = base_s45["d12"]
    lu: dict[tuple[str, str], float] = {}
    for df, dc in ((d12["df_h"], "d2_dt"), (d12["df_tf"], "dt")):
        for bd, c6, tv in zip(df[dc].astype(str).str[:10], df["c6"].astype(str).str.zfill(6), df["thr_vec"]):
            lu[(bd, c6)] = float(tv)
    return lu


def eval_single_candidate(
    spec_or_specs: dict[str, Any] | list[dict[str, Any]], eng: Any, hub: Any, track: str, mode: str,
    base_s45: dict[str, Any], tox_lu: dict[str, list[str]],
    ov_map: dict[tuple[str, str, str], dict[str, Any]] | None = None,
    sfc_map: dict[str, dict[str, Any]] | None = None,
    ov_maps: dict[str, dict[tuple[str, str, str], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate single strategy for 1 or more specs under mode in ('REORDER', 'NO_PROMOTE') and 3-tier switch."""
    specs = [spec_or_specs] if isinstance(spec_or_specs, dict) else list(spec_or_specs)
    amt_map = base_s45["raw_pit"]["mkt_amt_t"]
    prev_all = base_s45["prev_all"]
    ov_dict = dict(ov_maps or {})
    if ov_map is not None:
        for sp in specs:
            if sp["mode"] == "EXIT_OVERRIDE":
                ov_dict[sp["col"]] = ov_map

    exit_specs = [sp for sp in specs if sp["mode"] == "EXIT_OVERRIDE"]
    entry_specs = [sp for sp in specs if sp["mode"] != "EXIT_OVERRIDE"]

    def _apply_exits_pk(pk_in: pd.DataFrame) -> pd.DataFrame:
        if not exit_specs or pk_in.empty:
            return pk_in
        assert sfc_map is not None
        import json, _relay_mtm_lib as rmtm
        pk = pk_in.copy()
        dts_b = pk[eng.dt_col].astype(str).str[:10].to_numpy(dtype="<U10")
        c6s = pk[eng.c6_col].astype(str).str.zfill(6).to_numpy()
        amt_t1 = np.array([amt_map.get(prev_all.get(d, ""), np.nan) for d in dts_b], dtype=float)
        for sp in exit_specs:
            cur_ov = ov_dict[sp["col"]]
            _, act_km = apply_3tier_switch(np.zeros(len(pk)), np.zeros(len(pk), dtype=bool), dts_b, amt_t1, sp.get("track", track))
            is_act = ~act_km if act_km is not None else np.ones(len(pk), dtype=bool)
            for idx in range(len(pk)):
                if not is_act[idx]:
                    continue
                key = ("s_1to2", dts_b[idx], c6s[idx])
                ov = cur_ov.get(key)
                if ov is not None:
                    pk.at[pk.index[idx], eng.ret_col] = float(ov["var_ret80"])
                    pk.at[pk.index[idx], "exit_dt"] = str(ov["exit_date"])[:10]
                    if key[2] in sfc_map:
                        dc = sfc_map[key[2]]
                        if key[1] in dc["d2i"] and ov["exit_date"] in dc["d2i"]:
                            nr80, mp80_str = rmtm.recompute_exit_mtm(
                                dc, key[1], [[str(p[0])[:10], float(p[1])] for p in pk.at[pk.index[idx], "mtm_pairs_030"]],
                                ov["exit_date"], int(ov["exit_hhmm"]), float(ov["exit_px_raw"]), fee_rt=0.0080,
                            )
                            pk.at[pk.index[idx], "net_ret_080"] = float(nr80)
                            pk.at[pk.index[idx], "net_ret_030"] = float(nr80)
                            pk.at[pk.index[idx], "mtm_pairs_030"] = json.loads(mp80_str)
        return pk

    # Align T-1 turnover to SH+SZ rp["mkt_amt_t"] (matches live s44_rules_engine & portfolio)
    amt_t1_T = np.array(
        [amt_map.get(str(ds)[:10], amt_fallback / 10000.0) for ds, amt_fallback in zip(eng.dts_sig, eng.mkt_amt_t1)],
        dtype=float,
    )
    d_tr = np.zeros(eng.n_rows, dtype=float)
    km_tr: np.ndarray | None = None
    for sp in entry_specs:
        d_raw, km_raw = _eval_rule_vec(sp, hub, eng.dts_buy, eng.dts_sig, eng.c6s, tox_lu=tox_lu)
        d_s, km_s = apply_3tier_switch(d_raw, km_raw, eng.dts_buy, amt_t1_T, sp.get("track", track))
        d_tr += d_s
        if km_s is not None:
            km_tr = km_s if km_tr is None else (km_tr & km_s)

    if not entry_specs:
        pk = _apply_exits_pk(eng.base_pk)
        dr80 = _single_dr80_from_10cm_pk(pk, eng.cal_arr) if not eng.is_20cm else eng.base_dr80
        return _summarize_single_df(pk, dr80, eng.base_pk, eng.dt_col, eng.c6_col, eng.ret_col, eng.cal_arr, eng=eng)

    if mode == "REORDER":
        _, pk = eng.eval_variant(d_tr, km_tr)
        _, dr80 = eng._run_raw(d_tr, km_tr)
        if exit_specs:
            pk = _apply_exits_pk(pk)
            if not eng.is_20cm:
                dr80 = _single_dr80_from_10cm_pk(pk, eng.cal_arr)
        return _summarize_single_df(pk, dr80, eng.base_pk, eng.dt_col, eng.c6_col, eng.ret_col, eng.cal_arr, eng=eng)

    # STRICT NO_PROMOTE: Keep ONLY baseline picked trades (eng.base_pk) that survive penalty/veto
    bpk = eng.base_pk.copy()
    key_to_idx: dict[tuple[str, str], int] = {}
    for i, (bd, c6) in enumerate(zip(eng.dts_buy, eng.c6s)):
        key_to_idx[(str(bd)[:10], str(c6).zfill(6))] = i

    thr_map_12 = _get_1to2_thr_map(base_s45) if eng.name == "1to2" else {}
    sh_sc_lu: dict[tuple[str, str], float] = {}
    if eng.name == "s_high_S45":
        for bd, c6, bsc in zip(eng.dts_buy, eng.c6s, eng._ortho_df["base_v51"].to_numpy(float)):
            sh_sc_lu[(str(bd)[:10], str(c6).zfill(6))] = float(bsc)

    keep_rows = np.ones(len(bpk), dtype=bool)
    sc_col = "_sc_use" if "_sc_use" in bpk.columns else "score"
    for r_i, row in enumerate(bpk.to_dict("records")):
        bd = str(row[eng.dt_col])[:10]
        c6 = str(row[eng.c6_col]).zfill(6)
        idx = key_to_idx.get((bd, c6))
        if idx is None:
            continue
        if km_tr is not None and not bool(km_tr[idx]):
            keep_rows[r_i] = False
            continue
        dv = float(d_tr[idx])
        if dv < 0.0:
            if eng.name == "1to2":
                sc0 = float(row["score"])
                thr = thr_map_12.get((bd, c6), 304.8)
                if sc0 >= 304.8 and (sc0 + dv) < thr:
                    keep_rows[r_i] = False
                elif 295.0 <= sc0 < 304.8 and (sc0 + dv) < 295.0:
                    keep_rows[r_i] = False
            elif eng.name == "s_high_S45":
                sc0 = sh_sc_lu.get((bd, c6), 90.0)
                if (sc0 + dv) < 88.0:
                    keep_rows[r_i] = False
            else:
                sc0 = float(row[sc_col])
                thr = 114.0 if eng.name == "4to5_S45" else (90.0 if eng.name in ("2to3", "3to4_S45") else 70.0)
                if (sc0 + dv) < thr:
                    keep_rows[r_i] = False

    pk_np = bpk.loc[keep_rows].copy().reset_index(drop=True)
    if exit_specs:
        pk_np = _apply_exits_pk(pk_np)
    if not eng.is_20cm and eng.name != "s_high_S45":
        dr80_np = _single_dr80_from_10cm_pk(pk_np, eng.cal_arr)
    else:
        surv = set(zip(pk_np[eng.dt_col].astype(str).str[:10], pk_np[eng.c6_col].astype(str).str.zfill(6)))
        km_exact = np.array([(str(bd)[:10], str(c6).zfill(6)) in surv for bd, c6 in zip(eng.dts_buy, eng.c6s)], dtype=bool)
        pk_np2, dr80_np = eng._run_raw(np.zeros(eng.n_rows, dtype=float), km_exact)
        pk_np = pk_np2
    return _summarize_single_df(pk_np, dr80_np, eng.base_pk, eng.dt_col, eng.c6_col, eng.ret_col, eng.cal_arr, eng=eng)
