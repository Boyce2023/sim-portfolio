#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w9_eval_lib.py — Single-strategy slot/DEW, pulled-in cohort & S6.1 (P0 + F_Joint) + Luck-Strip evaluators."""
from __future__ import annotations

import json
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import DECAY_CACHE, RD_PREV, SIM, W4_QA_DIR, WINDOWS_5Y, ret80_to_120, summarize_trades

for _p in (RD_PREV, W4_QA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
from _qa_s61_variants import _r_1to2_c, _r_3to4, _r_l1  # noqa: E402


def pick_strategy_slot(df_pass: pd.DataFrame, sid: str, use_score_col: str = "score") -> pd.DataFrame:
    if df_pass.empty:
        return df_pass.iloc[0:0].copy()
    d = df_pass.copy()
    d["_sc_rk"] = d[use_score_col].astype(float)
    if sid == "s_1to2":
        d["_k1"] = -(d["_sc_rk"] + d["sv_off"].fillna(0.0).astype(float))
        d = d.sort_values(["buy_date", "_k1", "code6"], ascending=[True, True, True], kind="mergesort")
    elif sid == "s_2to3":
        d = d.sort_values(["buy_date", "_sc_rk", "open_pct", "plate_sz", "code6"], ascending=[True, False, False, False, True], kind="mergesort")
    elif sid == "s_3to4":
        d["_k2"] = -(d["_sc_rk"] * 10.0 + d["prio_tie"].fillna(0.0).astype(float) * 0.1)
        d = d.sort_values(["buy_date", "buy_hhmm", "_k2", "code6"], ascending=[True, True, True, True], kind="mergesort")
    elif sid == "s_high":
        d = d.sort_values(["buy_date", "_sc_rk", "buy_hhmm", "tie_amt_bps", "code6"], ascending=[True, False, True, False, True], kind="mergesort")
    elif sid == "s_20cm_l2_inst":
        d["_k1"] = -(d["_sc_rk"] + d["l2_tiebreak_bonus"].fillna(0.0).astype(float))
        d = d.sort_values(["buy_date", "_k1", "tie_amt_bps", "code6"], ascending=[True, True, False, True], kind="mergesort")
    elif sid in ("s_20cm_l4_v11", "s_20cm_l1_lowopen"):
        d = d.sort_values(["buy_date", "_sc_rk", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
    else:
        d = d.sort_values(["buy_date", "_sc_rk", "code6"], ascending=[True, False, True], kind="mergesort")

    taken, fdt, fhh, fop = [], "", 0, False
    for r in d.itertuples(index=False):
        bd, bh = str(r.buy_date)[:10], int(r.buy_hhmm)
        if sid == "s_1to2":
            can = (not fdt) or (bd > fdt) or (bd == fdt and fop)
        elif sid in ("s_2to3", "s_3to4"):
            can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh)
        else:
            can = (not fdt) or (bd > fdt)
        if not can:
            continue
        if bool(r.is_untrig):
            fdt, fhh, fop = str(r.exit_date)[:10], int(r.exit_hhmm), False
            continue
        taken.append(r._asdict() if hasattr(r, "_asdict") else r)
        fdt, fhh, fop = str(r.exit_date)[:10], int(r.exit_hhmm), bool(r.exit_at_open)
    if not taken:
        return df_pass.iloc[0:0].copy()
    return pd.DataFrame(taken).reset_index(drop=True)


def eval_pulled_in_cohort(df_pulled: pd.DataFrame, df_near_base: pd.DataFrame | None = None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for wn, lo, hi in WINDOWS_5Y:
        sub = df_pulled[(df_pulled["buy_date"] >= lo) & (df_pulled["buy_date"] <= hi)]
        r80 = sub["net_ret_080"].to_numpy(float) if not sub.empty else np.array([])
        cmp_r = None
        if df_near_base is not None and not df_near_base.empty:
            nb = df_near_base[(df_near_base["buy_date"] >= lo) & (df_near_base["buy_date"] <= hi)]
            if not nb.empty:
                cmp_r = nb["net_ret_080"].to_numpy(float)
        out[wn] = summarize_trades(r80, cmp_r80=cmp_r)
    return out


def compute_mtm_single(pk: pd.DataFrame, cal: list[str], c300: np.ndarray, windows: list[tuple[str, str, str]] = WINDOWS_5Y) -> dict[str, dict[str, Any]]:
    cal_arr = np.asarray(cal, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal)}
    m80 = np.ones(len(cal), dtype=np.float64)
    m120 = np.ones(len(cal), dtype=np.float64)
    if not pk.empty:
        for r in pk.itertuples(index=False):
            mp = str(getattr(r, "mtm_pairs_json", "") or "")
            r80 = float(r.net_ret_080)
            r120 = float(r.net_ret_120)
            if mp.startswith("[") and len(mp) > 2:
                pairs = json.loads(mp)
                vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
                rat120 = (1.0 + r120) / max(1e-8, 1.0 + r80)
                for ki, (ti, mv) in enumerate(vp):
                    m80[ti] *= mv
                    m120[ti] *= (mv * rat120 if ki == len(vp) - 1 else mv)
            else:
                ti = d2i.get(str(r.exit_date)[:10])
                if ti is not None:
                    m80[ti] *= (1.0 + r80)
                    m120[ti] *= (1.0 + r120)
    dr80, dr120 = m80 - 1.0, m120 - 1.0
    out: dict[str, dict[str, Any]] = {}
    for wn, lo, hi in windows:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s80, s120, c3 = dr80[m], dr120[m], c300[m]
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        nav120 = float(np.prod(1.0 + s120)) if len(s120) else 1.0
        c3x = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv = np.cumprod(1.0 + s120) if len(s120) else np.array([1.0])
        pk_c = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
        mdd120 = float(np.max((pk_c - cv) / np.maximum(pk_c, 1e-12)) * 100.0) if len(cv) else 0.0
        st = pk[(pk["buy_date"] >= lo) & (pk["buy_date"] <= hi)] if not pk.empty else pk
        r80_t = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([])
        r120_t = st["net_ret_120"].to_numpy(float) if not st.empty else np.array([])
        sr120 = np.sort(r120_t[np.isfinite(r120_t)])
        ex2_120 = nav120
        for k in (-1, -2):
            if len(sr120) >= abs(k) and sr120[k] > 0:
                ex2_120 /= (1.0 + sr120[k])
        yrs = max(int(m.sum()) / 242.0, 0.1)
        cal120 = ((nav120 ** (1.0 / yrs) - 1.0) * 100.0) / mdd120 if (mdd120 > 1e-6 and nav120 > 0) else 0.0
        out[wn] = {
            "n": int(len(st)),
            "wr80%": round(float((r80_t > 0).mean() * 100.0), 1) if len(r80_t) else 0.0,
            "wr120%": round(float((r120_t > 0).mean() * 100.0), 1) if len(r120_t) else 0.0,
            "avg120%": round(float(r120_t.mean() * 100.0), 2) if len(r120_t) else 0.0,
            "nav80x": round(nav80, 4), "nav120x": round(nav120, 4),
            "exTop2_120x": round(ex2_120, 4), "mdd120%": round(-mdd120, 2),
            "calmar120": round(cal120, 2), "ex300_120pp": round((nav120 - c3x) * 100.0, 2),
        }
    return out


def init_s61_context() -> dict[str, Any]:
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    cal_h, cal_l, cal_26 = s5["cal_h"], s5["cal_l"], [str(d) for d in s6["cal_2026"]]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    oh_pq = pd.read_parquet(SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/s61_overhead_features_all.parquet")
    oh_cols = ["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "days_since_peak_60d", "runup_20d_hl"]
    oh_sub = oh_pq[[c for c in oh_cols if c in oh_pq.columns]].copy()
    oh_map = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in oh_sub.itertuples(index=False)}

    def _att(df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        for c in ("dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "days_since_peak_60d", "runup_20d_hl"):
            if c in oh_sub.columns:
                d[c] = [oh_map.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
        return d

    v2_b, v3_b, v3_e = _att(pools["v2_plus_a"]), _att(pools["v3_plus_a"]), _att(pools["v3_ext"])
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    all_codes = set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"])
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    return {
        "cal_h": cal_h, "cal_l": cal_l, "cal_26": cal_26, "prev_all": prev_all,
        "mkt_amt_t": mkt_amt_t, "hs300_map": hs300_map, "zdjk_fn": zdjk_fn, "rk_fn": rk_fn,
        "v2_b": v2_b, "v3_b": v3_b, "v3_e": v3_e, "t2_abn": t2_abn, "t2_ext": t2_ext,
        "all_codes": all_codes, "tpl_cols": list(v2_b.columns),
    }


def to_s61_rows(df_pk: pd.DataFrame, sid: str, tpl_cols: list[str], score_col: str = "score") -> pd.DataFrame:
    if df_pk.empty:
        return pd.DataFrame(columns=tpl_cols)
    tier_fn = {
        "s_1to2": lambda sc: "1to2_S(>=340)" if sc >= 340.0 else "1to2_A(304.8-339.9)",
        "s_2to3": lambda sc: "2to3_S(>=96)" if sc >= 96.0 else "2to3_A(90-95)",
        "s_3to4": lambda sc: "3to4_S(>=102)" if sc >= 102.0 else "3to4_A(90-101)",
        "s_4to5": lambda sc: "4to5_SJ114_7f_DtDefer",
        "s_high": lambda sc: "high_S(>=96)" if sc >= 96.0 else "high_A(88-95)",
        "s_20cm_l4_v11": lambda sc: "L4_V11_DeepOpen",
        "s_20cm_l2_inst": lambda sc: "L2_Inst",
        "s_20cm_l1_lowopen": lambda sc: "L1_LowOpen",
    }.get(sid, lambda sc: sid)
    recs = []
    for r in df_pk.itertuples(index=False):
        sc = float(getattr(r, score_col))
        un = bool(getattr(r, "is_untrig", False))
        recs.append({
            "buy_date": str(r.buy_date)[:10], "buy_hhmm": int(r.buy_hhmm),
            "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
            "code6": str(r.code6).zfill(6), "name": str(r.name),
            "strategy": sid.replace("s_", ""), "tier": tier_fn(sc), "score": sc,
            "net_ret": 0.0 if un else float(r.net_ret_080), "is_untrig": un,
            "is_wide": False, "is_open_mtm": False,
            "mtm_pairs_json": "[]" if un else str(r.mtm_pairs_json),
            "prio": float(p3.S45_PRIO.get(sid, 5.0)),
            "t0_date": str(r.sig_date)[:10], "legs_json": np.nan,
            "tie_amt_bps": float(getattr(r, "tie_amt_bps", 0.0) or 0.0),
            "open_pct": float(getattr(r, "open_pct", 0.0) or 0.0),
            "sid": sid, "leg": sid, "sig_date": str(r.sig_date)[:10],
            "dd20_hl": getattr(r, "dd20_hl", np.nan), "dd60_hl": getattr(r, "dd60_hl", np.nan),
            "pos20_cc": getattr(r, "pos20_cc", np.nan), "runup_20d_hl": getattr(r, "runup_20d_hl", np.nan),
            "overhead_amt_ratio_20d": getattr(r, "overhead_amt_ratio_20d", np.nan),
            "days_since_peak_60d": getattr(r, "days_since_peak_60d", np.nan),
        })
    out = pd.DataFrame(recs)
    for c in tpl_cols:
        if c not in out.columns:
            out[c] = np.nan
    return out[tpl_cols]
