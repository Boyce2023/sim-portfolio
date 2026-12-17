#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_s61_portfolio_loo_and_joint.py — S6.1 single-slot + Luck-Strip + DEW + Top-2 Trim LOO & Joint Prune."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
CACHE = CUR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
W4_QA = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa"
DECAY_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm"
DECAY_CACHE = DECAY_DIR / "_cache"
RAW_1TO2_PKL = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track2_existing_factor_antimasking/_cache/raw_1to2.pkl"
FG_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track2_high_fg_tier0"

for _p in (RD_PREV, W4_QA, DECAY_DIR, FG_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
from _qa_s61_variants import _r_1to2_c, _r_3to4, _r_l1  # noqa: E402
import s5_regime_engine as s5e  # noqa: E402
import part2_fangong_boundary_slope as p2fg  # noqa: E402


def _make_mtm_json(pairs_030: Any, r30: float, r80: float) -> str:
    if isinstance(pairs_030, str):
        pairs = json.loads(pairs_030)
    else:
        pairs = list(pairs_030) if pairs_030 is not None else []
    if not pairs:
        return "[]"
    rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
    out = []
    for k, (ds, mv) in enumerate(pairs):
        v = float(mv) * rat if k == len(pairs) - 1 else float(mv)
        out.append([str(ds)[:10], v])
    return json.dumps(out)


def _rows_to_s61_df(rows: list[dict], sid: str, template_cols: list[str]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=template_cols)
    recs = []
    for r in rows:
        bd = str(r["dt"])[:10]
        r30 = float(r.get("net_ret_030", 0.0))
        r80 = float(r.get("net_ret_080", 0.0))
        is_un = bool(r.get("is_untrig", False))
        sc = float(r.get("score", r.get("_sc_use", 90.0)))
        tier = str(r.get("tier") or sid)
        mtm_j = r.get("mtm_pairs_json") or _make_mtm_json(r.get("mtm_pairs_030"), r30, r80)
        d = {
            "buy_date": bd,
            "buy_hhmm": int(r.get("buy_hhmm", 925)),
            "exit_date": str(r.get("exit_dt", bd))[:10],
            "exit_hhmm": int(r.get("exit_hhmm", 1500)),
            "code6": str(r["c6"]),
            "name": str(r.get("name", "")),
            "strategy": str(r.get("strategy", sid.replace("s_", ""))),
            "tier": tier,
            "score": sc,
            "net_ret": 0.0 if is_un else r80,
            "is_untrig": is_un,
            "is_wide": False,
            "is_open_mtm": False,
            "mtm_pairs_json": "[]" if is_un else mtm_j,
            "prio": float(p3.S45_PRIO.get(sid, 5.0)),
            "t0_date": str(r.get("t0_date", r.get("sig_date", "")))[:10],
            "legs_json": r.get("legs_json", np.nan),
            "tie_amt_bps": float(r.get("tie_amt_bps", 0.0) or 0.0),
            "open_pct": float(r.get("open_pct", 0.0) or 0.0),
            "sid": sid,
            "leg": sid,
            "sig_date": str(r.get("sig_date", r.get("t0_date", "")))[:10],
            "dd20_hl": float(r.get("dd20_hl", np.nan)) if pd.notna(r.get("dd20_hl", np.nan)) else np.nan,
            "dd60_hl": float(r.get("dd60_hl", np.nan)) if pd.notna(r.get("dd60_hl", np.nan)) else np.nan,
            "pos20_cc": float(r.get("pos20_cc", np.nan)) if pd.notna(r.get("pos20_cc", np.nan)) else np.nan,
        }
        recs.append(d)
    out = pd.DataFrame(recs)
    for c in template_cols:
        if c not in out.columns:
            out[c] = np.nan
    return out[template_cols]


def _pick_slot(rows: list[dict], strat: str) -> list[dict]:
    if strat == "1to2":
        rows.sort(key=lambda r: (r["dt"], -(r["_sc_use"] + r.get("sv_off", 0.0)), r["c6"]))
    elif strat == "2to3":
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], -float(r["open_pct"]), -float(r["plate_sz"]), r["c6"]))
    elif strat == "3to4":
        rows.sort(key=lambda r: (r["dt"], int(r["buy_hhmm"]), -(r["_sc_use"] * 10.0 + float(r.get("prio_tie", 0.0)) * 0.1), r["c6"]))
    elif strat == "shigh":
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), r["c6"]))
    else:
        rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["c6"]))
    taken, fdt, fhh, fop = [], "", 0, False
    for r in rows:
        bd, bh = r["dt"], int(r["buy_hhmm"])
        if strat == "1to2":
            can = (not fdt) or (bd > fdt) or (bd == fdt and fop)
        elif strat in ("2to3", "3to4"):
            can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh)
        else:
            can = (not fdt) or (bd > fdt)
        if not can:
            continue
        taken.append(r)
        fdt, fhh, fop = str(r["exit_dt"])[:10], int(r["exit_hhmm"]), bool(r.get("exit_at_open", False))
    return taken


def _apply_oh3_to_pools(d: pd.DataFrame) -> pd.DataFrame:
    """Apply W4-approved F_Joint OH3 penalties (1to2 heavy -45, 3to4 pos20_cc -15, L1 days60>20 -4)."""
    out = _r_l1(_r_3to4(d, "pos20_cc", -0.25, -0.10, -15.0), "pen4")
    # 1to2 F_Joint: dd20_hl < -0.35 OR ([-0.35,-0.25) & runup>=0.25 & oh20>=0.85) -> -45
    if {"runup_20d_hl", "overhead_amt_ratio_20d"}.issubset(out.columns):
        m_12 = (out["sid"] == "s_1to2") & (
            (out["dd20_hl"] < -0.35)
            | (out["dd20_hl"].between(-0.35, -0.25, inclusive="left") & (out["runup_20d_hl"] >= 0.25) & (out["overhead_amt_ratio_20d"] >= 0.85))
        )
        out.loc[m_12, "score"] = out.loc[m_12, "score"].astype(float) - 45.0
        out = out[~(m_12 & (out["score"].astype(float) < 304.8))].copy().reset_index(drop=True)
        dem = (out["sid"] == "s_1to2") & (out["score"].astype(float) < 340.0) & (out["tier"] == "1to2_S(>=340)")
        out.loc[dem, "tier"] = "1to2_A(304.8-339.9)"
    return out


def main() -> None:
    t0 = time.time()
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

    # Attach OH3 features onto S6.1 base pools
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
    tpl_cols = list(v2_b.columns)

    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    # Load all strategy pools + collect ALL possible code6 for stk_map
    r12 = pd.read_pickle(RAW_1TO2_PKL)
    p23 = pickle.load(open(DECAY_CACHE / "pool_2to3.pkl", "rb"))
    p34 = pickle.load(open(DECAY_CACHE / "pool_3to4.pkl", "rb"))
    p45 = pickle.load(open(DECAY_CACHE / "pool_4to5.pkl", "rb"))
    psh = pickle.load(open(DECAY_CACHE / "pool_shigh.pkl", "rb"))
    pfg = pickle.load(open(CACHE / "pool_fangong.pkl", "rb"))

    all_codes = (
        set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"])
        | set(pfg["sub"]["code6"].astype(str).str.zfill(6))
        | set(r12["c6"].astype(str).str.zfill(6))
        | set(p23["df_h"]["c6"].astype(str).str.zfill(6)) | set(p23["df_tf"]["c6"].astype(str).str.zfill(6))
        | set(p34["df_all"]["c6"].astype(str).str.zfill(6))
        | set(p45["df_all"]["c6"].astype(str).str.zfill(6))
        | set(psh["df_all"]["code6"].astype(str).str.zfill(6))
    )
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")
    print(f"[stk_map loaded {len(stk_map)} codes in {time.time()-t0:.1f}s]", flush=True)

    # Pre-cache S5.0 ANC+REF3 evaluation for all s_2to3 passing candidates
    dh23, dt23 = p23["df_h"], p23["df_tf"]
    s5_23_cache: dict[tuple[str, str], tuple[float, float]] = {}
    for df_x in (dh23, dt23):
        m_x = df_x["open_pct"].between(-0.065, 0.025) & (df_x["plate_sz"] < 15) & (~df_x["w1_veto_a18"]) & df_x["net_ret_080"].notna()
        for r in df_x.loc[m_x, ["sig_date", "c6", "plate", "base_sc"]].itertuples(index=False):
            k = (str(r.sig_date)[:10], str(r.c6).zfill(6))
            if k not in s5_23_cache and float(r.base_sc) >= 55.0:
                pass

    def _s5_23_delta(sig_dt: str, c6: str, plate: str) -> tuple[float, float]:
        k = (sig_dt, c6)
        if k not in s5_23_cache:
            res = s5e.apply_s5_2to3_rank1(c6, 90.0, sig_dt, pass_thr=90.0, kpl_plates_by_code={c6: plate})
            s5_23_cache[k] = (float(res["delta_anc"]), float(res["delta_ref3"]))
        return s5_23_cache[k]

    # Builders for each strategy (returning S6.1 formatted DataFrame across 2021-11-16..2026-12-03)
    def build_s61_1to2(drop_cols: list[str]) -> pd.DataFrame:
        sc = r12["s45_score"].to_numpy(float).copy()
        sp = r12["sp_score"].to_numpy(float).copy()
        for col in drop_cols:
            v = r12[col].to_numpy(float)
            sc -= v
            if col.startswith("f_sp_"):
                sp -= v
            elif col == "f_yizi_gran":
                sp -= 0.5 * v
        m = (sc >= r12["thr_vec"].to_numpy(float)) & (sp >= 45.0)
        sub = r12.loc[m].copy()
        sub["_sc_use"] = sc[m]
        rows = sub.to_dict("records")
        for r in rows:
            r["tier"] = "1to2_S(>=340)" if r["_sc_use"] >= 340.0 else "1to2_A(304.8-339.9)"
            r["score"] = r["_sc_use"]
            r["strategy"] = "1to2"
        pk = _pick_slot(rows, "1to2")
        return _rows_to_s61_df(pk, "s_1to2", tpl_cols)

    def build_s61_2to3(drop_cols: list[str], use_s5: bool = True) -> pd.DataFrame:
        parts = []
        for is_tf, df_x in [(False, dh23), (True, dt23)]:
            sc = df_x["base_sc"].to_numpy(float).copy()
            for col in drop_cols:
                sc -= df_x[col].to_numpy(float)
            m = df_x["open_pct"].between(-0.065, 0.025).to_numpy(bool) & (df_x["plate_sz"].to_numpy(int) < 15) & (sc >= 90.0) & df_x["net_ret_080"].notna().to_numpy(bool) & (~df_x["w1_veto_a18"].to_numpy(bool))
            if is_tf:
                m &= df_x["core_gate"].fillna(False).to_numpy(bool)
            m &= ~((df_x["dt"].astype(str).to_numpy() >= "2025-01-01") & (df_x["sv_org_60d"].fillna(0).to_numpy(int) >= 20))
            if m.any():
                sub = df_x.loc[m, ["dt", "sig_date", "exit_dt", "buy_hhmm", "exit_hhmm", "c6", "name", "plate", "open_pct", "plate_sz", "net_ret_030", "net_ret_080", "mtm_pairs_030"]].copy()
                sub["_sc_use"] = sc[m]
                sub["exit_at_open"] = False
                parts.append(sub)
        df_all = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if df_all.empty:
            return _rows_to_s61_df([], "s_2to3", tpl_cols)
        # S5.0: lock daily Rank-1 BEFORE S5, apply ANC+REF3, strict NO_PROMOTE
        rows_all = df_all.to_dict("records")
        rows_all.sort(key=lambda r: (r["dt"], -r["_sc_use"], -float(r["open_pct"]), -float(r["plate_sz"]), r["c6"]))
        kept_pre = []
        seen_dt = set()
        for r in rows_all:
            if r["dt"] in seen_dt:
                continue
            seen_dt.add(r["dt"])
            if use_s5:
                da, dr3 = _s5_23_delta(str(r["sig_date"])[:10], str(r["c6"]).zfill(6), str(r["plate"]))
                s5_sc = float(r["_sc_use"]) + da + dr3
                if s5_sc < 90.0:
                    continue
                r["_sc_use"] = s5_sc
            r["score"] = r["_sc_use"]
            r["tier"] = "2to3_S(>=96)" if r["score"] >= 96.0 else "2to3_A(90-95)"
            r["strategy"] = "2to3"
            kept_pre.append(r)
        pk = _pick_slot(kept_pre, "2to3")
        return _rows_to_s61_df(pk, "s_2to3", tpl_cols)

    df34 = p34["df_all"].copy()
    # Attach OH3 pos20_cc & dd20_hl for 3to4 OH3 test
    df34["dd20_hl"] = [oh_map.get(("s_3to4", str(r.dt)[:10], str(r.c6).zfill(6)), {}).get("dd20_hl", np.nan) for r in df34.itertuples(index=False)]
    df34["pos20_cc"] = [oh_map.get(("s_3to4", str(r.dt)[:10], str(r.c6).zfill(6)), {}).get("pos20_cc", np.nan) for r in df34.itertuples(index=False)]

    def build_s61_3to4(drop_cols: list[str], apply_oh3: bool = False) -> pd.DataFrame:
        sc = df34["sc_s45"].to_numpy(float).copy()
        for col in drop_cols:
            sc -= df34[col].to_numpy(float)
        if apply_oh3:
            m_oh = df34["dd20_hl"].between(-0.25, -0.10, inclusive="both").fillna(False).to_numpy(bool) & (df34["pos20_cc"].fillna(1.0).to_numpy(float) <= 0.50)
            sc = np.where(m_oh, sc - 15.0, sc)
        m = df34["can_buy"].to_numpy(bool) & df34["bmask"].to_numpy(bool) & (~df34["w1_veto_a18"].to_numpy(bool)) & (sc >= 90.0)
        sub = df34.loc[m].copy()
        sub["_sc_use"] = sc[m]
        rows = sub.to_dict("records")
        for r in rows:
            r["score"] = r["_sc_use"]
            r["tier"] = "3to4_S(>=102)" if r["score"] >= 102.0 else "3to4_A(90-101)"
            r["strategy"] = "3to4"
        pk = _pick_slot(rows, "3to4")
        return _rows_to_s61_df(pk, "s_3to4", tpl_cols)

    df45 = p45["df_all"].copy()
    def build_s61_4to5(drop_cols: list[str]) -> pd.DataFrame:
        sc = df45["sc_s45"].to_numpy(float).copy()
        for col in drop_cols:
            sc -= df45[col].to_numpy(float)
        m = df45["can_buy"].to_numpy(bool) & df45["in_base_pool"].fillna(False).to_numpy(bool) & (~df45["w1_veto_a18"].to_numpy(bool)) & (sc >= 114.0)
        sub = df45.loc[m].copy()
        sub["_sc_use"] = sc[m]
        rows = sub.to_dict("records")
        for r in rows:
            r["score"] = r["_sc_use"]
            r["tier"] = "4to5_SJ114_7f_DtDefer"
            r["strategy"] = "4to5"
        pk = _pick_slot(rows, "4to5")
        return _rows_to_s61_df(pk, "s_4to5", tpl_cols)

    hv = psh["df_all"].copy()
    sc_sh_s60 = hv["base_v51"].to_numpy(float) - hv["f_qu1"].to_numpy(float) - hv["f_kpl_theme"].to_numpy(float) - hv["f_top_locked"].to_numpy(float)
    import _eval_engines as ee
    meta_sh = pickle.load(open(DECAY_CACHE / "meta_cal.pkl", "rb"))
    lu_sh = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): r for r in hv.itertuples(index=False)}

    def build_s61_shigh(drop_cols: list[str], use_sweet: bool = True) -> pd.DataFrame:
        sc_pre = sc_sh_s60.copy()
        for col in drop_cols:
            sc_pre -= hv[col].to_numpy(float)
        ev = ee.eval_shigh(psh, meta_sh["cal_5y"], meta_sh["c300"], sc_pre, flags={"no_sweet": not use_sweet}, thr=88.0)
        pk_df = ev["_picked"]
        rows = []
        for r in pk_df.to_dict("records"):
            hr = lu_sh[(str(r["dt"])[:10], str(r["c6"]).zfill(6))]
            sc_u = float(r["_sc_use"])
            rows.append({
                "dt": str(r["dt"])[:10], "exit_dt": str(hr.exit_date)[:10], "buy_hhmm": int(hr.buy_hhmm or 925),
                "exit_hhmm": int(hr.exit_hhmm or 1500), "c6": str(r["c6"]).zfill(6), "name": str(r["name"]),
                "strategy": "high", "tier": "high_S(>=96)" if sc_u >= 96.0 else "high_A(88-95)",
                "score": sc_u, "_sc_use": sc_u,
                "net_ret_030": float(hr.net_ret_030), "net_ret_080": float(hr.net_ret_080),
                "mtm_pairs_030": hr.mtm_030, "sig_date": str(hr.sig_date)[:10], "tie_amt_bps": float(getattr(hr, "tie_amt_bps", 0.0) or 0.0),
            })
        return _rows_to_s61_df(rows, "s_high", tpl_cols)

    mkt_fg, sub_fg = pfg["mkt"], pfg["sub"].copy()
    def build_s61_fangong(drop_cols: list[str]) -> pd.DataFrame:
        stmp = sub_fg.copy()
        sc = stmp["m4_5f_rebuilt"].to_numpy(float).copy()
        for col in drop_cols:
            sc -= stmp[col].to_numpy(float)
        stmp["_sc_tmp"] = sc
        _, r80, _ = p2fg.build_fangong_baskets(mkt_fg, stmp, score_col="_sc_tmp", cal_hi="2026-12-03")
        if r80.empty:
            return _rows_to_s61_df([], "s_fangong", tpl_cols)
        for c in tpl_cols:
            if c not in r80.columns:
                r80[c] = np.nan
        return r80[tpl_cols]

    def _replace_sid(sid: str, df_new: pd.DataFrame, apply_oh3: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        def _rep(base_df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
            keep = base_df[base_df["sid"] != sid].copy()
            add = df_new[(df_new["buy_date"] >= lo) & (df_new["buy_date"] <= hi)].copy()
            if sid in ("s_high", "s_3to4"):
                add_dts = set(add["buy_date"].astype(str).str[:10])
                un_orig = base_df[(base_df["sid"] == sid) & base_df["is_untrig"].astype(bool) & (~base_df["buy_date"].astype(str).str[:10].isin(add_dts))].copy()
                comb = pd.concat([keep, add, un_orig], ignore_index=True)
            else:
                comb = pd.concat([keep, add], ignore_index=True)
            return _apply_oh3_to_pools(comb) if apply_oh3 else comb
        return _rep(v2_b, "2021-01-01", "2024-12-31"), _rep(v3_b, "2025-01-01", "2026-12-03"), _rep(v3_e, "2026-01-01", "2026-12-03")

    # Build strategy baselines
    base_dfs = {
        "s_1to2": build_s61_1to2([]),
        "s_2to3": build_s61_2to3([], use_s5=True),
        "s_3to4": build_s61_3to4([], apply_oh3=False),
        "s_3to4_oh3": build_s61_3to4([], apply_oh3=True),
        "s_4to5": build_s61_4to5([]),
        "s_high": build_s61_shigh([], use_sweet=True),
        "s_fangong": build_s61_fangong([]),
    }

    # Define all evaluation jobs: (tag, ref_tag, sid, v2f, v3f, vef)
    jobs: list[tuple[str, str, str, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = [
        ("P0_S61_Base", "P0_S61_Base", "all", v2_b, v3_b, v3_e),
        ("S61_OH3", "S61_OH3", "all", _apply_oh3_to_pools(v2_b), _apply_oh3_to_pools(v3_b), _apply_oh3_to_pools(v3_e)),
    ]
    for sid_k, df_b in base_dfs.items():
        if sid_k == "s_3to4_oh3":
            v2f, v3f, vef = _replace_sid("s_3to4", df_b, apply_oh3=True)
            jobs.append(("Base_s_3to4_oh3", "S61_OH3", "s_3to4", v2f, v3f, vef))
        else:
            v2f, v3f, vef = _replace_sid(sid_k, df_b, apply_oh3=False)
            jobs.append((f"Base_{sid_k}", "P0_S61_Base", sid_k, v2f, v3f, vef))

    # Single-factor LOO candidates across all 6 strategies
    cands_12 = ["f_auc_plate_yz", "f_bon_tp_ht", "f_d_ov", "f_sq_mkt_dtc", "f_sq_mkt_ztc", "f_v18_cap", "f_v18_t3", "f_yizi_gran"]
    for c in cands_12:
        jobs.append((f"1to2__DROP_{c}", "Base_s_1to2", "s_1to2", *_replace_sid("s_1to2", build_s61_1to2([c]))))

    cands_23 = ["f_P4_3", "f_P3_2", "f_U5", "f_U4", "f_P2_4", "f_P2_2", "f_P1_3", "f_P4_2", "f_P5_1", "f_ML_cold45"]
    for c in cands_23:
        jobs.append((f"2to3__DROP_{c}", "Base_s_2to3", "s_2to3", *_replace_sid("s_2to3", build_s61_2to3([c], use_s5=True))))

    cands_34 = ["f_T09_seal_early", "f_T15_peers_nuke", "f_T18_csi_drop", "f_T21_lh3", "f_T19_fb_yz", "f_U02_xq4", "f_T11_ex_reg"]
    for c in cands_34:
        jobs.append((f"3to4__DROP_{c}", "Base_s_3to4", "s_3to4", *_replace_sid("s_3to4", build_s61_3to4([c], False))))
    for c in ["f_T09_seal_early", "f_T15_peers_nuke", "f_T18_csi_drop", "f_T21_lh3"]:
        jobs.append((f"3to4_OH3__DROP_{c}", "Base_s_3to4_oh3", "s_3to4", *_replace_sid("s_3to4", build_s61_3to4([c], True), apply_oh3=True)))

    cands_45 = ["f45_env_dow_thufri", "f45_lhb_quant_sell_s45", "f45_env_jan_may", "f45_env_dow_mon", "f45_left_v34_sole", "f45_env_px_gt20"]
    for c in cands_45:
        jobs.append((f"4to5__DROP_{c}", "Base_s_4to5", "s_4to5", *_replace_sid("s_4to5", build_s61_4to5([c]))))

    cands_sh = ["f_tech", "f_lock_fmcap", "f_early_seal", "f_n_zt", "f_csi5", "f_op2", "f_pelo_dom", "f_lh_heavy", "f_day_surf"]
    for c in cands_sh:
        jobs.append((f"shigh__DROP_{c}", "Base_s_high", "s_high", *_replace_sid("s_high", build_s61_shigh([c], True))))
    jobs.append(("shigh__DROP_sweet_bonus", "Base_s_high", "s_high", *_replace_sid("s_high", build_s61_shigh([], False))))

    cands_fg = ["fg_amtr20", "fg_r1_t0", "fg_is_zt_t0", "fg_sw2_rk", "fg_m4_t0yz", "fg_upsh", "fg_r1_m1", "fg_sw2_br", "fg_m3_old90", "fg_fmv", "fg_m1_byz", "fg_gap_t1", "fg_m1_width", "fg_m2_spring"]
    for c in cands_fg:
        jobs.append((f"fangong__DROP_{c}", "Base_s_fangong", "s_fangong", *_replace_sid("s_fangong", build_s61_fangong([c]))))

    # Joint pruning combinations
    # 1) Joint 3to4 4 zombies (T09+T15+T18+T21)
    jobs.append(("JOINT_3to4_4zombies", "Base_s_3to4", "s_3to4", *_replace_sid("s_3to4", build_s61_3to4(["f_T09_seal_early", "f_T15_peers_nuke", "f_T18_csi_drop", "f_T21_lh3"], False))))
    jobs.append(("JOINT_3to4_OH3_4zombies", "Base_s_3to4_oh3", "s_3to4", *_replace_sid("s_3to4", build_s61_3to4(["f_T09_seal_early", "f_T15_peers_nuke", "f_T18_csi_drop", "f_T21_lh3"], True), apply_oh3=True)))
    # 2) Joint fangong top grey candidates (amtr20 + is_zt_t0 + sw2_rk, and + m4_t0yz, and all 4)
    jobs.append(("JOINT_fg_amtr_zt_swrk", "Base_s_fangong", "s_fangong", *_replace_sid("s_fangong", build_s61_fangong(["fg_amtr20", "fg_is_zt_t0", "fg_sw2_rk"]))))
    jobs.append(("JOINT_fg_amtr_zt_swrk_t0yz", "Base_s_fangong", "s_fangong", *_replace_sid("s_fangong", build_s61_fangong(["fg_amtr20", "fg_is_zt_t0", "fg_sw2_rk", "fg_m4_t0yz"]))))
    # 3) Joint 2to3 grey (P4_3 + U5)
    jobs.append(("JOINT_2to3_P43_U5", "Base_s_2to3", "s_2to3", *_replace_sid("s_2to3", build_s61_2to3(["f_P4_3", "f_U5"], True))))
    # 4) Joint 4to5 grey (thufri + quantsell)
    jobs.append(("JOINT_4to5_thufri_qsell", "Base_s_4to5", "s_4to5", *_replace_sid("s_4to5", build_s61_4to5(["f45_env_dow_thufri", "f45_lhb_quant_sell_s45"]))))

    hi_l = str(cal_l[-1])
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("5Y", "2021-11-16", hi_l), ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l)]
    ref_runs: dict[str, dict[str, Any]] = {}
    out_rows, diff_rows = [], []

    for tag, ref_tag, sid_k, v2f, v3f, vef in jobs:
        r2_80 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
        r3_80 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r2_120 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3_120 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        if tag in ("P0_S61_Base", "S61_OH3") or tag.startswith("Base_"):
            ref_runs[tag] = {"v2": v2f, "v3": v3f, "r2": r2_120, "r3": r3_120}

        cal5, c3_5 = np.concatenate([r2_120["cal"], r3_120["cal"]]), np.concatenate([r2_120["c300"], r3_120["c300"]])
        dr80, dr120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        tdf = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

        lk2 = lk3 = None
        if tag != ref_tag and ref_tag in ref_runs:
            rr = ref_runs[ref_tag]
            lk2 = p3.strip_luck_vs_ref(rr["v2"], rr["r2"]["tdf"], v2f, t2_abn, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn)
            lk3 = p3.strip_luck_vs_ref(rr["v3"], rr["r3"]["tdf"], v3f, t2_abn, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
            for ep, lk in (("M2", lk2), ("M3", lk3)):
                if lk["drop_n"] > 0 or lk["add_n"] > 0:
                    diff_rows.append({
                        "variant": tag, "ref": ref_tag, "sid": sid_k, "epoch": ep,
                        "drop_n": lk["drop_n"], "add_n": lk["add_n"], "casc_n": lk["casc_n"],
                        "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                        "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"]),
                    })

        for wn, lo, hi in wins:
            p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
            st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
            dew = p3._dew_stats(v2f, v3f, t2_abn, lo, hi, 120.0)
            casc_nav = p120["nav"]
            if lk2 is not None and wn in ("M2_IS", "M3_OOS"):
                rc = (lk2 if wn == "M2_IS" else lk3)["res_casc"]
                casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
            # Top-2 Win Trim inside window
            rets_w = st["net_ret"].to_numpy(float) if not st.empty else np.array([], dtype=float)
            top2_w = np.sort(rets_w[rets_w > 0])[-2:] if len(rets_w[rets_w > 0]) else np.array([])
            st2_nav = float(p120["nav"] / np.prod(1.0 + top2_w)) if len(top2_w) else p120["nav"]
            out_rows.append({
                "variant": tag, "ref": ref_tag, "sid": sid_k, "window": wn,
                "n_tr": len(st), "wr120%": round((st["net_ret"] > 0).mean() * 100, 1) if len(st) else 0.0,
                "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": round(casc_nav, 4),
                "st2_120x": round(st2_nav, 4), "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"],
                "c300_x": p120["c300_x"], "ex300_80pp": p80["ex300_pp"], "ex300_120pp": p120["ex300_pp"],
                "drop_n": (lk2["drop_n"] if wn == "M2_IS" else (lk3["drop_n"] if wn == "M3_OOS" else 0)) if lk2 is not None else 0,
                "add_n": (lk2["add_n"] if wn == "M2_IS" else (lk3["add_n"] if wn == "M3_OOS" else 0)) if lk2 is not None else 0,
                **dew,
            })

    df_res = pd.DataFrame(out_rows)
    df_diff = pd.DataFrame(diff_rows)
    df_res.to_csv(CUR / "w7_s61_portfolio_loo.csv", index=False)
    df_diff.to_csv(CUR / "w7_s61_trade_diffs.csv", index=False)
    print(f"[step3 DONE in {time.time()-t0:.1f}s] variants={len(jobs)}, diffs={len(df_diff)}", flush=True)


if __name__ == "__main__":
    main()
