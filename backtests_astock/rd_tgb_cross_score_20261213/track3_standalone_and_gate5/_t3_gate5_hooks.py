#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t3_gate5_hooks.py — Causal rolling-PIT TGB hooks (G1..G5) for S4.5+F061 Gate 5."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
LINE23_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3_DIR = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
for _p in (LINE23_DIR, OLD_T3_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from run_partA_gate5 import _l1_zt60_hook, _l2_zt60_hook, _l4_f061_hook, _merge_hooks, _sh_mod, _ten_cm_hooks  # noqa: E402
import _jw_builders_t1 as jb1  # noqa: E402
import _t1_patcher_1to2 as pat12  # noqa: E402
import _t1_patchers as pat  # noqa: E402
import _w2a_s43_helper as sh2a  # noqa: E402

TGB_DIR = SIM / "backtests_astock/rd_tgb_cross_score_20261213"
ST_PQ = TGB_DIR / "rolling_pit_stock_scores.parquet"
KG_PQ = TGB_DIR / "rolling_pit_kol_grades.parquet"
MV_PQ = SIM / "data/tgb_kol_market_theme_views.parquet"


def build_tgb_pit_maps() -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, int]]]:
    """Load strictly PIT stock & market regime maps from Gate-0 rolling tables."""
    st = pd.read_parquet(ST_PQ)
    st["buy_date"] = st["buy_date"].astype(str).str[:10]
    st["sig_date"] = st["sig_date"].astype(str).str[:10]
    st["code6"] = st["code6"].astype(str).str.zfill(6)
    assert (st["sig_date"] < st["buy_date"]).all(), "PIT VIOLATION in rolling_pit_stock_scores"

    st_lu: dict[tuple[str, str], dict[str, Any]] = {}
    reg_lu: dict[str, dict[str, int]] = {}
    for r in st.to_dict("records"):
        k = (r["buy_date"], r["code6"])
        st_lu[k] = r
        reg_lu[r["buy_date"]] = {
            "mkt_strict_regime_net": int(r["mkt_strict_regime_net"]),
            "mkt_raw_att": int(r["mkt_raw_att"]),
            "mkt_raw_dfn": int(r["mkt_raw_dfn"]),
        }

    # Backfill any market-view-only dates using rolling KOL grades
    kg = pd.read_parquet(KG_PQ)
    mv = pd.read_parquet(MV_PQ)
    mv = mv[mv["tradable_at_open"].fillna(False)].copy()
    mv["buy_date"] = mv["target_buy_date"].astype(str).str[:10]
    mv["pub_dt"] = mv["pub_dt"].astype(str).str.strip()
    mv = mv[mv["pub_dt"] <= (mv["buy_date"] + " 09:25:00")].sort_values(["kol", "buy_date", "pub_dt"]).drop_duplicates(["kol", "buy_date"], keep="last")
    m = mv.merge(kg[["buy_date", "kol", "reg_g"]], on=["buy_date", "kol"], how="inner")
    for bd, g in m.groupby("buy_date"):
        if bd in reg_lu:
            continue
        s_net, att, dfn = 0, 0, 0
        for r in g.itertuples(index=False):
            w = 3 if r.reg_g == "A" else (2 if r.reg_g == "B" else 0)
            if r.regime_call == "repair_attack":
                att += 1; s_net += w
            elif r.regime_call in ("diverge_fade", "ice_defense"):
                dfn += 1; s_net -= w
        reg_lu[str(bd)[:10]] = {"mkt_strict_regime_net": s_net, "mkt_raw_att": att, "mkt_raw_dfn": dfn}
    return st_lu, reg_lu


def make_veto_hooks(st_lu: dict, veto_fn: Callable[[dict | None], bool]) -> dict[str, Any]:
    """Veto any S4.5 passing stock matching veto_fn across all legs + post_pool."""
    def _ok(p: pd.DataFrame) -> np.ndarray:
        return ~np.array([veto_fn(st_lu.get((str(bd)[:10], str(c6).zfill(6)))) for bd, c6 in zip(p["buy_date"], p["code6"])], dtype=bool)

    def _post(v2: pd.DataFrame, v3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        keep = [not any(veto_fn(st_lu.get((str(bd)[:10], x.zfill(6)))) for x in str(c6).split("|")) for bd, c6 in zip(v3["buy_date"], v3["code6"])]
        return v2, v3.loc[keep].reset_index(drop=True)

    return _merge_hooks(
        _ten_cm_hooks(None, _ok), _sh_mod(None, _ok),
        _l4_f061_hook(None, _ok), _l2_zt60_hook(None, _ok), _l1_zt60_hook(None, _ok),
        {"post_pool": _post},
    )


def make_regime_hooks(reg_lu: dict, pause_fn: Callable[[dict | None], bool], legs: tuple[str, ...]) -> dict[str, Any]:
    """Pause selected low-tier legs (e.g. 1to2, L1) when market regime meets pause_fn."""
    def _ok(p: pd.DataFrame) -> np.ndarray:
        return ~np.array([pause_fn(reg_lu.get(str(bd)[:10])) for bd in p["buy_date"]], dtype=bool)

    hd: dict[str, Any] = dict(_l4_f061_hook())
    if "12" in legs:
        hd.update(_ten_cm_hooks(None, _ok, legs=("12",)))
    if "L1" in legs:
        hd.update(_l1_zt60_hook(None, _ok))
    return hd


def make_multipass_rerank_hooks(
    ctx: dict[str, Any], st_lu: dict, metric_fn: Callable[[dict | None], float],
) -> dict[str, Any]:
    """G1/G3 tie-break: re-rank within (buy_date, sid) on multi-pass days ONLY without changing membership."""
    def _mp_bonus(dts: np.ndarray, c6s: np.ndarray, pass_m: np.ndarray, orig_sc: np.ndarray, scale: float) -> np.ndarray:
        delta = np.zeros(len(dts), dtype=float)
        by_d: dict[str, list[int]] = {}
        for idx in np.flatnonzero(pass_m):
            dt_s = str(dts[idx])[:10]
            if dt_s >= "2025-02-14":
                by_d.setdefault(dt_s, []).append(int(idx))
        for dt_s, idxs in by_d.items():
            if len(idxs) < 2:
                continue
            mvals = [float(metric_fn(st_lu.get((dt_s, str(c6s[i]).zfill(6))))) for i in idxs]
            if len(set(mvals)) <= 1:
                continue
            order = sorted(range(len(idxs)), key=lambda j: (mvals[j], float(orig_sc[idxs[j]])), reverse=True)
            for rk, pos in enumerate(order):
                delta[idxs[pos]] = (len(order) - rk) * scale
        return delta

    def _s12(df_h, p12h, df_tf, p12t):
        pur_h = df_h["common_ok"] & df_h["open_in_win"] & df_h["pass_l1"] & df_h["pass_l2"] & df_h["pass_l3"] & df_h["pass_nd"] & df_h["pass_ac"] & (df_h["d1_seal_tightness"] >= 37.0)
        p_h = ((pur_h & (df_h["sp_v"] >= 45.0) & (df_h["score_active"] >= df_h["thr_vec"])) | df_h["m_t2_flag"]).to_numpy(bool)
        pur_t = df_tf["common_ok"] & df_tf["o_ok"] & df_tf["pass_l1"] & df_tf["pass_l2"] & df_tf["pass_l3"] & df_tf["pass_nd"] & df_tf["pass_ac"] & df_tf["p_tight"]
        p_t = (pur_t & (df_tf["sp_kpl"] >= 45.0) & (df_tf["sc_kpl"] >= df_tf["thr_vec"])).to_numpy(bool)
        dh = _mp_bonus(df_h["d2_dt"].to_numpy(), df_h["c6"].to_numpy(), p_h, df_h["score_active"].to_numpy(float), 500.0)
        dt = _mp_bonus(df_tf["dt"].to_numpy(), df_tf["c6"].to_numpy(), p_t, df_tf["sc_kpl"].to_numpy(float), 500.0)
        return {"sc_h_delta": dh, "sc_t_delta": dt}

    def _s23(df_h, p23h, df_tf, p23t):
        sh, st = df_h["base_sc"].to_numpy(float).copy(), df_tf["base_sc"].to_numpy(float).copy()
        m_h = (df_h["open_pct"].between(-0.065, 0.025) & (df_h["plate_sz"] < 15) & (sh >= 90.0) & (~df_h["w1_veto"]) & df_h["net_ret_080"].notna()).to_numpy(bool)
        m_t = (df_tf["open_pct"].between(-0.065, 0.025) & (df_tf["plate_sz"] < 15) & (st >= 90.0) & (~df_tf["w1_veto"]) & df_tf["net_ret_080"].notna() & df_tf["core_gate"]).to_numpy(bool)
        sh += _mp_bonus(df_h["dt"].to_numpy(), df_h["c6"].to_numpy(), m_h, sh, 50.0)
        st += _mp_bonus(df_tf["dt"].to_numpy(), df_tf["c6"].to_numpy(), m_t, st, 50.0)
        return sh, st, None, None

    def _s34(df34, p34):
        sc = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        m34 = (df34["bmask"] & df34["can_buy"]).to_numpy(bool) & (sc >= 90.0)
        sc += _mp_bonus(df34["dt"].to_numpy(), df34["c6"].to_numpy(), m34, sc, 50.0)
        return sc, None

    def _20(sid_key: str):
        def _hk(df, psub, is_live, km, sc):
            if not is_live:
                return km, sc
            sc2 = sc.copy()
            if sid_key == "l4":
                km2 = (
                    (sc2 >= 70.0)
                    & df["open_ret"].to_numpy(float).__ge__(-0.10 - 1e-9)
                    & df["open_ret"].to_numpy(float).__le__(-0.03 + 1e-9)
                    & (df["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
                    & (df["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3)
                    & (~df["is_ov_veto"].fillna(False).to_numpy(bool))
                    & (psub["t1_margin_elig"].to_numpy(float) > 0.5)
                )
            else:
                km2 = km.copy()
            dts = df["buy_date"].astype(str).str[:10].to_numpy()
            c6s = df["code6"].astype(str).str.zfill(6).to_numpy()
            by_d: dict[str, list[int]] = {}
            for idx in np.flatnonzero(km2):
                if dts[idx] >= "2025-02-14":
                    by_d.setdefault(dts[idx], []).append(int(idx))
            for dt_s, idxs in by_d.items():
                if len(idxs) < 2:
                    continue
                mvals = [float(metric_fn(st_lu.get((dt_s, c6s[i])))) for i in idxs]
                if len(set(mvals)) <= 1:
                    continue
                order = sorted(range(len(idxs)), key=lambda j: (mvals[j], float(sc2[idxs[j]])), reverse=True)
                for rk, pos in enumerate(order):
                    sc2[idxs[pos]] = 75.0 + (len(order) - rk) * 6.0
            return km2, sc2
        return {sid_key: _hk}

    def _post(v2: pd.DataFrame, v3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        d = v3.copy()
        dts = d["buy_date"].astype(str).str[:10].to_numpy()
        sids = d["sid"].astype(str).to_numpy()
        c6s = d["code6"].astype(str).str.zfill(6).to_numpy()
        scs = d["score"].to_numpy(float).copy()
        untrig = d["is_untrig"].fillna(False).to_numpy(bool)
        by_ds: dict[tuple[str, str], list[int]] = {}
        for idx in range(len(d)):
            if (not untrig[idx]) and dts[idx] >= "2025-02-14":
                by_ds.setdefault((dts[idx], sids[idx]), []).append(idx)
        for (dt_s, _), idxs in by_ds.items():
            if len(idxs) < 2:
                continue
            mvals = [float(metric_fn(st_lu.get((dt_s, c6s[i])))) for i in idxs]
            if len(set(mvals)) <= 1:
                continue
            order = sorted(range(len(idxs)), key=lambda j: (mvals[j], scs[idxs[j]]), reverse=True)
            base_max = max(scs[i] for i in idxs)
            for rk, pos in enumerate(order):
                scs[idxs[pos]] = base_max + (len(order) - rk) * 0.05
        d["score"] = scs
        return v2, d

    return _merge_hooks({"s12": _s12, "s23": _s23, "s34": _s34}, _20("l4"), _20("l2"), _20("l1"), {"post_pool": _post})


def build_nearline_rows(ctx: dict[str, Any], st_lu: dict, hot_fn: Callable[[dict | None], bool]) -> pd.DataFrame:
    """Extract exact S4.5-schema rows for near-line candidates matching TGB hot_fn (2025-02-14..2026-12-03)."""
    base, pit = ctx["base"], ctx["pit"]
    bps_lu = base["assets"]["bps_lu"]
    rows_10cm: list[dict] = []

    def _ok_tgb(bd: str, c6: str) -> bool:
        return ("2025-02-14" <= bd <= "2026-12-03") and hot_fn(st_lu.get((bd, c6)))

    for is_tf, df in [(False, base["p23"]["df_h"]), (True, base["p23"]["df_tf"])]:
        m = df["open_pct"].between(-0.065, 0.025) & (df["plate_sz"] < 15) & (~df["w1_veto"]) & df["net_ret_080"].notna() & (df["sv_org_60d"] < 20) & df["base_sc"].between(80.0, 90.0, inclusive="left")
        if is_tf:
            m &= df["core_gate"]
        for r in df.loc[m].itertuples(index=False):
            bd, c6 = str(r.dt)[:10], str(r.c6).zfill(6)
            if _ok_tgb(bd, c6):
                abn = {"sig_date": str(r.sig_date)[:10], "space_10d100_t1": float(r.space_10d100_t1), "space_30d200_t1": float(r.space_30d200_t1),
                       "reg_letter_10d": int(r.reg_letter_10d), "reg_risk_10d": int(r.reg_risk_10d), "halt_10d": 0, "zdjk_active": bool(r.zdjk_active), "zdjk_json_same_dt": False, "mkt_ice_3d_max": int(r.mkt_ice_3d_max)}
                _, r80 = pat._from_ref_or_new(base["ref30"], base["ref80"], bps_lu, "s_2to3", "2to3", bd, c6, r.name, float(r.base_sc), "2to3_NearLine", r, False, abn)
                r80.pop("_has_abn", None); rows_10cm.append(r80)

    df34 = base["p34"]["trig_cache"][0.065]
    sc34 = jb1._s34_scores(df34, {"S34_pos20_50"})
    m34 = df34["bmask"].to_numpy(bool) & df34["can_buy"].to_numpy(bool) & (sc34 >= 80.0) & (sc34 < 90.0)
    for idx in np.flatnonzero(m34):
        r = df34.iloc[idx]; bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
        if _ok_tgb(bd, c6):
            _, r80 = pat._from_ref_or_new(base["ref30"], base["ref80"], bps_lu, "s_3to4", "3to4", bd, c6, r["name"], float(sc34[idx]), "3to4_NearLine", r, False)
            rows_10cm.append(r80)

    df45 = base["p45"]
    sc45 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
    m45 = df45["in_base_pool"].to_numpy(bool) & df45["can_buy"].to_numpy(bool) & (sc45 >= 102.0) & (sc45 < 114.0)
    for idx in np.flatnonzero(m45):
        r = df45.iloc[idx]; bd, c6 = str(r["dt"])[:10], str(r["c6"]).zfill(6)
        if _ok_tgb(bd, c6):
            _, r80 = pat._from_ref_or_new(base["ref30"], base["ref80"], bps_lu, "s_4to5", "4to5", bd, c6, r["name"], float(sc45[idx]), "4to5_NearLine", r, False)
            rows_10cm.append(r80)

    if rows_10cm:
        sh2a._enrich_new_rows(rows_10cm, base["prev_all"], base["dm"], base["abn_cache"])

    import _jw_builders_t2 as jb2  # noqa: E402
    import _jw_builders_t3 as jb3  # noqa: E402
    import _t3_bucket_lib as tbl  # noqa: E402
    d25, p25 = base["d25_80"], pit["25"]
    parts_20 = []
    for sid in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        m_s = d25["sid"] == sid
        sub = d25[m_s].reset_index(drop=True); psub = p25[m_s].reset_index(drop=True)
        km, sc = jb3._eval_leg(sub, sid, True, {"L4_F05_sr", "L4_F08_yz20", "L2_rk_slope"})
        a_ok = tbl.w1_ok_mask(sub) & (sub["space_10d100_t1"].fillna(100.0) > 0.0) & (sub["space_30d200_t1"].fillna(200.0) > 15.0)
        if sid == "s_20cm_l4_v11":
            nr = a_ok & (~km) & (sc >= 64.0) & (sc < 70.0) & sub["open_ret"].between(-0.10 - 1e-9, -0.03 + 1e-9) & (sub["sw2_max_stk"].fillna(0.0) < 4.0) & (sub["mkt_ice_3d_max"].fillna(0) < 3) & (~sub["is_ov_veto"].fillna(False)) & (psub["t1_margin_elig"] > 0.5)
        elif sid == "s_20cm_l2_inst":
            nr = a_ok & (~km) & (sc >= 64.0) & (sc < 70.0) & (sub["fund_same_chg"].fillna(0.0) < 8.0)
        else:
            nr = a_ok & (~km) & (sc >= 64.0) & (sc < 70.0) & (sub["sw2_max_stk"].fillna(0.0) < 4.0) & (~sub["is_ov_veto"].fillna(False))
        pick = [bool(nr.iloc[i]) and _ok_tgb(str(sub["buy_date"].iloc[i])[:10], str(sub["code6"].iloc[i]).zfill(6)) for i in range(len(sub))]
        if any(pick):
            p_df = sub.loc[pick].copy(); p_df["score"] = sc[pick]
            parts_20.append(p_df)

    df10 = jb2.apply_custom_a34(pd.DataFrame(rows_10cm), 0.0, 18.0) if rows_10cm else pd.DataFrame()
    df20 = jb2.apply_custom_a34(pd.concat(parts_20, ignore_index=True), 0.0, 18.0) if parts_20 else pd.DataFrame()
    out = pd.concat([x for x in (df10, df20) if not x.empty], ignore_index=True) if (not df10.empty or not df20.empty) else pd.DataFrame()
    if not out.empty:
        out["is_wide"], out["k_wide"], out["k_nec"], out["wide_tags"] = False, 0, 0, "NearLineTGB"
    return out


def make_nearline_hooks(near_df: pd.DataFrame, mode: str) -> dict[str, Any]:
    """Inject near-line TGB promotions in empty_wide, empty_norm, or compete_r1 mode."""
    def _post(v2: pd.DataFrame, v3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        if near_df.empty:
            return v2, v3
        inj = near_df.copy()
        ex_ds = {(str(r.buy_date)[:10], str(r.sid)) for r in v3.itertuples(index=False)}
        ex_dsc = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in v3.itertuples(index=False)}
        if mode in ("empty_wide", "empty_norm"):
            keep = [(str(r.buy_date)[:10], str(r.sid)) not in ex_ds for r in inj.itertuples(index=False)]
            inj = inj.loc[keep].copy()
            inj["is_wide"] = (mode == "empty_wide")
        else:
            keep = [(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) not in ex_dsc for r in inj.itertuples(index=False)]
            inj = inj.loc[keep].copy()
            inj["is_wide"] = False
            max_sc = v3.groupby(["buy_date", "sid"])["score"].max().to_dict()
            inj["score"] = [max_sc.get((str(r.buy_date)[:10], str(r.sid)), float(r.score)) + 50.0 for r in inj.itertuples(index=False)]
        return v2, pd.concat([v3, inj], ignore_index=True) if not inj.empty else v3

    return _merge_hooks(_l4_f061_hook(), {"post_pool": _post})
