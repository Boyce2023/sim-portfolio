#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_era_engines.py — Unified fast S4.5+F061 8-strategy true score-table injection engine + Gate 4 ortho."""
from __future__ import annotations

import json
import pickle
from typing import Any

import numpy as np
import pandas as pd

from _era_common import (
    SFC_PQ, W2A_DIR, W2B_DIR, W2C_DIR,
    eval_5era_metrics, load_mkt_amt_map,
)
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402
from step3_gate23_20cm_and_gate4 import (  # noqa: E402
    L1_INTERNAL_COLS, L2_INTERNAL_COLS, L4_INTERNAL_COLS, _eval_20cm_leg,
)
from step1_shigh_ablation import FACTORS_22, compute_factor_breakdown  # noqa: E402
import _hd_common as hdc  # noqa: E402
import _w2c_lib as w2c  # noqa: E402

ALL_STRATS = ["1to2", "2to3", "3to4_S45", "4to5_S45", "L4_F061_S45", "L2_C2", "L1", "s_high_S45"]


class StrategyEngine:
    """Uniform wrapper for a single S4.5+F061 strategy score-table injection."""
    def __init__(self, name: str, is_20cm: bool, dts_buy: np.ndarray, dts_sig: np.ndarray,
                 c6s: np.ndarray, mkt_amt_t1: np.ndarray, eval_fn, ortho_df: pd.DataFrame,
                 ortho_cols: list[str], ortho_slice: slice | None = None,
                 dt_col: str = "dt", c6_col: str = "c6", ret_col: str = "net_ret_080",
                 cal_arr: np.ndarray | None = None):
        self.name = name
        self.is_20cm = is_20cm
        self.dts_buy = dts_buy
        self.dts_sig = dts_sig
        self.c6s = c6s
        self.mkt_amt_t1 = mkt_amt_t1
        self._eval_fn = eval_fn
        self._ortho_df = ortho_df
        self._ortho_cols = ortho_cols
        self._ortho_slice = ortho_slice
        self.dt_col = dt_col
        self.c6_col = c6_col
        self.ret_col = ret_col
        self.cal_arr = cal_arr
        self.n_rows = len(dts_buy)
        self._cache: dict[tuple[bytes, bytes], tuple[pd.DataFrame, np.ndarray | None]] = {}
        self.base_pk, self.base_dr80 = self._run_raw(np.zeros(self.n_rows, dtype=float), None)
        self.base_metrics = eval_5era_metrics(
            self.base_pk, None, self.dt_col, self.c6_col, self.ret_col, self.base_dr80, self.cal_arr
        )

    def _run_raw(self, delta: np.ndarray, keep_mask: np.ndarray | None) -> tuple[pd.DataFrame, np.ndarray | None]:
        dk = np.round(delta, 5).tobytes()
        mk = b"" if keep_mask is None else np.asarray(keep_mask, dtype=bool).tobytes()
        hit = self._cache.get((dk, mk))
        if hit is not None:
            return hit
        pk, dr80 = self._eval_fn(delta, keep_mask)
        if len(self._cache) < 256:
            self._cache[(dk, mk)] = (pk, dr80)
        return pk, dr80

    def eval_variant(self, delta: np.ndarray, keep_mask: np.ndarray | None = None) -> tuple[dict[str, Any], pd.DataFrame]:
        pk, dr80 = self._run_raw(delta, keep_mask)
        m = eval_5era_metrics(pk, self.base_pk, self.dt_col, self.c6_col, self.ret_col, dr80, self.cal_arr)
        return m, pk

    def check_ortho(self, feat_vec: np.ndarray) -> dict[str, Any]:
        fv = feat_vec[self._ortho_slice] if self._ortho_slice is not None else feat_vec
        fv = np.asarray(fv, dtype=float)
        best_r, best_c, best_j = 0.0, "", 0.0
        for col in self._ortho_cols:
            if col not in self._ortho_df.columns:
                continue
            s = self._ortho_df[col]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            av = pd.to_numeric(s, errors="coerce").fillna(0.0).to_numpy(float)
            m = np.isfinite(fv) & np.isfinite(av)
            if m.sum() < 20 or np.std(fv[m]) < 1e-12 or np.std(av[m]) < 1e-12:
                continue
            r = abs(float(np.corrcoef(fv[m], av[m])[0, 1]))
            fb, ab = fv[m] != 0, av[m] != 0
            u = int((fb | ab).sum())
            j = int((fb & ab).sum()) / u if u > 0 else 0.0
            if r > best_r:
                best_r, best_c = r, col
            if j > best_j:
                best_j = j
        return {"max_abs_r": round(best_r, 4), "max_r_col": best_c, "max_jacc": round(best_j, 4),
                "ortho_pass": bool(best_r < 0.60)}


def _map_amt(dts_sig: np.ndarray, amt_map: dict[str, float]) -> np.ndarray:
    return np.array([amt_map.get(str(d)[:10], np.nan) for d in dts_sig], dtype=float)


def _build_10cm_engines(amt_map: dict[str, float], wanted: set[str]) -> dict[str, StrategyEngine]:
    engines: dict[str, StrategyEngine] = {}
    if not (wanted & {"1to2", "2to3", "3to4_S45", "4to5_S45"}):
        return engines
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    cal = [str(d)[:10] for d in s42["cal"]]
    cal_arr = np.array(cal, dtype="<U10")
    prev_map = {cal[i]: cal[i - 1] for i in range(1, len(cal))}

    if "1to2" in wanted or "2to3" in wanted:
        p_trib = pickle.load(open(TRIB_PKL, "rb"))
    if "1to2" in wanted:
        audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
        tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
        tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}
        d12 = pickle.load(open(W2A_DIR / "_cache/w2a_1to2_data.pkl", "rb"))
        hf, tf = d12["df_h"], d12["df_tf"]
        nh = len(hf)
        dts_buy = np.concatenate([hf["d2_dt"].astype(str).str[:10].to_numpy(), tf["dt"].astype(str).str[:10].to_numpy()])
        dts_sig = np.concatenate([hf["dt_str"].astype(str).str[:10].to_numpy(), tf["sig_date"].astype(str).str[:10].to_numpy()])
        c6s = np.concatenate([hf["c6"].astype(str).str.zfill(6).to_numpy(), tf["c6"].astype(str).str.zfill(6).to_numpy()])
        sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
        nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
        sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
        nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)
        def _ev12(dlt, km):
            v = dlt - (0.0 if km is None else np.where(km, 0.0, 9999.0))
            vh, vt = v[:nh], v[nh:]
            ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + vh, sp_h0, nt3_h0 + vh, sc_t0 + vt, sp_t0, nt3_t0 + vt)
            return ev["_picked"], ev["_dr80"]
        engines["1to2"] = StrategyEngine("1to2", False, dts_buy, dts_sig, c6s, _map_amt(dts_sig, amt_map),
                                         _ev12, hf, d12.get("atom_cols", []), slice(0, nh), "dt", "c6", "net_ret_080", cal_arr)

    if "2to3" in wanted:
        ra_full = pickle.load(open(REBUILD_PKL, "rb"))
        df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")
        d23 = pickle.load(open(W2A_DIR / "_cache/w2a_2to3_data.pkl", "rb"))
        h2, t2 = d23["df_h"], d23["df_tf"]
        nh2 = len(h2)
        dts_buy = np.concatenate([h2["dt"].astype(str).str[:10].to_numpy(), t2["dt"].astype(str).str[:10].to_numpy()])
        dts_sig = np.concatenate([h2["sig_date"].astype(str).str[:10].to_numpy(), t2["sig_date"].astype(str).str[:10].to_numpy()])
        c6s = np.concatenate([h2["c6"].astype(str).str.zfill(6).to_numpy(), t2["c6"].astype(str).str.zfill(6).to_numpy()])
        s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
        def _ev23(dlt, km):
            v = dlt - (0.0 if km is None else np.where(km, 0.0, 9999.0))
            ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 + v[:nh2], s2t0 + v[nh2:])
            return ev["_picked"], ev["_dr80"]
        engines["2to3"] = StrategyEngine("2to3", False, dts_buy, dts_sig, c6s, _map_amt(dts_sig, amt_map),
                                         _ev23, h2, d23.get("atom_cols", []), slice(0, nh2), "dt", "c6", "net_ret_080", cal_arr)

    if "3to4_S45" in wanted:
        d34 = pickle.load(open(W2A_DIR / "_cache/w2a_3to4_data.pkl", "rb"))
        df34 = d34["df_all"]
        dts_buy = df34["dt"].astype(str).str[:10].to_numpy()
        dts_sig = df34["sig_date"].astype(str).str[:10].to_numpy()
        c6s = df34["c6"].astype(str).str.zfill(6).to_numpy()
        sc34 = (df34["base_sc"] - df34["f_T17_to_out"] - df34["f_U01_pos20"] + np.where(df34["pos20_d0"] <= 0.50, 5.0, 0.0)).to_numpy(float)
        def _ev34(dlt, km):
            v = dlt - (0.0 if km is None else np.where(km, 0.0, 9999.0))
            ev = s1.eval_3to4_variant(d34, s42, sc34 + v)
            return ev["_picked"], ev["_dr80"]
        engines["3to4_S45"] = StrategyEngine("3to4_S45", False, dts_buy, dts_sig, c6s, _map_amt(dts_sig, amt_map),
                                             _ev34, df34, d34.get("atom_cols", []), None, "dt", "c6", "net_ret_080", cal_arr)

    if "4to5_S45" in wanted:
        d45 = pickle.load(open(W2A_DIR / "_cache/w2a_4to5_data.pkl", "rb"))
        df45 = d45["df_all"]
        dts_buy = df45["dt"].astype(str).str[:10].to_numpy()
        dts_sig = np.array([prev_map.get(d, "") for d in dts_buy], dtype="<U10")
        c6s = df45["c6"].astype(str).str.zfill(6).to_numpy()
        sc45 = (df45["base_sc"] - (df45["f45_lhb_lh3"] + df45["f45_left_obc_turn"] + 0.5 * df45["f45_lhb_quant_sell"])).to_numpy(float)
        def _ev45(dlt, km):
            v = dlt - (0.0 if km is None else np.where(km, 0.0, 9999.0))
            ev = s1.eval_4to5_variant(d45, s42, sc45 + v)
            return ev["_picked"], ev["_dr80"]
        engines["4to5_S45"] = StrategyEngine("4to5_S45", False, dts_buy, dts_sig, c6s, _map_amt(dts_sig, amt_map),
                                             _ev45, df45, d45.get("atom_cols", []), None, "dt", "c6", "net_ret_080", cal_arr)
    return engines


def _build_20cm_engines(amt_map: dict[str, float], wanted: set[str]) -> dict[str, StrategyEngine]:
    engines: dict[str, StrategyEngine] = {}
    if not (wanted & {"L4_F061_S45", "L2_C2", "L1"}):
        return engines
    import _w2b_lib as w2b  # noqa: F401
    import _u31_sim_lib as sl_u
    pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    cal_arr = np.array([str(d)[:10] for d in pack["all_dts"]], dtype="<U10")
    sfc_m = pd.read_parquet(SFC_PQ, columns=["date", "code6", "margin_elig"])
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    sfc_m["code6"] = sfc_m["code6"].astype(str).str.zfill(6)

    def _make_leg(leg: str, df_l: pd.DataFrame, sc0: np.ndarray, km0: np.ndarray, ocols: list[str]) -> StrategyEngine:
        dts_buy = df_l["dt"].astype(str).str[:10].to_numpy()
        dts_sig = df_l["sig_date"].astype(str).str[:10].to_numpy()
        c6s = df_l["c6"].astype(str).str.zfill(6).to_numpy()
        ret_valid = df_l["ret_use"].notna().to_numpy(bool)
        def _ev20(dlt, km, thr=70.0):
            sc_u = sc0 + dlt
            km_u = km0 if km is None else (km0 & km)
            mask = km_u & (sc_u >= thr) & ret_valid
            sub = df_l.loc[mask]
            if sub.empty:
                cands = pd.DataFrame(columns=["dt", "exit_dt", "hhmm", "c6", "name", "ret_gross", "score", "tie_bps", "buy_ao", "leg"])
            else:
                cands = pd.DataFrame({
                    "dt": sub["dt"].astype(str).str[:10], "exit_dt": sub["ed_use"].astype(str).str[:10],
                    "hhmm": 925, "c6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
                    "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
                    "score": sc_u[mask].astype(float), "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
                    "buy_ao": sub["adj_open"].astype(float), "leg": leg,
                }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort").drop_duplicates(["dt", "c6"])
            r80 = sl_u.simulate_unified_slots(cands, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"], n_slots=1, fee_bps=80.0, mode="fifo")
            return r80["picked_df"], np.asarray(r80["daily_rets"], dtype=float)
        eng = StrategyEngine(leg, True, dts_buy, dts_sig, c6s, _map_amt(dts_sig, amt_map),
                             _ev20, df_l, ocols, None, "dt", "c6", "net_ret", cal_arr)
        if leg == "L1":
            eng.bare_thr_refs = {}
            for tb in (68.0, 67.0, 65.0):
                pk_b, dr_b = _ev20(np.zeros(len(df_l)), None, thr=tb)
                eng.bare_thr_refs[f"THR_{int(tb)}"] = eval_5era_metrics(pk_b, eng.base_pk, "dt", "c6", "net_ret", dr_b, cal_arr)
        return eng

    if "L4_F061_S45" in wanted:
        l4 = pack["l4"].copy().reset_index(drop=True)
        l4["sd"], l4["c6s"] = l4["sig_date"].astype(str).str[:10], l4["c6"].astype(str).str.zfill(6)
        l4 = l4.merge(sfc_m, left_on=["sd", "c6s"], right_on=["date", "code6"], how="left")
        km_l4 = ((~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
                 & l4["margin_elig"].fillna(False).to_numpy(bool)
                 & (l4["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0)
                 & (l4["mkt_ice_3d_max"].fillna(0).to_numpy(int) < 3))
        sr, yz = l4["prev_seal_ratio"].to_numpy(float), l4["mkt20_yz0925"].to_numpy(float)
        d_s45 = ((np.where(sr < 0.10, 0.0, np.interp(sr, [0.10, 0.15], [-2.5, -5.0])) - np.where(sr >= 0.10, -5.0, 0.0))
                 + (np.where(yz == 1.0, -3.0, np.where(yz >= 2.0, -5.0, 0.0)) - np.where(yz >= 1.0, -5.0, 0.0))) / 6.324420882616706 * 10.0
        engines["L4_F061_S45"] = _make_leg("L4_F061_S45", l4, l4["old_score_uni"].to_numpy(float) + d_s45, km_l4, L4_INTERNAL_COLS)
    if "L2_C2" in wanted:
        l2 = pack["l2"].copy().reset_index(drop=True)
        sc2_0 = l2["old_score_uni"].to_numpy(float)
        sc_l2 = np.where((l2["hn_chg_pct"].fillna(0).to_numpy(float) >= 10.0) | (l2["brok_orgs90"].fillna(0).to_numpy(float) >= 2.0),
                         np.where(sc2_0 >= 70.0, np.maximum(70.01, sc2_0 - 5.0), sc2_0 - 5.0), sc2_0)
        engines["L2_C2"] = _make_leg("L2_C2", l2, sc_l2, (l2["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0), L2_INTERNAL_COLS)
    if "L1" in wanted:
        l1 = pack["l1"].copy().reset_index(drop=True)
        km_l1 = ((l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool)
                 & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)
                 & (l1["sw2_max_stk"].fillna(0.0).to_numpy(float) < 4.0))
        engines["L1"] = _make_leg("L1", l1, l1["old_score_uni"].to_numpy(float), km_l1, L1_INTERNAL_COLS)
    return engines


def _build_shigh_engine(amt_map: dict[str, float]) -> StrategyEngine:
    hv = pickle.load(open(W2C_DIR / "_cache/shigh_119_sim.pkl", "rb")).copy()
    hv["sig_date"] = hv["sig_date" if "sig_date" in hv.columns else "d1"].astype(str).str[:10]
    hv["buy_date"] = hv["buy_date"].astype(str).str[:10]
    hv["code6"] = hv["code6" if "code6" in hv.columns else "code"].astype(str).str.zfill(6)
    hv_ok = hv[hv["sim_ok"].astype(bool)].copy().reset_index(drop=True)
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    cal_5y = sorted([d for d in px_b["sh_map"].keys() if "2022-01-04" <= d <= "2026-12-03"])
    cal_arr = np.array(cal_5y, dtype="<U10")
    hs_map, _, _ = hdc.load_hs300_nav()
    veto0 = ((hv_ok["op2"] > 0.045) | (hv_ok["op2"] < -0.065) | hv_ok["s_reg"].fillna(False).astype(bool) | hv_ok["tox"].fillna(False).astype(bool)
             | (hv_ok["ex_reg5"].fillna(0) >= 2) | (hv_ok["lh1"].fillna(0) >= 3) | hv_ok["us_drop_veto"].fillna(False).astype(bool)
             | hv_ok["early_launch_veto"].fillna(False).astype(bool) | (hv_ok["d1_to"].fillna(0.0) > 35.0)
             | hv_ok["zdjk_active"].fillna(False).astype(bool) | (hv_ok["reg_letter_10d"].fillna(0) > 0)
             | (hv_ok["space_10d100_t1"].fillna(100.0) <= 0.0) | (hv_ok["space_30d200_t1"].fillna(200.0) <= 18.0)).to_numpy(bool)
    sc0 = hv_ok["base_v51"].to_numpy(float)
    in_pion = hv_ok["in_pion_sweet"].fillna(False).to_numpy(bool)
    sh_bd = pd.DataFrame([compute_factor_breakdown(r) for _, r in hv_ok.iterrows()], index=hv_ok.index)
    sh_full = hv_ok.copy()
    for c in sh_bd.columns:
        sh_full[c] = sh_bd[c].to_numpy()
    def _evsh(dlt, km):
        sc = sc0 + dlt
        vt = veto0 if km is None else (veto0 | (~km))
        sc_f = np.where((sc >= 88.0) & in_pion, sc + 6.0, sc)
        sel = hv_ok[(~vt) & (sc >= 88.0)].copy()
        sel["score"] = sc_f[(~vt) & (sc >= 88.0)]
        sel["sid"] = "s_high"
        _, r80 = w2c.run_single_slot_5y(sel, cal_5y, hs_map, use_cb=True)
        return r80["tdf"], np.asarray(r80["dr"], dtype=float)
    dts_buy, dts_sig, c6s = hv_ok["buy_date"].to_numpy(), hv_ok["sig_date"].to_numpy(), hv_ok["code6"].to_numpy()
    return StrategyEngine("s_high_S45", False, dts_buy, dts_sig, c6s, _map_amt(dts_sig, amt_map),
                          _evsh, sh_full, FACTORS_22 + ["d1_to", "real_turn_pct", "amt_yi", "lock_top10_pct"],
                          None, "buy_date", "code6", "net_ret", cal_arr)


def load_all_engines(strats: list[str] | None = None) -> tuple[dict[str, StrategyEngine], dict[str, float]]:
    wanted = set(strats or ALL_STRATS)
    amt_map = load_mkt_amt_map()
    engines = _build_10cm_engines(amt_map, wanted)
    engines.update(_build_20cm_engines(amt_map, wanted))
    if "s_high_S45" in wanted:
        engines["s_high_S45"] = _build_shigh_engine(amt_map)
    return engines, amt_map
