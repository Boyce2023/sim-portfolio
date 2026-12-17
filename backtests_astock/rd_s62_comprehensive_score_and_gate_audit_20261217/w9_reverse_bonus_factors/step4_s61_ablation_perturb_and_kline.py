#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_s61_ablation_perturb_and_kline.py — S6.1 (P0 & OH3_F_Joint) + Luck-Strip + ±25% perturbation + >=12 raw K-line spot-checks."""
from __future__ import annotations

import pickle
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import CACHE_DIR, DECAY_CACHE, OUT_DIR, SFC_PQ, SIM, W1_OH_DIR, WINDOWS_5Y
from _w9_dir_b_lib import enrich_dir_b_columns
from _w9_eval_lib import compute_mtm_single, eval_pulled_in_cohort, init_s61_context, pick_strategy_slot, to_s61_rows
from _w9_step4_lib import replace_sid_in_pools, run_s61_one

for _p in (SIM / "scripts", W1_OH_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import step3_portfolio_ablation as p3  # noqa: E402
from step1_build_overhead_features import load_stock_series_with_amt  # noqa: E402

SD_L4 = 6.324420882616706


def _build_s61_df(df_s: pd.DataFrame, sid: str, mask_pass: np.ndarray, sc_arr: np.ndarray, tpl_cols: list[str]) -> tuple[pd.DataFrame, str]:
    sub = df_s.loc[mask_pass].copy()
    sub["sc_use"] = sc_arr[mask_pass]
    pk = pick_strategy_slot(sub, sid, use_score_col="sc_use")
    s61 = to_s61_rows(pk, sid, tpl_cols, score_col="sc_use")
    max_bd = str(df_s["buy_date"].max())[:10]
    return s61, max_bd


def _run_perturbation(full: pd.DataFrame, cal: list[str], c300: np.ndarray) -> pd.DataFrame:
    """±25% threshold & bonus perturbation on surviving/grey Direction A & B candidates."""
    rows: list[dict[str, Any]] = []

    def _add(sid: str, base_type: str, cand_id: str, pert_tag: str, df_s: pd.DataFrame, sc_base: np.ndarray, cond_m: np.ndarray, bon: float, g_m: np.ndarray | None = None) -> None:
        g0 = df_s["gates_active"].to_numpy(bool) if g_m is None else g_m
        thr = df_s["thr"].to_numpy(float)
        sc0 = df_s[base_type].to_numpy(float)
        pass0 = df_s["gates_active"].to_numpy(bool) & (sc0 >= thr)
        pk0 = pick_strategy_slot(df_s.loc[pass0], sid, use_score_col=base_type)
        bm0 = compute_mtm_single(pk0, cal, c300, WINDOWS_5Y)
        sc1 = sc_base + np.where(cond_m, bon, 0.0)
        pass1 = g0 & (sc1 >= thr)
        pulled = df_s.loc[pass1 & (~pass0)]
        st_pull = eval_pulled_in_cohort(pulled, df_s.loc[pass0])
        sub1 = df_s.loc[pass1].copy()
        sub1["_sc1"] = sc1[pass1]
        pk1 = pick_strategy_slot(sub1, sid, use_score_col="_sc1")
        m1 = compute_mtm_single(pk1, cal, c300, WINDOWS_5Y)
        rows.append({
            "sid": sid, "base_type": "F_Joint" if base_type == "score_oh3" else "P0",
            "candidate": cand_id, "pert_tag": pert_tag, "bonus": bon, "pull_n": len(pulled),
            "pull_IS_avg120": st_pull["IS_21_24"]["avg120%"], "pull_OOS_avg120": st_pull["OOS_25_26"]["avg120%"],
            "pull_5Y_ex2_120": st_pull["5Y"]["exTop2_avg120%"],
            "slot_IS_d_nav120%": round((m1["IS_21_24"]["nav120x"] / max(bm0["IS_21_24"]["nav120x"], 1e-8) - 1) * 100, 2),
            "slot_OOS_d_nav120%": round((m1["OOS_25_26"]["nav120x"] / max(bm0["OOS_25_26"]["nav120x"], 1e-8) - 1) * 100, 2),
            "slot_2026_d_nav120%": round((m1["2026"]["nav120x"] / max(bm0["2026"]["nav120x"], 1e-8) - 1) * 100, 2),
            "slot_5Y_d_nav120%": round((m1["5Y"]["nav120x"] / max(bm0["5Y"]["nav120x"], 1e-8) - 1) * 100, 2),
            "slot_5Y_d_ex2_120%": round((m1["5Y"]["exTop2_120x"] / max(bm0["5Y"]["exTop2_120x"], 1e-8) - 1) * 100, 2),
        })

    # 1) L1 prewave_strong_15 (±25% thr: 11.25% / 15% / 18.75%; ±25% bonus: +3.75 / +5.0 / +6.25)
    d1 = full[full["sid"] == "s_20cm_l1_lowopen"].reset_index(drop=True)
    for sc_c in ("score", "score_oh3"):
        for thr_ret, tl in [(0.1125, "thr-25%(11.25%)"), (0.15, "base(15%)"), (0.1875, "thr+25%(18.75%)")]:
            _add("s_20cm_l1_lowopen", sc_c, "A_L1_prewave15", tl, d1, d1[sc_c].to_numpy(float), d1["ret_pre20"].fillna(-9.0).to_numpy(float) >= thr_ret, 5.0)
        for bon, bl in [(3.75, "bon-25%(+3.75)"), (6.25, "bon+25%(+6.25)")]:
            _add("s_20cm_l1_lowopen", sc_c, "A_L1_prewave15", bl, d1, d1[sc_c].to_numpy(float), d1["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15, bon)
        # L1 gold_dip_25_18
        for lo_d, hi_d, tl in [(-0.275, -0.155, "band+25%"), (-0.25, -0.18, "base[-25,-18]"), (-0.225, -0.205, "band-25%")]:
            _add("s_20cm_l1_lowopen", sc_c, "A_L1_golddip", tl, d1, d1[sc_c].to_numpy(float), d1["dd20_hl"].between(lo_d, hi_d, inclusive="both").fillna(False).to_numpy(bool), 5.0)
        # L1 dP2_siph flip (+2.25 / +3.0 / +3.75 and thr on d_p2_siph < 0)
        c_siph = d1["d_p2_siph"].fillna(0.0).to_numpy(float)
        for bon, bl in [(2.25, "bon-25%(+2.25)"), (3.0, "base(+3.0)"), (3.75, "bon+25%(+3.75)")]:
            _add("s_20cm_l1_lowopen", sc_c, "B_L1_dP2_siph_flip", bl, d1, d1[sc_c].to_numpy(float) - c_siph, c_siph < 0.0, bon)

    # 2) L2 near_high_clean (±25% thr: dd20>-7.5% / -10% / -12.5%; bonus: +2.25 / +3.0 / +3.75)
    d2 = full[full["sid"] == "s_20cm_l2_inst"].reset_index(drop=True)
    for dd_t, tl in [(-0.125, "dd>-12.5%"), (-0.10, "base(dd>-10%)"), (-0.075, "dd>-7.5%")]:
        _add("s_20cm_l2_inst", "score", "A_L2_near_high", tl, d2, d2["score"].to_numpy(float), (d2["dd20_hl"].fillna(-9.0).to_numpy(float) > dd_t) & (d2["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0), 3.0)
    for bon, bl in [(2.25, "bon-25%(+2.25)"), (3.75, "bon+25%(+3.75)")]:
        _add("s_20cm_l2_inst", "score", "A_L2_near_high", bl, d2, d2["score"].to_numpy(float), (d2["dd20_hl"].fillna(-9.0).to_numpy(float) > -0.10) & (d2["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0), bon)

    # 3) 2to3 f_P3_2 flip (+3.75 / +5.0 / +6.25)
    d23 = full[full["sid"] == "s_2to3"].reset_index(drop=True)
    v_p32 = d23["f_P3_2"].fillna(0.0).to_numpy(float)
    for bon, bl in [(3.75, "bon-25%(+3.75)"), (5.0, "base(+5.0)"), (6.25, "bon+25%(+6.25)")]:
        _add("s_2to3", "score", "B_2to3_P3_2_flip", bl, d23, d23["score"].to_numpy(float) - v_p32, v_p32 < 0.0, bon)

    return pd.DataFrame(rows)


def _run_kline_spotcheck(samples: pd.DataFrame) -> pd.DataFrame:
    """Independently verify >=12 pulled-in/flipped trades directly from raw stock_flow_chip_pit.parquet + daily K-line."""
    codes = set(samples["code6"].astype(str).str.zfill(6))
    sfc = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "name", "open", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "is_zt"],
        filters=[("code6", "in", sorted(codes)), ("date", ">=", "2020-09-01")],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r.code6, r.date): r for r in sfc.itertuples(index=False)}
    zt_set = {(r.code6, r.date) for r in sfc.itertuples(index=False) if bool(r.is_zt)}
    raw_map = load_stock_series_with_amt(codes)

    out_rows: list[dict[str, Any]] = []
    for r in samples.itertuples(index=False):
        c6, bd, ws = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.ws_date)[:10]
        sr = raw_map.get(c6)
        sfc_b = sfc_lu.get((c6, bd))
        if sr is None:
            continue
        dates = sr["dates"]
        idx_ws = int(np.searchsorted(dates, ws))
        ac, ah = sr["ac"], sr["ah"]
        iz = np.array([(c6, str(d)[:10]) in zt_set for d in dates], dtype=bool)
        raw_ret20 = float(ac[idx_ws] / ac[max(0, idx_ws - 20)] - 1.0) if (idx_ws < len(dates) and dates[idx_ws] == ws and idx_ws >= 20) else np.nan
        raw_zt20 = int(np.sum(iz[max(0, idx_ws - 19) : idx_ws + 1])) if (idx_ws < len(dates) and dates[idx_ws] == ws) else -1
        lo20 = max(0, idx_ws - 19)
        hi20 = float(np.max(ah[lo20 : idx_ws + 1])) if (idx_ws < len(dates) and dates[idx_ws] == ws) else np.nan
        raw_dd20 = float(ac[idx_ws] / hi20 - 1.0) if (np.isfinite(hi20) and hi20 > 0) else np.nan
        z_idx = [k for k in range(max(0, idx_ws - 19), idx_ws + 1) if bool(iz[k])]
        raw_post_zt = float(ac[idx_ws] / ac[z_idx[-1]] - 1.0) if z_idx else np.nan
        raw_open_ret = float(sfc_b.open_ret) if sfc_b is not None else np.nan

        err_ret20 = abs(raw_ret20 - float(r.ret_pre20)) if np.isfinite(raw_ret20) and pd.notna(r.ret_pre20) else 0.0
        err_zt20 = abs(raw_zt20 - int(r.zt_cnt_pre20)) if raw_zt20 >= 0 else 0
        err_dd20 = abs(raw_dd20 - float(r.dd20_hl)) if np.isfinite(raw_dd20) and pd.notna(r.dd20_hl) else 0.0
        err_post = abs(raw_post_zt - float(r.post_zt_cum_ret_20d)) if np.isfinite(raw_post_zt) and pd.notna(r.post_zt_cum_ret_20d) else 0.0
        out_rows.append({
            "case_tag": r.case_tag, "sid": r.sid, "buy_date": bd, "ws_date": ws, "code6": c6, "name": str(getattr(r, "name", "")),
            "net_ret_120%": round(float(r.net_ret_120) * 100.0, 2),
            "pool_ret20%": round(float(r.ret_pre20) * 100.0, 2) if pd.notna(r.ret_pre20) else np.nan,
            "raw_ret20%": round(raw_ret20 * 100.0, 2) if np.isfinite(raw_ret20) else np.nan,
            "pool_zt20": int(r.zt_cnt_pre20), "raw_zt20": raw_zt20,
            "pool_dd20%": round(float(r.dd20_hl) * 100.0, 2) if pd.notna(r.dd20_hl) else np.nan,
            "raw_dd20%": round(raw_dd20 * 100.0, 2) if np.isfinite(raw_dd20) else np.nan,
            "pool_postzt20%": round(float(r.post_zt_cum_ret_20d) * 100.0, 2) if pd.notna(r.post_zt_cum_ret_20d) else np.nan,
            "raw_postzt20%": round(raw_post_zt * 100.0, 2) if np.isfinite(raw_post_zt) else np.nan,
            "raw_open_ret%": round(raw_open_ret * 100.0, 2) if np.isfinite(raw_open_ret) else np.nan,
            "max_err": round(float(max(err_ret20, err_zt20, err_dd20, err_post)), 6),
        })
    return pd.DataFrame(out_rows)


def main() -> None:
    t0 = time.time()
    full = enrich_dir_b_columns(pd.read_parquet(CACHE_DIR / "w9_full_pools.parquet"))
    meta = pickle.load(open(DECAY_CACHE / "meta_cal.pkl", "rb"))
    cal, c300 = meta["cal_5y"], meta["c300"]

    pert_df = _run_perturbation(full, cal, c300)
    pert_df.to_csv(OUT_DIR / "w9_perturbation.csv", index=False)
    print(f"[Perturbation DONE in {time.time()-t0:.1f}s | rows={len(pert_df)}]", flush=True)

    ctx = init_s61_context()
    extra_codes = set(full["code6"].astype(str).str.zfill(6))
    stk_map = p3.load_universal_stk_map(ctx["all_codes"] | extra_codes, min_date="2021-01-01")
    tpl_cols = ctx["tpl_cols"]

    # Build S6.1 baselines per strategy (P0 & OH3)
    by_sid = {s: full[full["sid"] == s].reset_index(drop=True) for s in full["sid"].unique()}
    base_rep_p0: dict[str, tuple[pd.DataFrame, str]] = {}
    base_rep_oh3: dict[str, tuple[pd.DataFrame, str]] = {}
    for s, ds in by_sid.items():
        g0 = ds["gates_active"].to_numpy(bool)
        thr = ds["thr"].to_numpy(float)
        base_rep_p0[s] = _build_s61_df(ds, s, g0 & (ds["score"].to_numpy(float) >= thr), ds["score"].to_numpy(float), tpl_cols)
        sc_c = "score_oh3" if s in ("s_1to2", "s_3to4", "s_20cm_l1_lowopen") else "score"
        base_rep_oh3[s] = _build_s61_df(ds, s, g0 & (ds[sc_c].to_numpy(float) >= thr), ds[sc_c].to_numpy(float), tpl_cols)

    def _var_rep(sid: str, sc_col: str, bonus_fn, gate_fn=None) -> tuple[pd.DataFrame, str]:
        ds = by_sid[sid]
        g_m = ds["gates_active"].to_numpy(bool) if gate_fn is None else gate_fn(ds)
        sc_v = bonus_fn(ds, ds[sc_col].to_numpy(float))
        return _build_s61_df(ds, sid, g_m & (sc_v >= ds["thr"].to_numpy(float)), sc_v, tpl_cols)

    # Run S6.1 jobs grouped cleanly by (base_lbl, ref_tag)
    all_rows, all_diffs = [], []
    for base_lbl, apply_oh3, sc_map, br_map in [
        ("P0", False, {s: "score" for s in by_sid}, base_rep_p0),
        ("F_Joint", True, {s: ("score_oh3" if s in ("s_1to2", "s_3to4", "s_20cm_l1_lowopen") else "score") for s in by_sid}, base_rep_oh3),
    ]:
        # True portfolio reference & strategy rebuilt references
        jobs: list[tuple[str, str, dict[str, tuple[pd.DataFrame, str]]]] = [("00_ORIG_BASE", "", {})]
        for s in ("s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_1to2", "s_2to3", "s_3to4", "s_4to5"):
            jobs.append((f"Base_{s}", f"Base_{s}", {s: br_map[s]}))

        # Direction A finalists + representative negatives
        l1_c = sc_map["s_20cm_l1_lowopen"]
        jobs += [
            ("A_L1_prewave15_b3", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s + np.where(d["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15, 3.0, 0.0))}),
            ("A_L1_prewave15_b5", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s + np.where(d["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15, 5.0, 0.0))}),
            ("A_L1_prewave15_b8", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s + np.where(d["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15, 8.0, 0.0))}),
            ("A_L1_prewave15_rerank", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: np.where((s >= d["thr"].to_numpy(float)) & (d["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15), s + 5.0, s))}),
            ("A_L1_golddip_b5", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s + np.where(d["dd20_hl"].between(-0.25, -0.18, inclusive="both").fillna(False).to_numpy(bool), 5.0, 0.0))}),
            ("A_L1_pre20zt_pb_b5", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s + np.where((d["zt_cnt_pre20"].fillna(0).to_numpy(float) >= 1) & (d["post_zt_cum_ret_20d"].fillna(9.0).to_numpy(float) <= 0.0), 5.0, 0.0))}),
            ("A_L1_clean_low_b3", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s + np.where((d["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0) & d["ret_pre20"].between(-0.15, 0.10, inclusive="both").fillna(False).to_numpy(bool), 3.0, 0.0))}),
            ("A_L2_near_high_b3", "Base_s_20cm_l2_inst", {"s_20cm_l2_inst": _var_rep("s_20cm_l2_inst", "score", lambda d, s: s + np.where((d["dd20_hl"].fillna(-9.0).to_numpy(float) > -0.10) & (d["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0), 3.0, 0.0))}),
            ("A_3to4_golddip_b8", "Base_s_3to4", {"s_3to4": _var_rep("s_3to4", sc_map["s_3to4"], lambda d, s: s + np.where(d["dd20_hl"].between(-0.25, -0.18, inclusive="both").fillna(False).to_numpy(bool), 8.0, 0.0))}),
            ("A_1to2_pre20zt_pb_b25_NEG", "Base_s_1to2", {"s_1to2": _var_rep("s_1to2", sc_map["s_1to2"], lambda d, s: s + np.where((d["zt_cnt_pre20"].fillna(0).to_numpy(float) >= 1) & (d["post_zt_cum_ret_20d"].fillna(9.0).to_numpy(float) <= 0.0), 25.0, 0.0))}),
            ("A_3to4_near_high_b8_NEG", "Base_s_3to4", {"s_3to4": _var_rep("s_3to4", sc_map["s_3to4"], lambda d, s: s + np.where((d["dd20_hl"].fillna(-9.0).to_numpy(float) > -0.10) & (d["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0), 8.0, 0.0))}),
            ("A_4to5_pre20zt_pb_b8_NEG", "Base_s_4to5", {"s_4to5": _var_rep("s_4to5", "score", lambda d, s: s + np.where((d["zt_cnt_pre20"].fillna(0).to_numpy(float) >= 1) & (d["post_zt_cum_ret_20d"].fillna(9.0).to_numpy(float) <= 0.0), 8.0, 0.0))}),
            # Direction B: Zero vs Sign-Flip side-by-side
            ("B_L1_dP2_siph_zero", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s - d["d_p2_siph"].fillna(0.0).to_numpy(float))}),
            ("B_L1_dP2_siph_flip_+3", "Base_s_20cm_l1_lowopen", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s - d["d_p2_siph"].fillna(0.0).to_numpy(float) + np.where(d["d_p2_siph"].fillna(0.0).to_numpy(float) < 0.0, 3.0, 0.0))}),
            ("B_2to3_P3_2_zero", "Base_s_2to3", {"s_2to3": _var_rep("s_2to3", "score", lambda d, s: s - d["f_P3_2"].fillna(0.0).to_numpy(float))}),
            ("B_2to3_P3_2_flip_+5", "Base_s_2to3", {"s_2to3": _var_rep("s_2to3", "score", lambda d, s: s - d["f_P3_2"].fillna(0.0).to_numpy(float) + np.where(d["f_P3_2"].fillna(0.0).to_numpy(float) < 0.0, 5.0, 0.0))}),
            ("B_4to5_quantsell_zero", "Base_s_4to5", {"s_4to5": _var_rep("s_4to5", "score", lambda d, s: s - d["f45_lhb_quant_sell_s45"].fillna(0.0).to_numpy(float))}),
            ("B_4to5_quantsell_flip_+5", "Base_s_4to5", {"s_4to5": _var_rep("s_4to5", "score", lambda d, s: s - d["f45_lhb_quant_sell_s45"].fillna(0.0).to_numpy(float) + np.where(d["f45_lhb_quant_sell_s45"].fillna(0.0).to_numpy(float) < 0.0, 5.0, 0.0))}),
            ("B_L4_F03_dist3_zero", "Base_s_20cm_l4_v11", {"s_20cm_l4_v11": _var_rep("s_20cm_l4_v11", "score", lambda d, s: s - d["f_dist3"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0)}),
            ("B_L4_F03_dist3_flip_+6", "Base_s_20cm_l4_v11", {"s_20cm_l4_v11": _var_rep("s_20cm_l4_v11", "score", lambda d, s: s - d["f_dist3"].fillna(0.0).to_numpy(float) / SD_L4 * 10.0 + np.where(d["f_dist3"].fillna(0.0).to_numpy(float) == 0.0, 6.0, 0.0))}),
            ("B_L4_F061_nonmrg_off", "Base_s_20cm_l4_v11", {"s_20cm_l4_v11": _var_rep("s_20cm_l4_v11", "score", lambda d, s: s, gate_fn=lambda d: d["gates_active"].to_numpy(bool) | (d["gate_a1_a4"].fillna(False).to_numpy(bool) & (d["sw2_max_stk"].fillna(9).to_numpy(float) < 4) & (d["mkt_ice_3d_max"].fillna(9).to_numpy(float) < 3) & (~d["is_ov_veto"].fillna(True).to_numpy(bool)) & (~d["b2_veto"].fillna(True).to_numpy(bool)) & (~d["margin_elig"].fillna(True).to_numpy(bool))))}),
            ("B_L4_F061_nonmrg_flip_+3", "Base_s_20cm_l4_v11", {"s_20cm_l4_v11": _var_rep("s_20cm_l4_v11", "score", lambda d, s: np.where(~d["margin_elig"].fillna(True).to_numpy(bool), s + 3.0, s), gate_fn=lambda d: d["gates_active"].to_numpy(bool) | (d["gate_a1_a4"].fillna(False).to_numpy(bool) & (d["sw2_max_stk"].fillna(9).to_numpy(float) < 4) & (d["mkt_ice_3d_max"].fillna(9).to_numpy(float) < 3) & (~d["is_ov_veto"].fillna(True).to_numpy(bool)) & (~d["b2_veto"].fillna(True).to_numpy(bool)) & (~d["margin_elig"].fillna(True).to_numpy(bool))))}),
            ("B_3to4_tox_impair_b8_NEG", "Base_s_3to4", {"s_3to4": _var_rep("s_3to4", sc_map["s_3to4"], lambda d, s: s + np.where(d["tox_impair_forecast"].fillna(False).to_numpy(bool) & (~d["tox_true_evil"].fillna(False).to_numpy(bool)), 8.0, 0.0))}),
            # Joint combos
            ("JOINT_L1_prewave15_plus_dP2flip3", "00_ORIG_BASE", {"s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s - d["d_p2_siph"].fillna(0.0).to_numpy(float) + np.where(d["d_p2_siph"].fillna(0.0).to_numpy(float) < 0.0, 3.0, 0.0) + np.where(d["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15, 5.0, 0.0))}),
            ("JOINT_L1_prewave15_plus_L2_nh3", "00_ORIG_BASE", {
                "s_20cm_l1_lowopen": _var_rep("s_20cm_l1_lowopen", l1_c, lambda d, s: s + np.where(d["ret_pre20"].fillna(-9.0).to_numpy(float) >= 0.15, 5.0, 0.0)),
                "s_20cm_l2_inst": _var_rep("s_20cm_l2_inst", "score", lambda d, s: s + np.where((d["dd20_hl"].fillna(-9.0).to_numpy(float) > -0.10) & (d["zt_cnt_pre20"].fillna(9).to_numpy(float) == 0), 3.0, 0.0)),
            }),
        ]
        refs: dict[str, dict[str, Any]] = {}
        for tag, ref_tag, reps in jobs:
            v2f, v3f, vef = replace_sid_in_pools(ctx, reps, apply_oh3=apply_oh3)
            r_list, d_list, pack = run_s61_one(ctx, tag, base_lbl, v2f, v3f, vef, stk_map, refs.get(ref_tag) if ref_tag and tag != ref_tag else None)
            if not ref_tag or tag == ref_tag:
                refs[tag] = pack
            all_rows.extend(r_list)
            all_diffs.extend(d_list)
            m3 = next(x for x in r_list if x["window"] == "M3_OOS")
            y5 = next(x for x in r_list if x["window"] == "5Y")
            print(f"[{base_lbl:7s} | {tag:30s}] M3={m3['nav_120x']:8.1f}x(casc={m3['casc_120x']:8.1f}x) | 5Y={y5['nav_120x']:10.2e}(casc={y5['casc_120x']:10.2e})", flush=True)

    pd.DataFrame(all_rows).to_csv(OUT_DIR / "w9_s61_portfolio_ablation.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(OUT_DIR / "w9_s61_trade_diffs.csv", index=False)

    # Raw K-line spot-checks (>=14 pulled-in / flipped stocks across L1, L2, 2to3, 3to4, 1to2)
    d1, d2, d23, d34, d12 = by_sid["s_20cm_l1_lowopen"], by_sid["s_20cm_l2_inst"], by_sid["s_2to3"], by_sid["s_3to4"], by_sid["s_1to2"]
    picks = [
        ("L1_prewave15_pull", d1[d1["gates_active"] & (d1["score_oh3"] < d1["thr"]) & ((d1["score_oh3"] + 5.0) >= d1["thr"]) & (d1["ret_pre20"].fillna(-9.0) >= 0.15)].head(4)),
        ("L1_golddip_pull", d1[d1["gates_active"] & (d1["score_oh3"] < d1["thr"]) & ((d1["score_oh3"] + 5.0) >= d1["thr"]) & d1["dd20_hl"].between(-0.25, -0.18, inclusive="both").fillna(False)].head(2)),
        ("L2_near_high_pull", d2[d2["gates_active"] & (d2["score"] < d2["thr"]) & ((d2["score"] + 3.0) >= d2["thr"]) & (d2["dd20_hl"].fillna(-9.0) > -0.10) & (d2["zt_cnt_pre20"].fillna(9) == 0)].head(3)),
        ("2to3_P3_2_flip", d23[d23["gates_active"] & (d23["score"] < d23["thr"]) & ((d23["score"] - d23["f_P3_2"].fillna(0.0) + 5.0) >= d23["thr"]) & (d23["f_P3_2"].fillna(0.0) < 0.0)].head(2)),
        ("3to4_near_high_pull_NEG", d34[d34["gates_active"] & (d34["score_oh3"] < d34["thr"]) & ((d34["score_oh3"] + 8.0) >= d34["thr"]) & (d34["dd20_hl"].fillna(-9.0) > -0.10) & (d34["zt_cnt_pre20"].fillna(9) == 0)].head(2)),
        ("1to2_pre20zt_pb_NEG", d12[d12["gates_active"] & (d12["score_oh3"] < d12["thr"]) & ((d12["score_oh3"] + 25.0) >= d12["thr"]) & (d12["zt_cnt_pre20"].fillna(0) >= 1) & (d12["post_zt_cum_ret_20d"].fillna(9.0) <= 0.0)].head(3)),
    ]
    samp_parts = []
    for ctag, dfp in picks:
        if not dfp.empty:
            t = dfp.copy()
            t["case_tag"] = ctag
            samp_parts.append(t)
    kdf = _run_kline_spotcheck(pd.concat(samp_parts, ignore_index=True))
    kdf.to_csv(OUT_DIR / "w9_kline_spotcheck.csv", index=False)
    print(f"[Step 4 ALL DONE in {time.time()-t0:.1f}s | s61_rows={len(all_rows)} | kline_checks={len(kdf)} | max_err={kdf['max_err'].max():.6f}]", flush=True)


if __name__ == "__main__":
    main()
