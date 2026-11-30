#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_f6_sector.py: 34 Small-Beta Sub-Industry (SW2/SW3) Aggregation & Resonance factors (Streaming RSS < 950MB)."""
from __future__ import annotations
import os, sys, gc, json, time, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import get_eval_slice, within_sw_rank_pct, register_factors, check_mem

def _agg_sector(mat_e: np.ndarray, sw_e: np.ndarray, trad_e: np.ndarray, unk: int, min_p: int, agg: str = "mean") -> np.ndarray:
    T_e, N = mat_e.shape
    out = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        cols = np.flatnonzero(trad_e[t] & np.isfinite(mat_e[t]) & (sw_e[t] != unk))
        if len(cols) < min_p: continue
        s = pd.Series(mat_e[t, cols]).groupby(sw_e[t, cols])
        g_map = s.agg(agg); c_map = s.count(); valid_g = g_map[c_map >= min_p]
        if valid_g.empty: continue
        lut = np.full(int(sw_e[t].max()) + 1, np.nan, dtype=np.float32)
        for gid, val in valid_g.items(): lut[int(gid)] = float(val)
        out[t] = lut[sw_e[t]]
    return out

def _sector_combo_and_top15(mats: list[np.ndarray], sw_e: np.ndarray, trad_e: np.ndarray, unk: int):
    T_e, N = sw_e.shape
    combo = np.full((T_e, N), np.nan, dtype=np.float32)
    top15 = np.full((T_e, N), np.nan, dtype=np.float32)
    for t in range(T_e):
        g_all = sw_e[t]; act_t = trad_e[t] & (g_all != unk)
        if act_t.sum() < 20: continue
        g_act = g_all[act_t]; u_g = np.unique(g_act)
        if len(u_g) < 6: continue
        sr, sw = np.zeros(len(u_g)), np.zeros(len(u_g))
        for m in mats:
            s_val = pd.Series(m[t, act_t]).groupby(g_act).first().reindex(u_g).to_numpy(np.float64)
            ok = np.isfinite(s_val)
            if ok.sum() >= 6:
                sr[ok] += rankdata(s_val[ok], method="average") / float(ok.sum()); sw[ok] += 1.0
        ok_s = sw >= 3.0
        if ok_s.sum() < 6: continue
        sc = np.full(len(u_g), np.nan); sc[ok_s] = sr[ok_s] / sw[ok_s]
        q85 = np.nanpercentile(sc[ok_s], 85.0)
        mx = int(g_all.max()) + 1
        lc = np.full(mx, np.nan, dtype=np.float32); lt = np.full(mx, np.nan, dtype=np.float32)
        for gid, v in zip(u_g, sc):
            if np.isfinite(v): lc[int(gid)] = v; lt[int(gid)] = 1.0 if v >= q85 else 0.0
        combo[t] = lc[g_all]; top15[t] = lt[g_all]
    return combo, top15

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    args = ap.parse_args()
    t0, mdir = time.time(), args.mmap_dir
    rdir, fdir = f"{mdir}/raw", f"{mdir}/factors"
    dates_all, _, codes, i0, T_all, T_e = get_eval_slice(mdir)
    trad_e = np.load(f"{rdir}/tradable_T.npy", mmap_mode="r")[i0:].copy()
    sw2_e = np.load(f"{rdir}/sw_l2.npy", mmap_mode="r")[i0:].copy()
    sw3_e = np.load(f"{rdir}/sw_l3.npy", mmap_mode="r")[i0:].copy()
    with open(f"{rdir}/sw_vocab.json", encoding="utf-8") as f: vocab = json.load(f)
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    items = []
    def _save(k, arr):
        np.save(f"{fdir}/{k}.npy", np.asarray(arr, dtype=np.float32))
        items.append({"factor": k, "kind": "small_beta_sector"})

    specs = [
        ("rev_accel_mean", "f1_rev_accel_qoq", "mean"),
        ("gm_chg_qoq_mean", "f1_gm_chg_qoq", "mean"),
        ("cl_yoy_med", "f1_cl_yoy", "median"),
        ("capex_slope_mean", "f1_capex_slope_4q", "mean"),
        ("fund_yoy_mean", "f3_fund_cnt_yoy_logchg", "mean"),
        ("fund_hp_yoy_mean", "f3_fund_hp_yoy_diff", "mean"),
        ("rzjme_20d_mean", "f4_rzjme_20d_fmv", "mean"),
        ("rzjme_5d_mean", "f4_rzjme_5d_fmv", "mean"),
        ("pre_pos_rate_60d", "f5_pre_pos_60d", "mean"),
    ]
    for lvl, sw_e, unk, mp in [("sw2", sw2_e, unk2, 4), ("sw3", sw3_e, unk3, 3)]:
        for s_name, src_fn, agg in specs:
            src = np.load(f"{fdir}/{src_fn}.npy")
            _save(f"f6_{lvl}_{s_name}", _agg_sector(src, sw_e, trad_e, unk, mp, agg)); del src
        pnet = np.load(f"{fdir}/f5_pre_pos_60d.npy") + np.load(f"{fdir}/f5_pre_neg_60d_neg.npy")
        _save(f"f6_{lvl}_pre_net_rate_60d", _agg_sector(pnet, sw_e, trad_e, unk, mp, "mean")); del pnet; gc.collect()

        combo_inputs = [np.load(f"{fdir}/f6_{lvl}_{k}.npy") for k in ["rev_accel_mean", "gm_chg_qoq_mean", "cl_yoy_med", "fund_yoy_mean", "rzjme_20d_mean", "pre_net_rate_60d"]]
        combo, top15 = _sector_combo_and_top15(combo_inputs, sw_e, trad_e, unk)
        del combo_inputs; gc.collect()
        _save(f"f6_{lvl}_prosperity_combo", combo); _save(f"f6_{lvl}_top15pct_resonance", top15); del top15

        for tag, s_fn, neg in [("gm", "f1_gm_chg_qoq", False), ("peg", "f2_peg_g3_inv", False), ("fund", "f3_fund_cnt_yoy_logchg", False), ("rz", "f4_rzjme_20d_fmv", False)]:
            s_arr = np.load(f"{fdir}/{s_fn}.npy")
            _save(f"f6_{lvl}_combo_x_stock_{tag}", combo * within_sw_rank_pct(s_arr, sw_e, trad_e, unk, mp)); del s_arr
        ret20 = np.load(f"{rdir}/ret_20d.npy", mmap_mode="r")[i0:]
        _save(f"f6_{lvl}_combo_x_lag20", combo * within_sw_rank_pct(-ret20, sw_e, trad_e, unk, mp))
        del ret20, combo; gc.collect()

    register_factors(f"{mdir}/factor_manifest.json", "F6_SmallBeta_SectorAgg", items)
    check_mem("gen_f6_sector")
    print(f"[F6 DONE] count={len(items)}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
