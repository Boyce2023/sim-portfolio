#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_p6_export_s2.py
Subprocess worker: exports S2_ROT2 (F7_CTRL_F5_REVERSE, T100/T101/T102),
S2_ROT1 (F7_CTRL_PURE_STOCK, T91), and S2_V21 (F0_V21_BE17, T95) daily signal parquets
+ macro flags strictly <= cutoff_date. Peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _p6_common as p6  # noqa: E402

V2_ROOT = p6.V2_ROOT
for _p in (
    str(V2_ROOT / "v3_part5_s2_softscore_funnel_overhaul"),
    str(V2_ROOT / "v3_part2_ranking_instgap_opt"),
    str(V2_ROOT / "s2_rotation_card_v21"),
    str(V2_ROOT / "s2_rotation_card"),
    str(V2_ROOT.parent / "astock_beta_v1/common"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _part5_common as p5  # noqa: E402
import _part5_m23_worker as m23  # noqa: E402
import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import s2_v21_engine as e21  # noqa: E402


def _build_day_table_s2(nf_dir: Path, extra_dir: Path, cutoff_date: str) -> tuple[dict, dict[int, pd.DataFrame]]:
    """Build exact Part 5 day_dfs for active g1c & rebound_ok days using streaming mmaps (RSS < 1.3 GB)."""
    env = p5.load_s2_part5_env(nf_dir, extra_dir, cutoff_date=cutoff_date)
    masks = p5.build_hard_masks(env)
    T, K2, unk2 = env["T"], env["K2"], env["unk2"]
    active_ts = [int(t) for t in np.flatnonzero(env["g1c"] & env["rebound_ok"]) if int(t) + 1 < T]

    ts_list, j_list = [], []
    for ts in active_ts:
        cjs = np.flatnonzero(masks["elig"][ts])
        if len(cjs) == 0:
            continue
        ts_list.append(np.full(len(cjs), ts, dtype=np.int32))
        j_list.append(cjs.astype(np.int32))
    ts_arr = np.concatenate(ts_list)
    j_arr = np.concatenate(j_list)
    n_obs = len(ts_arr)
    del ts_list, j_list

    g2_arr = np.asarray(env["sw2"][ts_arr, j_arr], dtype=np.int32)
    ok2 = (g2_arr >= 0) & (g2_arr < K2) & (g2_arr != unk2)

    def _k2_map(arr_k2: np.ndarray, def_v: float = np.nan) -> np.ndarray:
        out = np.full(n_obs, def_v, dtype=np.float32)
        out[ok2] = arr_k2[ts_arr[ok2], g2_arr[ok2]]
        return out

    ac_v = np.asarray(env["ac"][ts_arr, j_arr], np.float32)
    m20_v = np.asarray(env["ma20"][ts_arr, j_arr], np.float32)
    m60_v = np.asarray(env["ma60"][ts_arr, j_arr], np.float32)
    ab20 = ac_v > m20_v
    m20_lt_m60 = m20_v < m60_v
    p180 = np.asarray(env["pos180"][ts_arr, j_arr], np.float32)
    dd60 = np.asarray(env["dd60"][ts_arr, j_arr], np.float32)
    dd120 = np.asarray(env["dd120"][ts_arr, j_arr], np.float32)
    hl = np.asarray(env["h_lead"][ts_arr, j_arr], np.float32)
    r1 = np.asarray(env["r1"][ts_arr, j_arr], np.float32)
    sw2_r1 = np.asarray(env["sw2_r1"][ts_arr, j_arr], np.float32)
    amtr20 = np.asarray(env["amtr20"][ts_arr, j_arr], np.float32)
    is_20cm = np.asarray(env["is_20cm"][j_arr], bool)

    secA = np.zeros(n_obs, dtype=bool); secA[ok2] = env["k2_scenA"][ts_arr[ok2], g2_arr[ok2]]
    secB = np.zeros(n_obs, dtype=bool); secB[ok2] = env["k2_scenB"][ts_arr[ok2], g2_arr[ok2]]

    cols = {
        "ts": ts_arr, "j": j_arr,
        "in_fnl_v21": masks["fnl_v21"][ts_arr, j_arr],
        "ac_gt_ma20": ab20, "pos180": p180,
        "r1": r1, "r20": np.asarray(env["r20"][ts_arr, j_arr], np.float32),
        "amtr20": amtr20, "upsh1": np.asarray(env["upsh1"][ts_arr, j_arr], np.float32),
        "sw2_el": np.asarray(env["sw2_el"][ts_arr, j_arr], np.float32),
        "h_lead": hl,
        "sw2_streak": np.asarray(env["sw2_streak"][ts_arr, j_arr], np.float32),
        "sw2_sh5": np.asarray(env["sw2_sh5"][ts_arr, j_arr], np.float32),
        "sw2_d5": np.asarray(env["sw2_d5"][ts_arr, j_arr], np.float32),
        "sw2_zt5": np.asarray(env["sw2_zt5"][ts_arr, j_arr], np.float32),
        "k2_rk_native": np.full(n_obs, 999, dtype=np.int16),
        "k2_rk_native_cap": np.full(n_obs, 999, dtype=np.int16),
        "k2_rk_t5_r20": np.full(n_obs, 999, dtype=np.int16),
        "k2_rk_t5_r20_n5": np.full(n_obs, 999, dtype=np.int16),
        "k2_ew_r3": _k2_map(env["k2_ew_r3"]),
        "k2_ew_r5": _k2_map(env["k2_ew_r5"]),
        "k2_ew_r20": _k2_map(env["k2_ew_r20"]),
        "k2_dd40_min10": _k2_map(env["k2_dd40_min10"]),
        "k2_sh_ratio": _k2_map(env["k2_sh_ratio"], 1.0),
    }
    del masks

    meta_save = {
        "dates": env["dates"].copy(), "tickers": env["tickers"].copy(), "codes": env["codes"].copy(),
        "sw2": np.array(env["sw2"], dtype=np.int32), "sw2_names": list(env["sw2_names"]),
        "g1c": env["g1c"].copy(), "rebound_ok": env["rebound_ok"].copy(),
        "c3o": env["c3o"].copy(), "c3c": env["c3c"].copy(),
    }
    i0_sl, i_end_sl = env["i0"], env["i_end"]
    c21.close_s2_v21_env(env)
    xq_5v60 = np.load(nf_dir / "xq_surge_5v60.npy", mmap_mode="r")[i0_sl:i_end_sl][ts_arr, j_arr].astype(np.float32)

    def _get_col(fn: str, is_ex: bool) -> np.ndarray:
        with s2e._stream_npy(env, fn, is_extra=is_ex) as mm:
            return np.asarray(mm[ts_arr, j_arr], np.float32)

    brk180 = _get_col("brk180_raw.npy", True)
    amt20v60 = _get_col("amt20v60.npy", False)
    br_fc = _get_col("br_fc_30d.npy", True)
    br_acc = _get_col("f_br_cov_accel.npy", False)
    fh_sq = _get_col("f_fh_sweet_qoq.npy", False)
    pm_nf = _get_col("f_pm_newface_anti_old.npy", False)
    rk_wave = _get_col("rk_wave_tier_w25.npy", True)
    rk_20cm = _get_col("rk_20cm_elastic.npy", True)
    xq_rk = _get_col("rk_xq_surge.npy", True)
    gb_rk = _get_col("rk_gb_euph.npy", True)
    lh_rk = _get_col("rk_lhb_lhasa_20d.npy", True)
    hmz = _get_col("f_heat_mainline_z120.npy", False)
    pm_prev4q = _get_col("pm_prev4q_max.npy", False)
    fh_cnt = _get_col("fh_cnt.npy", False)
    in_r60 = _get_col("f_intra_sw2_r60.npy", False)
    in_r3 = _get_col("f_intra_sw2_r3.npy", False)
    sw2_dd60 = _get_col("f_sw2_dd60.npy", False)
    sw2_lcnt_f = _get_col("f_sw2_liq_cnt.npy", False)

    sA_f = ab20 & np.isfinite(p180) & (p180 >= 0.48) & (p180 <= 0.90) & (secA | (in_r60 >= 0.70) | (sw2_dd60 <= -0.04))
    b_inst = (fh_sq >= 0.60) | (pm_nf >= 1.0) | (br_fc >= 1) | (hl >= 0.25)
    sB_f = (~sA_f) & m20_lt_m60 & ((dd60 <= -0.20) | (dd120 <= -0.30)) & (pm_prev4q <= 2) & (fh_cnt <= 60) & (secB | (in_r3 >= 0.65)) & b_inst

    r1_pt = np.zeros(n_obs, dtype=np.int8)
    r1_pt[ab20 & (p180 >= 0.45) & (p180 < 0.55)] = 4
    r1_pt[ab20 & (p180 >= 0.55) & (p180 <= 0.88)] = 8
    r1_pt[p180 > 0.92] = -6
    r1_pt[sB_f] = 5

    r2_pt = np.zeros(n_obs, dtype=np.int8)
    r2_pt[brk180 >= 0.86] = 3
    r2_pt[brk180 >= 0.92] = 6
    r2_pt[amt20v60 >= 1.55] += 4

    outp = r1 - sw2_r1
    r3_pt = np.zeros(n_obs, dtype=np.int8)
    r3_pt[(r1 >= 0.02) & (outp >= 0.01) & (amtr20 >= 1.1)] = 3
    r3_pt[(r1 >= 0.04) & (outp >= 0.015) & (amtr20 >= 1.2)] = 6
    r3_pt[is_20cm & (r1 >= 0.06) & (amtr20 >= 1.3)] = 10

    r4_pt = np.zeros(n_obs, dtype=np.int8)
    r4_pt[np.isfinite(br_acc) & (br_acc >= 1.5)] = 4
    r4_pt[br_fc >= 1] = 8
    r4_pt[br_fc >= 2] = 12

    r5_pt = np.zeros(n_obs, dtype=np.int8)
    r5_pt[fh_sq >= 0.50] = 2
    r5_pt[fh_sq >= 0.78] = 6
    r5_pt[fh_sq >= 0.95] = 10
    r5_pt[pm_nf >= 1.0] += 4

    r6_pt = np.zeros(n_obs, dtype=np.int8)
    r6_pt[sw2_lcnt_f >= 132] = 4
    r6_pt[sw2_lcnt_f >= 185] = 8
    r6_pt[(sw2_dd60 <= -0.05) & (cols["sw2_d5"] >= 0.65)] += 5

    r7_pt = np.zeros(n_obs, dtype=np.int8)
    fin_h = np.isfinite(hl)
    r7_pt[fin_h & (hl < 0.0)] = -4
    r7_pt[fin_h & (hl < -0.50)] = -8
    r7_pt[fin_h & (hl >= 0.30)] = 5
    r7_pt[fin_h & (hl >= 0.90)] = 8
    mw = rk_wave >= 0.90
    r7_pt[(~mw) & (rk_20cm >= 0.90)] += 4
    r7_pt[mw] += 5

    r8_pt = np.zeros(n_obs, dtype=np.int8)
    r8_pt[sA_f] = 6
    r8_pt[sB_f] = 4

    r9_pt = np.zeros(n_obs, dtype=np.int8)
    r9_pt[np.isfinite(xq_rk) & (xq_rk >= 0.4900)] = -6
    r9_pt[(np.isfinite(xq_rk) & (xq_rk >= 0.4929)) | (xq_5v60 > 0.0)] = -14
    d_gb = np.zeros(n_obs, dtype=np.int8)
    d_gb[np.isfinite(gb_rk) & (gb_rk >= 0.789)] = -5
    d_gb[np.isfinite(gb_rk) & (gb_rk >= 0.869)] = -10
    r9_pt = (r9_pt + d_gb).astype(np.int8)

    r10_pt = np.zeros(n_obs, dtype=np.int8)
    r10_pt[np.isfinite(lh_rk) & (lh_rk >= 0.468)] = -5
    r10_pt[np.isfinite(lh_rk) & (lh_rk >= 0.882)] = -10
    r10_pt[(p180 >= 0.70) & (amtr20 >= 2.2) & (cols["upsh1"] >= 0.35) & (r1 < 0)] += -14

    stk = cols["sw2_streak"]
    r11_pt = np.zeros(n_obs, dtype=np.int8)
    r11_pt[stk >= 1] = -6
    r11_pt[stk >= 3] = -12
    r11_pt[cols["sw2_sh5"] >= 0.052] += -5
    r11_pt[cols["sw2_zt5"] >= 0.035] += -4
    d_hm = np.zeros(n_obs, dtype=np.int8)
    d_hm[hmz >= 2.5] = -4
    d_hm[hmz >= 3.5] = -8
    r11_pt = (r11_pt + d_hm).astype(np.int8)

    r12_pt = np.zeros(n_obs, dtype=np.int8)
    r12_pt[(pm_prev4q >= 2) | (fh_cnt >= 150)] = -4
    r12_pt[(pm_prev4q >= 3) | (fh_cnt >= 265)] = -10

    cols.update({
        "rk_wave": rk_wave, "rk_20cm": rk_20cm,
        "pm_prev4q": pm_prev4q, "fh_cnt": fh_cnt,
        "sA_f": sA_f, "sB_f": sB_f,
        "R2_brk_vol": r2_pt, "R3_ignite": r3_pt, "R5_fund": r5_pt,
        "score_v21": (
            e21.BASE_SCORE
            + r1_pt.astype(np.int16) + r2_pt + r3_pt + r4_pt + r5_pt + r6_pt
            + r7_pt + r8_pt + r9_pt + r10_pt + r11_pt + r12_pt
        ),
        "tie_v21": (cols["sw2_el"] + 0.1 * np.clip(np.nan_to_num(hl, nan=0.0), -1.0, 2.0)).astype(np.float32),
    })
    df_all = pd.DataFrame(cols)
    day_dfs = {int(ts_k): grp.reset_index(drop=True) for ts_k, grp in df_all.groupby("ts", sort=False)}
    del df_all, cols, env
    gc.collect()
    return meta_save, day_dfs


def export_s2(out_dir: Path, cutoff_date: str, use_trunc: bool) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ex = out_dir / "_tmp_s2_extra"
    if use_trunc:
        nf_dir = p6.CACHE_NF_TRUNC
        if tmp_ex.exists():
            shutil.rmtree(tmp_ex)
        c21.build_v21_trunc_caches(nf_dir, tmp_ex, cutoff_date=cutoff_date)
        extra_dir = tmp_ex
    else:
        nf_dir = p6.CACHE_NF_FULL
        extra_dir = p5.S2_EXTRA_FULL

    meta_s, day_dfs = _build_day_table_s2(nf_dir, extra_dir, cutoff_date)
    if use_trunc and tmp_ex.exists():
        shutil.rmtree(tmp_ex, ignore_errors=True)

    pit_names = p6.load_pit_names(cutoff_date)
    dates = meta_s["dates"]
    tickers = meta_s["tickers"]
    codes = meta_s["codes"]
    sw2_m = meta_s["sw2"]
    sw2_names = meta_s["sw2_names"]

    variants = [
        ("S2_ROT2", "F7_CUSTOM", {"use_rot_gate": True, "builder": m23._make_minimal_builder("F5_REVERSE", 0)}, 100, 101),
        ("S2_ROT1", "F7_CUSTOM", {"use_rot_gate": True, "builder": m23._make_minimal_builder("NONE", 0)}, 91, 91),
        ("S2_V21", "F0_V21", {}, 95, 95),
    ]

    for vid, cfg, p_d, min_export_thr, nominal_thr in variants:
        rows = []
        for ts in sorted(day_dfs):
            df_d = day_dfs[ts]
            if df_d.empty:
                continue
            df_s = p5.score_and_filter_day(df_d, bool(meta_s["rebound_ok"][ts]), cfg, p_d)
            if df_s.empty:
                continue
            sub = df_s[df_s["score"] >= min_export_thr].iloc[:12]
            if sub.empty:
                continue
            ds = str(dates[ts])
            r20_map = dict(zip(df_d["j"].to_numpy(int), df_d["r20"].to_numpy(float)))
            for rk, r in enumerate(sub.itertuples(index=False), 1):
                jc = int(r.j)
                tk = str(tickers[jc])
                c6 = str(codes[jc])
                k2 = int(sw2_m[ts, jc])
                r20v = r20_map.get(jc, 0.0)
                rows.append({
                    "variant": vid, "ts": int(ts), "signal_date": ds,
                    "ticker": tk, "code": c6, "name": p6.lookup_pit_name(c6, ds, pit_names, tk),
                    "sw2": sw2_names[k2] if 0 <= k2 < len(sw2_names) else "未知",
                    "score": int(r.score), "thr": int(nominal_thr), "rank": rk,
                    "r20": float(r20v) if np.isfinite(r20v) else 0.0,
                })
        pd.DataFrame(rows).to_parquet(out_dir / f"{vid.lower()}_sigs.parquet", index=False)

    np.savez_compressed(
        out_dir / "s2_macro.npz",
        dates=dates, g1c=meta_s["g1c"], rebound_ok=meta_s["rebound_ok"],
        c3o=meta_s["c3o"], c3c=meta_s["c3c"],
    )
    del day_dfs, meta_s
    gc.collect()
    rss = p6.rss_mb()
    assert rss < 1800.0, f"S2 export RSS exceeded 1.8 GB: {rss}"
    meta = {"worker": "s2", "cutoff_date": cutoff_date, "rss_mb": rss, "sec": round(time.time() - t0, 1)}
    (out_dir / "s2_export_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    print(f"[Export S2] {meta}", flush=True)


if __name__ == "__main__":
    export_s2(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "1")
