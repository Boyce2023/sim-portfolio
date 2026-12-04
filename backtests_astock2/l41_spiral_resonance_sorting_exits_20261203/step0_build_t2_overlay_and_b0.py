#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_t2_overlay_and_b0.py — Build strictly causal Table 2 spiral/beacon overlay for extra_rot rows
(100% matched to Wave 8A on in_w8==1, zero fwd_* leakage, 0.0 truncation drift) and verify B0 (L4 C6).
"""
from __future__ import annotations

import gc
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

L41 = Path(__file__).resolve().parent
sys.path.insert(0, str(L41))

from l41_common import (  # noqa: E402
    FORBIDDEN_FWD_COLS, IS_HI, IS_LO, L41_CACHE, MAINLINE_PQ, RES_CACHE,
    VAL_HI, VAL_LO, VLT_HI, VLT_LO, W10_CACHE, assert_no_fwd,
    load_parquet_sharded, load_px_hub, rss_mb, slice_d15_metrics,
)
from w10_common_scorers import prepare_w10_features, score_l4_scheme  # noqa: E402
from w10_sim_engine import build_w10_queue, run_w10_sim  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_t2_patch_for_mode(mode: str) -> None:
    t0 = time.time()
    cutoff = {"iv": "2025-06-30", "trunc": "2024-12-31", "full": "2026-12-02"}[mode]
    tag = "20241231" if cutoff <= "2024-12-31" else "20261202"

    df = load_parquet_sharded(
        W10_CACHE / f"w10_feat_{mode}.parquet",
        columns=[
            "date", "code6", "sig_ti", "j", "in_w8",
            "t2_dual_t4", "t2_bsub_t4", "t2_bsub_sp2", "t2_bsub_bcn08",
            "t2_bsub_ext_zt_sh", "t2_bsub_cold_ign", "t2_any_brk",
        ],
    )
    assert_no_fwd(df)
    M = len(df)
    ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    in_w8 = df["in_w8"].to_numpy(np.int8) == 1

    npz = np.load(RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)
    cal = [str(d) for d in npz["cal"] if str(d) <= cutoff]
    T = len(cal)
    sw2_list = [str(x) for x in npz["sw2_list"]]
    sub_ids = [str(x) for x in npz["sub_ids"]]
    stock_sw2 = npz["stock_sw2"][:T].astype(np.int16)
    sub_mask = npz["sub_mask"][:T].astype(np.uint64)
    d2i = {d: i for i, d in enumerate(cal)}
    del npz

    t2_need = [
        "trade_date", "theme_layer", "theme_id", "n_const",
        "score_track2_money", "score_track4_reflex",
        "F_up_dn_spread_ratio_2d", "F_beacon_20cm_08_cnt_2d",
        "ext_zt_amt_share", "F_zt_1d", "F_spiral_break_alert",
    ]
    assert FORBIDDEN_FWD_COLS.isdisjoint(set(t2_need))
    mr = pd.read_parquet(MAINLINE_PQ, columns=t2_need, filters=[("trade_date", "<=", cutoff)])

    def _build_mats(layer: str, id_list: list[str]) -> dict[str, np.ndarray]:
        id_map = {s: i for i, s in enumerate(id_list)}
        K = len(id_list)
        sub_df = mr[mr["theme_layer"] == layer]
        ti_m = sub_df["trade_date"].astype(str).map(d2i).fillna(-1).to_numpy(np.int32)
        ki_m = sub_df["theme_id"].astype(str).map(id_map).fillna(-1).to_numpy(np.int32)
        ok = (ti_m >= 0) & (ki_m >= 0)
        ti_m, ki_m = ti_m[ok], ki_m[ok]
        mats: dict[str, np.ndarray] = {}
        for col, dval in [
            ("n_const", 0.0), ("score_track2_money", 50.0), ("score_track4_reflex", 50.0),
            ("F_up_dn_spread_ratio_2d", 0.0), ("F_beacon_20cm_08_cnt_2d", 0.0),
            ("ext_zt_amt_share", 0.0), ("F_zt_1d", 0.0), ("F_spiral_break_alert", 0.0),
        ]:
            arr = np.full((T, K), np.nan, dtype=np.float32)
            arr[ti_m, ki_m] = pd.to_numeric(sub_df[col], errors="coerce").to_numpy(np.float32)[ok]
            mats[col] = arr
        # Causal cold_ign matching _w8_t2_kpl_helper.py identically
        zt1 = np.nan_to_num(mats["F_zt_1d"], nan=0.0).astype(np.float32)
        zt1_p20 = np.zeros((T, K), dtype=np.float32)
        dormant = np.zeros((T, K), dtype=np.float32)
        cs_zt = np.vstack([np.zeros((1, K), dtype=np.float64), np.cumsum(zt1, axis=0, dtype=np.float64)])
        for t in range(1, T):
            zt1_p20[t] = (cs_zt[t] - cs_zt[max(0, t - 20)]).astype(np.float32)
        cur_d = np.full(K, 60.0, dtype=np.float32)
        for t in range(T):
            dormant[t] = cur_d
            cur_d = np.where(zt1[t] >= 1.5, 0.0, np.minimum(cur_d + 1.0, 60.0))
        mats["cold_ign"] = (np.minimum(zt1, 6.0) * np.log1p(dormant) / (1.0 + zt1_p20 / 3.0)).astype(np.float32)
        return mats

    sw2_m = _build_mats("SW2", sw2_list)
    sub_m = _build_mats("SUB_THEME", sub_ids)
    del mr
    gc.collect()

    K_sub, K_sw2 = len(sub_ids), len(sw2_list)
    bits = np.uint64(1) << np.arange(K_sub, dtype=np.uint64)
    sub_nc_m = np.nan_to_num(sub_m["n_const"], nan=0.0)
    sub_t4_m = np.nan_to_num(sub_m["score_track4_reflex"], nan=50.0)
    sub_t2_m = np.nan_to_num(sub_m["score_track2_money"], nan=50.0)

    has_sub = np.zeros(M, dtype=bool)
    b_idx = np.zeros(M, dtype=np.int32)
    for lo in range(0, M, 80_000):
        hi = min(M, lo + 80_000)
        tc, jc = ti[lo:hi], jj[lo:hi]
        mem = (sub_mask[tc, jc, None] & bits[None, :]) != 0
        m_big = mem & (sub_nc_m[tc] >= 5.0)
        mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
        hs = mem_eff.any(axis=1)
        has_sub[lo:hi] = hs
        sc = np.where(mem_eff, sub_t4_m[tc] + 1e-4 * sub_t2_m[tc], -1e9)
        b_idx[lo:hi] = np.argmax(sc, axis=1).astype(np.int32)

    sw2_i = stock_sw2[ti, jj]
    has_sw2 = (sw2_i >= 0) & (sw2_i < K_sw2)
    sw2_safe = np.maximum(sw2_i, 0)
    b_safe = np.where(has_sub, np.maximum(b_idx, 0), 0)

    del sub_mask, stock_sw2, sub_nc_m, sub_t4_m, sub_t2_m, bits
    gc.collect()

    out: dict[str, np.ndarray] = {}
    for out_col, src_col, dval in [
        ("t2_bsub_sp2", "F_up_dn_spread_ratio_2d", 0.0),
        ("t2_bsub_bcn08", "F_beacon_20cm_08_cnt_2d", 0.0),
        ("t2_bsub_ext_zt_sh", "ext_zt_amt_share", 0.0),
        ("t2_bsub_cold_ign", "cold_ign", 0.0),
    ]:
        vs = sub_m[src_col][ti, b_safe]
        vw = sw2_m[src_col][ti, sw2_safe]
        vs = np.where(np.isfinite(vs), vs, dval)
        vw = np.where(np.isfinite(vw), vw, dval)
        vw_eff = np.where(has_sw2, vw, dval)
        vb = np.where(has_sub, vs, vw_eff).astype(np.float32)

        # Verify 100% parity on in_w8 == 1!
        orig = df[out_col].to_numpy(np.float32)
        diff_w8 = float(np.max(np.abs(vb[in_w8] - orig[in_w8])))
        assert diff_w8 < 1e-5, f"[{mode}] {out_col} mismatch on in_w8==1: max_diff={diff_w8}"

        # Keep exact W8 value on in_w8==1 and fill newly computed causal value on in_w8==0
        out[out_col] = np.where(in_w8, orig, vb).astype(np.float32)

        # Report non-zero coverage on in_w8 == 0
        ex = out[out_col][~in_w8]
        print(f"  [{mode}] {out_col:18s}: w8_diff={diff_w8:.1e} | extra_rot nz={(ex!=0).mean()*100:5.1f}% p50={np.median(ex):.3f} p90={np.quantile(ex,0.9):.3f}")

    pd.DataFrame(out).to_parquet(L41_CACHE / f"l41_t2_patch_{mode}.parquet", index=False, compression="zstd")
    del df, sub_m, sw2_m, out
    pa.default_memory_pool().release_unused()
    gc.collect()
    print(f"[T2 Patch {mode} DONE] in {time.time()-t0:.1f}s | RSS={rss_mb()} MB", flush=True)


def verify_b0_repro() -> None:
    print("\n=== [Verifying B0 (L4 C6) Exact Reproduction on IV & FULL] ===")
    c6_spec = {
        "label": "B0: L4_Full (C6)",
        "pol_off": -22.0, "us_off": -10.0, "sg_off": 0.0, "pb_off": -12.0, "ign_off": 38.0,
        "rot_off": -3.0, "rot_hold": 8, "thr": 95.0,
        "use_resonance": True, "res_gate": 92.0, "res_b2": 3.0, "res_b3": 6.0, "use_code6_tie": False,
        "min_gap": -2.0, "max_gap": 4.5, "branch_gaps": {},
        "exit_cfg": {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.20, "harv_dd": 0.09},
    }
    px = load_px_hub(VLT_HI)
    df = load_parquet_sharded(W10_CACHE / "w10_feat_full.parquet")
    feat = prepare_w10_features(df, px)
    sc, hd, br, rcnt = score_l4_scheme(feat, "C6", c6_spec)
    qd = build_w10_queue(df, px, sc, c6_spec["thr"], hd, br, tie_arr=feat["tie_ortho"], res_cnt_arr=rcnt, end_cutoff=VLT_HI)
    r30 = run_w10_sim(px, qd, IS_LO, VLT_HI, 30.0, c6_spec["thr"], c6_spec["exit_cfg"], True, -2.0, 4.5)
    mf = slice_d15_metrics(r30, IS_LO, VLT_HI, True)
    mi = slice_d15_metrics(r30, IS_LO, IS_HI, False)
    mv = slice_d15_metrics(r30, VAL_LO, VAL_HI, True)
    mlt = slice_d15_metrics(r30, VLT_LO, VLT_HI, True)
    print(f"  B0 (C6): IS={mi['mult']:.2f}x VAL={mv['mult']:.2f}x FULL_ex924={mf['mult']:.2f}x(MDD={mf['mdd_pct']}%,n={mf['n']},ties={r30['n_code6_ties']}) VAULT={mlt['mult']:.2f}x")
    assert abs(mf["mult"] - 123.67) < 0.05 and abs(mlt["mult"] - 2.48) < 0.02


if __name__ == "__main__":
    for m in ("iv", "trunc", "full"):
        build_t2_patch_for_mode(m)
    verify_b0_repro()
