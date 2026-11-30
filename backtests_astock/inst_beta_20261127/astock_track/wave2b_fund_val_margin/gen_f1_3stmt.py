#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_f1_3stmt.py: Build 72 strictly PIT Three-Statement Supply-Chain Inflection factors."""
from __future__ import annotations
import os, sys, gc, json, time, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import get_eval_slice, save_eval_factor, within_sw_rank_pct, register_factors, check_mem
from gen_f1_core import Q_METRICS, compute_quarterly_3stmt_table

SW2_RANK_TARGETS = [
    "f1_cl_yoy", "f1_cl_to_rev_chg_qoq", "f1_prep_inv_scissors", "f1_cip_to_fa", "f1_capex_slope_4q",
    "f1_gm_chg_qoq", "f1_gm_chg_yoy", "f1_rev_accel_qoq", "f1_deduct_np_accel_qoq", "f1_ocf_to_rev_chg_yoy", "f1_fcf_improve_yoy",
]
SW3_RANK_TARGETS = [
    "f1_cl_yoy", "f1_prep_inv_scissors", "f1_capex_slope_4q", "f1_gm_chg_qoq",
    "f1_rev_accel_qoq", "f1_deduct_np_accel_qoq", "f1_fcf_improve_yoy", "f1_roe_chg_yoy",
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    ap.add_argument("--out-fac-dir", default="")
    ap.add_argument("--restatement-mode", default="full", choices=["full", "excl_restated", "lag5d"])
    ap.add_argument("--skip-sw-ranks", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    mdir = args.mmap_dir
    rdir = f"{mdir}/raw"
    fdir = args.out_fac_dir or f"{mdir}/factors"
    os.makedirs(fdir, exist_ok=True)
    dates_all, _, codes, i0, T_all, T_e = get_eval_slice(mdir)
    N = len(codes)
    c6_j = {str(c): j for j, c in enumerate(codes)}

    qdf = compute_quarterly_3stmt_table(args.cutoff, dates_all, args.restatement_mode)
    # Build per-stock (col_j, avail_idx_arr, row_idx_arr) once for ultra-fast scatter
    qdf["cj"] = qdf["code"].map(c6_j).fillna(-1).astype(np.int32)
    qdf = qdf[qdf["cj"] >= 0].reset_index(drop=True)
    # Deduplicate same (cj, avail_idx) keeping last (e.g. FY followed by Q1 same day -> Q1)
    qdf = qdf.drop_duplicates(subset=["cj", "avail_idx"], keep="last").reset_index(drop=True)

    c_arr = qdf["cj"].to_numpy(np.int32)
    a_arr = qdf["avail_idx"].to_numpy(np.int32)
    # Group spans in c_arr
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [len(c_arr)]))

    def _fill_daily(col_name: str, max_stale: int = 220) -> np.ndarray:
        vals = qdf[col_name].to_numpy(np.float32)
        mat = np.full((T_all, N), np.nan, dtype=np.float32)
        for s, e in zip(starts, ends):
            j = c_arr[s]
            ais = a_arr[s:e]
            vsub = vals[s:e]
            for k in range(len(ais)):
                lo = ais[k]
                hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, lo + max_stale)
                if np.isfinite(vsub[k]):
                    mat[lo:hi, j] = vsub[k]
        return mat

    trad_e = np.load(f"{rdir}/tradable_T.npy", mmap_mode="r")[i0:]
    sw2_e = np.load(f"{rdir}/sw_l2.npy", mmap_mode="r")[i0:]
    sw3_e = np.load(f"{rdir}/sw_l3.npy", mmap_mode="r")[i0:]
    with open(f"{rdir}/sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    sw2_set, sw3_set = set(SW2_RANK_TARGETS), set(SW3_RANK_TARGETS)
    items = []
    for col in Q_METRICS:
        mat = _fill_daily(col)
        if col == "_fcf_ttm_yuan":
            np.save(f"{fdir}/_tmp_fcf_ttm_yuan.npy", mat[i0:].astype(np.float32))
            del mat; continue
        save_eval_factor(fdir, col, mat, i0)
        items.append({"factor": col, "kind": "raw_3stmt"})
        if not args.skip_sw_ranks:
            mat_e = mat[i0:]
            if col in sw2_set:
                r2 = within_sw_rank_pct(mat_e, sw2_e, trad_e, unk_id=unk2, min_peers=4)
                np.save(f"{fdir}/{col}_sw2_pct.npy", r2)
                items.append({"factor": f"{col}_sw2_pct", "kind": "sw2_pct"})
                del r2
            if col in sw3_set:
                r3 = within_sw_rank_pct(mat_e, sw3_e, trad_e, unk_id=unk3, min_peers=3)
                np.save(f"{fdir}/{col}_sw3_pct.npy", r3)
                items.append({"factor": f"{col}_sw3_pct", "kind": "sw3_pct"})
                del r3
        del mat
    del qdf; gc.collect()

    if args.restatement_mode == "full":
        register_factors(f"{mdir}/factor_manifest.json", "F1_ThreeStmt_SupplyChain", items)
    check_mem(f"gen_f1_3stmt_{args.restatement_mode}")
    print(f"[F1 DONE] mode={args.restatement_mode}, count={len(items)}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
