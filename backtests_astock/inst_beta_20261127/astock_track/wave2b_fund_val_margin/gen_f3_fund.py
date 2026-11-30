#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""gen_f3_fund.py: 46 strictly PIT Mutual Fund Consensus & Inflection factors (Streaming RSS < 950MB)."""
from __future__ import annotations
import os, sys, gc, json, time, argparse
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common_2b import DATA, get_eval_slice, cs_rank_pct, within_sw_rank_pct, register_factors, check_mem

QUARTERS = [f"{y}-{md}" for y in range(2014, 2027) for md in ("03-31", "06-30", "09-30", "12-31") if "2014-12-31" <= f"{y}-{md}" <= "2026-09-30"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", required=True)
    args = ap.parse_args()
    t0, mdir = time.time(), args.mmap_dir
    rdir, fdir = f"{mdir}/raw", f"{mdir}/factors"
    dates_all, _, codes, i0, T_all, T_e = get_eval_slice(mdir)
    N = len(codes); c6_j = {str(c): j for j, c in enumerate(codes)}

    fh = pd.read_parquet(f"{DATA}/a_fund_holdings_pit_2015_2026.parquet")
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pit_avail_date"] <= args.cutoff].copy()
    fh["_qi"] = fh["report_date"].map({q: i for i, q in enumerate(QUARTERS)}).astype(np.int32)
    fh = fh.sort_values(["code", "_qi"]).reset_index(drop=True)

    p2 = fh[["code", "_qi", "fund_cnt", "hold_pct_float"]].copy(); p2["_qi"] += 2
    p2 = p2.rename(columns={"fund_cnt": "prev_2q_fc", "hold_pct_float": "prev_2q_hp"})
    fh = fh.merge(p2, on=["code", "_qi"], how="left")
    fh["prev_2q_fc"] = fh["prev_2q_fc"].fillna(0.0); fh["prev_2q_hp"] = fh["prev_2q_hp"].fillna(0.0)
    fh["fc_yoy_lchg"] = np.log((fh["fund_cnt"].clip(lower=0) + 5.0) / (fh["prev_yoy_fund_cnt"].clip(lower=0) + 5.0))
    fh["fc_2q_lchg"] = np.log((fh["fund_cnt"].clip(lower=0) + 5.0) / (fh["prev_2q_fc"].clip(lower=0) + 5.0))
    fh["hp_2q_diff"] = fh["hold_pct_float"] - fh["prev_2q_hp"]
    p4_acc = fh[["code", "_qi", "fc_yoy_lchg"]].copy(); p4_acc["_qi"] += 4; p4_acc = p4_acc.rename(columns={"fc_yoy_lchg": "_p4_lchg"})
    p2_acc = fh[["code", "_qi", "fc_2q_lchg"]].copy(); p2_acc["_qi"] += 2; p2_acc = p2_acc.rename(columns={"fc_2q_lchg": "_p2_lchg"})
    fh = fh.merge(p4_acc, on=["code", "_qi"], how="left").merge(p2_acc, on=["code", "_qi"], how="left")
    fh["fc_yoy_acc"] = fh["fc_yoy_lchg"] - fh["_p4_lchg"]; fh["fc_2q_acc"] = fh["fc_2q_lchg"] - fh["_p2_lchg"]
    fh["avg_sz"] = np.where(fh["fund_cnt"] > 0, fh["hold_mv"] / np.maximum(fh["fund_cnt"], 1), 0.0)
    p4_sz = fh[["code", "_qi", "avg_sz"]].copy(); p4_sz["_qi"] += 4; p4_sz = p4_sz.rename(columns={"avg_sz": "_p4_sz"})
    fh = fh.merge(p4_sz, on=["code", "_qi"], how="left")
    fh["avg_sz_yoy"] = np.log1p(fh["avg_sz"] / 1e8) - np.log1p(fh["_p4_sz"].fillna(0.0) / 1e8)

    fh["_add_ok"] = (fh["fund_cnt_yoy"] > 0) & (fh["hold_pct_float_yoy"] > 0)
    stk = np.zeros(len(fh), dtype=np.float32); pc, cur = "", 0
    for i, (c, ok) in enumerate(zip(fh["code"].to_numpy(), fh["_add_ok"].to_numpy())):
        if c != pc: pc, cur = c, 0
        cur = min(cur + 1, 4) if ok else 0; stk[i] = cur
    fh["consec_yoy_add"] = stk

    fh["ai"] = np.searchsorted(dates_all, fh["pit_avail_date"].to_numpy(dtype="<U10"), side="right").astype(np.int32)
    fh = fh[fh["ai"] < T_all].sort_values(["code", "ai", "report_date"]).drop_duplicates(["code", "ai"], keep="last").reset_index(drop=True)
    fh["cj"] = fh["code"].map(c6_j).fillna(-1).astype(np.int32)
    fh = fh[fh["cj"] >= 0].reset_index(drop=True)
    c_arr, a_arr = fh["cj"].to_numpy(np.int32), fh["ai"].to_numpy(np.int32)
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))

    dl_e = np.load(f"{rdir}/days_listed.npy", mmap_mode="r")[i0:]
    post_q1 = (dates_all[i0:] >= "2015-05-04")[:, None] & (dl_e >= 90); del dl_e
    trad_e = np.load(f"{rdir}/tradable_T.npy", mmap_mode="r")[i0:].copy()
    sw2_e = np.load(f"{rdir}/sw_l2.npy", mmap_mode="r")[i0:].copy()
    sw3_e = np.load(f"{rdir}/sw_l3.npy", mmap_mode="r")[i0:].copy()
    with open(f"{rdir}/sw_vocab.json", encoding="utf-8") as f: vocab = json.load(f)
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    items = []
    def _save(k, arr):
        np.save(f"{fdir}/{k}.npy", np.asarray(arr, dtype=np.float32))
        items.append({"factor": k, "kind": "fund_holdings"})

    def _fill(col, fill0=True):
        vals = fh[col].to_numpy(np.float32)
        m = np.full((T_all, N), 0.0 if fill0 else np.nan, dtype=np.float32)
        for s, e in zip(starts, ends):
            j, ais, vs = c_arr[s], a_arr[s:e], vals[s:e]
            for k in range(len(ais)):
                hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, ais[k] + 220)
                if np.isfinite(vs[k]): m[ais[k]:hi, j] = vs[k]
        return np.where(post_q1, m[i0:], np.nan).astype(np.float32)

    fc = np.maximum(_fill("fund_cnt"), 0.0); fc_log = np.log1p(fc).astype(np.float32)
    _save("f3_fund_cnt_log", fc_log); _save("f3_fund_cnt_pct_mkt", cs_rank_pct(fc, trad_e))
    hp = np.clip(_fill("hold_pct_float"), 0.0, 100.0)
    _save("f3_fund_hold_pct_flt", hp); _save("f3_fund_hp_pct_mkt", cs_rank_pct(hp, trad_e))
    _save("f3_fund_hold_pct_tot", np.clip(_fill("hold_pct_total"), 0.0, 100.0))
    hmv = np.maximum(_fill("hold_mv"), 0.0); _save("f3_fund_hold_mv_log", np.log1p(hmv / 1e8))
    tmv_e = np.load(f"{rdir}/total_mv_yi.npy", mmap_mode="r")[i0:]
    _save("f3_fund_hold_mv_to_totmv", np.where(tmv_e > 0, np.clip((hmv / 1e8) / tmv_e, 0.0, 1.0), np.nan))
    del hmv, tmv_e; gc.collect()

    hp_yoy_d = np.clip(_fill("hold_pct_float_yoy"), -50.0, 50.0)
    py_hp = np.clip(hp - hp_yoy_d, 0.0, 100.0)
    _save("f3_fund_cnt_yoy_diff", _fill("fund_cnt_yoy"))
    fc_yoy_l = _fill("fc_yoy_lchg"); _save("f3_fund_cnt_yoy_logchg", fc_yoy_l)
    _save("f3_fund_hp_yoy_diff", hp_yoy_d); _save("f3_fund_hp_yoy_ratio", (hp + 0.2) / (py_hp + 0.2))
    _save("f3_fund_cnt_yoy_accel", _fill("fc_yoy_acc", False))

    fc_2q_l = _fill("fc_2q_lchg"); hp_2q_d = np.clip(_fill("hp_2q_diff"), -50.0, 50.0)
    _save("f3_fund_cnt_2q_logchg", fc_2q_l); _save("f3_fund_hp_2q_diff", hp_2q_d)
    _save("f3_fund_cnt_2q_accel", _fill("fc_2q_acc", False))

    _save("f3_fund_cnt_qoq_raw", _fill("fund_cnt_qoq"))
    hp_qoq = np.clip(_fill("hold_pct_float_qoq"), -50.0, 50.0); _save("f3_fund_hp_qoq_raw", hp_qoq)
    pq_fc = np.maximum(_fill("prev_q_fund_cnt"), 0.0)
    _save("f3_fund_cnt_qoq_cs_pct", cs_rank_pct(np.log((fc + 5.0) / (pq_fc + 5.0)), trad_e))
    _save("f3_fund_hp_qoq_cs_pct", cs_rank_pct(hp_qoq, trad_e)); del pq_fc, hp_qoq; gc.collect()

    _save("f3_fund_new_inst_entry", _fill("new_inst_entry"))
    py_fc = np.maximum(_fill("prev_yoy_fund_cnt"), 0.0); p2_fc = np.maximum(_fill("prev_2q_fc"), 0.0)
    lb = np.where(post_q1, np.maximum(fc_yoy_l, 0.0) * (0.3 + np.where((py_fc <= 25.0) & (fc >= 15.0), np.clip((fc - py_fc) / 20.0, 0.0, 2.0), 0.0)), np.nan).astype(np.float32)
    _save("f3_fund_lowbase_jump_5_30", lb)
    _save("f3_fund_lowbase_hp_jump", np.where(post_q1, np.where((py_hp < 1.5) & (hp >= 1.5), hp - py_hp, 0.0), np.nan))
    _save("f3_fund_2q_discovery", np.where(post_q1, np.where((p2_fc <= 20.0) & (fc >= 15.0), np.maximum(fc_2q_l, 0.0), 0.0), np.nan))
    _save("f3_fund_consec_yoy_add_q", _fill("consec_yoy_add"))
    del py_fc, p2_fc, py_hp, fc; gc.collect()

    dnp_y = np.load(f"{fdir}/f1_deduct_np_yoy_q.npy"); gm_qoq = np.load(f"{fdir}/f1_gm_chg_qoq.npy"); cl_y = np.load(f"{fdir}/f1_cl_yoy.npy")
    _save("f3_fund_underowned_growth", cs_rank_pct(dnp_y, trad_e) * np.where(post_q1, np.clip(1.0 - hp / 5.0, 0.0, 1.0), np.nan))
    _save("f3_fund_crowd_warning_neg", np.where(post_q1, -np.where(hp > 12.0, hp - 12.0, 0.0), np.nan))
    _save("f3_fund_crowd_decel_exit", np.where(post_q1, -np.where((hp >= 10.0) & (hp_yoy_d < 0.0), -hp_yoy_d, 0.0), np.nan))
    avg_sz = np.log1p(_fill("avg_sz") / 1e8).astype(np.float32); _save("f3_fund_avg_size_per_fund", avg_sz)
    _save("f3_fund_avg_size_yoy", _fill("avg_sz_yoy", False))
    r_fyc = cs_rank_pct(fc_yoy_l, trad_e)
    _save("f3_fund_x_gm_inflect", r_fyc * cs_rank_pct(gm_qoq, trad_e))
    _save("f3_fund_x_cl_accel", r_fyc * cs_rank_pct(cl_y, trad_e))
    _save("f3_fund_em_chg_pct", np.clip(_fill("em_hold_chg_pct", False), -80.0, 300.0))
    del dnp_y, gm_qoq, cl_y, r_fyc, fh; gc.collect()

    for col, mat in [("f3_fund_cnt_log", fc_log), ("f3_fund_hold_pct_flt", hp), ("f3_fund_cnt_yoy_logchg", fc_yoy_l),
                     ("f3_fund_hp_yoy_diff", hp_yoy_d), ("f3_fund_cnt_2q_logchg", fc_2q_l), ("f3_fund_hp_2q_diff", hp_2q_d),
                     ("f3_fund_lowbase_jump_5_30", lb), ("f3_fund_avg_size_per_fund", avg_sz)]:
        _save(f"{col}_sw2_pct", within_sw_rank_pct(mat, sw2_e, trad_e, unk2, 4))
    for col, mat in [("f3_fund_cnt_log", fc_log), ("f3_fund_hold_pct_flt", hp), ("f3_fund_cnt_yoy_logchg", fc_yoy_l),
                     ("f3_fund_hp_yoy_diff", hp_yoy_d), ("f3_fund_cnt_2q_logchg", fc_2q_l), ("f3_fund_hp_2q_diff", hp_2q_d)]:
        _save(f"{col}_sw3_pct", within_sw_rank_pct(mat, sw3_e, trad_e, unk3, 3))

    register_factors(f"{mdir}/factor_manifest.json", "F3_FundHoldings_47Q", items)
    check_mem("gen_f3_fund")
    print(f"[F3 DONE] count={len(items)}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
