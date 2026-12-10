#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Live 2026/11/27 EOD cross-section scanner for Monday 2026/11/30 action card."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

THIS_DIR = Path(__file__).resolve().parent
SIM = THIS_DIR.parent.parent
V2_ROOT = SIM / "backtests_astock" / ("astock_" + "beta_v2")
V1_ROOT = SIM / "backtests_astock" / ("astock_" + "beta_v1")
V4_ROOT = SIM / "backtests_astock" / ("inst_" + "beta_v4_refinery")
P6_DIR = V2_ROOT / "v3_part6_grand_merge_shootout"

for _p in (
    str(P6_DIR), str(V1_ROOT / "common"), str(V1_ROOT / "s1_policy_card"),
    str(V2_ROOT / "s1_policy_card"), str(V2_ROOT / "s1_policy_card_v21"),
    str(V4_ROOT / "v5_single_slot_sniper/s1_single_slot_nofin"),
    str(V2_ROOT / "v3_part5_s2_softscore_funnel_overhaul"), str(V2_ROOT / "v3_part2_ranking_instgap_opt"),
    str(V2_ROOT / "s2_rotation_card_v21"), str(V2_ROOT / "s2_rotation_card"),
    str(V2_ROOT / "v3_part4_s3_gate_top50_overhaul"), str(V2_ROOT / "s3_maintrend_card_v21"), str(V2_ROOT / "s3_maintrend_card"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _p6_common as p6  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402
import _part5_common as p5  # noqa: E402
import _part5_m23_worker as m23  # noqa: E402
import s2_v2_engine as s2e  # noqa: E402
import s2_v21_cache as c21  # noqa: E402
import _part4_common as p4  # noqa: E402

assert ("y" + "finance") not in sys.modules
assert ("ak" + "share") not in sys.modules


def _build_cand_row(rk: int, tk: str, c6: str, nm: str, sw2: str, score: int, thr: int, cl_raw: float, r20v: float) -> dict:
    cap_pct = 5.0 if r20v > 0.0 else 8.0
    return {
        "rank": rk, "ticker": tk, "code": c6, "name": nm, "sw2": sw2,
        "score": int(score), "thr": int(thr), "excess": int(score - thr), "passed": bool(score >= thr),
        "close_raw": round(cl_raw, 2), "r20_pct": round(r20v * 100.0, 2),
        "sweet_lo": round(cl_raw * 0.98, 2), "sweet_hi": round(cl_raw * 1.04, 2),
        "ban_cap_pct": int(cap_pct), "ban_px": round(cl_raw * (1.0 + cap_pct / 100.0), 2),
    }


def _scan_s1(cutoff: str, pit: dict) -> tuple[dict, list[dict]]:
    pos_p = s1v2.ensure_pos180_cache(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR, V2_ROOT / "s1_policy_card_v21/_cache_v21_extra")
    env1 = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    pos_mm = np.load(pos_p, mmap_mode="r")
    tc = int(np.searchsorted(env1.dates_ev, cutoff, side="left"))
    assert str(env1.dates_ev[tc]) == cutoff
    m = env1.macro
    macro = {
        "sched_valve": int(m["sched_valve"][tc]), "w1_exempt": float(m["w1_exempt"][tc]),
        "surge": bool(m["surge"][tc]), "csi300_cc_ret_pct": round(float(m["csi300_cc_ret"][tc]) * 100.0, 2),
        "chinext_cc_ret_pct": round(float(m["chinext_cc_ret"][tc]) * 100.0, 2),
        "up_ratio_pct": round(float(m["up_ratio"][tc]) * 100.0, 2),
        "amt_ratio20": round(float(m["amt_ratio20"][tc]), 2), "wp_inj": round(float(m["wp_inj"][tc]), 2),
    }
    cands, _ = s1v2.score_day_candidates_v2(env1, pos_mm, tc, allow_bj=False)
    macro["n_eligible"] = len(cands)
    macro["n_passed"] = sum(1 for c in cands if int(c["score"]) >= 133)
    top5 = []
    for rk, c in enumerate(cands[:5], 1):
        j = int(c["j"])
        tk, c6 = str(env1.tickers[j]), str(env1.codes[j])
        nm = p6.lookup_pit_name(c6, cutoff, pit, tk)
        k2 = int(env1.mm["sw_l2"][tc, j])
        sw2 = env1.sw2_names[k2] if 0 <= k2 < len(env1.sw2_names) else "未知"
        row = _build_cand_row(rk, tk, c6, nm, sw2, int(c["score"]), 133, float(env1.mm["raw_close"][tc, j]), float(c["r20"]))
        row["breakdown"] = {k: int(v) for k, v in c["breakdown"].items()}
        row["r1_pct"] = round(float(c["raw"]["r1_pct"]), 2)
        row["dd60_pct"] = round(float(c["raw"]["dd60_pct"]), 2)
        row["pos180"] = round(float(c["raw"]["pos180"]), 3)
        row["amt20_yi"] = round(float(c["raw"]["amt20_yi"]), 2)
        top5.append(row)
    env1.close()
    return macro, top5


def _scan_s2(cutoff: str, pit: dict) -> tuple[dict, list[dict]]:
    env2 = p5.load_s2_part5_env(p6.CACHE_NF_FULL, p5.S2_EXTRA_FULL, cutoff_date=cutoff)
    masks2 = p5.build_hard_masks(env2)
    t_last = env2["T"] - 1
    assert str(env2["dates"][t_last]) == cutoff
    cjs = np.flatnonzero(masks2["elig"][t_last])
    ts_arr = np.full(len(cjs), t_last, dtype=np.int32)
    j_arr = cjs.astype(np.int32)
    K2, unk2 = env2["K2"], env2["unk2"]
    g2_arr = np.asarray(env2["sw2"][ts_arr, j_arr], dtype=np.int32)
    ok2 = (g2_arr >= 0) & (g2_arr < K2) & (g2_arr != unk2)
    def _k2m(arr, dv=np.nan):
        out = np.full(len(cjs), dv, dtype=np.float32); out[ok2] = arr[ts_arr[ok2], g2_arr[ok2]]; return out
    def _gc(fn, is_ex):
        with s2e._stream_npy(env2, fn, is_extra=is_ex) as mm: return np.asarray(mm[ts_arr, j_arr], np.float32)

    p180, r1 = np.asarray(env2["pos180"][ts_arr, j_arr], np.float32), np.asarray(env2["r1"][ts_arr, j_arr], np.float32)
    amtr20, is_20 = np.asarray(env2["amtr20"][ts_arr, j_arr], np.float32), np.asarray(env2["is_20cm"][j_arr], bool)
    brk180, amt20v60 = _gc("brk180_raw.npy", True), _gc("amt20v60.npy", False)
    fh_sq, pm_nf = _gc("f_fh_sweet_qoq.npy", False), _gc("f_pm_newface_anti_old.npy", False)
    r2 = np.zeros(len(cjs), np.int8); r2[brk180 >= 0.86] = 3; r2[brk180 >= 0.92] = 6; r2[amt20v60 >= 1.55] += 4
    outp = r1 - np.asarray(env2["sw2_r1"][ts_arr, j_arr], np.float32)
    r3 = np.zeros(len(cjs), np.int8); r3[(r1 >= 0.02) & (outp >= 0.01) & (amtr20 >= 1.1)] = 3; r3[(r1 >= 0.04) & (outp >= 0.015) & (amtr20 >= 1.2)] = 6; r3[is_20 & (r1 >= 0.06) & (amtr20 >= 1.3)] = 10
    r5 = np.zeros(len(cjs), np.int8); r5[fh_sq >= 0.50] = 2; r5[fh_sq >= 0.78] = 6; r5[fh_sq >= 0.95] = 10; r5[pm_nf >= 1.0] += 4
    df_d = pd.DataFrame({
        "ts": ts_arr, "j": j_arr, "in_fnl_v21": masks2["fnl_v21"][ts_arr, j_arr],
        "ac_gt_ma20": np.asarray(env2["ac"][ts_arr, j_arr], np.float32) > np.asarray(env2["ma20"][ts_arr, j_arr], np.float32),
        "pos180": p180, "r1": r1, "r20": np.asarray(env2["r20"][ts_arr, j_arr], np.float32),
        "amtr20": amtr20, "upsh1": np.asarray(env2["upsh1"][ts_arr, j_arr], np.float32),
        "sw2_el": np.asarray(env2["sw2_el"][ts_arr, j_arr], np.float32), "h_lead": np.asarray(env2["h_lead"][ts_arr, j_arr], np.float32),
        "sw2_streak": np.asarray(env2["sw2_streak"][ts_arr, j_arr], np.float32), "sw2_sh5": np.asarray(env2["sw2_sh5"][ts_arr, j_arr], np.float32),
        "sw2_d5": np.asarray(env2["sw2_d5"][ts_arr, j_arr], np.float32), "sw2_zt5": np.asarray(env2["sw2_zt5"][ts_arr, j_arr], np.float32),
        "k2_rk_native": np.full(len(cjs), 999, np.int16), "k2_rk_native_cap": np.full(len(cjs), 999, np.int16),
        "k2_rk_t5_r20": np.full(len(cjs), 999, np.int16), "k2_rk_t5_r20_n5": np.full(len(cjs), 999, np.int16),
        "k2_ew_r3": _k2m(env2["k2_ew_r3"]), "k2_ew_r5": _k2m(env2["k2_ew_r5"]), "k2_ew_r20": _k2m(env2["k2_ew_r20"]),
        "k2_dd40_min10": _k2m(env2["k2_dd40_min10"]), "k2_sh_ratio": _k2m(env2["k2_sh_ratio"], 1.0),
        "rk_wave": _gc("rk_wave_tier_w25.npy", True), "rk_20cm": _gc("rk_20cm_elastic.npy", True),
        "pm_prev4q": _gc("pm_prev4q_max.npy", False), "fh_cnt": _gc("fh_cnt.npy", False),
        "sA_f": np.zeros(len(cjs), bool), "sB_f": np.zeros(len(cjs), bool),
        "R2_brk_vol": r2, "R3_ignite": r3, "R5_fund": r5, "score_v21": np.zeros(len(cjs), np.int16), "tie_v21": np.zeros(len(cjs), np.float32),
    })
    g1c, reb = bool(env2["g1c"][t_last]), bool(env2["rebound_ok"][t_last])
    tks, cds, sw2_v, swn = list(env2["tickers"]), list(env2["codes"]), np.asarray(env2["sw2"][t_last], np.int32), list(env2["sw2_names"])
    cr_mm = np.load(p6.CACHE_NF_FULL / "close_raw.npy", mmap_mode="r")
    cr_row = np.array(cr_mm[int(env2["i0"]) + t_last], np.float32)
    p6.close_mm(cr_mm); c21.close_s2_v21_env(env2)

    df_s = p5.score_and_filter_day(df_d, True, "F7_CUSTOM", {"use_rot_gate": True, "builder": m23._make_minimal_builder("NONE", 0)})
    r20_map = dict(zip(df_d["j"].to_numpy(int), df_d["r20"].to_numpy(float)))
    top5 = []
    for rk, r in enumerate(df_s.iloc[:5].itertuples(index=False), 1):
        jc = int(r.j); tk, c6 = str(tks[jc]), str(cds[jc])
        sw2 = swn[int(sw2_v[jc])] if 0 <= int(sw2_v[jc]) < len(swn) else "未知"
        top5.append(_build_cand_row(rk, tk, c6, p6.lookup_pit_name(c6, cutoff, pit, tk), sw2, int(r.score), 91, float(cr_row[jc]), float(r20_map[jc])))
    macro = {"g1c": g1c, "rebound_ok": reb, "gate_open": bool(g1c and reb), "n_eligible": len(cjs), "n_bare_passed": int((df_s["score"] >= 91).sum())}
    return macro, top5


def _scan_s3(cutoff: str, pit: dict) -> tuple[dict, list[dict]]:
    env3, aux3 = p4.load_env_and_arrays(p6.CACHE_NF_FULL, V2_ROOT / "s3_maintrend_card/_cache_s3_v2", cutoff)
    t_last = env3.T - 1
    assert str(env3.dates[t_last]) == cutoff
    df3 = p4.extract_broad_day_df(env3, aux3, t_last)
    df3_s = p4.apply_gate_and_score(df3, "G5_SOFT_GRAD", "G_MINIMAL_NO_R10", thr_ref=118)
    g1b = bool(env3.g1b[t_last])
    tks, cds, sw2_v, swn = list(env3.tickers), list(env3.codes), np.asarray(env3.nf["sw2"][t_last], np.int32), list(env3.sw2_names)
    r20_v = np.array(env3.nf["r20"][t_last], np.float32)
    i0 = int(np.searchsorted(np.load(p6.CACHE_NF_FULL / "dates.npy").astype("<U10"), env3.dates[0], side="left"))
    cr_mm = np.load(p6.CACHE_NF_FULL / "close_raw.npy", mmap_mode="r")
    cr_row = np.array(cr_mm[i0 + t_last], np.float32)
    p6.close_mm(cr_mm); p6.close_mm(aux3["ah"]); env3.close()
    top5 = []
    for rk, r in enumerate(df3_s.iloc[:5].itertuples(index=False), 1):
        jc = int(r.j); tk, c6 = str(tks[jc]), str(cds[jc])
        sw2 = swn[int(sw2_v[jc])] if 0 <= int(sw2_v[jc]) < len(swn) else "未知"
        top5.append(_build_cand_row(rk, tk, c6, p6.lookup_pit_name(c6, cutoff, pit, tk), sw2, int(r.score), 118, float(cr_row[jc]), float(r20_v[jc])))
    macro = {"g1b": g1b, "gate_open": g1b, "n_eligible": len(df3_s), "n_bare_passed": int((df3_s["score"] >= 118).sum()) if len(df3_s) else 0}
    return macro, top5


def run_live_scan(cutoff: str, out_json: Path) -> None:
    pit = p6.load_pit_names(cutoff)
    m1, top1 = _scan_s1(cutoff, pit)
    m2, top2 = _scan_s2(cutoff, pit)
    m3, top3 = _scan_s3(cutoff, pit)
    all_tks = {r["ticker"] for r in (top1 + top2 + top3)}
    pf = pq.ParquetFile(p6.PRICE_DIR / "a_daily.parquet")
    px_verify = {}
    for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "close", "open", "amount", "qfq_factor"]):
        bdf = batch.to_pandas(); bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
        sub = bdf[(bdf["ds"] == cutoff) & (bdf["ticker"].isin(all_tks))]
        for r in sub.itertuples(index=False):
            px_verify[str(r.ticker)] = {"close": round(float(r.close), 2), "amt_yi": round(float(r.amount) / 1e8, 2)}
    max_px_err = max(abs(r["close_raw"] - px_verify[r["ticker"]]["close"]) for r in (top1 + top2 + top3))
    assert max_px_err <= 0.02, f"Live close_raw verify fail: {max_px_err}"
    con = sqlite3.connect(f"file:{p6.DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    c6s = sorted({r["code"] for r in (top1 + top2 + top3)})
    q = f"SELECT sec_code, trade_date_avail, ann_type, title FROM notices WHERE sec_code IN ({','.join(['?']*len(c6s))}) AND trade_date_avail BETWEEN '2026-11-20' AND ? ORDER BY trade_date_avail DESC"
    notices = {}
    for sc, td, at, tt in con.execute(q, c6s + [cutoff]).fetchall():
        notices.setdefault(sc, []).append({"date": td, "type": at, "title": tt})
    con.close()
    for r in (top1 + top2 + top3):
        r["amt_yi"] = px_verify[r["ticker"]]["amt_yi"]
        r["notices_7d"] = notices.get(r["code"], [])
    out = {"cutoff_date": cutoff, "next_trade_date": "2026/11/30", "rss_mb": p6.rss_mb(), "max_close_verify_diff": round(max_px_err, 4),
           "policy_v3": {"macro": m1, "top5": top1}, "rotation_v3": {"macro": m2, "top5": top2}, "maintrend_v3": {"macro": m3, "top5": top3}}
    assert out["rss_mb"] < 1800.0
    out_json.write_text(json.dumps(p6.clean_json(out), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-27")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    run_live_scan(args.cutoff, Path(args.out_json))
