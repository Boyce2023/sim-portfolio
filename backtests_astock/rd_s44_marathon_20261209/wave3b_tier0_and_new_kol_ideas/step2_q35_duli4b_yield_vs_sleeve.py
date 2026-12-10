#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_q35_duli4b_yield_vs_sleeve.py — Q3.5: s_duli_4b 09:25 open yield vs independent 25% sleeve."""
from __future__ import annotations

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3b_lib as w3  # noqa: E402
import step4_family_merge_and_dual_s43 as s4_m  # noqa: E402


def build_duli4b_px_map(d4: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    codes = sorted(d4["code6"].astype(str).str.zfill(6).unique())
    sfc = pd.read_parquet(
        w3.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_dt", "is_yizi", "is_zt"],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(codes) & (sfc["date"] >= "2024-12-01")].copy()
    mp: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sfc.itertuples(index=False):
        qf = float(r.qfq_factor) if (pd.notna(r.qfq_factor) and float(r.qfq_factor) > 0) else 1.0
        pre_c = float(r.pre_close) if pd.notna(r.pre_close) else 0.0
        dt_px = round(pre_c * 0.90, 2) if pre_c > 0 else 0.0
        op = float(r.open) if pd.notna(r.open) else 0.0
        sellable = (
            op > 0 and (not (bool(r.is_yizi) and bool(r.is_dt)))
            and (dt_px <= 0 or op > dt_px + 0.011)
        )
        mp[(r.code6, r.date)] = {
            "ao": op / qf if op > 0 else np.nan,
            "ac": float(r.adj_close) if pd.notna(r.adj_close) else np.nan,
            "sellable_0925": bool(sellable),
            "is_zt": bool(r.is_zt),
        }
    return mp


def run_slot_with_duli4b_yield(
    assets: dict[str, Any],
    df30: pd.DataFrame,
    df80: pd.DataFrame,
    prio_map: dict[str, float],
    d4_px: dict[tuple[str, str], dict[str, Any]],
    yield_scope: str = "none",  # "none" | "s_5ban" | "tier0" | "all_higher_0925"
    extra_bps_80: float = 0.0,
    lo_dt: str = "2025-01-02",
    hi_dt: str = "2026-12-03",
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Exact S4.3 single-slot sim adding s_duli_4b 09:25 open yield preemption."""
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    cal = [d for d in assets["cal_full"] if lo_dt <= d <= hi_dt]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    t1_s_set = {"3to4_S(>=102)", "high_S(>=96)"}
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}
    rank_fn = w3.s2b.make_custom_rank_key(prio_map, "s4_default", None)
    yield_log: list[dict[str, Any]] = []

    def _sim(df_src: pd.DataFrame, fee_mode: str) -> dict[str, Any]:
        fee_rt = 0.0030 if fee_mode == "030" else 0.0080
        preempt_extra = 0.0 if fee_mode == "030" else 30.0
        d4_extra = 0.0 if fee_mode == "030" else extra_bps_80
        sub = df_src[(df_src["buy_date"] >= lo_dt) & (df_src["buy_date"] <= hi_dt)].copy()
        by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sub.to_dict("records"):
            by_dt[str(r["buy_date"])[:10]].append(r)

        taken, cur_hold, cur_ed, cur_eh = [], None, "", 0
        for dt in cal:
            cands_raw = by_dt.get(dt, [])
            if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
                cur_hold = None

            if cur_hold is not None and cur_hold["sid"] == "s_fangong" and dt > cur_hold["buy_date"]:
                held_codes = set(str(cur_hold["code6"]).split("|"))
                pre_pool = [
                    c for c in cands_raw
                    if c["sid"] not in ({"s_fangong"} | ranglu_sids)
                    and str(c["code6"]) not in held_codes
                    and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in t1_s_set))
                ]
                if pre_pool:
                    pre_pool.sort(key=lambda r: rank_fn(r, dt, None))
                    pc = pre_pool[0]
                    bh_new = int(pc["buy_hhmm"])
                    is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in t1_s_set)
                    eh_ex = 925 if is_0925_k else bh_new
                    if dt <= "2026-11-11":
                        ok_s, n_ret, n_segs = w3.s2b.yse.sim._recompute_jiushi_preempt(
                            ra_full["c_assets_aug"]["px"], cur_hold, dt, eh_ex, fee_rt=fee_rt,
                            preempt_extra_bps=preempt_extra, cal_target=cal, require_open_sellable=True,
                        )
                    else:
                        ok_s, n_ret, n_segs = w3.s2b.yse._recompute_jiushi_tf_preempt(
                            cur_hold, dt, eh_ex, P["tf_data_full"], fee_rt, preempt_extra, d2i_cal,
                        )
                    if ok_s:
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, int(eh_ex)
                        cur_hold, cur_ed, cur_eh = None, dt, (924 if is_0925_k else bh_new - 1)

            if cur_hold is not None and cur_hold["sid"] in ranglu_sids and dt > cur_hold["buy_date"]:
                rk_cur = rank_fn(cur_hold, dt, None)
                held_c6 = str(cur_hold["code6"]).zfill(6)
                s4_cands = [
                    c for c in cands_raw
                    if c["sid"] not in ranglu_sids and str(c["code6"]).zfill(6) != held_c6
                    and rank_fn(c, dt, None)[:3] < rk_cur[:3]
                    and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set)
                ]
                if s4_cands:
                    s4_cands.sort(key=lambda r: rank_fn(r, dt, None))
                    dc = d20.get(held_c6)
                    if dc is not None and w3.ydl.is_20cm_sellable_0925(dc, dt):
                        if not w3.s2b.yse._should_keep_strong_20cm("keep_zt", cur_hold, dc, dt):
                            n_ret, n_segs = w3.s2b.yse._recompute_20cm_yield_0925(dc, cur_hold, dt, fee_rt, preempt_extra, d2i_cal)
                            cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                            cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, 925
                            cur_hold, cur_ed, cur_eh = None, dt, 924

            if cur_hold is not None and cur_hold["sid"] == "s_duli_4b" and yield_scope != "none" and dt > cur_hold["buy_date"]:
                held_c6 = str(cur_hold["code6"]).zfill(6)
                trig_pool = []
                for c in cands_raw:
                    if str(c["code6"]).zfill(6) == held_c6 or c["sid"] == "s_duli_4b":
                        continue
                    is_0925 = int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set
                    if not is_0925:
                        continue
                    if yield_scope == "s_5ban" and c["sid"] == "s_5ban":
                        trig_pool.append(c)
                    elif yield_scope == "tier0" and c["sid"] in ("s_5ban", "s_duli_20cm"):
                        trig_pool.append(c)
                    elif yield_scope == "all_higher_0925" and rank_fn(c, dt, None)[:3] < rank_fn(cur_hold, dt, None)[:3]:
                        trig_pool.append(c)
                if trig_pool:
                    trig_pool.sort(key=lambda r: rank_fn(r, dt, None))
                    pc = trig_pool[0]
                    info_buy = d4_px.get((held_c6, str(cur_hold["buy_date"])[:10]))
                    info_sell = d4_px.get((held_c6, dt))
                    if info_buy and info_sell and info_sell["sellable_0925"] and np.isfinite(info_sell["ao"]) and np.isfinite(info_buy["ac"]):
                        sell_adj = float(info_sell["ao"]) * (1.0 - d4_extra / 10000.0)
                        buy_adj = float(info_buy["ac"])
                        n_ret = (sell_adj / buy_adj) * (1.0 - fee_rt) - 1.0
                        kept_p = [(it, m) for it, m in cur_hold["mtm_segs"] if cal[it] < dt]
                        mult_so_far = float(np.prod([m for _, m in kept_p])) if kept_p else 1.0
                        kept_p.append((d2i_cal[dt], float((1.0 + n_ret) / mult_so_far)))
                        if fee_mode == "080":
                            yield_log.append({
                                "dt": dt, "duli_code": held_c6, "duli_name": cur_hold["name"],
                                "duli_buy": cur_hold["buy_date"], "orig_ret%": round(cur_hold["net_ret"] * 100, 2),
                                "yield_ret%": round(n_ret * 100, 2), "to_sid": pc["sid"], "to_name": pc["name"],
                            })
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), kept_p
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, 925
                        cur_hold, cur_ed, cur_eh = None, dt, 924

            elig = [r for r in cands_raw if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if elig:
                elig.sort(key=lambda r: rank_fn(r, dt, None))
                ch = elig[0]
                if bool(ch.get("is_untrig", False)):
                    cur_hold, cur_ed, cur_eh = None, str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                else:
                    segs_raw = json.loads(ch["mtm_pairs_json"]) if isinstance(ch["mtm_pairs_json"], str) else ch["mtm_pairs_json"]
                    rec = dict(ch)
                    rec["mtm_segs"] = [(d2i_cal[str(ds)[:10]], float(m)) for ds, m in segs_raw if str(ds)[:10] in d2i_cal]
                    if str(rec["exit_date"])[:10] > cal[-1]:
                        rec["exit_date"] = cal[-1]
                        rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
                    taken.append(rec)
                    cur_hold, cur_ed, cur_eh = rec, str(rec["exit_date"])[:10], int(rec["exit_hhmm"])

        dm = np.ones(T, dtype=np.float64)
        for rec in taken:
            for i_t, m in rec["mtm_segs"]:
                if 0 <= i_t < T:
                    dm[i_t] *= float(m)
        dr = dm - 1.0
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
        c300_map, _, _ = w3.ydl.pdl.load_benchmarks(hi_dt)
        c300 = np.zeros(T)
        off_cal = ra_full["cal_5y"].index(lo_dt)
        n_pre = cal.index("2026-11-11") + 1 if "2026-11-11" in cal else len(cal)
        c300[:n_pre] = ra_full["c300_ret"][off_cal:off_cal + n_pre]
        for idx_t in range(n_pre, T):
            p_dt, c_dt = cal[idx_t - 1], cal[idx_t]
            if p_dt in c300_map and c_dt in c300_map and c300_map[p_dt] > 0:
                c300[idx_t] = c300_map[c_dt] / c300_map[p_dt] - 1.0
        return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf}

    return _sim(df30, "030"), _sim(df80, "080"), yield_log


def eval_sleeve_combo(
    dr30_a: np.ndarray, dr80_a: np.ndarray, tdf_a: pd.DataFrame,
    dr30_b: np.ndarray, dr80_b: np.ndarray, tdf_b: pd.DataFrame,
    cal: np.ndarray, c300: np.ndarray, w_a: float, w_b: float, scope: str, tag: str,
) -> dict[str, Any]:
    r30_c = {"dr": w_a * dr30_a + w_b * dr30_b, "c300": c300, "tdf": pd.concat([tdf_a, tdf_b], ignore_index=True), "cal": cal}
    r80_c = {"dr": w_a * dr80_a + w_b * dr80_b, "c300": c300, "tdf": pd.concat([tdf_a, tdf_b], ignore_index=True), "cal": cal}
    row = w3.eval_s43_curve_ext(r30_c, r80_c, scope, tag, {"peak_cap": round(w_a + w_b, 2), "d4_n": int((tdf_b["sid"] == "s_duli_4b").sum()) if not tdf_b.empty else 0, "abn_n": int((tdf_b["sid"] == "s_abn12").sum()) if not tdf_b.empty else 0})
    yrs = max(len(cal) / 242.0, 0.25)
    cagr_80 = (float(row["2Y_80x"]) ** (1.0 / yrs) - 1.0) * 100.0
    row["cap_eff_cagr_per_cap%"] = round(cagr_80 / max(w_a + w_b, 0.01), 1)
    return row


def run_q35() -> None:
    t0 = time.time()
    bundle = w3.w2c.load_s43_base_bundle()
    d4 = pd.read_parquet(w3.W2C_DIR / "_cache/duli4b_with_abn.parquet")
    df_abn = pd.read_parquet(w3.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    px_b = pickle.load(open(w3.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    d4_px = build_duli4b_px_map(d4)
    cal_full = bundle["cal_full"]

    m_s3 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s4 = m_s3 & df_abn["t1_days_since_last_zt"].between(1, 2)
    s3_30, s3_80, _ = s4_m.build_abn12_records_both_fees(df_abn[m_s3], px_b, cal_full)
    s4_30, s4_80, _ = s4_m.build_abn12_records_both_fees(df_abn[m_s4], px_b, cal_full)

    d4_oct_ztr_30 = s4_m.build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0030, oct15_only=True)
    d4_oct_ztr_80 = s4_m.build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0080, oct15_only=True)
    d4_oct_t1_30 = s4_m.build_duli4b_s43_records(d4, cal_full, "t1_close", 0.0030, oct15_only=True)
    d4_oct_t1_80 = s4_m.build_duli4b_s43_records(d4, cal_full, "t1_close", 0.0080, oct15_only=True)
    d4_all_ztr_30 = s4_m.build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0030, oct15_only=False)
    d4_all_ztr_80 = s4_m.build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0080, oct15_only=False)

    rows_yield, ylogs = [], []
    base_sims = {}
    for scope in ("w1_t0", "w1_9"):
        b30, b80, bp = bundle[scope]
        r0_30, r0_80, _ = run_slot_with_duli4b_yield(bundle["assets"], b30, b80, bp, d4_px, "none")
        base_sims[scope] = (r0_30, r0_80)
        rows_yield.append(w3.eval_s43_curve_ext(r0_30, r0_80, scope, "00_BASE"))
        for dtag, d3, d8 in [("Oct15_ZTR", d4_oct_ztr_30, d4_oct_ztr_80), ("Oct15_T1", d4_oct_t1_30, d4_oct_t1_80), ("Full_ZTR", d4_all_ztr_30, d4_all_ztr_80)]:
            for pv in (14.0, 0.25):
                if dtag != "Oct15_ZTR" and pv == 0.25:
                    continue
                for ysc, eb in [("none", 0.0), ("s_5ban", 0.0), ("tier0", 0.0), ("tier0", 30.0), ("all_higher_0925", 0.0)]:
                    if scope == "w1_9" and ysc in ("s_5ban", "tier0"):
                        continue
                    if dtag == "Full_ZTR" and ysc not in ("none", "tier0", "all_higher_0925"):
                        continue
                    pm = {**bp, "s_duli_4b": pv}
                    c30, c80 = pd.concat([b30, d3], ignore_index=True), pd.concat([b80, d8], ignore_index=True)
                    r30, r80, yl = run_slot_with_duli4b_yield(bundle["assets"], c30, c80, pm, d4_px, ysc, eb)
                    tag = f"D4_{dtag}_P{int(pv) if pv>=1 else '025'}_Y_{ysc}_E{int(eb)}"
                    d4_n = int((r80["tdf"]["sid"] == "s_duli_4b").sum())
                    rows_yield.append(w3.eval_s43_curve_ext(r30, r80, scope, tag, {"d4_n": d4_n, "yield_n": len(yl)}))
                    for rec in yl:
                        ylogs.append({"scope": scope, "scheme": tag, **rec})
    pd.DataFrame(rows_yield).to_csv(w3.OUT_DIR / "q35_yield_results.csv", index=False)
    pd.DataFrame(ylogs).to_csv(w3.OUT_DIR / "q35_yield_events.csv", index=False)

    # Part B: Independent 25% sleeve running s_duli_4b + s_abn12(S3_Pure / S4_Pure)
    sl_rows = []
    sleeve_pools = [
        ("SL_S3Pure_Only", s3_30, s3_80, {"s_abn12": 1.0}, "none"),
        ("SL_S4Pure_Only", s4_30, s4_80, {"s_abn12": 1.0}, "none"),
        ("SL_S3Pure_p_D4Oct15_NoY", pd.concat([s3_30, d4_oct_ztr_30], ignore_index=True), pd.concat([s3_80, d4_oct_ztr_80], ignore_index=True), {"s_abn12": 1.0, "s_duli_4b": 2.0}, "none"),
        ("SL_S3Pure_p_D4Oct15_Y0925", pd.concat([s3_30, d4_oct_ztr_30], ignore_index=True), pd.concat([s3_80, d4_oct_ztr_80], ignore_index=True), {"s_abn12": 1.0, "s_duli_4b": 2.0}, "all_higher_0925"),
        ("SL_S3Pure_p_D4Full_Y0925", pd.concat([s3_30, d4_all_ztr_30], ignore_index=True), pd.concat([s3_80, d4_all_ztr_80], ignore_index=True), {"s_abn12": 1.0, "s_duli_4b": 2.0}, "all_higher_0925"),
        ("SL_S4Pure_p_D4Oct15_Y0925", pd.concat([s4_30, d4_oct_ztr_30], ignore_index=True), pd.concat([s4_80, d4_oct_ztr_80], ignore_index=True), {"s_abn12": 1.0, "s_duli_4b": 2.0}, "all_higher_0925"),
        ("SL_D4Oct15_Only", d4_oct_ztr_30, d4_oct_ztr_80, {"s_duli_4b": 1.0}, "none"),
    ]
    for sl_nm, sl30, sl80, sl_p, ysc in sleeve_pools:
        rs30, rs80, _ = run_slot_with_duli4b_yield(bundle["assets"], sl30, sl80, sl_p, d4_px, ysc, 0.0)
        sl_rows.append(eval_sleeve_combo(np.zeros_like(rs30["dr"]), np.zeros_like(rs80["dr"]), pd.DataFrame(), rs30["dr"], rs80["dr"], rs80["tdf"], rs80["cal"], rs80["c300"], 0.0, 1.0, "SOLO_SLEEVE", sl_nm))
        for sc in ("w1_t0", "w1_9"):
            b30_r, b80_r = base_sims[sc]
            for wa, wb, wnm in [(0.75, 0.25, "75_25_Norm100"), (0.80, 0.20, "80_20_Norm100"), (1.00, 0.25, "100_25_Overlay")]:
                sl_rows.append(eval_sleeve_combo(b30_r["dr"], b80_r["dr"], b80_r["tdf"], rs30["dr"], rs80["dr"], rs80["tdf"], b80_r["cal"], b80_r["c300"], wa, wb, f"{sc}_{wnm}", sl_nm))
    for sc in ("w1_t0", "w1_9"):
        b30_r, b80_r = base_sims[sc]
        sl_rows.append(eval_sleeve_combo(b30_r["dr"], b80_r["dr"], b80_r["tdf"], np.zeros_like(b30_r["dr"]), np.zeros_like(b80_r["dr"]), pd.DataFrame(), b80_r["cal"], b80_r["c300"], 1.0, 0.0, f"{sc}_100_0_BASE", "00_NO_SLEEVE"))
    pd.DataFrame(sl_rows).to_csv(w3.OUT_DIR / "q35_sleeve_results.csv", index=False)
    print(f"[Q3.5 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    run_q35()
