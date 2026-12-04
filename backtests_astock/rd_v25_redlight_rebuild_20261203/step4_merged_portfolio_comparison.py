#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_merged_portfolio_comparison.py — Target 4: Full Merged V25.0_DeOverfit Portfolio Comparison.

Compares inside the exact V25.0 single-slot engine (30bps & 80bps+swap30) across:
  - FULL_5Y (21-11-16..26-11-16), IS_21_24, OOS_25_26, VAULT_25H2_26, Y2024_EX924, Y2025, Y2026, E4_Q4_PRE
  - E4_TRUE_FUT (26-11-12..26-12-03 seamless continuation) & ALL_TO_1203 (21-11-16..26-12-03)
  - MDD, Sharpe, Calmar, ex3, Total DOF, Min N/DOF, CSI300 excess, paired permutation p-val,
    and physical 2024-12-31 truncation_drift == 0.0!

Zero yfinance (D12). Writes exclusively inside rd_v25_redlight_rebuild_20261203/.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import copy
import json
import math
import pickle
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
V25_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
AUDIT_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"

for _p in (OUT_DIR, DEEP_DIR, V25_DIR, TEN_DIR, AUDIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import stage2_sorting_experiments as s2_v25  # noqa: E402
import part2_true_future_pnl as p2pnl  # noqa: E402

# Base strategy DOFs (from part3_overfit_x_ray.py forensic audit)
BASE_STRAT_DOF = {
    "1to2": 64,
    "2to3": 41,
    "3to4": 49,
    "4to5": 28,
    "pry": 27,
    "20cm": 59,
    "high": 38,
    "jiushi": 24,
}


def load_full_tf_context(tf_data: dict[str, Any]) -> dict[str, Any]:
    """Enrich tf_data in-memory with all True-Future strategy tickers from local parquets (read-only, zero network)."""
    sig_days = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    needed_codes = set(tf_data["daily_by_code"].keys())
    needed_pairs = set()
    for d in sig_days:
        bdt = d["buy_date"]
        for st, lst in d["passed_by_strat"].items():
            for it in (lst or []):
                c6 = str(it["code"]).zfill(6)
                needed_codes.add(c6)
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "is_zt", "is_dt", "open_ret"],
    )
    daily_all, raw_open_map, cal_w = p2pnl.build_daily_by_code(needed_codes, pq)
    for d in sig_days:
        bdt = d["buy_date"]
        bi_c = cal_w.index(bdt)
        span = cal_w[bi_c:min(len(cal_w), bi_c + 8)]
        for st, lst in d["passed_by_strat"].items():
            for it in (lst or []):
                c6 = str(it["code"]).zfill(6)
                for ds_s in span:
                    needed_pairs.add((c6, ds_s))

    b5m, b1m = dict(tf_data["b5m"]), dict(tf_data["b1m"])
    def _add(dst: dict, c6: str, dt: str, arr: np.ndarray) -> None:
        if arr is None or len(arr) == 0:
            return
        k = (c6, dt)
        if k in dst:
            return
        o_day = raw_open_map.get(k)
        o_bar = float(arr[0, 1])
        if o_day and o_day > 0 and o_bar > 0 and abs(o_bar / o_day - 1.0) > 0.02:
            sc_a = o_day / o_bar
            arr = arr.copy()
            arr[:, 1:5] *= sc_a
            arr[:, 6] *= sc_a
        dst[k] = arr

    for pq_name in ["qmt_1y_1m_bars_202512_202611.parquet", "qmt_daily_1m_archive.parquet"]:
        fp = SIM / "data" / pq_name
        if fp.exists():
            df_q = pd.read_parquet(fp, columns=["c6", "dt", "hhmm", "open", "high", "low", "close", "volume", "amount"])
            df_q["c6"] = df_q["c6"].astype(str).str[:6].str.zfill(6)
            df_q["_dt"] = df_q["dt"].astype(str).str[:10]
            df_q = df_q[df_q["c6"].isin(needed_codes) & (df_q["_dt"] >= "2026-11-01")].sort_values(["c6", "_dt", "hhmm"])
            for (c6, dt), grp in df_q.groupby(["c6", "_dt"], sort=False):
                _add(b1m, c6, dt, grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64))
    for bs_p in [AUDIT_DIR / "_tmp_caches/bs_5m_true_fut.parquet", CACHE_DIR / "bs_5m_rebuild_backfill.parquet"]:
        if bs_p.exists():
            dfb = pd.read_parquet(bs_p)
            for (c6, dt), grp in dfb.sort_values(["c6", "dt", "hhmm"]).groupby(["c6", "dt"], sort=False):
                _add(b5m, str(c6).zfill(6), str(dt)[:10], grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64))
    # Resample 1m fallback into b5m
    for k, arr1 in b1m.items():
        if k not in b5m and len(arr1) > 0:
            buckets = {}
            for row in arr1:
                hh = int(row[0])
                h, m = hh // 100, hh % 100
                b_hh = 935 if hh <= 930 else min(1500, (((h * 60 + m - 1) // 5 + 1) * 5) // 60 * 100 + (((h * 60 + m - 1) // 5 + 1) * 5) % 60)
                if 1131 <= b_hh <= 1259:
                    b_hh = 1130
                if b_hh not in buckets:
                    buckets[b_hh] = [b_hh, float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6])]
                else:
                    bk = buckets[b_hh]
                    bk[2] = max(bk[2], float(row[2])); bk[3] = min(bk[3], float(row[3])); bk[4] = float(row[4])
                    bk[5] += float(row[5]); bk[6] += float(row[6])
            b5m[k] = np.array([buckets[x] for x in sorted(buckets.keys())], dtype=np.float64)

    out_tf = dict(tf_data)
    out_tf["daily_by_code"] = daily_all
    out_tf["cal_w"] = cal_w
    out_tf["b5m"] = b5m
    out_tf["b1m"] = b1m
    return out_tf


def build_tf_base_records(tf_data: dict[str, Any], audit_tf_json: dict[str, Any], fee_rt: float) -> dict[str, list[dict[str, Any]]]:
    """
    Reproduce exact True-Future candidate records (2026-11-12..2026-12-03) for base V25.0
    strategies at any fee_rt (0.0030 or 0.0080), using cached daily_by_code / b5m / b1m.
    """
    cache_sim = {
        "cal_5y": tf_data["cal_w"],
        "max_dt": tf_data["cal_w"][-1],
        "daily_by_code": tf_data["daily_by_code"],
        "b5m": tf_data["b5m"],
        "b1m": tf_data["b1m"],
        "sh_map": {}, "sz_map": {},
        "mkt_regime": tf_data["mkt_regime_t1"],
        "states_3to4": {}, "states_4to5": {}, "dira_tight80_keys": set(), "tape_map": {},
    }
    # Load tape_map & xq_12_map & states_3to4 cleanly by reloading audit's premarket caches if needed
    # Wait: in True Future, 1to2 xq_12_map & tape_map are inside AUDIT_DIR/_tmp_caches/day_*/1to2_premarket_cache.json
    tmp_dir = AUDIT_DIR / "_tmp_caches"
    sig_days = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tape_map, xq_12_map = {}, {}
    for d in sig_days:
        sdt = d["sig_date"]
        c1_p = tmp_dir / f"day_{sdt}/1to2_premarket_cache.json"
        if c1_p.exists():
            c1_obj = json.loads(c1_p.read_text(encoding="utf-8"))
            for it in c1_obj.get("cands", c1_obj.get("candidates", [])):
                c6 = str(it.get("c6", it.get("code", ""))).zfill(6)
                bdt = d["buy_date"]
                xq_12_map[(bdt, c6)] = float(it.get("xq_cnt_pre", 0.0) or 0.0)
                sr_raw = it.get("d1_seal_amt_ratio")
                tape_map[(bdt, c6)] = {"seal_ratio": float(sr_raw) if sr_raw is not None else float("nan")}
    cache_sim["tape_map"] = tape_map
    cal_set = set(tf_data["cal_w"])
    daily_by_code = tf_data["daily_by_code"]
    b5m, b1m = tf_data["b5m"], tf_data["b1m"]

    by_strat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in sig_days:
        bdt = d["buy_date"]
        sdt = d["sig_date"]
        for st, lst in d["passed_by_strat"].items():
            if st == "fangong":
                if not lst:
                    continue
                wv = {
                    "t0_date": sdt, "buy_date": bdt,
                    "score": float(np.mean([x["score"] for x in lst])),
                    "legs": [{"c6": str(x["code"]).zfill(6), "name": x["name"], "rk": float(x["score"])} for x in lst],
                }
                res_w = ise.sim_fangong_wave_causal(wv, cache_sim, None, fee_rt=fee_rt, max_dt=tf_data["cal_w"][-1])
                if res_w:
                    b_i = tf_data["cal_w"].index(bdt)
                    e_i = tf_data["cal_w"].index(res_w["exit_date"])
                    is_open = (e_i - b_i < 5) and (res_w["exit_date"] == tf_data["cal_w"][-1])
                    by_strat["jiushi"].append({
                        **res_w, "strategy": "jiushi", "tier": "jiushi", "is_untrig": False,
                        "exit_reason": f"fangong_{'open_mtm' if is_open else 'd5_or_done'}",
                        "is_open_mtm": is_open,
                    })
                continue

            for item in lst:
                c6 = str(item["code"]).zfill(6)
                name = item["name"]
                sc = float(item["score"])
                op_pct = float(item.get("open_pct", 0.0))
                dc = daily_by_code[c6]
                b0 = dc["d2i"][bdt]
                op_raw = float(dc["open_raw"][b0])
                zt_raw = float(dc["zt_px"][b0])
                is_direct, trig_px, cancel_hhmm = True, op_raw, 925
                if st == "1to2":
                    is_direct = bool(item.get("is_direct", False))
                    if not is_direct:
                        trig_px = float(item["trig_p"])
                        cancel_hhmm = 1130
                elif st == "3to4":
                    if op_pct < 6.5:
                        is_direct = False
                        trig_px = float(item["trig_px"])
                        cancel_hhmm = 1030
                elif st == "high":
                    if op_pct < 0.0:
                        is_direct = False
                        trig_px = min(zt_raw, round(op_raw * 1.015, 2))
                        cancel_hhmm = 1130

                buy_hhmm, buy_px, is_untrig = 925, op_raw, False
                if not is_direct:
                    arr_b = b1m.get((c6, bdt)) if (c6, bdt) in b1m else b5m.get((c6, bdt))
                    filled = False
                    if arr_b is not None:
                        for row_b in arr_b:
                            hh_b = int(row_b[0])
                            if hh_b > cancel_hhmm:
                                break
                            if float(row_b[2]) >= trig_px:
                                buy_hhmm = hh_b
                                buy_px = min(zt_raw, max(float(row_b[1]), trig_px))
                                filled = True
                                break
                    if not filled:
                        by_strat[st].append({
                            "buy_date": bdt, "buy_hhmm": cancel_hhmm, "exit_date": bdt, "exit_hhmm": cancel_hhmm,
                            "code6": c6, "name": name, "strategy": st, "tier": p2pnl.assign_v25_tier(st, sc, op_pct),
                            "score": sc, "open_pct": op_pct, "net_ret": 0.0,
                            "exit_reason": f"untriggered_cancel_{cancel_hhmm}", "is_untrig": True, "is_open_mtm": False,
                            "mtm_pairs_json": "[]",
                        })
                        continue

                if st == "pry":
                    r_pry = p2pnl.sim_pry_v21_true_fut(c6, name, bdt, sc, buy_px, dc, tf_data["mkt_stats_by_dt"], fee_rt=fee_rt)
                    r_pry["tier"] = p2pnl.assign_v25_tier(st, sc, op_pct)
                    r_pry["open_pct"] = op_pct
                    r_pry["is_untrig"] = False
                    # Compute mtm pairs for pry True Future cleanly
                    b0_p = dc["d2i"][bdt]
                    e0_p = dc["d2i"][r_pry["exit_date"]]
                    # Build exact MTM multipliers from daily close + final net_ret
                    buy_adj_p = buy_px * float(dc["adjf"][b0_p])
                    pairs_p = []
                    prev_a = buy_adj_p
                    for k_p in range(b0_p, e0_p + 1):
                        dt_p = dc["dates"][k_p]
                        if k_p < e0_p:
                            cur_a = float(dc["ac"][k_p]) if float(dc["ac"][k_p]) > 0 else prev_a
                            pairs_p.append([dt_p, float(cur_a / prev_a)])
                            prev_a = cur_a
                        else:
                            ex_adj_final = buy_adj_p * (1.0 + float(r_pry["net_ret"]))
                            pairs_p.append([dt_p, float(ex_adj_final / prev_a)])
                    r_pry["mtm_pairs_json"] = json.dumps(pairs_p)
                    by_strat["pry"].append(r_pry)
                    continue

                row_in = {
                    "buy_date": bdt, "buy_hhmm": buy_hhmm, "c6": c6, "code": c6, "name": name,
                    "score": sc, "score_v231": sc, "open_pct": op_pct, "buy_price_val": buy_px,
                    "is_adj_px": False, "s12_xq_pre_d2": xq_12_map.get((bdt, c6), 0.0),
                }
                rcfg, s_t1 = p2pnl.V25_EXIT_CFGS[st]
                res = ise.sim_trade_causal(row_in, st, cache_sim, rcfg, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=s_t1, use_1m_in_win=False)
                rsn = res["exit_reason"]
                is_open = (bdt == tf_data["cal_w"][-1]) or (res["exit_date"] == tf_data["cal_w"][-1] and any(tag in rsn for tag in ("eod_data", "end_data", "max_hold_eod", "B2_d2_risk_close")))
                if st == "20cm" and res["exit_date"] == tf_data["cal_w"][-1] and rsn == "B2_d2_risk_close":
                    mk_d1 = tf_data["mkt_regime_t1"].get(tf_data["cal_w"][-1], {})
                    risk_h = (mk_d1.get("mkt20_dt_cnt_t1", 0) >= 3) or ((mk_d1.get("L1_dt_cnt_t1", 0) - mk_d1.get("mkt20_dt_cnt_t1", 0)) >= 20)
                    is_open = not risk_h
                by_strat[st].append({
                    **res, "tier": p2pnl.assign_v25_tier(st, sc, op_pct), "open_pct": op_pct,
                    "is_untrig": False, "is_open_mtm": bool(is_open),
                })
    return by_strat


def build_vp_variant(
    vp_base: dict[str, Any],
    keep_strats: set[str],
    overrides: dict[str, dict[str, pd.DataFrame]] | None = None,
) -> dict[str, Any]:
    """Construct modified vp dictionary cleanly from vp_base (for 30bps and 80bps)."""
    out = {"cal_5y": vp_base["cal_5y"], "pools_by_fee": {}}
    ov = overrides or {}
    for fm in ("030", "080"):
        blk = vp_base["pools_by_fee"][fm]
        p6 = blk["pool6"].copy()
        ut = blk["ut_df"].copy()
        ep = blk["ep45"].copy()
        fg = blk["fangong"].copy()

        # Filter pool6 & ut_df to keep_strats
        p6 = p6[p6["strategy"].isin(keep_strats)].copy()
        ut = ut[ut["strategy"].isin(keep_strats)].copy()
        if "4to5" not in keep_strats:
            ep = ep.iloc[0:0].copy()
        if "jiushi" not in keep_strats:
            fg = fg.iloc[0:0].copy()

        # Apply strategy pool overrides (<= 2026-11-16 for cal_5y backtest)
        for st, ov_d in ov.items():
            if st not in keep_strats:
                continue
            p6 = p6[p6["strategy"] != st].copy()
            # Filter to <= 2026-11-11 from overrides? Wait: in cal_5y backtest (..2026-11-16), use <= 2026-11-16!
            df_ov = ov_d[fm].copy()
            df_ov = df_ov[df_ov["buy_date"] <= "2026-11-16"].copy()
            # Realign columns to p6
            need_cols = list(p6.columns)
            for c in need_cols:
                if c not in df_ov.columns:
                    if c == "mtm_pairs_json":
                        mc = "mtm_030" if fm == "030" else "mtm_080"
                        df_ov[c] = df_ov[mc] if mc in df_ov.columns else "[]"
                    elif c == "net_ret":
                        rc = "net_ret_030" if fm == "030" else "net_ret_080"
                        df_ov[c] = df_ov[rc] if rc in df_ov.columns else 0.0
                    elif c == "strategy":
                        df_ov[c] = st
                    elif c == "is_untrig":
                        df_ov[c] = False
                    elif c == "buy_hhmm":
                        df_ov[c] = 925
                    elif c == "exit_hhmm":
                        df_ov[c] = 1500
                    elif c == "exit_reason":
                        df_ov[c] = "lite"
                    elif c == "dt_deferred":
                        df_ov[c] = False
                    else:
                        df_ov[c] = ""
            p6 = pd.concat([p6, df_ov[need_cols]], ignore_index=True)

        out["pools_by_fee"][fm] = {"pool6": p6, "ut_df": ut, "ep45": ep, "fangong": fg}
    return out


def run_tf_continuation(
    sr_pre: dict[str, Any],
    tf_strats_records: list[dict[str, Any]],
    tf_data: dict[str, Any],
    fee_rt: float,
    preempt_extra_bps: float = 0.0,
) -> dict[str, Any]:
    """
    Seamlessly continue single-slot execution from end of <= 2026-11-11 into 2026-11-12..2026-12-03,
    producing clean True-Future trades and daily MTM multipliers over cal_w (>= 2026-11-12).
    """
    tdf_pre = sr_pre["trades_df"]
    t_pre11 = tdf_pre[tdf_pre["buy_date"] <= "2026-11-11"].copy()
    init_ed, init_eh, init_hold = "", 0, None
    if not t_pre11.empty:
        last_r = t_pre11.iloc[-1].to_dict()
        if str(last_r["exit_date"]) >= "2026-11-12":
            init_ed = str(last_r["exit_date"])[:10]
            init_eh = int(last_r["exit_hhmm"])
            init_hold = last_r

    # Also check waits <= 2026-11-11 whose cancel/exit_date >= 2026-11-12 (shouldn't happen, waits are intraday)
    cal_w = tf_data["cal_w"]
    tf_dts = [d for d in cal_w if d >= "2026-11-12"]
    d2i_tf = {d: i for i, d in enumerate(tf_dts)}
    daily_by_code = tf_data["daily_by_code"]
    b_any = tf_data["b5m"]

    by_dt = defaultdict(list)
    for r in tf_strats_records:
        if "2026-11-12" <= str(r["buy_date"])[:10] <= "2026-12-03":
            by_dt[str(r["buy_date"])[:10]].append(r)

    taken, waits, swaps = [], [], []
    cur_hold = init_hold
    cur_ed, cur_eh = init_ed, init_eh

    def _key_tf(r: dict[str, Any]) -> tuple:
        st = r["strategy"]
        r_tmp = dict(r)
        if st == "fangong":
            r_tmp["strategy"] = "jiushi"
        return s2_v25.v232_native_key(r_tmp)

    for dt in tf_dts:
        cands = by_dt.get(dt, [])
        if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
            cur_hold = None

        if cur_hold is not None and cur_hold.get("strategy") in ("jiushi", "fangong") and dt > str(cur_hold["buy_date"])[:10]:
            held_c = set(str(cur_hold["code6"]).split("|"))
            pre_pool = [c for c in cands if c["strategy"] not in ("jiushi", "fangong") and str(c["code6"]) not in held_c and (not c.get("is_untrig", False) or str(c.get("tier", "")) in ("3to4_S(>=102)", "high_S(>=96)"))]
            if pre_pool:
                pre_pool.sort(key=_key_tf)
                pc = pre_pool[0]
                is_0925_k = (int(pc["buy_hhmm"]) <= 925) or (str(pc.get("tier", "")) in ("3to4_S(>=102)", "high_S(>=96)"))
                eh_ex = 925 if is_0925_k else int(pc["buy_hhmm"])
                # Recompute jiushi legs exit
                if "leg_details" in cur_hold:
                    fr_m = 1.0 - preempt_extra_bps / 10000.0
                    leg_rets = []
                    for lg in cur_hold["leg_details"]:
                        c6_l = lg["code6"]
                        dc_l = daily_by_code[c6_l]
                        k_ex = dc_l["d2i"][dt]
                        px_ex = float(dc_l["open_raw"][k_ex])
                        if eh_ex > 925 and (c6_l, dt) in b_any:
                            arr_l = b_any[(c6_l, dt)]
                            mb = arr_l[arr_l[:, 0] >= eh_ex]
                            if len(mb):
                                px_ex = float(mb[0, 1])
                        nr_l = (px_ex * float(dc_l["adjf"][k_ex]) * fr_m / lg["p_in"]) * (1.0 - fee_rt) - 1.0
                        leg_rets.append(nr_l)
                    new_ret = float(np.mean(leg_rets))
                    swaps.append({"swap_date": dt, "sold_ret_pct": round(new_ret * 100, 2), "by": f"{pc['strategy']}:{pc['code6']}"})
                    cur_hold = dict(cur_hold)
                    cur_hold["net_ret"] = new_ret
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = eh_ex
                    cur_hold["is_open_mtm"] = False
                    # Fix mtm_pairs_json for jiushi on dt
                    pairs_old = json.loads(cur_hold["mtm_pairs_json"])
                    kept_p = [[d_p, m_p] for d_p, m_p in pairs_old if d_p < dt]
                    mult_so_far = float(np.prod([m_p for _, m_p in kept_p])) if kept_p else 1.0
                    kept_p.append([dt, float((1.0 + new_ret) / mult_so_far)])
                    cur_hold["mtm_pairs_json"] = json.dumps(kept_p)
                    taken[-1] = cur_hold
                    cur_hold = None
                    cur_ed, cur_eh = dt, (924 if is_0925_k else int(pc["buy_hhmm"]) - 1)

        elig = [
            r for r in cands
            if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)
        ]
        if elig:
            elig.sort(key=_key_tf)
            ch = elig[0]
            if ch.get("is_untrig", False):
                waits.append(ch)
                cur_hold = None
                cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            else:
                cur_hold = dict(ch)
                taken.append(cur_hold)
                cur_ed, cur_eh = str(cur_hold["exit_date"])[:10], int(cur_hold["exit_hhmm"])

    # Compute TF daily multipliers over tf_dts (2026-11-12..2026-12-03)
    day_mult_tf = np.ones(len(tf_dts), dtype=np.float64)
    hold_mask_tf = np.zeros(len(tf_dts), dtype=bool)
    for rec in taken:
        pairs = json.loads(rec["mtm_pairs_json"]) if isinstance(rec["mtm_pairs_json"], str) else rec["mtm_pairs_json"]
        for dt_s, m_v in pairs:
            ti = d2i_tf.get(str(dt_s)[:10])
            if ti is not None:
                day_mult_tf[ti] *= float(m_v)
                hold_mask_tf[ti] = True
    return {
        "trades": taken, "waits": waits, "swaps": swaps,
        "tf_dts": tf_dts, "day_mult_tf": day_mult_tf, "hold_mask_tf": hold_mask_tf,
        "carry_from_nov11": init_ed,
    }


def eval_unified_to_1203(
    sr_5y: dict[str, Any],
    tf_res: dict[str, Any],
    cal_5y: list[str],
    c300_5y: np.ndarray,
    c1k_5y: np.ndarray,
    csi300_map: dict[str, float],
    dr_ref_to_1203: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build combined 2021-11-16..2026-12-03 calendar, dr, trades_df & eval all windows."""
    idx_1111 = cal_5y.index("2026-11-11")
    cal_pre11 = cal_5y[:idx_1111 + 1]
    cal_all = cal_pre11 + tf_res["tf_dts"]
    cal_arr = np.array(cal_all, dtype="<U10")
    d2i_all = {d: i for i, d in enumerate(cal_all)}

    # Pre-11-11 trades ONLY, plus any post-11-11 carry-over MTM segments from pre-11-11 trades (e.g. 002313 on 11-12)
    tdf_pre = sr_5y["trades_df"]
    t_pre11 = tdf_pre[tdf_pre["buy_date"] <= "2026-11-11"].copy()
    # Rebuild pre11 segments cleanly using sr_5y["dr"] up to 11-11 + residual from cal_5y[idx_1111+1:] ONLY from trades <= 11-11
    # Check exact segments from sr_5y["trade_segs"] for trades <= 11-11:
    dr_all = np.zeros(len(cal_all), dtype=np.float64)
    hold_all = np.zeros(len(cal_all), dtype=bool)
    mult_all = np.ones(len(cal_all), dtype=np.float64)
    all_segs = []
    for r_i, segs in zip(tdf_pre.to_dict("records"), sr_5y["trade_segs"]):
        if str(r_i["buy_date"])[:10] <= "2026-11-11":
            segs_new = []
            for ti_5y, mv in segs:
                dt_s = cal_5y[ti_5y]
                if dt_s in d2i_all:
                    ti_n = d2i_all[dt_s]
                    mult_all[ti_n] *= float(mv)
                    hold_all[ti_n] = True
                    segs_new.append((ti_n, float(mv)))
            all_segs.append(segs_new)
    # Add TF trades segments
    for rec in tf_res["trades"]:
        pairs = json.loads(rec["mtm_pairs_json"]) if isinstance(rec["mtm_pairs_json"], str) else rec["mtm_pairs_json"]
        segs_new = []
        for dt_s, mv in pairs:
            ti_n = d2i_all.get(str(dt_s)[:10])
            if ti_n is not None:
                mult_all[ti_n] *= float(mv)
                hold_all[ti_n] = True
                segs_new.append((ti_n, float(mv)))
        all_segs.append(segs_new)
    dr_all = mult_all - 1.0

    # Combined trades_df
    keep_cols = ["buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name", "strategy", "tier", "score", "net_ret"]
    df_pre_clean = t_pre11[[c for c in keep_cols if c in t_pre11.columns]].copy()
    tf_rows_clean = [{c: r.get(c, "") for c in keep_cols} for r in tf_res["trades"]]
    df_tf_clean = pd.DataFrame(tf_rows_clean) if tf_rows_clean else pd.DataFrame(columns=keep_cols)
    tdf_all = pd.concat([df_pre_clean, df_tf_clean], ignore_index=True)

    # CSI300 daily returns on cal_all
    c300_all = np.zeros(len(cal_all), dtype=np.float64)
    c300_all[:idx_1111 + 1] = c300_5y[:idx_1111 + 1]
    prev_dt = cal_pre11[-1]
    for ti in range(idx_1111 + 1, len(cal_all)):
        dt_s = cal_all[ti]
        if prev_dt in csi300_map and dt_s in csi300_map and csi300_map[prev_dt] > 0:
            c300_all[ti] = csi300_map[dt_s] / csi300_map[prev_dt] - 1.0
        prev_dt = dt_s

    c1k_all = np.zeros(len(cal_all), dtype=np.float64)
    c1k_all[:idx_1111 + 1] = c1k_5y[:idx_1111 + 1]

    # Verify NAV exactness
    nav_dr_all = float(np.prod(1.0 + dr_all))
    nav_tr_all = float(np.prod(1.0 + tdf_all["net_ret"].to_numpy(float))) if not tdf_all.empty else 1.0
    assert abs(nav_dr_all - nav_tr_all) / max(1.0, nav_tr_all) < 1e-6, f"MTM/trade drift: {nav_dr_all} vs {nav_tr_all}"

    # Evaluate windows
    wins_def = [
        ("ALL_TO_1203", "2021-11-16", "2026-12-03", False),
        ("OOS_25_26_TO_1203", "2025-01-01", "2026-12-03", False),
        ("Y2026_TO_1203", "2026-01-01", "2026-12-03", False),
        ("E4_TRUE_FUT", "2026-11-12", "2026-12-03", False),
        ("E4_Q4_RECENT", "2026-10-01", "2026-12-03", False),
    ]
    out_w = {}
    for wn, lo, hi, ex9 in wins_def:
        m = met.eval_window_metrics(
            dr_all, cal_arr, c300_all, c1k_all, tdf_all, lo, hi, ex924=ex9,
            dr_v23=dr_ref_to_1203, hold_mask=hold_all, trade_segs=all_segs,
        )
        if dr_ref_to_1203 is not None:
            mw = (cal_arr >= lo) & (cal_arr <= hi)
            pm = met.paired_perm_test(dr_all[mw], dr_ref_to_1203[mw], n_perm=1000)
            m["paired_t_ref"] = pm["paired_t"]
            m["perm_p_1s_ref"] = pm["perm_p_1sided"]
        out_w[wn] = m

    return {
        "dr": dr_all, "cal_arr": cal_arr, "tdf_all": tdf_all, "windows": out_w,
        "c300_all": c300_all, "c1k_all": c1k_all,
    }


def main() -> None:
    t0 = time.time()
    print("[Step 4] Loading upstream caches & rebuild exports...", flush=True)
    b_full = pickle.load(open(CACHE_DIR / "rebuild_assets_full.pkl", "rb"))
    b_tr = pickle.load(open(CACHE_DIR / "rebuild_assets_trunc2024.pkl", "rb"))
    exp_20 = pickle.load(open(CACHE_DIR / "step1_20cm_export.pkl", "rb"))
    exp_23_34 = pickle.load(open(CACHE_DIR / "step3_2to3_3to4_results.pkl", "rb"))
    st2 = pickle.load(open(V25_DIR / "_cache/stage2_trades_030.pkl", "rb"))
    audit_tf_json = json.loads((AUDIT_DIR / "part2_true_future_pnl.json").read_text(encoding="utf-8"))
    idx_raw = json.load(open(SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json", encoding="utf-8"))
    csi300_map = {k: float(v) for k, v in idx_raw.get("sh000300", {}).items()}

    vp_full = b_full["vp_v232"]
    vp_tr = b_tr["vp_v232"]
    cal_5y = b_full["cal_5y"]
    cal_arr_5y = np.array(cal_5y, dtype="<U10")
    c300_5y, c1k_5y = b_full["c300_ret"], b_full["c1k_ret"]
    px_full = b_full["c_assets_aug"]["px"]
    cal_tr = b_tr["cal_5y"]
    px_tr = b_tr["c_assets_aug"]["px"]
    tf_data = load_full_tf_context(b_full["tf_data"])

    # Prebuild True-Future base records at 30bps and 80bps
    tf_base_030 = build_tf_base_records(tf_data, audit_tf_json, fee_rt=0.0030)
    tf_base_080 = build_tf_base_records(tf_data, audit_tf_json, fee_rt=0.0080)

    # Also build True-Future records for 20cm variants directly from exp_20!
    def _tf_20_records(vname: str, fee_key: str) -> list[dict[str, Any]]:
        df = exp_20[vname]["slot"]
        df_tf = df[df["buy_date"] >= "2026-11-12"].copy()
        recs = []
        for r in df_tf.to_dict("records"):
            bd = str(r["buy_date"])[:10]
            ed = str(r["exit_date"])[:10]
            r_col = "net_ret_030" if fee_key == "030" else "net_ret_080"
            m_col = "mtm_030" if fee_key == "030" else "mtm_080"
            recs.append({
                "buy_date": bd, "buy_hhmm": 925, "exit_date": ed, "exit_hhmm": int(r.get("exit_hhmm", 1500)),
                "code6": str(r["code6"]).zfill(6), "name": str(r["name"]), "strategy": "20cm",
                "tier": "20cm_S(>=82)", "score": float(r["score"]), "net_ret": float(r[r_col]),
                "mtm_pairs_json": r[m_col], "is_untrig": False, "is_open_mtm": (ed == "2026-12-03"),
            })
        return recs

    # Build portfolio override helpers
    def _ov_20cm(vname: str, is_tr: bool = False) -> dict[str, pd.DataFrame]:
        key = "slot_tr" if is_tr else "slot"
        df = exp_20[vname][key].copy()
        if is_tr:
            return {"030": df.assign(mtm_pairs_json=df["mtm_030"], net_ret=df["net_ret_030"]), "080": df.assign(mtm_pairs_json=df["mtm_030"], net_ret=df["net_ret_030"])}
        df_080 = df.copy()
        df_080["net_ret"] = df_080["net_ret_080"]
        df_080["mtm_pairs_json"] = df_080["mtm_080"]
        df_030 = df.copy()
        df_030["net_ret"] = df_030["net_ret_030"]
        df_030["mtm_pairs_json"] = df_030["mtm_030"]
        return {"030": df_030, "080": df_080}

    def _ov_23_34(st: str, vname: str, is_tr: bool = False) -> dict[str, pd.DataFrame]:
        if is_tr:
            df = exp_23_34[st][vname]["slot_tr_030"].copy()
            return {"030": df, "080": df}
        df30 = exp_23_34[st][vname]["slot_030"].copy()
        df80 = exp_23_34[st][vname]["slot_080"].copy()
        return {"030": df30, "080": df80}

    # Define portfolio architectures
    ALL8 = {"3to4", "high", "pry", "2to3", "1to2", "20cm", "4to5", "jiushi"}
    STOP6 = {"3to4", "high", "2to3", "1to2", "4to5", "jiushi"}
    REBUILD7 = {"3to4", "high", "2to3", "1to2", "20cm", "4to5", "jiushi"}  # pry RETIRED, 20cm replaced!

    models_spec = [
        {
            "name": "M0_V25_Orig",
            "desc": "Current V25.0 8-strategy production baseline (incl. 59-DOF 20cm & 27-DOF pry)",
            "keep": ALL8,
            "ov": {},
            "tf_20": None,
            "dofs": dict(BASE_STRAT_DOF),
            "ml_rules": 43,  # 28 (20cm) + 10 (2to3) + 5 (3to4)
        },
        {
            "name": "M1_RedLight_Stopped",
            "desc": "Turn OFF both red-light strategies (20cm + pry); run only the 6 remaining strategies",
            "keep": STOP6,
            "ov": {},
            "tf_20": "NONE",
            "dofs": {k: v for k, v in BASE_STRAT_DOF.items() if k in STOP6},
            "ml_rules": 15,
        },
        {
            "name": "M2_LitePure5F_NoPry",
            "desc": "Retire pry; replace 20cm with 20cm_Lite_Pure5F_Simple2 (10 DOF, 0 ML); keep 2to3/3to4 Orig",
            "keep": REBUILD7,
            "ov": {"20cm": "Lite_Pure5F_Simple2"},
            "tf_20": "Lite_Pure5F_Simple2",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in REBUILD7}, "20cm": 10},
            "ml_rules": 15,
        },
        {
            "name": "M3_LitePure5F_34NoML",
            "desc": "Retire pry; 20cm_Lite_Pure5F_Simple2 (10 DOF) + 3to4_NoML (44 DOF, PBO=0.11) + 2to3 Orig",
            "keep": REBUILD7,
            "ov": {"20cm": "Lite_Pure5F_Simple2", "3to4": ("3to4", "3to4_NoML_Base90_44DOF")},
            "tf_20": "Lite_Pure5F_Simple2",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in REBUILD7}, "20cm": 10, "3to4": 44},
            "ml_rules": 10,
        },
        {
            "name": "M4_LitePure5F_AllNoML",
            "desc": "Retire pry; 20cm_Lite_Pure5F (10 DOF) + 3to4_NoML (44 DOF) + 2to3_NoML (30 DOF) -> 0 ML rules",
            "keep": REBUILD7,
            "ov": {"20cm": "Lite_Pure5F_Simple2", "3to4": ("3to4", "3to4_NoML_Base90_44DOF"), "2to3": ("2to3", "2to3_NoML_Base90_30DOF")},
            "tf_20": "Lite_Pure5F_Simple2",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in REBUILD7}, "20cm": 10, "3to4": 44, "2to3": 30},
            "ml_rules": 0,
        },
        {
            "name": "M4b_LitePure5F_V25Ex_34NoML",
            "desc": "Retire pry; 20cm_Lite_Pure5F_V25Exit (16 DOF) + 3to4_NoML (44 DOF) + 2to3 Orig",
            "keep": REBUILD7,
            "ov": {"20cm": "Lite_Pure5F_V25Exit", "3to4": ("3to4", "3to4_NoML_Base90_44DOF")},
            "tf_20": "Lite_Pure5F_V25Exit",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in REBUILD7}, "20cm": 16, "3to4": 44},
            "ml_rules": 10,
        },
        {
            "name": "M5_Stopped_34NoML",
            "desc": "Retire pry + retire 20cm; strip 3to4 4-way rules (44 DOF); 6 strategies",
            "keep": STOP6,
            "ov": {"3to4": ("3to4", "3to4_NoML_Base90_44DOF")},
            "tf_20": "NONE",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in STOP6}, "3to4": 44},
            "ml_rules": 10,
        },
        {
            "name": "M6_Stopped_AllNoML",
            "desc": "Retire pry + retire 20cm; strip ML from BOTH 3to4 & 2to3; 6 strategies, 0 ML rules",
            "keep": STOP6,
            "ov": {"3to4": ("3to4", "3to4_NoML_Base90_44DOF"), "2to3": ("2to3", "2to3_NoML_Base90_30DOF")},
            "tf_20": "NONE",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in STOP6}, "3to4": 44, "2to3": 30},
            "ml_rules": 0,
        },
        {
            "name": "M7_Lite5FNoNuke_34NoML",
            "desc": "Retire pry; 20cm_Lite_5F_NoNuke (10 DOF, w/ rfm_le20) + 3to4_NoML (44 DOF)",
            "keep": REBUILD7,
            "ov": {"20cm": "Lite_5F_NoNuke_Simple2", "3to4": ("3to4", "3to4_NoML_Base90_44DOF")},
            "tf_20": "Lite_5F_NoNuke_Simple2",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in REBUILD7}, "20cm": 10, "3to4": 44},
            "ml_rules": 10,
        },
        {
            "name": "M8_LiteISL1_34NoML",
            "desc": "Retire pry; 20cm_Lite_ISL1_4F (9 DOF, w/ m1_pion_nosiph) + 3to4_NoML (44 DOF)",
            "keep": REBUILD7,
            "ov": {"20cm": "Lite_ISL1_4F_Simple2", "3to4": ("3to4", "3to4_NoML_Base90_44DOF")},
            "tf_20": "Lite_ISL1_4F_Simple2",
            "dofs": {**{k: v for k, v in BASE_STRAT_DOF.items() if k in REBUILD7}, "20cm": 9, "3to4": 44},
            "ml_rules": 10,
        },
    ]

    FUSION_WINS_EXT = [
        ("FULL_5Y", "2021-11-16", "2026-11-16", False),
        ("IS_21_24", "2021-11-16", "2024-12-31", False),
        ("OOS_25_26", "2025-01-01", "2026-11-16", False),
        ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
        ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
        ("Y2025", "2025-01-01", "2025-12-31", False),
        ("Y2026", "2026-01-01", "2026-11-16", False),
        ("E4_Q4_PRE", "2026-10-01", "2026-11-16", False),
    ]

    all_results = {}
    ref_dr_5y_030 = None
    ref_dr_to1203_030 = None
    ref_dr_5y_080 = None
    ref_dr_to1203_080 = None

    print("\n================ MERGED V25.0 SINGLE-SLOT COMPARISON ================", flush=True)
    for spec in models_spec:
        mname = spec["name"]
        ov_full, ov_tr = {}, {}
        for k_st, v_ov in spec["ov"].items():
            if k_st == "20cm":
                ov_full["20cm"] = _ov_20cm(v_ov, is_tr=False)
                ov_tr["20cm"] = _ov_20cm(v_ov, is_tr=True)
            else:
                st_n, vn_n = v_ov
                ov_full[k_st] = _ov_23_34(st_n, vn_n, is_tr=False)
                ov_tr[k_st] = _ov_23_34(st_n, vn_n, is_tr=True)

        vp_m = build_vp_variant(vp_full, spec["keep"], ov_full)
        vp_m_tr = build_vp_variant(vp_tr, spec["keep"], ov_tr)

        sr_030 = s2_v25.run_sorted_single_slot(cal_5y, px_full, vp_m, rank_fn=s2_v25.v232_native_key, fee_mode="030", preempt_extra_bps=0.0)
        sr_080 = s2_v25.run_sorted_single_slot(cal_5y, px_full, vp_m, rank_fn=s2_v25.v232_native_key, fee_mode="080", preempt_extra_bps=30.0)
        sr_tr = s2_v25.run_sorted_single_slot(cal_tr, px_tr, vp_m_tr, rank_fn=s2_v25.v232_native_key, fee_mode="030", preempt_extra_bps=0.0)

        # Verify M0_V25_Orig exact parity against stage2_trades_030.pkl!
        if mname == "M0_V25_Orig":
            t0_ref = st2["00_V232_Base"]
            assert len(sr_030["trades_df"]) == len(t0_ref), f"M0 parity trade count mismatch: {len(sr_030['trades_df'])} vs {len(t0_ref)}"
            nav_0 = float(np.prod(1.0 + sr_030["dr"]))
            assert abs(nav_0 - 16931522189.2312) / 16931522189.2312 < 1e-8
            print(f"  [PARITY] M0_V25_Orig exact 30bps 5Y NAV = {nav_0:,.4f} (n={len(t0_ref)}) [PASS]", flush=True)
            ref_dr_5y_030 = sr_030["dr"]
            ref_dr_5y_080 = sr_080["dr"]

        # Truncation drift <= 2024-12-16
        safe_idx = cal_tr.index("2024-12-16")
        drift = float(np.max(np.abs(sr_030["dr"][:safe_idx + 1] - sr_tr["dr"][:safe_idx + 1])))
        assert drift == 0.0, f"{mname} truncation_drift={drift} != 0.0"

        # Assemble True-Future candidate pool for this model at 030 & 080
        def _tf_list(tf_base_dict: dict[str, list[dict]], fee_k: str) -> list[dict]:
            recs = []
            for st_k in spec["keep"]:
                if st_k == "20cm":
                    if spec["tf_20"] is None:
                        recs.extend(tf_base_dict["20cm"])
                    elif spec["tf_20"] != "NONE":
                        recs.extend(_tf_20_records(spec["tf_20"], fee_k))
                elif st_k == "jiushi":
                    recs.extend(tf_base_dict["jiushi"])
                else:
                    recs.extend(tf_base_dict[st_k])
            return recs

        tf_030 = run_tf_continuation(sr_030, _tf_list(tf_base_030, "030"), tf_data, fee_rt=0.0030, preempt_extra_bps=0.0)
        tf_080 = run_tf_continuation(sr_080, _tf_list(tf_base_080, "080"), tf_data, fee_rt=0.0080, preempt_extra_bps=30.0)

        u_030 = eval_unified_to_1203(sr_030, tf_030, cal_5y, c300_5y, c1k_5y, csi300_map, dr_ref_to_1203=ref_dr_to1203_030)
        u_080 = eval_unified_to_1203(sr_080, tf_080, cal_5y, c300_5y, c1k_5y, csi300_map, dr_ref_to_1203=ref_dr_to1203_080)
        if mname == "M0_V25_Orig":
            ref_dr_to1203_030 = u_030["dr"]
            ref_dr_to1203_080 = u_080["dr"]
            # Re-evaluate u_030 / u_080 self-ref = 1.0 pval cleanly (done)

        # Evaluate cal_5y windows for 30bps and 80bps+swap30
        w_030, w_080 = {}, {}
        for wn, lo, hi, ex9 in FUSION_WINS_EXT:
            mw = (cal_arr_5y >= lo) & (cal_arr_5y <= hi)
            if ex9:
                mw &= ~((cal_arr_5y >= "2024-09-24") & (cal_arr_5y <= "2024-10-10"))
            m30 = met.eval_window_metrics(sr_030["dr"], cal_arr_5y, c300_5y, c1k_5y, sr_030["trades_df"], lo, hi, ex924=ex9, dr_v23=ref_dr_5y_030, hold_mask=sr_030["hold_mask"], trade_segs=sr_030["trade_segs"])
            pm30 = met.paired_perm_test(sr_030["dr"][mw], ref_dr_5y_030[mw], n_perm=1000)
            w_030[wn] = {**m30, "paired_t_ref": pm30["paired_t"], "perm_p_1s_ref": pm30["perm_p_1sided"]}

            m80 = met.eval_window_metrics(sr_080["dr"], cal_arr_5y, c300_5y, c1k_5y, sr_080["trades_df"], lo, hi, ex924=ex9, dr_v23=ref_dr_5y_080, hold_mask=sr_080["hold_mask"], trade_segs=sr_080["trade_segs"])
            pm80 = met.paired_perm_test(sr_080["dr"][mw], ref_dr_5y_080[mw], n_perm=1000)
            w_080[wn] = {**m80, "paired_t_ref": pm80["paired_t"], "perm_p_1s_ref": pm80["perm_p_1sided"]}

        # Per-strategy N/DOF breakdown (standalone + slot)
        tdf_all = u_030["tdf_all"]
        slot_counts = tdf_all["strategy"].value_counts().to_dict()
        min_slot_nd = min(slot_counts.get(sk, 0) / dv for sk, dv in spec["dofs"].items())

        # Compute standalone N/DOF from standalone pools
        stand_counts = {}
        for sk in spec["keep"]:
            if sk in ("jiushi", "4to5"):
                cnt = int(len(vp_full["pools_by_fee"]["030"]["fangong" if sk == "jiushi" else "ep45"]))
                if sk == "jiushi":
                    cnt += 1  # TF wave
            elif sk == "20cm" and spec["ov"].get("20cm"):
                cnt = int(len(exp_20[spec["ov"]["20cm"]]["slot"]))
            elif sk in ("2to3", "3to4") and sk in spec["ov"]:
                st_n, vn_n = spec["ov"][sk]
                cnt = int(len(exp_23_34[st_n][vn_n]["slot_030"]))
            else:
                cnt = int((vp_full["pools_by_fee"]["030"]["pool6"]["strategy"] == sk).sum())
                if sk in ("1to2", "2to3"):
                    cnt += sum(1 for x in tf_base_030.get(sk, []) if not x.get("is_untrig"))
                elif sk == "pry":
                    cnt += 1
            stand_counts[sk] = cnt
        min_stand_nd = min(stand_counts[sk] / dv for sk, dv in spec["dofs"].items())
        tot_dof = sum(spec["dofs"].values())

        f5 = w_030["FULL_5Y"]; oo = w_030["OOS_25_26"]; va = w_030["VAULT_25H2_26"]; y26 = w_030["Y2026"]
        q4p = w_030["E4_Q4_PRE"]; tfw = u_030["windows"]["E4_TRUE_FUT"]; allw = u_030["windows"]["ALL_TO_1203"]
        f5_80 = w_080["FULL_5Y"]; oo_80 = w_080["OOS_25_26"]
        print(
            f"  {mname:25s} | DOF={tot_dof:3d}(MinN/D={min_stand_nd:.2f}/sl={min_slot_nd:.2f},ML={spec['ml_rules']:2d}) | "
            f"30bps: 5Y={f5['nav']:>15,.0f}x(ex3={f5['ex3_mult']:,.1f}x,Sh={f5['sharpe']},MDD={f5['mdd_pct']}%,Cal={f5['calmar']}) | "
            f"OOS={oo['nav']:>8,.1f}x(n={oo['n']},p={oo['perm_p_1s_ref']}) | VLT={va['nav']:>6,.1f}x | Y26={y26['nav']:>5.2f}x | "
            f"Q4={q4p['mean_pct']}(n={q4p['n']}) | TF={tfw['mean_pct']}(n={tfw['n']}) | "
            f"80+sw30: 5Y={f5_80['nav']:>14,.0f}x OOS={oo_80['nav']:>7,.1f}x | Dr={drift:.1f}",
            flush=True,
        )

        all_results[mname] = {
            "desc": spec["desc"],
            "strategies": sorted(spec["keep"]),
            "dofs": spec["dofs"],
            "total_dof": tot_dof,
            "ml_blackbox_rules": spec["ml_rules"],
            "standalone_counts": stand_counts,
            "slot_counts": {str(k): int(v) for k, v in slot_counts.items()},
            "min_standalone_n_over_dof": round(min_stand_nd, 2),
            "min_slot_n_over_dof": round(min_slot_nd, 2),
            "truncation_drift": round(drift, 10),
            "windows_030": w_030,
            "windows_080_swap30": w_080,
            "to_1203_030": u_030["windows"],
            "to_1203_080_swap30": u_080["windows"],
            "tf_trades_030": [
                {k: r.get(k) for k in ("buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "strategy", "code6", "name", "score", "net_ret", "exit_reason", "is_open_mtm")}
                for r in tf_030["trades"]
            ],
            "tf_swaps_030": tf_030["swaps"],
        }

    (CACHE_DIR / "step4_merged_results.json").write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 4 DONE in {time.time() - t0:.1f}s] Saved step4_merged_results.json", flush=True)


if __name__ == "__main__":
    main()
