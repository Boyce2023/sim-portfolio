#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s42_pool_lib.py — Full pre-threshold 5Y+TF candidate pools & causal TF trade simulator."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
P3_V22_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
V25_RED_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
V25_SORT_DIR = SIM / "backtests_astock/rd_v25_score_priority_forward_mirror_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
AUDIT_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"
SCRIPTS_DIR = SIM / "scripts"
LADDER_AUDIT_DIR = SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"

for _p in (W2_DIR, P3_V22_DIR, V25_RED_DIR, V25_SORT_DIR, TEN_DIR, DEEP_DIR, AUDIT_DIR, SCRIPTS_DIR, LADDER_AUDIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2_data_lib as w2  # noqa: E402
import _v22_engine as v22  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import step2_run_ladder_legs_audit as s2_lad  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import part2_true_future_pnl as p2pnl  # noqa: E402
import fast_1to2_today as f12  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import replay_helpers as rh  # noqa: E402
from _s42_mainline_pit import MainlineTable2PIT  # noqa: E402


def _build_tf_sim_context(P: dict[str, Any], extra_codes: set[str]) -> dict[str, Any]:
    """Build causal intraday sim context for any newly-passing TF candidates (<= 2026-12-03)."""
    tf = P["tf_data_full"]
    cal_w = tf["cal_w"]
    daily_by_code = dict(tf["daily_by_code"])
    missing_c = extra_codes - set(daily_by_code.keys())
    if missing_c:
        pq = pd.read_parquet(
            SIM / "data/feature_store/stock_flow_chip_pit.parquet",
            columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "is_zt", "is_dt", "open_ret"],
        )
        d_extra, _, _ = p2pnl.build_daily_by_code(missing_c, pq)
        daily_by_code.update(d_extra)

    b5m = dict(tf["b5m"])
    b1m = dict(tf["b1m"])
    if missing_c:
        for pq_name in ["qmt_daily_1m_archive.parquet", "qmt_1y_1m_bars_202512_202611.parquet"]:
            fp = SIM / "data" / pq_name
            if not fp.exists():
                continue
            df_q = pd.read_parquet(fp, columns=["c6", "dt", "hhmm", "open", "high", "low", "close", "volume", "amount"])
            df_q["c6"] = df_q["c6"].astype(str).str[:6].str.zfill(6)
            df_q["_dt"] = df_q["dt"].astype(str).str[:10]
            df_q = df_q[df_q["c6"].isin(missing_c) & (df_q["_dt"] >= "2026-11-01")].sort_values(["c6", "_dt", "hhmm"])
            for (c6, dt), grp in df_q.groupby(["c6", "_dt"], sort=False):
                if (c6, dt) not in b1m:
                    b1m[(c6, dt)] = grp[["hhmm", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
        for k, arr1 in b1m.items():
            if k not in b5m and len(arr1) > 0:
                buckets: dict[int, list[float]] = {}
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

    return {
        "cal_5y": cal_w, "max_dt": cal_w[-1], "daily_by_code": daily_by_code,
        "b5m": b5m, "b1m": b1m, "sh_map": {}, "sz_map": {},
        "mkt_regime": tf["mkt_regime_t1"], "states_3to4": {}, "states_4to5": {},
        "dira_tight80_keys": set(), "tape_map": {},
    }


def _sim_tf_one(
    strat: str, bdt: str, c6: str, name: str, sc: float, op_pct: float,
    buy_hhmm: int, buy_px: float, xq_pre: float, cache_sim: dict[str, Any], cal_set: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    row_in = {
        "buy_date": bdt, "buy_hhmm": buy_hhmm, "c6": c6, "code": c6, "name": name,
        "score": sc, "score_v231": sc, "open_pct": op_pct, "buy_price_val": buy_px,
        "is_adj_px": False, "s12_xq_pre_d2": xq_pre,
    }
    rcfg, s_t1 = p2pnl.V25_EXIT_CFGS[strat]
    r30 = ise.sim_trade_causal(row_in, strat, cache_sim, rcfg, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=s_t1, use_1m_in_win=False)
    r80 = ise.sim_trade_causal(row_in, strat, cache_sim, rcfg, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=s_t1, use_1m_in_win=False)
    return r30, r80


def _extract_tf_full_1to2_2to3(P: dict[str, Any], tf_030: dict[str, Any], tf_080: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract TF (2026-11-12..2026-12-03) full candidates for 1to2 (near-thr+passed) and 2to3 (score>=75+passed)."""
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    sh21.CAUSAL_CACHE_PKL = str(tmp / "causal_20261111.pkl")
    causal = sh21.build_or_load_causal_cache(force_refresh=False, cutoff_dt="2026-11-11")

    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("1to2", [])}
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("1to2", [])}
    tf80_23 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("2to3", [])}
    tf30_23 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("2to3", [])}

    rows_12, rows_23, need_sim = [], [], set()
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        dd = tmp / f"day_{sdt}"
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c1 = json.loads((dd / "1to2_premarket_cache.json").read_text(encoding="utf-8"))
        mkt1 = c1.get("mkt_sentiment", {})
        thr1 = float(mkt1.get("tot_thr", 329.8 if float(mkt1.get("d1_1to2_seal_rate", 0.55)) > 0.75 else 304.8))
        df1, _ = f12.evaluate_1to2_v19_df(c1, q, mock_map={})
        if not df1.empty:
            for r in df1.to_dict("records"):
                c6 = str(r["c6"]).zfill(6)
                is_p = bool(r["passed_base"])
                cand_elig = bool(r["purifier_ok"] and r["pass_l3"] and r["pass_nd"] and r["o_ok"] and r["is_buyable_open"] and r["tot_v18"] >= thr1 - 25.0)
                if not (is_p or cand_elig):
                    continue
                if (bdt, c6) not in tf30_12:
                    need_sim.add(c6)
                rows_12.append({"dt": bdt, "c6": c6, "name": str(r.get("name", c6)), "score": float(r["tot_v18"]), "thr_eff": thr1, "sv_off": float(r["rank_sv"]) - float(r["tot_v18"]), "open_pct": float(r["o_pct"]), "trig_p": float(r["trig_p"]), "is_direct": bool(r["is_direct_open"]), "xq_pre": float(r.get("xq_cnt_pre", 0.0) or 0.0), "base_pass": is_p})

        c23 = json.loads((dd / "2to3_premarket_cache.json").read_text(encoding="utf-8"))
        t1 = json.loads((dd / "t1_cache.json").read_text(encoding="utf-8"))
        mkt_f, stocks_f = t1["mkt"], t1["stocks"]
        yest_zt = int(round(float(mkt_f.get("mkt10_zt_est_t1", 50))))
        c23_list = c23.get("candidates", [])
        c23_card = causal["models"]["2to3"]
        f23_rows = sh21.attach_dyn_pairs_by_name([sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(rc["code"], {}), None, None) for rc in c23_list], c23_card)
        d23 = sh21.score_card_by_name(f23_rows, c23_card) if (yest_zt < 45 and c23_list) else np.zeros(len(c23_list), dtype=int)
        for idx, rc in enumerate(c23_list):
            c6 = str(rc["code"]).zfill(6)
            rq = q.get(c6, {})
            opn = float(rq.get("open", 0.0) or 0.0)
            op = float(rq.get("opct", 0.0)) if opn > 0 else 0.0
            pre_c = float(rc.get("prev_close", 0.0)) or float(rq.get("pre", 0.0))
            zt = float(np.floor(pre_c * 1.10 * 100.0 + 0.5) / 100.0) if pre_c > 0 else 999.0
            is_yz = bool(rq.get("is_yizi", False) or opn >= zt - 0.005)
            buyable = bool(opn > 0 and not is_yz)
            ev = f23.evaluate_2to3_candidate(rc, op, buyable)
            sc_s = float(ev["score"]) + float(d23[idx])
            other_v = [vt for vt in ev.get("veto_reasons", []) if "总分" not in str(vt) and "未过" not in str(vt)]
            if not (buyable and not other_v and sc_s >= 75.0):
                continue
            if (bdt, c6) not in tf30_23:
                need_sim.add(c6)
            rows_23.append({"dt": bdt, "c6": c6, "name": str(rc.get("name") or rq.get("name", c6)), "score": sc_s, "thr_eff": 90.0, "open_pct": op, "plate_sz": float(rc.get("plate_sz", 0.0) or 0.0), "buy_px": opn, "base_pass": bool(sc_s >= 90.0)})

    cache_sim = _build_tf_sim_context(P, need_sim)
    cal_set = set(P["tf_data_full"]["cal_w"])
    dc_map = cache_sim["daily_by_code"]

    def _fill_sim(rows: list[dict[str, Any]], strat: str, tf30_map: dict, tf80_map: dict) -> pd.DataFrame:
        out = []
        for r in rows:
            key = (r["dt"], r["c6"])
            if key in tf30_map:
                t3 = tf30_map[key]
                pairs30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
                r30 = float(t3["net_ret"])
                r80 = tf80_map.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
                out.append({
                    "dt": r["dt"], "exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]),
                    "exit_hhmm": int(t3["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "score": r["score"],
                    "thr_eff": r["thr_eff"], "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": pairs30,
                    "is_untrig": bool(t3.get("is_untrig", False)), "exit_at_open": False, "b_open_h": False,
                    "is_cb_loss": False, "sort_key_extra": (r.get("sv_off", 0.0), 0.0) if strat == "1to2" else (-r["open_pct"], -r["plate_sz"]),
                    "open_pct": r["open_pct"], "base_pass": r["base_pass"], "can_buy_hygiene": True, "sim_ok": not bool(t3.get("is_untrig", False)),
                })
            else:
                dc = dc_map.get(r["c6"])
                if dc is None or r["dt"] not in dc["d2i"]:
                    continue
                b0 = dc["d2i"][r["dt"]]
                op_raw = float(dc["open_raw"][b0])
                zt_raw = float(dc["zt_px"][b0])
                bh, bpx, untr = 925, op_raw, False
                if strat == "1to2" and not r["is_direct"]:
                    arr_b = cache_sim["b1m"].get(key) if key in cache_sim["b1m"] else cache_sim["b5m"].get(key)
                    filled = False
                    if arr_b is not None:
                        for rb in arr_b:
                            if int(rb[0]) > 1130:
                                break
                            if float(rb[2]) >= r["trig_p"]:
                                bh = int(rb[0])
                                bpx = min(zt_raw, max(float(rb[1]), r["trig_p"]))
                                filled = True
                                break
                    if not filled:
                        untr = True
                if untr:
                    out.append({
                        "dt": r["dt"], "exit_dt": r["dt"], "buy_hhmm": 1130, "exit_hhmm": 1130,
                        "c6": r["c6"], "name": r["name"], "score": r["score"], "thr_eff": r["thr_eff"],
                        "net_ret_030": 0.0, "net_ret_080": 0.0, "mtm_pairs_030": [], "is_untrig": True,
                        "exit_at_open": False, "b_open_h": False, "is_cb_loss": False,
                        "sort_key_extra": (r.get("sv_off", 0.0), 0.0), "open_pct": r["open_pct"],
                        "base_pass": r["base_pass"], "can_buy_hygiene": False, "sim_ok": False,
                    })
                else:
                    s30, s80 = _sim_tf_one(strat, r["dt"], r["c6"], r["name"], r["score"], r["open_pct"] * 100.0, bh, bpx, r.get("xq_pre", 0.0), cache_sim, cal_set)
                    p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
                    out.append({
                        "dt": r["dt"], "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]),
                        "exit_hhmm": int(s30["exit_hhmm"]), "c6": r["c6"], "name": r["name"], "score": r["score"],
                        "thr_eff": r["thr_eff"], "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]),
                        "mtm_pairs_030": p30, "is_untrig": False, "exit_at_open": False, "b_open_h": False,
                        "is_cb_loss": False,
                        "sort_key_extra": (r.get("sv_off", 0.0), 0.0) if strat == "1to2" else (-r["open_pct"], -r["plate_sz"]),
                        "open_pct": r["open_pct"], "base_pass": r["base_pass"], "can_buy_hygiene": True, "sim_ok": True,
                    })
        return pd.DataFrame(out)

    return _fill_sim(rows_12, "1to2", tf30_12, tf80_12), _fill_sim(rows_23, "2to3", tf30_23, tf80_23)


def load_all_full_pools() -> dict[str, Any]:
    """Load 5Y+TF full pre-threshold pools for 1to2, 2to3, 3to4, 4to5 + attach strictly T-1 Table 2 features."""
    with open(w2.REBUILD_FULL_PKL, "rb") as f:
        ra_full = pickle.load(f)
    with open(w2.TRIB_PRE_PKL, "rb") as f:
        P = pickle.load(f)
    audit_tf = json.loads(w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(P["tf_data_full"], audit_tf, fee_rt=0.0080)
    cal, c300, c1k = s2_lad._build_5y_cal_and_bench(ra_full, P)
    cal_5y_v22 = [str(x)[:10] for x in ra_full["c_v22"]["cal_5y"]]

    tf_12, tf_23 = _extract_tf_full_1to2_2to3(P, tf_030, tf_080)
    pit = MainlineTable2PIT()

    c_v22 = ra_full["c_v22"]
    pools: dict[str, dict[str, Any]] = {}

    # 1to2
    p12_5y = c_v22["pools_ext"]["1to2"].copy().reset_index(drop=True)
    p12_5y["net_ret"] = p12_5y["net_ret_030"]
    p12_5y["dt"] = p12_5y["buy_date"].astype(str).str[:10]
    p12_5y["c6"] = p12_5y["code"].astype(str).str.zfill(6)
    p12_5y = p12_5y[p12_5y["dt"] <= "2026-11-11"].reset_index(drop=True)
    t2_12_5y = pit.attach(p12_5y, "dt", "c6")
    p12_5y = pd.concat([p12_5y, t2_12_5y], axis=1)
    t2_12_tf = pit.attach(tf_12, "dt", "c6")
    tf_12 = pd.concat([tf_12.reset_index(drop=True), t2_12_tf.reset_index(drop=True)], axis=1)
    pools["1to2"] = {"df_5y": p12_5y, "df_tf": tf_12, "cal_5y_v22": cal_5y_v22}

    # 2to3
    p23_raw = c_v22["pools_ext"]["2to3"].copy().reset_index(drop=True)
    vc23 = c_v22["other5_variants"]["2to3"]["m2_pair_cold45_d15"]
    p23_raw["base_sc"] = np.asarray(vc23["score"], dtype=float)
    p23_raw["base_mask"] = np.asarray(vc23["mask"], dtype=bool) if vc23["mask"] is not None else True
    p23_raw["dt"] = p23_raw["buy_date"].astype(str).str[:10]
    p23_raw["c6"] = p23_raw["code"].astype(str).str.zfill(6)
    p23_raw = p23_raw[p23_raw["dt"] <= "2026-11-11"].reset_index(drop=True)
    p23_5y = _format_5y_generic(p23_raw, "2to3", cal_5y_v22, 90.0)
    p23_5y = pd.concat([p23_5y, pit.attach(p23_5y, "dt", "c6")], axis=1)
    tf_23 = pd.concat([tf_23.reset_index(drop=True), pit.attach(tf_23, "dt", "c6").reset_index(drop=True)], axis=1)
    pools["2to3"] = {"df_all": pd.concat([p23_5y, tf_23], ignore_index=True)}

    # 3to4
    p34_raw = c_v22["pools_ext"]["3to4"].copy().reset_index(drop=True)
    vc34 = c_v22["other5_variants"]["3to4"]["m4_4way_bl15"]
    p34_raw["base_sc"] = np.asarray(vc34["score"], dtype=float)
    p34_raw["base_mask"] = np.asarray(vc34["mask"], dtype=bool) if vc34["mask"] is not None else True
    p34_raw["dt"] = p34_raw["buy_date"].astype(str).str[:10]
    p34_raw["c6"] = p34_raw["code"].astype(str).str.zfill(6)
    p34_raw = p34_raw[(p34_raw["dt"] <= "2026-11-11") & p34_raw["can_buy_hygiene"].fillna(True)].reset_index(drop=True)
    p34_5y = _format_5y_generic(p34_raw, "3to4", cal_5y_v22, 90.0)
    tf_34 = _format_tf_simple("3to4", tf_030, tf_080, 90.0)
    p34_all = pd.concat([p34_5y, tf_34], ignore_index=True)
    p34_all = pd.concat([p34_all, pit.attach(p34_all, "dt", "c6").reset_index(drop=True)], axis=1)
    pools["3to4"] = {"df_all": p34_all}

    # 4to5
    df45 = P["df45_full"].copy()
    df45["dt"] = df45["buy_date"].astype(str).str[:10]
    df45["c6"] = df45["c6"].astype(str).str.zfill(6)
    df45 = df45[(df45["dt"] <= "2026-11-11") & df45["gate_ok"].astype(bool)].reset_index(drop=True)
    p45_5y = _format_5y_4to5(df45)
    tf_45 = _format_tf_simple("4to5", tf_030, tf_080, 114.0)
    p45_all = pd.concat([p45_5y, tf_45], ignore_index=True)
    p45_all = pd.concat([p45_all, pit.attach(p45_all, "dt", "c6").reset_index(drop=True)], axis=1)
    pools["4to5"] = {"df_all": p45_all}

    return {
        "pools": pools, "pit": pit, "cal": cal, "c300": c300, "c1k": c1k,
        "ra_full": ra_full, "P": P, "tf_030": tf_030, "tf_080": tf_080,
    }


def _format_5y_generic(df: pd.DataFrame, strat: str, cal_5y_v22: list[str], thr_e: float) -> pd.DataFrame:
    rows = []
    for r in df.itertuples(index=False):
        segs = getattr(r, "mtm_5y_030", [])
        pairs30 = [[cal_5y_v22[int(ti)], float(m)] for ti, m in segs if 0 <= int(ti) < len(cal_5y_v22)]
        if strat == "2to3":
            sk_ex = (-float(getattr(r, "open_pct", 0.0) or 0.0), -float(getattr(r, "plate_sz", 0.0) or 0.0))
        else:
            sk_ex = (-int(r.buy_hhmm), float(getattr(r, "prio_tie", 0.0) or 0.0))
        rows.append({
            "dt": r.dt, "exit_dt": str(r.exit_date)[:10], "buy_hhmm": int(r.buy_hhmm),
            "exit_hhmm": int(getattr(r, "exit_hhmm", 1500)), "c6": r.c6,
            "name": str(getattr(r, "name", r.c6)), "score": float(r.base_sc), "thr_eff": thr_e,
            "base_mask": bool(r.base_mask), "net_ret_030": float(r.net_ret_030), "net_ret_080": float(r.net_ret_080),
            "mtm_pairs_030": pairs30, "sort_key_extra": sk_ex, "open_pct": float(getattr(r, "open_pct", 0.0) or 0.0),
            "exit_at_open": bool(getattr(r, "exit_at_open", getattr(r, "eo", False))),
            "b_open_h": bool(getattr(r, "b_open_h", False)), "is_cb_loss": False, "is_untrig": False,
        })
    return pd.DataFrame(rows)


def _format_5y_4to5(df45: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df45.itertuples(index=False):
        pairs30 = json.loads(r.mtm_030) if isinstance(r.mtm_030, str) else r.mtm_030
        rows.append({
            "dt": r.dt, "exit_dt": str(r.exit_date)[:10], "buy_hhmm": 925,
            "exit_hhmm": int(r.exit_hhmm), "c6": r.c6, "name": str(r.name),
            "score": float(r.orig_score), "thr_eff": 114.0, "base_mask": True,
            "net_ret_030": float(r.net_ret_030), "net_ret_080": float(r.net_ret_080),
            "mtm_pairs_030": pairs30, "sort_key_extra": (0.0, 0.0), "open_pct": float(getattr(r, "open_pct", 0.0) or 0.0),
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    return pd.DataFrame(rows)


def _format_tf_simple(strat: str, tf_030: dict, tf_080: dict, thr_e: float) -> pd.DataFrame:
    tf80_map = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get(strat, [])}
    rows = []
    for r in tf_030.get(strat, []):
        bd = str(r["buy_date"])[:10]
        if bd < "2026-11-12" or bd > "2026-12-03":
            continue
        c6 = str(r["code6"]).zfill(6)
        pairs30 = json.loads(r["mtm_pairs_json"]) if isinstance(r["mtm_pairs_json"], str) else r["mtm_pairs_json"]
        r30 = float(r["net_ret"])
        r80 = tf80_map.get((bd, c6), (1.0 + r30) / 0.997 * 0.992 - 1.0)
        rows.append({
            "dt": bd, "exit_dt": str(r["exit_date"])[:10], "buy_hhmm": int(r["buy_hhmm"]),
            "exit_hhmm": int(r["exit_hhmm"]), "c6": c6, "name": str(r.get("name", c6)),
            "score": float(r["score"]), "thr_eff": thr_e, "base_mask": True,
            "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": pairs30,
            "sort_key_extra": (0.0, 0.0), "open_pct": float(r.get("open_pct", 0.0) or 0.0),
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": bool(r.get("is_untrig", False)),
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame()
