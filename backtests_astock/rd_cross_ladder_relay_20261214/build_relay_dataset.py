#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_relay_dataset.py — Build unified PIT cross-ladder relay dataset, 5m bars & daily cache."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
for _p in (CUR, W2A):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _relay_scoring as rs  # noqa: E402
import _w2a_common as wc  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
from _s7b_common import AUDIT_DIR, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402

CACHE_DIR = CUR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _build_daily_by_code_from_sfc(sfc: pd.DataFrame, codes: set[str]) -> dict[str, dict]:
    sub = sfc[sfc["code6"].isin(codes)].sort_values(["code6", "date"], kind="mergesort")
    out = {}
    for c6, grp in sub.groupby("code6", sort=False):
        grp = grp.reset_index(drop=True)
        close = grp["close"].to_numpy(np.float64)
        adj_c = np.where(grp["adj_close"].fillna(0.0) > 0, grp["adj_close"].to_numpy(np.float64), close)
        adjf = np.where(close > 0, adj_c / close, 1.0)
        pre_c = grp["pre_close"].to_numpy(np.float64)
        zt_px = np.floor(pre_c * 1.10 * 100.0 + 0.5) / 100.0
        dt_px = np.floor(pre_c * 0.90 * 100.0 + 0.5) / 100.0
        dts = grp["date"].tolist()
        out[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open_raw": grp["open"].to_numpy(np.float64), "high_raw": grp["high"].to_numpy(np.float64),
            "low_raw": grp["low"].to_numpy(np.float64), "close_raw": close, "adjf": adjf,
            "pac": pre_c * adjf, "ac": close * adjf, "ao": grp["open"].to_numpy(np.float64) * adjf,
            "ah": grp["high"].to_numpy(np.float64) * adjf, "ht": (grp["open"].to_numpy(np.float64) > 0),
            "zt_px": zt_px, "dt_px": dt_px, "is_zt": grp["is_zt"].to_numpy(bool),
            "is_yizi": grp["is_yizi"].to_numpy(bool), "is_dt": grp["is_dt"].to_numpy(bool),
        }
    return out


def _attach_t0_t1_and_5m(
    sub: pd.DataFrame, picked_keys: set[tuple[str, str]], strat: str,
    sfc_lu: dict[tuple[str, str], dict], next_td: dict[str, str], prev_td: dict[str, str],
    d12: dict, d34: dict,
) -> pd.DataFrame:
    df = sub.copy().reset_index(drop=True)
    df["dt"] = df["dt"].astype(str).str[:10]
    df["c6"] = df["c6"].astype(str).str.zfill(6)
    df["strat"] = strat
    df["is_picked"] = [(r.dt, r.c6) in picked_keys for r in df.itertuples(index=False)]
    df["t1_dt"] = df["dt"].map(next_td)
    df["d1_dt"] = df["dt"].map(prev_td)
    t0_rows = [sfc_lu.get((r.dt, r.c6), {}) for r in df.itertuples(index=False)]
    t1_rows = [sfc_lu.get((r.t1_dt, r.c6), {}) for r in df.itertuples(index=False)]
    df["t0_is_zt"] = [bool(x.get("is_zt", False)) for x in t0_rows]
    df["t0_open_ret"] = [float(x.get("open_ret", np.nan) or np.nan) for x in t0_rows]
    df["t0_ret"] = [float(x.get("ret", np.nan) or np.nan) for x in t0_rows]
    df["t1_is_zt"] = [bool(x.get("is_zt", False)) for x in t1_rows]
    df["t1_is_yizi"] = [bool(x.get("is_yizi", False)) for x in t1_rows]
    df["t1_is_dt"] = [bool(x.get("is_dt", False)) for x in t1_rows]
    df["t1_open_ret"] = [float(x.get("open_ret", np.nan) or np.nan) for x in t1_rows]
    df["t1_ret"] = [float(x.get("ret", np.nan) or np.nan) for x in t1_rows]
    return df


def _attach_buy_px_and_1to2_meta(df12: pd.DataFrame, d12: dict, sfc_lu: dict) -> pd.DataFrame:
    h_lu = {(str(r["d2_dt"])[:10], str(r["c6"]).zfill(6)): r for r in d12["df_h"].to_dict("records")}
    t_lu = {(str(r["dt"])[:10], str(r["c6"]).zfill(6)): r for r in d12["df_tf"].to_dict("records")}
    bpx_l, pos20_l, xq_l, d1yz_l, nh_l, sr_l = [], [], [], [], [], []
    tp_map = d12["inv12"]["tape_map"]
    amt_map = d12["inv12"]["amt_lookup"]
    for r in df12.itertuples(index=False):
        k = (r.dt, r.c6)
        s0 = sfc_lu.get(k, {})
        hr = h_lu.get(k) or t_lu.get(k) or {}
        if int(r.buy_hhmm) <= 925:
            bpx = float(s0.get("open") or 0.0)
        else:
            bpx = round(float(hr.get("trig_p", s0.get("open", 0.0)) or 0.0), 2)
        bpx_l.append(bpx)
        pos20_l.append(float(hr.get("f_pos20_d0", hr.get("pos20_d0", 0.5)) or 0.5))
        xq_l.append(float(hr.get("xq_pre_d2", hr.get("xq_pre", 0.0)) or 0.0))
        d1yz_l.append(bool(hr.get("surf_yz_d1", 0) == 1) if "surf_yz_d1" in hr else False)
        nh_l.append(bool(hr.get("notice_hard", False)))
        tp = tp_map.get(k)
        amt = amt_map.get((r.c6, r.dt), 0.0)
        sr_l.append(float(tp[1]) / amt if (tp and tp[1] is not None and amt > 0) else np.nan)
    df12["buy_px"] = bpx_l
    df12["pos20_d0"] = pos20_l
    df12["s12_xq_pre_d2"] = xq_l
    df12["d2_seal_ratio"] = sr_l
    df12["notice_hard"] = nh_l
    return df12


def _extract_5m_and_daily(dfs: list[pd.DataFrame], sfc: pd.DataFrame, cal: list[str], d12: dict, ra_full: dict) -> tuple[dict, dict]:
    all_c6 = set().union(*[set(d["c6"]) for d in dfs])
    daily_by_code = _build_daily_by_code_from_sfc(sfc, all_c6)
    d2i = {d: i for i, d in enumerate(cal)}
    need_pairs = set()
    for d in dfs:
        for r in d.itertuples(index=False):
            bi = d2i.get(r.dt, -1)
            if bi >= 0:
                for off in range(0, 14):
                    if bi + off < len(cal):
                        need_pairs.add((r.c6, cal[bi + off]))
    m5 = pd.read_parquet(SIM / "data/all_strategies_5m_complete_pit.parquet", filters=[("c6", "in", sorted(all_c6))])
    m5["date"] = m5["date"].astype(str).str[:10]
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    m5 = m5[m5["c6"].isin(all_c6)].copy()
    m5["hhmm_int"] = m5["hhmm"].astype(int)
    m5 = m5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    b5m = {}
    for (c6, dt), grp in m5.groupby(["c6", "date"], sort=False):
        if (c6, dt) in need_pairs:
            b5m[(c6, dt)] = grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)
    # Fill any pairs absent in all_strategies_5m_complete_pit from Wave2A / rebuild caches
    for src_map in (d12["inv12"]["bars_5m_map"], ra_full["c_assets_aug"]["b5m"]):
        for k in need_pairs:
            if k not in b5m and k in src_map:
                b5m[k] = src_map[k]
    return b5m, daily_by_code


def _merge_next_info(df: pd.DataFrame, nxt_map: dict[tuple[str, str], dict]) -> pd.DataFrame:
    recs = []
    for r in df.itertuples(index=False):
        if bool(r.t0_is_zt) and pd.notna(r.t1_dt):
            ni = nxt_map.get((str(r.t1_dt), r.c6), {})
            recs.append({f"nxt_{k}": v for k, v in ni.items()})
        else:
            recs.append({})
    ndf = pd.DataFrame(recs, index=df.index)
    return pd.concat([df, ndf], axis=1)


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2017-08-01", "2026-12-03")
    d12 = pickle.load(open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "rb"))
    d23 = pickle.load(open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "rb"))
    d34 = pickle.load(open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))
    d45 = pickle.load(open(wc.CACHE_DIR / "w2a_4to5_data.pkl", "rb"))

    orig_pad, subs = wc._pick_and_daily, {}
    wc._pick_and_daily = lambda sub, st, cal, u=None: (subs.setdefault(st, sub.copy()), orig_pad(sub, st, cal, u))[1]
    hf12, tf12 = d12["df_h"], d12["df_tf"]
    ev12 = s1.eval_1to2_variant(
        d12, s42, p_trib, tf30_12, tf80_12,
        hf12["score_active"].to_numpy(float), hf12["sp_v"].to_numpy(float), (hf12["score_active"] - hf12["f_v18_t3"]).to_numpy(float),
        tf12["sc_kpl"].to_numpy(float), tf12["sp_kpl"].to_numpy(float), (tf12["sc_kpl"] - tf12["f_v18_t3"]).to_numpy(float),
    )
    ev23 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, d23["df_h"]["base_sc"].to_numpy(float), d23["df_tf"]["base_sc"].to_numpy(float), 15)
    ev34 = s1.eval_3to4_variant(d34, s42, d34["df_all"]["base_sc"].to_numpy(float), 90.0, True)
    wc._pick_and_daily = orig_pad

    need_codes = set(subs["1to2"]["c6"].astype(str).str.zfill(6)) | set(subs["2to3"]["c6"].astype(str).str.zfill(6)) | set(subs["3to4"]["c6"].astype(str).str.zfill(6))
    sfc_cal_tbl = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date"])
    cal_sfc = sorted(sfc_cal_tbl["date"].astype(str).str[:10].unique())
    next_td = {cal_sfc[i]: cal_sfc[i + 1] for i in range(len(cal_sfc) - 1)}
    prev_td = {cal_sfc[i + 1]: cal_sfc[i] for i in range(len(cal_sfc) - 1)}
    sfc = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "open", "high", "low", "close", "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "lock_top10_pct", "is_zt", "is_yizi", "is_dt", "streak"],
        filters=[("code6", "in", sorted(need_codes))],
    )
    sfc["low_ret"] = np.where(sfc["pre_close"] > 0, sfc["low"] / sfc["pre_close"] - 1.0, 0.0)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r["date"], r["code6"]): r for r in sfc.to_dict("records")}

    pk12 = set(zip(ev12["_picked"]["dt"], ev12["_picked"]["c6"]))
    pk23 = set(zip(ev23["_picked"]["dt"], ev23["_picked"]["c6"]))
    pk34 = set(zip(ev34["_picked"]["dt"], ev34["_picked"]["c6"]))
    df12 = _attach_buy_px_and_1to2_meta(_attach_t0_t1_and_5m(subs["1to2"], pk12, "1to2", sfc_lu, next_td, prev_td, d12, d34), d12, sfc_lu)
    df23 = _attach_t0_t1_and_5m(subs["2to3"], pk23, "2to3", sfc_lu, next_td, prev_td, d12, d34)
    df34 = _attach_t0_t1_and_5m(subs["3to4"], pk34, "3to4", sfc_lu, next_td, prev_td, d12, d34)
    df23["buy_px"] = [float(sfc_lu.get((r.dt, r.c6), {}).get("open") or 0.0) for r in df23.itertuples(index=False)]

    helpers23 = rs.load_2to3_raw_helpers("2026-12-03", df_d18)
    tf_dir = AUDIT_DIR / "_tmp_caches"
    t12 = [{"t1": r.t1_dt, "t0": r.dt, "d1_dt": r.d1_dt, "c6": r.c6, "pos20_d0": r.pos20_d0, "notice_hard": r.notice_hard, "d1_is_yizi": bool(sfc_lu.get((r.d1_dt, r.c6), {}).get("is_yizi", False))} for r in df12[df12["t0_is_zt"]].itertuples(index=False)]
    t23 = [{"t1": r.t1_dt, "t0": r.dt, "c6": r.c6} for r in df23[df23["t0_is_zt"]].itertuples(index=False)]
    t34 = [{"t1": r.t1_dt, "t0": r.dt, "c6": r.c6} for r in df34[df34["t0_is_zt"]].itertuples(index=False)]
    nxt12 = rs.score_2to3_for_targets(t12, d23, sfc_lu, helpers23, tf_dir)
    nxt23 = rs.score_3to4_for_targets(t23, d34, sfc_lu, tf_dir)
    nxt34 = rs.score_4to5_for_targets(t34, d45, sfc_lu, tf_dir)

    df12 = _merge_next_info(df12, nxt12)
    df23 = _merge_next_info(df23, nxt23)
    df34 = _merge_next_info(df34, nxt34)
    b5m, daily_by_code = _extract_5m_and_daily([df12, df23, df34], sfc, cal_sfc, d12, ra_full)
    # Attach 3to4 buy_px for intraday triggers
    b34 = []
    for r in df34.itertuples(index=False):
        dc = daily_by_code.get(r.c6)
        if dc and r.dt in dc["d2i"] and int(r.buy_hhmm) > 925:
            b0 = dc["d2i"][r.dt]
            trig = (dc["pac"][b0] / dc["adjf"][b0]) * 1.065
            arr = b5m.get((r.c6, r.dt))
            bpx = trig
            if arr is not None:
                for bar in arr:
                    if int(bar[0]) == int(r.buy_hhmm):
                        bpx = max(float(bar[1]), trig)
                        break
            b34.append(float(bpx))
        else:
            b34.append(float(sfc_lu.get((r.dt, r.c6), {}).get("open") or 0.0))
    df34["buy_px"] = b34

    # Save master pickle & compact CSV of all sealed holdings
    pkg = {
        "df12": df12, "df23": df23, "df34": df34, "cal": s42["cal"], "c300": s42["c300"],
        "cal_sfc": cal_sfc, "next_td": next_td, "prev_td": prev_td,
        "b5m": b5m, "daily_by_code": daily_by_code,
        "states_3to4": ra_full["c_assets_aug"]["states_3to4"],
        "dira_tight80_keys": ra_full["c_assets_aug"]["dira_tight80_keys"],
        "sh_map": ra_full["c_assets_aug"]["sh_map"], "sz_map": ra_full["c_assets_aug"]["sz_map"],
        "tape_map": d12["inv12"]["tape_map"],
    }
    pickle.dump(pkg, open(CACHE_DIR / "relay_master.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    sealed_all = pd.concat([
        df12[df12["t0_is_zt"]][["strat", "dt", "t1_dt", "c6", "name", "is_picked", "_sc_use", "net_ret_080", "t1_open_ret", "t1_ret", "t1_is_zt", "nxt_score_raw", "nxt_veto_open_win", "nxt_veto_open_hi", "nxt_veto_open_lo", "nxt_veto_fund", "nxt_veto_any", "nxt_passed_next", "nxt_src"]],
        df23[df23["t0_is_zt"]][["strat", "dt", "t1_dt", "c6", "name", "is_picked", "_sc_use", "net_ret_080", "t1_open_ret", "t1_ret", "t1_is_zt", "nxt_score_raw", "nxt_veto_open_win", "nxt_veto_open_hi", "nxt_veto_open_lo", "nxt_veto_fund", "nxt_veto_any", "nxt_passed_next", "nxt_src"]],
        df34[df34["t0_is_zt"]][["strat", "dt", "t1_dt", "c6", "name", "is_picked", "_sc_use", "net_ret_080", "t1_open_ret", "t1_ret", "t1_is_zt", "nxt_score_raw", "nxt_veto_open_win", "nxt_veto_open_hi", "nxt_veto_open_lo", "nxt_veto_fund", "nxt_veto_any", "nxt_passed_next", "nxt_src"]],
    ], ignore_index=True)
    sealed_all.to_csv(CUR / "relay_sealed_pool.csv", index=False)
    print(f"[DONE] Saved relay_master.pkl & relay_sealed_pool.csv ({len(sealed_all)} sealed rows) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
