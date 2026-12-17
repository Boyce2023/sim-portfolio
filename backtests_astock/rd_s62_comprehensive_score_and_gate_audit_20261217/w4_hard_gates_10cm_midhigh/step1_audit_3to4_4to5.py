#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_audit_3to4_4to5.py — Exhaustive Leave-One-Out hard-gate ablation for s_3to4 and s_4to5."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _w4_common as wc  # noqa: E402

for _p in (
    wc.T1_LAD_DIR, wc.W2A_DIR,
    wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
    wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave4a_s44_final_showdown",
    wc.SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207",
    wc.SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204",
    wc.SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    wc.SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine",
    wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge",
    wc.SIM / "backtests_astock/rd_s44_marathon_20261209/wave3a_live_parity_and_20cm_drill",
    wc.SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209",
    wc.SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a_common as w2a  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import step0b_build_34_45 as s0b  # noqa: E402
import _t1_4to5_pool as t45  # noqa: E402
import s44_rules_engine as eng  # noqa: E402


def _build_local_ca_sim(codes: set[str], pairs_5m: set[tuple[str, str]], cal_5y: list[str]) -> dict[str, Any]:
    """Build self-contained ca_sim (daily_by_code + b5m + sh/sz maps) directly from SFC_PQ + 5m parquets."""
    c_list = sorted({str(c).zfill(6) for c in codes if c})
    sfc = pq.read_table(
        wc.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "amt_yi", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", c_list), ("date", ">=", "2021-10-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    daily_by_code: dict[str, dict[str, Any]] = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        pc = g["pre_close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        qf = g["qfq_factor"].to_numpy(float)
        adjf = np.where((cl > 0) & np.isfinite(ac) & (ac > 0), ac / cl, np.where(qf > 0, 1.0 / qf, 1.0))
        pac = np.concatenate([[np.nan], ac[:-1]])
        zt_px = np.floor(pc * 1.10 * 100.0 + 0.5) / 100.0
        dt_px = np.floor(pc * 0.90 * 100.0 + 0.5) / 100.0
        daily_by_code[str(c6)] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "open_raw": op, "high_raw": hi, "low_raw": lo, "close_raw": cl,
            "adjf": adjf, "ac": ac, "ah": hi * adjf, "ao": op * adjf, "pac": pac,
            "ht": (g["amt_yi"].fillna(0.0).to_numpy(float) > 0),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yizi": g["is_yizi"].fillna(False).to_numpy(bool),
            "zt_px": zt_px, "dt_px": dt_px,
        }

    b5m: dict[tuple[str, str], np.ndarray] = {}
    if pairs_5m:
        p_codes = sorted({c for c, _ in pairs_5m})
        p_dts = sorted({d for _, d in pairs_5m})
        for fp in (wc.SIM / "data/all_strategies_5m_complete_pit.parquet", wc.SIM / "data/cand_5m_bars_v15_complete.parquet"):
            if not fp.exists():
                continue
            need_now = {p for p in pairs_5m if p not in b5m}
            if not need_now:
                break
            t5 = pq.read_table(
                fp,
                columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"],
                filters=[("c6", "in", p_codes), ("date", "in", p_dts)],
            ).to_pandas()
            if t5.empty:
                continue
            t5["c6"] = t5["c6"].astype(str).str.zfill(6)
            t5["date"] = t5["date"].astype(str).str[:10]
            for (c6, dt), grp in t5.groupby(["c6", "date"], sort=False):
                if (c6, dt) in need_now:
                    grp = grp.sort_values("hhmm_int")
                    b5m[(c6, dt)] = grp[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64)

    idx_j = json.loads((wc.SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text(encoding="utf-8"))
    def _to_map(raw):
        if isinstance(raw, dict):
            return {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in raw.items()}
        return {str(r[0])[:10]: float(r[2] if len(r) > 2 else r[1]) for r in raw}

    return {
        "cal_5y": cal_5y,
        "daily_by_code": daily_by_code,
        "b5m": b5m,
        "b1m": {},
        "sh_map": _to_map(idx_j.get("sh000002", {})),
        "sz_map": _to_map(idx_j.get("sz399107", {})),
        "states_3to4": {},
        "states_4to5": {},
        "dira_tight80_keys": set(),
    }


def _sim_3to4_rows_local(df_ext: pd.DataFrame, cal_5y: list[str], cal_v22: list[str]) -> dict[tuple[str, str], dict]:
    if df_ext.empty:
        return {}
    d2i_cal = {d: i for i, d in enumerate(cal_5y)}
    need_5m = set()
    for r in df_ext.itertuples(index=False):
        bi = d2i_cal.get(r.dt, -1)
        if bi >= 0:
            for off in range(0, 14):
                if bi + off < len(cal_5y):
                    need_5m.add((r.c6, cal_5y[bi + off]))
    ca_sim = _build_local_ca_sim(set(df_ext["c6"]), need_5m, cal_5y)
    cal_set = set(cal_5y)
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik]))
               for c6, dc in ca_sim["daily_by_code"].items() for dk, ik in dc["d2i"].items()}
    d2i_v22 = {d: i for i, d in enumerate(cal_v22)}
    out = {}
    for r in df_ext.itertuples(index=False):
        bd, c6 = r.dt, r.c6
        dc = ca_sim["daily_by_code"].get(c6)
        if dc is None or bd not in dc["d2i"]:
            out[(bd, c6)] = {"can_buy": False}
            continue
        pos = dc["d2i"][bd]
        op, zt = float(dc["open_raw"][pos]), float(dc["zt_px"][pos])
        pc = float(dc["pac"][pos] / dc["adjf"][pos]) if (dc["adjf"][pos] > 0 and np.isfinite(dc["pac"][pos])) else (op / (1.0 + float(r.open_pct)))
        trig = pc * 1.065
        if op >= zt - 0.005 or trig >= zt - 0.005:
            out[(bd, c6)] = {"can_buy": False}
            continue
        bpx, bhh = (op, 925) if op >= trig else (None, None)
        if bpx is None:
            arr = ca_sim["b5m"].get((c6, bd))
            if arr is not None:
                for row in arr:
                    hh = int(row[0])
                    if hh > 1030:
                        break
                    if float(row[3]) >= zt - 0.005:
                        continue
                    if float(row[2]) >= trig:
                        fp = max(float(row[1]), trig)
                        if fp < zt - 0.005:
                            bpx, bhh = float(fp), hh
                            break
        if bpx is None:
            out[(bd, c6)] = {"can_buy": False}
            continue
        row_in = {
            "buy_date": bd, "buy_hhmm": int(bhh), "c6": c6, "code": c6, "name": str(r.name),
            "score": float(r.base_sc), "open_pct": float(r.open_pct) * 100.0,
            "buy_price_val": bpx, "is_adj_px": False,
        }
        s30 = ise.sim_trade_causal(row_in, "3to4", ca_sim, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
        s80 = ise.sim_trade_causal(row_in, "3to4", ca_sim, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
        ed = str(s30["exit_date"])[:10]
        p30 = e12._build_mtm_030(c6, bd, ed, bpx, float(s30["net_ret"]), adj_map, cal_v22, d2i_v22)
        out[(bd, c6)] = {
            "can_buy": True, "exit_dt": ed, "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
            "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]),
            "mtm_pairs_030": p30, "exit_at_open": bool(int(s30["exit_hhmm"]) == 925),
        }
    return out


def _attach_sfc_abn(df: pd.DataFrame, sig_col: str, c6_col: str, prev_all: dict[str, str], zd_records: list | None = None) -> pd.DataFrame:
    out = df.copy()
    out[c6_col] = out[c6_col].astype(str).str.zfill(6)
    if sig_col not in out.columns or out[sig_col].isna().any():
        out[sig_col] = out["dt"].map(lambda d: prev_all.get(str(d)[:10], ""))
    out[sig_col] = out[sig_col].astype(str).str[:10]
    codes = sorted(out[c6_col].unique())
    dts = sorted(d for d in out[sig_col].unique() if d)
    sfc = pq.read_table(
        wc.SFC_PQ,
        columns=["date", "code6", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d"],
        filters=[("date", "in", dts), ("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.drop_duplicates(["date", "code6"]).rename(columns={"date": sig_col, "code6": c6_col})
    drop_c = [c for c in ("reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d") if c in out.columns]
    if drop_c:
        out = out.drop(columns=drop_c)
    out = out.merge(sfc, on=[sig_col, c6_col], how="left")

    # Attach strict PIT A3/A4 spaces via s44_rules_engine grouped by sig_date
    sp10_map, sp30_map = {}, {}
    for sd, grp in out.groupby(sig_col, sort=False):
        if not sd or sd not in eng.get_sfc_calendar():
            continue
        c_ok = [c for c in grp[c6_col].unique() if c[:2] in ("60", "00", "30", "68")]
        if not c_ok:
            continue
        ab = eng.compute_abn_spaces_batch(c_ok, sd)
        for c6, rec in ab.items():
            sp10_map[(sd, c6)] = float(rec["space_10d100"])
            sp30_map[(sd, c6)] = float(rec["space_30d200"])
    out["space_10d100_t1"] = [sp10_map.get((sd, c6), 100.0) for sd, c6 in zip(out[sig_col], out[c6_col])]
    out["space_30d200_t1"] = [sp30_map.get((sd, c6), 200.0) for sd, c6 in zip(out[sig_col], out[c6_col])]
    out["a1_zdjk"] = out["zdjk_active"].fillna(False).astype(bool)
    out["a2_letter"] = out["reg_letter_10d"].fillna(0).astype(float) > 0
    out["a3_sp10"] = out["space_10d100_t1"].fillna(100.0).astype(float) <= 0.0
    out["a4_sp30_18"] = out["space_30d200_t1"].fillna(200.0).astype(float) <= 18.0
    out["a1_a4_veto"] = out["a1_zdjk"] | out["a2_letter"] | out["a3_sp10"] | out["a4_sp30_18"]
    return out


def build_or_load_3to4_universe(s42: dict, prev_all: dict[str, str], force: bool = False) -> pd.DataFrame:
    cache_p = wc.CACHE_DIR / "w4_3to4_full_pool.pkl"
    if cache_p.exists() and not force:
        return pickle.load(open(cache_p, "rb"))

    t0 = time.time()
    p34 = pickle.load(open(wc.T1_LAD_DIR / "_cache/p34_exp.pkl", "rb"))
    df_skel = p34["trig_cache"][0.065].copy()
    df_skel["dt"] = df_skel["dt"].astype(str).str[:10]
    df_skel["c6"] = df_skel["c6"].astype(str).str.zfill(6)
    df_skel["gate_fail"] = "PASS_SKEL"

    df_low = p34["df34_low"].copy()
    df_low["dt"] = df_low["dt"].astype(str).str[:10]
    df_low["c6"] = df_low["c6"].astype(str).str.zfill(6)
    df_low["gate_fail"] = "OPEN_LT_3"

    # Supplement any blocked skeleton rows (obc==0, op>9.2%, has_tox_notice, has_stock_reg) from cand_3to4_enriched54
    e34 = pd.read_parquet(wc.SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet")
    e34["dt"] = e34["buy_date"].astype(str).str[:10]
    e34["c6"] = e34["code"].astype(str).str.zfill(6)
    have_keys = set(zip(df_skel["dt"], df_skel["c6"])) | set(zip(df_low["dt"], df_low["c6"]))
    pos_map = {(str(r.dt), str(r.c6)): float(r.pos20_d0) for r in df_skel.itertuples(index=False)}
    xq_map = {(str(r.dt), str(r.c6)): int(r.xq_cnt_2d) for r in df_skel.itertuples(index=False)}
    # Also compute pos20_d0 & xq_cnt_2d cleanly for all e34 rows
    cal_5y = list(s42["cal"])
    pos_all, xq_all, _ = s0b._compute_pos20_d0_and_xq(e34, cal_5y)

    extra_rows = []
    for r in e34.to_dict("records"):
        bd, c6 = r["dt"], r["c6"]
        if (bd, c6) in have_keys:
            continue
        if not (bool(r.get("is_10cm_non_st", True)) and (not bool(r.get("prev_is_yizi", False))) and bool(r.get("buyable_open", True))):
            continue
        p20 = pos_all.get((bd, c6), pos_map.get((bd, c6), 0.50))
        xq2 = xq_all.get((bd, c6), xq_map.get((bd, c6), 0))
        r_in = {**r, "pos20_d0": p20, "xq_cnt_2d": xq2}
        cf_sc, _, comps = l34._calc_3to4_v40_core_score(r_in)
        atoms = {s0b.S34_LBL_MAP[k]: float(comps.get(k, 0)) for k in s0b.S34_LBL_MAP}
        reasons = []
        if int(r.get("open_board_count", 0) or 0) < 1:
            reasons.append("OBC_0")
        op = float(r.get("open_pct", 0.0))
        if op > 0.092:
            reasons.append("OPEN_GT_92")
        elif op < 0.030:
            reasons.append("OPEN_LT_3")
        if bool(r.get("has_tox_notice", False)):
            reasons.append("TOX")
        if bool(r.get("has_stock_reg", False)):
            reasons.append("REG")
        if not reasons:
            reasons.append("OTHER")
        extra_rows.append({
            "dt": bd, "sig_date": str(r["sig_date"])[:10], "c6": c6, "name": str(r["name"]),
            "plate": str(r.get("plate", "")), "plate_sz": int(r.get("p_sz", 0) or 0),
            "open_pct": op, "prev_to": float(r["prev_to"]), "prev_real_to": float(r.get("prev_real_to", np.nan)),
            "lock_top10": float(r["lock_top10"]), "real_free_mcap": float(r["real_free_mcap"]),
            "px_d3": float(r["px_d3"]), "p_elo": float(r.get("p_elo", 100.0)),
            "pos20_d0": p20, "xq_cnt_2d": xq2,
            "first_seal_time": str(r.get("first_seal_time", "")),
            "open_board_count": int(r.get("open_board_count", 0) or 0),
            "mkt_zt_prev": int(r.get("mkt_zt_prev", 50)),
            "mkt_max_board_prev": int(r.get("mkt_max_board_prev", 4)),
            "bmask": True, "base_sc": float(cf_sc), "prio_tie": float(r.get("prio_3to4", 0.0) or 0.0),
            "is_tf": False, "sim_src": "w4_extra",
            "has_tox_e34": bool(r.get("has_tox_notice", False)),
            "has_reg_e34": bool(r.get("has_stock_reg", False)),
            "gate_fail": "|".join(reasons),
            **atoms,
        })
    df_ext = pd.DataFrame(extra_rows)
    if not df_ext.empty:
        sm = _sim_3to4_rows_local(df_ext, cal_5y, s42["pools"]["1to2"]["cal_5y_v22"])
        for col in ("can_buy", "exit_dt", "buy_hhmm", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open"):
            df_ext[col] = [sm.get((r.dt, r.c6), {}).get(col, False if col in ("can_buy", "exit_at_open") else np.nan) for r in df_ext.itertuples(index=False)]

    # Reconcile has_tox_e34 / has_reg_e34 onto df_skel & df_low from e34
    e34_tox = e34.set_index(["dt", "c6"])["has_tox_notice"].to_dict()
    e34_reg = e34.set_index(["dt", "c6"])["has_stock_reg"].to_dict()
    for dsub in (df_skel, df_low):
        dsub["has_tox_e34"] = [bool(e34_tox.get((r.dt, r.c6), False)) for r in dsub.itertuples(index=False)]
        dsub["has_reg_e34"] = [bool(e34_reg.get((r.dt, r.c6), False)) for r in dsub.itertuples(index=False)]

    full = pd.concat([df_skel, df_low, df_ext], ignore_index=True)
    full = full.sort_values(["dt", "c6", "gate_fail"]).drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    full = _attach_sfc_abn(full, "sig_date", "c6", prev_all)
    # Active S4.5 score: drop f_T17_to_out, pos20_d0 <= 0.50 -> +5
    full["f_U01_pos20_s45"] = np.where(full["pos20_d0"].fillna(0.50).astype(float) <= 0.50, 5.0, 0.0)
    full["sc_s45"] = (
        full["base_sc"].astype(float)
        - full["f_T17_to_out"].fillna(0.0).astype(float)
        - full["f_U01_pos20"].fillna(0.0).astype(float)
        + full["f_U01_pos20_s45"].astype(float)
    )

    # Attach RD049 5-tier light + pos750_t1
    reg_p = wc.SIM / "backtests_astock2/rd049_traffic_light_granular_20261126/_cache/rd049_daily_regime_pit.parquet"
    sys.path.insert(0, str(wc.SIM / "backtests_astock2/rd049_traffic_light_granular_20261126"))
    from step1_explore_2d_and_5m import build_2d_states  # noqa: E402
    reg_2d = build_2d_states(pd.read_parquet(reg_p)).set_index("trade_date")["light_5"].to_dict()
    full["rd049_light"] = full["sig_date"].map(reg_2d).fillna("L1_纯绿畅通")

    # Compute pos750_t1 from a_daily + a_delisted
    codes_all = sorted(full["c6"].unique())
    tkrs = [f"{c}.SH" if c.startswith("6") else f"{c}.SZ" for c in codes_all]
    import pyarrow.dataset as ds
    p_cols = ["date", "ticker", "high", "low", "close", "adj_close"]
    pa_1 = ds.dataset(wc.A_DAILY_PQ, format="parquet").scanner(columns=p_cols, filter=ds.field("ticker").isin(tkrs)).to_table().to_pandas()
    pa_2 = ds.dataset(wc.A_DELIST_PQ, format="parquet").scanner(columns=p_cols, filter=ds.field("ticker").isin(tkrs)).to_table().to_pandas()
    pad = pd.concat([pa_1, pa_2], ignore_index=True)
    pad["c6"] = pad["ticker"].astype(str).str[:6].str.zfill(6)
    pad["dt"] = pd.to_datetime(pad["date"]).dt.strftime("%Y-%m-%d")
    pad = pad.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="first")
    pad["adjf"] = np.where((pad["close"] > 0) & pad["adj_close"].notna() & (pad["adj_close"] > 0), pad["adj_close"] / pad["close"], 1.0)
    pad["ah"] = pad["high"] * pad["adjf"]
    pad["al"] = pad["low"] * pad["adjf"]
    pad["ac"] = pad["close"] * pad["adjf"]
    g = pad.groupby("c6", sort=False)
    pad["hi750"] = g["ah"].transform(lambda s: s.rolling(750, min_periods=20).max())
    pad["lo750"] = g["al"].transform(lambda s: s.rolling(750, min_periods=20).min())
    pad["pos750"] = (pad["ac"] - pad["lo750"]) / (pad["hi750"] - pad["lo750"] + 1e-9)
    p750_map = dict(zip(zip(pad["dt"], pad["c6"]), pad["pos750"]))
    full["pos750_t1"] = [float(p750_map.get((sd, c6), np.nan)) for sd, c6 in zip(full["sig_date"], full["c6"])]

    # Attach tox-90d subcategories strictly PIT from CNINFO + REG_TOX_PQ
    tox_df = wc.classify_tox_notices_pit(list(zip(full["sig_date"], full["c6"])))
    full = full.merge(tox_df, left_on=["sig_date", "c6"], right_on=["sig_date", "code6"], how="left")
    if "code6" in full.columns:
        full.drop(columns=["code6"], inplace=True)

    pickle.dump(full, open(cache_p, "wb"))
    print(f"[3to4 full pool built in {time.time()-t0:.1f}s] rows={len(full)}, can_buy={int(full['can_buy'].fillna(False).sum())}", flush=True)
    return full


def build_or_load_4to5_universe(s42: dict, prev_all: dict[str, str], force: bool = False) -> pd.DataFrame:
    cache_p = wc.CACHE_DIR / "w4_4to5_full_pool.pkl"
    if cache_p.exists() and not force:
        return pickle.load(open(cache_p, "rb"))

    t0 = time.time()
    p45 = pickle.load(open(wc.T1_LAD_DIR / "_cache/p45_exp.pkl", "rb")).copy()
    p45["dt"] = p45["dt"].astype(str).str[:10]
    p45["c6"] = p45["c6"].astype(str).str.zfill(6)
    p45["d4_blown_pm"] = False
    p45["has_tox_master"] = False
    p45["has_reg_master"] = False

    m45 = pd.read_parquet(wc.SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
    m45["dt"] = m45["buy_date"].astype(str).str[:10]
    m45["c6"] = m45["code"].astype(str).str.zfill(6)
    m45_lu = {(r["dt"], r["c6"]): r for r in m45.to_dict("records")}

    have_keys = set(zip(p45["dt"], p45["c6"]))
    cal_5y = list(s42["cal"])
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    d2i_v22 = {d: i for i, d in enumerate(cal_v22)}
    d2i_cal = {d: i for i, d in enumerate(cal_5y)}

    extra_cands = []
    need_5m = set()
    need_codes = set()
    for r in m45.to_dict("records"):
        k = (r["dt"], r["c6"])
        if k in have_keys or (not bool(r.get("buyable_open", False))):
            continue
        op = float(r.get("open_pct", 0.0))
        r_mod = dict(r)
        for fk in ("d4_blown_pm_5m", "d4_blown_pm_proxy", "f_tox_90d", "f_s_reg_10d"):
            r_mod[fk] = False
        for ik in ("has_tox_notice", "has_stock_reg"):
            r_mod[ik] = 0
        sc, atoms = t45._score_45_atoms_from_master(r_mod, op)
        if sc < 0:
            continue
        sc_clean = sc - (atoms["f45_lhb_lh3"] + atoms["f45_left_obc_turn"] + 0.5 * atoms["f45_lhb_quant_sell"])
        if sc_clean < 100.0:
            continue
        extra_cands.append((k, r, sc, atoms))
        need_codes.add(k[1])
        bi = d2i_cal.get(k[0], -1)
        if bi >= 0:
            for off in range(0, 17):
                if bi + off < len(cal_5y):
                    need_5m.add((k[1], cal_5y[bi + off]))
    ca_sim = _build_local_ca_sim(need_codes, need_5m, cal_5y) if extra_cands else {"daily_by_code": {}, "b5m": {}}
    cal_set = set(cal_5y)
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik]))
               for c6, dc in ca_sim["daily_by_code"].items() for dk, ik in dc["d2i"].items()}

    ext_rows = []
    for (bd, c6), r, sc, atoms in extra_cands:
        dc = ca_sim["daily_by_code"].get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        bpx = float(dc["open_raw"][dc["d2i"][bd]])
        row_in = {"buy_date": bd, "buy_hhmm": 925, "c6": c6, "code": c6, "name": str(r["name"]),
                  "score": float(sc), "open_pct": float(r["open_pct"]) * 100.0, "buy_price_val": bpx, "is_adj_px": False}
        s30 = ise.sim_trade_causal(row_in, "4to5", ca_sim, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True, use_1m_in_win=False)
        s80 = ise.sim_trade_causal(row_in, "4to5", ca_sim, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=True, use_1m_in_win=False)
        ed, ehh, r30, r80 = str(s30["exit_date"])[:10], int(s30["exit_hhmm"]), float(s30["net_ret"]), float(s80["net_ret"])
        p30 = e12._build_mtm_030(c6, bd, ed, bpx, r30, adj_map, cal_v22, d2i_v22)
        blown_pm = bool(r.get("d4_blown_pm_5m", False)) or bool(r.get("d4_blown_pm_proxy", False))
        tox_m = bool(r.get("f_tox_90d", False)) or int(r.get("has_tox_notice", 0) or 0) > 0
        reg_m = bool(r.get("f_s_reg_10d", False)) or int(r.get("has_stock_reg", 0) or 0) > 0
        ext_rows.append({
            "dt": bd, "exit_dt": ed, "buy_hhmm": 925, "exit_hhmm": ehh, "c6": c6, "name": str(r["name"]),
            "base_sc": float(sc), "open_pct": float(r["open_pct"]), "net_ret_030": r30, "net_ret_080": r80,
            "mtm_pairs_030": p30, "exit_at_open": bool(ehh == 925), "can_buy": True, "is_tf": False,
            "core_gate": True, "in_base_pool": False,
            "hr_pit": float(r.get("tighter_headroom_pit", np.nan)), "px_d4": float(r.get("px_d4", np.nan)),
            "lock_top10": float(r.get("lock_top10", np.nan)), "real_free_mcap": float(r.get("real_free_mcap", np.nan)),
            "mkt_max_board_prev": int(r.get("mkt_max_board_prev", 4) or 4), "open_board_count": int(r.get("open_board_count", 0) or 0),
            "d4_blown_pm": blown_pm, "has_tox_master": tox_m, "has_reg_master": reg_m,
            **atoms,
        })

    full = pd.concat([p45, pd.DataFrame(ext_rows)], ignore_index=True)
    full = full.sort_values(["dt", "c6"]).drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    full["sig_date"] = full["dt"].map(lambda d: prev_all.get(str(d)[:10], ""))
    full = _attach_sfc_abn(full, "sig_date", "c6", prev_all)

    # S4.5 score: drop f45_lhb_lh3, f45_left_obc_turn, and halve f45_lhb_quant_sell (-5 -> -2.5)
    full["f45_lhb_quant_sell_s45"] = 0.5 * full["f45_lhb_quant_sell"].fillna(0.0).astype(float)
    full["sc_s45"] = (
        full["base_sc"].astype(float)
        - full["f45_lhb_lh3"].fillna(0.0).astype(float)
        - full["f45_left_obc_turn"].fillna(0.0).astype(float)
        - full["f45_lhb_quant_sell"].fillna(0.0).astype(float)
        + full["f45_lhb_quant_sell_s45"].astype(float)
    )
    # Recompute hr_pit cleanly when NaN
    full["hr_pit"] = np.where(full["hr_pit"].notna(), full["hr_pit"], np.minimum(full["space_10d100_t1"], full["space_30d200_t1"]) / 100.0)
    # Reconcile d4_blown_pm for all rows from m45_lu
    for idx in full.index:
        mr = m45_lu.get((full.at[idx, "dt"], full.at[idx, "c6"]))
        if mr is not None:
            full.at[idx, "d4_blown_pm"] = bool(mr.get("d4_blown_pm_5m", False)) or bool(mr.get("d4_blown_pm_proxy", False))
            full.at[idx, "has_tox_master"] = bool(mr.get("f_tox_90d", False)) or int(mr.get("has_tox_notice", 0) or 0) > 0
            full.at[idx, "has_reg_master"] = bool(mr.get("f_s_reg_10d", False)) or int(mr.get("has_stock_reg", 0) or 0) > 0

    tox_df = wc.classify_tox_notices_pit(list(zip(full["sig_date"], full["c6"])))
    full = full.merge(tox_df, left_on=["sig_date", "c6"], right_on=["sig_date", "code6"], how="left")
    if "code6" in full.columns:
        full.drop(columns=["code6"], inplace=True)

    pickle.dump(full, open(cache_p, "wb"))
    print(f"[4to5 full pool built in {time.time()-t0:.1f}s] rows={len(full)}", flush=True)
    return full


def _eval_3to4_mask(df: pd.DataFrame, mask: pd.Series, sc: np.ndarray, thr: np.ndarray | float, s42: dict, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    m = df["can_buy"].fillna(False).to_numpy(bool) & df["bmask"].fillna(True).to_numpy(bool) & mask.to_numpy(bool) & (sc >= thr)
    sub = df.loc[m].copy()
    sub["_sc_use"] = sc[m]
    sub["sort_key_extra"] = [(-int(bh), float(pt)) for bh, pt in zip(sub["buy_hhmm"].fillna(1030), sub["prio_tie"].fillna(0.0))]
    tdf, _, dr30, dr80 = w2a._pick_and_daily(sub, "3to4", cal)
    return {"picked": tdf, "perf": wc.eval_single_slot_periods(tdf, dr30, dr80, cal, c300, "dt")}


def _eval_4to5_mask(df: pd.DataFrame, mask: pd.Series, sc: np.ndarray, thr: float, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    m = df["can_buy"].fillna(False).to_numpy(bool) & mask.to_numpy(bool) & (sc >= thr)
    sub = df.loc[m].copy()
    sub["_sc_use"] = sc[m]
    sub["sort_key_extra"] = [(0.0, 0.0)] * len(sub)
    tdf, _, dr30, dr80 = w2a._pick_and_daily(sub, "4to5", cal)
    return {"picked": tdf, "perf": wc.eval_single_slot_periods(tdf, dr30, dr80, cal, c300, "dt")}


def _pack_gate_row(strat: str, gate_name: str, desc: str, res_var: dict, res_base: dict, blk_stats: dict | None) -> dict[str, Any]:
    pv, pb = res_var["perf"], res_base["perf"]
    row: dict[str, Any] = {"strategy": strat, "variant": gate_name, "desc": desc}
    for wn in ("IS_21_24", "OOS_25_26", "2026", "2026H2", "5Y"):
        v, b = pv[wn], pb[wn]
        row[f"{wn}_n"] = v["n"]
        row[f"{wn}_wr80"] = v["wr80%"]
        row[f"{wn}_wr120"] = v["wr120%"]
        row[f"{wn}_avg80"] = v["avg80%"]
        row[f"{wn}_nav80x"] = v["slot_nav80x"]
        row[f"{wn}_nav120x"] = v["slot_nav120x"]
        row[f"{wn}_d_nav120x"] = round(v["slot_nav120x"] / max(b["slot_nav120x"], 1e-9), 4)
        row[f"{wn}_ex2_120x"] = v["exTop2_120x"]
        row[f"{wn}_mdd120"] = v["mdd120%"]
        row[f"{wn}_cal120"] = v["calmar120"]
        row[f"{wn}_ex300pp"] = v["ex300_120pp"]
    if blk_stats is not None:
        for wn in ("IS_21_24", "OOS_25_26", "2026", "2026H2", "5Y"):
            bs = blk_stats[wn]
            row[f"blk_{wn}_n"] = bs["n"]
            row[f"blk_{wn}_wr80"] = bs["wr80%"]
            row[f"blk_{wn}_wr120"] = bs["wr120%"]
            row[f"blk_{wn}_avg80"] = bs["avg80%"]
            row[f"blk_{wn}_avg120"] = bs["avg120%"]
            row[f"blk_{wn}_l8_80"] = bs["l8_80%"]
            row[f"blk_{wn}_ex2_avg80"] = bs["exTop2_avg80%"]
            row[f"blk_{wn}_pval"] = bs["pval"]
    return row


def audit_3to4(df34: pd.DataFrame, s42: dict, cal: list[str], c300: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc0 = df34["sc_s45"].to_numpy(float)
    obc_ok = df34["open_board_count"].fillna(0) >= 1
    op_lo3 = df34["open_pct"] >= 0.030 - 1e-9
    op_hi92 = df34["open_pct"] <= 0.092 + 1e-9
    no_tox = (~df34["has_tox_e34"].fillna(False)) & (~df34["tox_true_evil"].fillna(False))
    # Production uses has_tox_e34 & has_reg_e34 & a1_a4_veto
    prod_tox_ok = ~df34["has_tox_e34"].fillna(False)
    prod_reg_ok = ~df34["has_reg_e34"].fillna(False)
    a14_ok = ~df34["a1_a4_veto"].fillna(False)
    base_m = obc_ok & op_lo3 & op_hi92 & prod_tox_ok & prod_reg_ok & a14_ok
    res_base = _eval_3to4_mask(df34, base_m, sc0, 90.0, s42, cal, c300)

    # Blocked-candidate diagnostics (candidates passing score >= 90 and all OTHER gates except the one being tested)
    sc_ok = df34["can_buy"].fillna(False) & df34["bmask"].fillna(True) & (sc0 >= 90.0)
    rd_req = np.where(df34["rd049_light"].isin(["L2_绿灯内杀", "L3_浅黄预警"]), 99.0,
             np.where(df34["rd049_light"] == "L4_深黄主跌", 102.0, 90.0))
    rd_af03_ok = np.where(df34["rd049_light"].isin(["L2_绿灯内杀", "L3_浅黄预警", "L4_深黄主跌"]), df34["f_T04_fb_ho"].fillna(0.0) >= 4.0, True)
    rd_pass_nop2 = (sc0 >= rd_req) & rd_af03_ok
    rd_pass_p2 = rd_pass_nop2 | (df34["pos750_t1"].fillna(1.0) < 0.50)

    variants = [
        ("00_BASE_S45_Flat90", "现役S4.5平槛90 (obc>=1, [3.0%,9.2%], no_tox, no_reg, A1..A4<=18%)", base_m, sc0, 90.0, None),
        ("G1_DROP_obc_ge1", "放开 Day3 非一字开板>=1 (允许obc==0)", op_lo3 & op_hi92 & prod_tox_ok & prod_reg_ok & a14_ok, sc0, 90.0, sc_ok & (~obc_ok) & op_lo3 & op_hi92 & prod_tox_ok & prod_reg_ok & a14_ok),
        ("G2_LO_open_2.0", "高开下界放宽 3.0%->2.0%", obc_ok & (df34["open_pct"] >= 0.020 - 1e-9) & op_hi92 & prod_tox_ok & prod_reg_ok & a14_ok, sc0, 90.0, sc_ok & obc_ok & df34["open_pct"].between(0.020 - 1e-9, 0.030 - 1e-9, inclusive="left") & prod_tox_ok & prod_reg_ok & a14_ok),
        ("G3_LO_open_0.0", "高开下界放宽 3.0%->0.0%", obc_ok & (df34["open_pct"] >= 0.0 - 1e-9) & op_hi92 & prod_tox_ok & prod_reg_ok & a14_ok, sc0, 90.0, sc_ok & obc_ok & df34["open_pct"].between(-1e-9, 0.030 - 1e-9, inclusive="left") & prod_tox_ok & prod_reg_ok & a14_ok),
        ("G4_HI_open_9.5", "高开上界放宽 9.2%->9.5%", obc_ok & op_lo3 & (df34["open_pct"] <= 0.095 + 1e-9) & prod_tox_ok & prod_reg_ok & a14_ok, sc0, 90.0, sc_ok & obc_ok & df34["open_pct"].between(0.092 + 1e-9, 0.095 + 1e-9) & prod_tox_ok & prod_reg_ok & a14_ok),
        ("G5_HI_open_UNLIM", "高开上界完全放开(>9.2%非一字)", obc_ok & op_lo3 & prod_tox_ok & prod_reg_ok & a14_ok, sc0, 90.0, sc_ok & obc_ok & (df34["open_pct"] > 0.092 + 1e-9) & prod_tox_ok & prod_reg_ok & a14_ok),
        ("G6_DROP_tox_e34", "拆除 90日毒丸 has_tox_e34", obc_ok & op_lo3 & op_hi92 & prod_reg_ok & a14_ok, sc0, 90.0, sc_ok & obc_ok & op_lo3 & op_hi92 & (~prod_tox_ok) & prod_reg_ok & a14_ok),
        ("G7_TOX_sfc_only_evil", "换用严格毒丸(仅立案/减持/退市/问询,放行减值/预告)", obc_ok & op_lo3 & op_hi92 & (~df34["tox_true_evil"].fillna(False)) & prod_reg_ok & a14_ok, sc0, 90.0, sc_ok & obc_ok & op_lo3 & op_hi92 & df34["tox_true_evil"].fillna(False) & prod_reg_ok & a14_ok),
        ("G8_DROP_A1_A4", "拆除 A1..A4<=18% 异动监管门", obc_ok & op_lo3 & op_hi92 & prod_tox_ok & prod_reg_ok, sc0, 90.0, sc_ok & obc_ok & op_lo3 & op_hi92 & prod_tox_ok & prod_reg_ok & (~a14_ok)),
        ("G9_DROP_A4_18", "仅拆除 A4(space30<=18%)", obc_ok & op_lo3 & op_hi92 & prod_tox_ok & prod_reg_ok & (~df34["a1_zdjk"]) & (~df34["a2_letter"]) & (~df34["a3_sp10"]), sc0, 90.0, sc_ok & obc_ok & op_lo3 & op_hi92 & prod_tox_ok & prod_reg_ok & df34["a4_sp30_18"]),
        ("G10_ADD_RD049_NoP2", "叠加 RD049 五档门槛(无P2 pos750豁免)", base_m & rd_pass_nop2, sc0, 90.0, sc_ok & base_m & (~rd_pass_nop2)),
        ("G11_ADD_RD049_WithP2", "叠加 RD049 五档门槛 + P2 pos750<0.50豁免", base_m & rd_pass_p2, sc0, 90.0, sc_ok & base_m & (~rd_pass_p2)),
        ("P1_DROP_U02_xq4", "敲除大扣分: U02雪球>=4 (-15)", base_m, sc0 - df34["f_U02_xq4"].fillna(0).to_numpy(float), 90.0, None),
        ("P2_SOFT_xq4_m5", "软化大扣分: U02雪球>=4 (-15改-5)", base_m, sc0 - df34["f_U02_xq4"].fillna(0).to_numpy(float) + np.where(df34["f_U02_xq4"].fillna(0) < 0, -5.0, 0.0), 90.0, None),
        ("P3_DROP_T13_notop1", "敲除大扣分: T13非竞价头名 (-12)", base_m, sc0 - df34["f_T13_not_top1"].fillna(0).to_numpy(float), 90.0, None),
        ("P4_DROP_T16_lockbad", "敲除大扣分: T16锁仓流通双低 (-10)", base_m, sc0 - df34["f_T16_lock_bad"].fillna(0).to_numpy(float), 90.0, None),
        ("P5_DROP_T11_exreg", "敲除大扣分: T11交易所监管 (-12)", base_m, sc0 - df34["f_T11_ex_reg"].fillna(0).to_numpy(float), 90.0, None),
        ("P6_DROP_T12_surfyz", "敲除大扣分: T12一日游 (-12)", base_m, sc0 - df34["f_T12_surf_yz"].fillna(0).to_numpy(float), 90.0, None),
        ("P7_DROP_T15_peersnuke", "敲除大扣分: T15队友核按钮 (-10)", base_m, sc0 - df34["f_T15_peers_nuke"].fillna(0).to_numpy(float), 90.0, None),
        ("P8_DROP_T18_csidrop", "敲除大扣分: T18沪深300急杀 (-8)", base_m, sc0 - df34["f_T18_csi_drop"].fillna(0).to_numpy(float), 90.0, None),
        ("P9_DROP_T19_fbyz", "敲除大扣分: T19首板顶一字 (-7)", base_m, sc0 - df34["f_T19_fb_yz"].fillna(0).to_numpy(float), 90.0, None),
    ]

    rows = []
    for nm, desc, vm, vsc, vthr, bmask in variants:
        rv = _eval_3to4_mask(df34, vm, vsc, vthr, s42, cal, c300)
        bs = wc.eval_blocked_windows(df34, bmask, "dt", "net_ret_080") if bmask is not None else None
        rows.append(_pack_gate_row("s_3to4", nm, desc, rv, res_base, bs))

    # Tox 90d detailed subtype breakdown on 3to4 buyable sc>=90
    sub_rows = []
    base_no_tox = sc_ok & obc_ok & op_lo3 & op_hi92 & prod_reg_ok & a14_ok
    for cat_nm, cm in [
        ("has_tox_e34", df34["has_tox_e34"].fillna(False)),
        ("sfc_tox_90d", df34["tox_90d"].fillna(False)),
        ("tox_cat_jianchi", df34["tox_cat_jianchi"].fillna(False)),
        ("tox_cat_lian", df34["tox_cat_lian"].fillna(False)),
        ("tox_cat_tuishi", df34["tox_cat_tuishi"].fillna(False)),
        ("tox_cat_wenxun", df34["tox_cat_wenxun"].fillna(False)),
        ("tox_cat_fxts", df34["tox_cat_fxts"].fillna(False)),
        ("tox_cat_jianzhi", df34["tox_cat_jianzhi"].fillna(False)),
        ("tox_cat_yugao", df34["tox_cat_yugao"].fillna(False)),
        ("tox_impair_forecast_ONLY", df34["tox_impair_forecast"].fillna(False) & (~df34["tox_true_evil"].fillna(False))),
    ]:
        st = wc.eval_blocked_windows(df34, base_no_tox & cm, "dt", "net_ret_080")
        for wn, sd in st.items():
            sub_rows.append({"strategy": "s_3to4", "tox_subtype": cat_nm, "window": wn, **sd})

    return pd.DataFrame(rows), pd.DataFrame(sub_rows)


def audit_4to5(df45: pd.DataFrame, cal: list[str], c300: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    sc0 = df45["sc_s45"].to_numpy(float)
    op_lo2 = df45["open_pct"] >= 0.020 - 1e-9
    op_hi75 = df45["open_pct"] <= 0.075 + 1e-9
    hr_12 = df45["hr_pit"].fillna(0.0) >= 0.12 - 1e-9
    no_blown = ~df45["d4_blown_pm"].fillna(False)
    no_tox = ~df45["has_tox_master"].fillna(False)
    no_reg = ~df45["has_reg_master"].fillna(False)
    a14_ok = ~df45["a1_a4_veto"].fillna(False)
    base_m = op_lo2 & op_hi75 & hr_12 & no_blown & no_tox & no_reg & a14_ok
    res_base = _eval_4to5_mask(df45, base_m, sc0, 114.0, cal, c300)

    sc_ok = df45["can_buy"].fillna(False) & (sc0 >= 114.0)
    sc110_ok = df45["can_buy"].fillna(False) & (sc0 >= 110.0)
    sc_no_q = sc0 - df45["f45_lhb_quant_sell_s45"].fillna(0.0).to_numpy(float)
    sc_old_q = sc0 - df45["f45_lhb_quant_sell_s45"].fillna(0.0).to_numpy(float) + df45["f45_lhb_quant_sell"].fillna(0.0).to_numpy(float)

    variants = [
        ("00_BASE_SJ114", "现役SJ114 ([2.0%,7.5%], hr>=12%, no_blown, no_tox, no_reg, A1..A4<=18%, thr=114)", base_m, sc0, 114.0, None),
        ("G1_LO_open_1.0", "开盘下界放宽 2.0%->1.0%", (df45["open_pct"] >= 0.010 - 1e-9) & op_hi75 & hr_12 & no_blown & no_tox & no_reg & a14_ok, sc0, 114.0, sc_ok & df45["open_pct"].between(0.010 - 1e-9, 0.020 - 1e-9, inclusive="left") & op_hi75 & hr_12 & no_blown & no_tox & no_reg & a14_ok),
        ("G2_LO_open_0.0", "开盘下界放宽 2.0%->0.0%", (df45["open_pct"] >= 0.0 - 1e-9) & op_hi75 & hr_12 & no_blown & no_tox & no_reg & a14_ok, sc0, 114.0, sc_ok & df45["open_pct"].between(-1e-9, 0.020 - 1e-9, inclusive="left") & op_hi75 & hr_12 & no_blown & no_tox & no_reg & a14_ok),
        ("G3_HI_open_8.5", "开盘上界放宽 7.5%->8.5%", op_lo2 & (df45["open_pct"] <= 0.085 + 1e-9) & hr_12 & no_blown & no_tox & no_reg & a14_ok, sc0, 114.0, sc_ok & op_lo2 & df45["open_pct"].between(0.075 + 1e-9, 0.085 + 1e-9) & hr_12 & no_blown & no_tox & no_reg & a14_ok),
        ("G4_HI_open_UNLIM", "开盘上界放开(>7.5%非一字)", op_lo2 & (df45["open_pct"] < 0.098) & hr_12 & no_blown & no_tox & no_reg & a14_ok, sc0, 114.0, sc_ok & op_lo2 & (df45["open_pct"] > 0.075 + 1e-9) & (df45["open_pct"] < 0.098) & hr_12 & no_blown & no_tox & no_reg & a14_ok),
        ("G5_HR_ge_08", "异动余量放宽 hr>=12%->8%", op_lo2 & op_hi75 & (df45["hr_pit"] >= 0.08 - 1e-9) & no_blown & no_tox & no_reg & a14_ok, sc0, 114.0, sc_ok & op_lo2 & op_hi75 & df45["hr_pit"].between(0.08 - 1e-9, 0.12 - 1e-9, inclusive="left") & no_blown & no_tox & no_reg & a14_ok),
        ("G6_DROP_HR12", "完全拆除 hr>=12% (仅留A1..A4<=18%)", op_lo2 & op_hi75 & no_blown & no_tox & no_reg & a14_ok, sc0, 114.0, sc_ok & op_lo2 & op_hi75 & (~hr_12) & no_blown & no_tox & no_reg & a14_ok),
        ("G7_DROP_blown_pm", "拆除 昨午后炸板 d4_blown_pm 硬否", op_lo2 & op_hi75 & hr_12 & no_tox & no_reg & a14_ok, sc0, 114.0, sc_ok & op_lo2 & op_hi75 & hr_12 & (~no_blown) & no_tox & no_reg & a14_ok),
        ("G8_DROP_tox", "拆除 90日毒丸 has_tox_master", op_lo2 & op_hi75 & hr_12 & no_blown & no_reg & a14_ok, sc0, 114.0, sc_ok & op_lo2 & op_hi75 & hr_12 & no_blown & (~no_tox) & no_reg & a14_ok),
        ("G9_TOX_only_evil", "毒丸仅拦立案/减持/退市/问询(放行减值/预告)", op_lo2 & op_hi75 & hr_12 & no_blown & (~df45["tox_true_evil"].fillna(False)) & no_reg & a14_ok, sc0, 114.0, sc_ok & op_lo2 & op_hi75 & hr_12 & no_blown & df45["tox_true_evil"].fillna(False) & no_reg & a14_ok),
        ("G10_DROP_A1_A4", "拆除 A1..A4<=18% 门", op_lo2 & op_hi75 & hr_12 & no_blown & no_tox & no_reg, sc0, 114.0, sc_ok & op_lo2 & op_hi75 & hr_12 & no_blown & no_tox & no_reg & (~a14_ok)),
        ("G11_QUANT_drop_25", "取消 量化罚分 -2.5 (改0)", base_m, sc_no_q, 114.0, None),
        ("G12_QUANT_back_50", "恢复 量化罚分 -5.0", base_m, sc_old_q, 114.0, None),
        ("G13_THR_110", "门槛 114 -> 110", base_m, sc0, 110.0, sc110_ok & base_m & (sc0 < 114.0)),
        ("G14_THR_112", "门槛 114 -> 112", base_m, sc0, 112.0, df45["can_buy"].fillna(False) & base_m & (sc0 >= 112.0) & (sc0 < 114.0)),
        ("G15_THR_116", "门槛 114 -> 116", base_m, sc0, 116.0, sc_ok & base_m & (sc0 < 116.0)),
    ]

    rows = []
    for nm, desc, vm, vsc, vthr, bmask in variants:
        rv = _eval_4to5_mask(df45, vm, vsc, vthr, cal, c300)
        bs = wc.eval_blocked_windows(df45, bmask, "dt", "net_ret_080") if bmask is not None else None
        rows.append(_pack_gate_row("s_4to5", nm, desc, rv, res_base, bs))

    sub_rows = []
    base_no_tox = sc_ok & op_lo2 & op_hi75 & hr_12 & no_blown & no_reg & a14_ok
    for cat_nm, cm in [
        ("has_tox_master", df45["has_tox_master"].fillna(False)),
        ("sfc_tox_90d", df45["tox_90d"].fillna(False)),
        ("tox_cat_jianchi", df45["tox_cat_jianchi"].fillna(False)),
        ("tox_cat_lian", df45["tox_cat_lian"].fillna(False)),
        ("tox_cat_tuishi", df45["tox_cat_tuishi"].fillna(False)),
        ("tox_cat_wenxun", df45["tox_cat_wenxun"].fillna(False)),
        ("tox_cat_fxts", df45["tox_cat_fxts"].fillna(False)),
        ("tox_cat_jianzhi", df45["tox_cat_jianzhi"].fillna(False)),
        ("tox_cat_yugao", df45["tox_cat_yugao"].fillna(False)),
        ("tox_impair_forecast_ONLY", df45["tox_impair_forecast"].fillna(False) & (~df45["tox_true_evil"].fillna(False))),
    ]:
        st = wc.eval_blocked_windows(df45, base_no_tox & cm, "dt", "net_ret_080")
        for wn, sd in st.items():
            sub_rows.append({"strategy": "s_4to5", "tox_subtype": cat_nm, "window": wn, **sd})

    return pd.DataFrame(rows), pd.DataFrame(sub_rows)


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    s5 = pickle.load(open(wc.SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_p13_baseline_cache.pkl", "rb"))
    s6 = pickle.load(open(wc.SIM / "backtests_astock/rd_duli_kayidong_transient_20261215/_cache/s6_ext_2026_1214.pkl", "rb"))
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    cal = list(s42["cal"])
    c300 = np.asarray(s42["c300"], dtype=np.float64)

    df34 = build_or_load_3to4_universe(s42, prev_all)
    # Refresh tox subcategories with updated _w4_common.py regexes without rebuilding 5m sims
    tox34 = wc.classify_tox_notices_pit(list(zip(df34["sig_date"], df34["c6"])))
    drop_tc = [c for c in tox34.columns if c in df34.columns and c not in ("sig_date", "c6")]
    if drop_tc:
        df34 = df34.drop(columns=drop_tc)
    df34 = df34.merge(tox34, left_on=["sig_date", "c6"], right_on=["sig_date", "code6"], how="left")
    if "code6" in df34.columns:
        df34.drop(columns=["code6"], inplace=True)
    pickle.dump(df34, open(wc.CACHE_DIR / "w4_3to4_full_pool.pkl", "wb"))

    df45 = build_or_load_4to5_universe(s42, prev_all, force=True)

    r34, t34 = audit_3to4(df34, s42, cal, c300)
    r45, t45_sub = audit_4to5(df45, cal, c300)

    r34.to_csv(wc.OUT_DIR / "w4_3to4_gates.csv", index=False)
    r45.to_csv(wc.OUT_DIR / "w4_4to5_gates.csv", index=False)
    pd.concat([t34, t45_sub], ignore_index=True).to_csv(wc.OUT_DIR / "w4_34_45_tox_subtypes.csv", index=False)

    print(f"\n[Step 1 DONE in {time.time()-t0:.1f}s]")
    cols = ["variant", "IS_21_24_n", "IS_21_24_d_nav120x", "OOS_25_26_n", "OOS_25_26_d_nav120x", "2026_d_nav120x", "5Y_nav120x", "5Y_mdd120", "blk_5Y_n", "blk_5Y_wr80", "blk_5Y_avg80", "blk_5Y_l8_80"]
    print("=== s_3to4 GATES ===")
    print(r34[cols].to_string(index=False))
    print("=== s_4to5 GATES ===")
    print(r45[cols].to_string(index=False))
    print("=== TOX SUBTYPES (5Y) ===")
    ts5 = pd.concat([t34, t45_sub])
    print(ts5[ts5["window"] == "5Y"][["strategy", "tox_subtype", "n", "wr80%", "avg80%", "l8_80%", "exTop2_avg80%"]].to_string(index=False))


if __name__ == "__main__":
    main()
