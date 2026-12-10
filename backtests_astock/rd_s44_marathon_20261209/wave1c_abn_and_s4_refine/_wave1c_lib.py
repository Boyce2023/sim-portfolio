#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wave1c_lib.py — Shared PIT abnormal enrichment & D15 evaluation helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ABN_DIR = SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209"
ICE_DIR = SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209"
HD_DIR = SIM / "backtests_astock/rd_high_dragon_playbooks_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
S42_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

for _p in (SIM / "scripts", ABN_DIR, ICE_DIR, HD_DIR, C_DIR, YF_DIR, S42_DIR, OUT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def calc_nav_metrics(dr: np.ndarray, c3: np.ndarray, tdf: pd.DataFrame, cal: np.ndarray, lo: str, hi: str) -> dict[str, Any]:
    """D15-compliant window metrics including explicit CSI300 compound return, net excess, and exTop3."""
    m = (cal >= lo) & (cal <= hi)
    d = dr[m]
    c = c3[m]
    if len(d) == 0:
        return {"n": 0, "nav_x": 1.0, "c300_x": 1.0, "ex300_x": 0.0, "ex300_pp": 0.0,
                "ex3_x": 1.0, "mdd%": 0.0, "calmar": 0.0, "wr%": 0.0, "avg%": 0.0}
    nav = np.cumprod(1.0 + d)
    nav_x = float(nav[-1])
    c3_x = float(np.prod(1.0 + c))
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    yrs = max(len(d) / 242.0, 0.1)
    cagr = (nav_x ** (1.0 / yrs) - 1.0) * 100.0 if nav_x > 0 else -100.0
    calmar = cagr / max(abs(mdd), 1.0)

    ts = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
    r_tr = ts["net_ret"].to_numpy(float) if not ts.empty else np.array([])
    if len(r_tr) > 3:
        ex3_x = float(np.prod(1.0 + np.sort(r_tr)[:-3]))
    elif len(r_tr) > 0:
        ex3_x = 1.0
    else:
        ex3_x = 1.0
    return {
        "n": int(len(r_tr)),
        "nav_x": round(nav_x, 2),
        "c300_x": round(c3_x, 4),
        "ex300_x": round(nav_x - c3_x, 2),
        "ex300_pp": round((nav_x - c3_x) * 100.0, 1),
        "ex3_x": round(ex3_x, 2),
        "mdd%": round(mdd, 2),
        "calmar": round(calmar, 2),
        "wr%": round(float((r_tr > 0).mean() * 100.0), 1) if len(r_tr) else 0.0,
        "avg%": round(float(r_tr.mean() * 100.0), 2) if len(r_tr) else 0.0,
    }


def compute_pit_abn_for_pairs(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Compute strictly PIT abnormal & regulatory features for arbitrary (sig_date, code6) pairs."""
    import _abn_engine as eng  # noqa: E402
    import glob

    u_pairs = sorted({(str(sd)[:10], str(c6).zfill(6)) for sd, c6 in pairs if sd and c6})
    target_codes = {c for _, c in u_pairs}
    need_by_code: dict[str, set[str]] = {}
    for sd, c6 in u_pairs:
        need_by_code.setdefault(c6, set()).add(sd)

    cols = [
        "date", "code6", "board_type", "listed_days", "adj_close", "ret", "float_mv_yi",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["board_type"].isin(["SH10", "SZ10", "20cm"]) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    all_dts = sorted(sfc["date"].unique())
    d2pos = {d: i for i, d in enumerate(all_dts)}
    bms = eng.load_benchmarks(sfc[["date", "code6", "ret", "float_mv_yi"]], all_dts)
    bm_arrs = {k: [bms[k].get(d, 0.0) for d in all_dts] for k in ("60", "00", "30", "68")}

    # Also build raw zdjk JSON start..end map (note 2026-10-16 Friday started zdjk before Monday 10-19 archive)
    zd_json_by_dt: dict[str, set[str]] = {}
    for fp in sorted(glob.glob(str(SIM / "data/kpl/zdjk/*.json"))):
        dt_r = Path(fp).stem
        dt_s = f"{dt_r[:4]}-{dt_r[4:6]}-{dt_r[6:8]}"
        obj = json.load(open(fp, encoding="utf-8"))
        zd_json_by_dt[dt_s] = {str(x[0])[:6].zfill(6) for x in obj.get("List", []) if isinstance(x, (list, tuple)) and x}

    sub = sfc[sfc["code6"].isin(target_codes)].sort_values(["code6", "date"], kind="mergesort")
    out_rows = []
    for c6, g in sub.groupby("code6", sort=False):
        pref = c6[:2]
        if pref not in bm_arrs:
            continue
        nd_set = need_by_code.get(c6, set())
        dts = g["date"].tolist()
        ac = g["adj_close"].fillna(0.0).astype(float).tolist()
        ld = g["listed_days"].fillna(0.0).astype(float).tolist()
        mi = [d2pos[d] for d in dts]
        need_mask = [d in nd_set for d in dts]
        if not any(need_mask):
            continue
        th_ord = 30.0 if pref in ("30", "68") else 20.0
        ab = eng.compute_stock_pit_abnormal(dts, ac, ld, mi, bm_arrs[pref], th_ord, need_mask)
        rr = g["reg_risk_10d"].fillna(0).to_numpy(int)
        rl = g["reg_letter_10d"].fillna(0).to_numpy(int)
        hl = g["halt_10d"].fillna(0).to_numpy(int)
        zd = g["zdjk_active"].fillna(False).to_numpy(bool)
        for i, d_s in enumerate(dts):
            if not need_mask[i]:
                continue
            out_rows.append({
                "sig_date": d_s, "code6": c6,
                "ord_trig_today": bool(ab["ord_trig"][i]),
                "ord_cnt_10d": int(ab["ord_cnt_10d"][i]),
                "space_10d100_t1": float(ab["space10_t1"][i]),
                "space_30d200_t1": float(ab["space30_t1"][i]),
                "trig_10d100_today": bool(ab["trig10"][i]),
                "trig_30d200_today": bool(ab["trig30"][i]),
                "sev_10d": bool(ab["sev_10d"][i]),
                "sev_prior_10d": bool(ab["sev_prior_10d"][i]),
                "reg_risk_10d": int(rr[i]),
                "reg_letter_10d": int(rl[i]),
                "halt_10d": int(hl[i]),
                "zdjk_active": bool(zd[i]) if d_s >= "2026-10-19" else False,
                "zdjk_json_same_dt": c6 in zd_json_by_dt.get(d_s, set()),
            })
    return pd.DataFrame(out_rows)
