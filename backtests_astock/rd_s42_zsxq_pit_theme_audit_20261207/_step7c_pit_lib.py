#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_step7c_pit_lib.py — Strict PIT (<= T-1) 5Y/2Y plate-feature rebuilder for 1-for-1 KPL taxonomy replacement."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
AUDIT_DIR = Path(__file__).resolve().parent
CACHE_DIR = AUDIT_DIR / "_cache"
CACHE_DIR.mkdir(exist_ok=True)

OLD_KPL_JL = SIM / "data/kpl_plates_2018_2026_merged.jsonl"
NEW_KPL_JL = CACHE_DIR / "kpl_plates_2018_2026_zsxq_upgraded_pit.jsonl"

for _p in (
    str(AUDIT_DIR),
    str(SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"),
    str(SIM / "backtests_astock/rd_20cm_unified_pwl_20261204"),
    str(SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"),
    str(SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"),
    str(SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"),
    str(SIM / "backtests_astock/rd_s41_astock2_absorption_audit_20261204"),
    str(SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pit_data_lib as pdl_pb  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _u31_data_lib as pdl_u  # noqa: E402
import _u31_pillar_lib as pb_u  # noqa: E402
import _buwen_scorer as bs  # noqa: E402
import _audit_m_features as amf  # noqa: E402
import _us_tech_lib as utl  # noqa: E402
import _chip_res_lib as crl  # noqa: E402
import step1_build_industry_macro_ts as s1_ind  # noqa: E402


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.interp(np.asarray(x, dtype=np.float64), xp, fp)
    return float(res) if np.ndim(x) == 0 else res


def load_kpl_rolling_map_from_jl(jl_path: Path, cal_dates: list[str], min_dt: str = "2024-12-01", win: int = 20) -> pd.DataFrame:
    """Strictly causal <= T-1 rolling KPL stock->plate mapping matching step1_build_industry_macro_ts."""
    raw_pairs: list[tuple[str, str, str]] = []
    with open(jl_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            dt = str(d.get("date", ""))[:10]
            if dt < min_dt or dt > "2026-12-03":
                continue
            for pl in d.get("plates") or []:
                pname = str(pl.get("plate", "")).strip()
                if not pname or pname == "其他":
                    continue
                for st in pl.get("stocks") or []:
                    c6 = str(st[0])[:6].zfill(6)
                    raw_pairs.append((dt, c6, pname))
    if not raw_pairs:
        return pd.DataFrame(columns=["dt", "c6", "kpl_plate"])
    kdf = pd.DataFrame(raw_pairs, columns=["kdt", "c6", "kpl_plate"]).drop_duplicates()
    cal_idx = {d: i for i, d in enumerate(cal_dates)}
    kdf["ki"] = kdf["kdt"].map(cal_idx)
    kdf = kdf.dropna(subset=["ki"]).copy()
    kdf["ki"] = kdf["ki"].astype(int)
    records: list[tuple[str, str, str]] = []
    by_ki = {k: g for k, g in kdf.groupby("ki")}
    active: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for ti, dt in enumerate(cal_dates):
        if dt >= "2021-01-04":
            for c6, lst in list(active.items()):
                fresh = [(k, p) for k, p in lst if (ti - 1 - k) < win and k < ti]
                if fresh:
                    active[c6] = fresh
                    cnt = Counter(p for _, p in fresh)
                    best_p = max(cnt.items(), key=lambda x: (x[1], x[0]))[0]
                    records.append((dt, c6, best_p))
                else:
                    del active[c6]
        if ti in by_ki:
            for row in by_ki[ti].itertuples(index=False):
                active[row.c6].append((ti, row.kpl_plate))
    return pd.DataFrame(records, columns=["dt", "c6", "kpl_plate"])


def compute_w1_kpl_theme_ts(jl_path: Path, cal_2025: list[str], zday_stk: pd.DataFrame) -> pd.DataFrame:
    """Recompute ZSXQ KPL_THEME TS strictly PIT for any KPL jsonl on 2025-02-13..2026-12-03."""
    mp = pd.read_parquet(
        SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/market_panel_pit.parquet",
        columns=["dt", "c6", "ret", "intraday_ret", "amt_yi", "amt_ratio_20d", "adj_c", "adj_open"],
    ).sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    dts_all = sorted(mp["dt"].unique().tolist())
    nxt_cal = {dts_all[i]: dts_all[i + 1] for i in range(len(dts_all) - 1)}
    g = mp.groupby("c6", sort=False)
    _nxt_dt, _nxt_ac = g["dt"].shift(-1), g["adj_c"].shift(-1).to_numpy(np.float64)
    _exp_dt = mp["dt"].map(nxt_cal)
    mp["stk_t1_ret"] = np.where(
        (_nxt_dt == _exp_dt) & (mp["adj_open"].to_numpy(np.float64) > 0) & np.isfinite(_nxt_ac),
        _nxt_ac / np.maximum(mp["adj_open"].to_numpy(np.float64), 1e-9) - 1.0,
        np.nan,
    )
    kmap = load_kpl_rolling_map_from_jl(jl_path, dts_all, min_dt="2024-12-01", win=20)
    mp = mp.merge(kmap, on=["dt", "c6"], how="left")
    ts = s1_ind.build_industry_ts_for_layer(mp, zday_stk, "kpl_plate", "KPL_THEME", dts_all)
    ts = ts.sort_values(["industry", "dt"]).reset_index(drop=True)
    ts["kpl_msg_20d_sum"] = ts.groupby("industry")["ind_msg_cnt"].rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
    return ts


def build_p1_and_cb_from_jl(
    jl_path: Path,
    df10_slim: pd.DataFrame,
    cal_5y: list[str],
    w1_kpl_ts: pd.DataFrame,
    max_dt: str = "2026-12-03",
) -> tuple[dict[tuple[str, str], tuple[float, float, float]], dict[tuple[str, str], tuple[float, float, float]]]:
    """Build (dt, kpl_plate) -> (kpl_active_5d, kpl_zt_t1, zsxq_mon_5d) & cb_10 (c2p, seal, yz09)."""
    kpl_cnt_map: dict[tuple[str, str], int] = {}
    all_kpl_dts: set[str] = set()
    with open(jl_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            obj = json.loads(ln)
            dt_s = str(obj.get("date", ""))[:10]
            if dt_s < "2020-10-01" or dt_s > max_dt:
                continue
            all_kpl_dts.add(dt_s)
            for p in obj.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                if pn:
                    kpl_cnt_map[(dt_s, pn)] = max(kpl_cnt_map.get((dt_s, pn), 0), len(p.get("stocks", [])))

    full_cal = sorted(all_kpl_dts | set(cal_5y))
    T = len(full_cal)
    cal_set = set(cal_5y)
    mon5_map = {(str(r.dt), str(r.industry)): float(r.ind_money_confirm_5d or 0.0) for r in w1_kpl_ts.itertuples(index=False)}
    plates = sorted({pn for (_, pn) in kpl_cnt_map.keys()} | {pn for (_, pn) in mon5_map.keys()})
    p1_map: dict[tuple[str, str], tuple[float, float, float]] = {}
    for pn in plates:
        zt_arr = np.array([float(kpl_cnt_map.get((d, pn), 0)) for d in full_cal], dtype=np.float64)
        act_arr = (zt_arr > 0).astype(np.float64)
        for t in range(1, T):
            d = full_cal[t]
            if d not in cal_set or d < "2021-01-04":
                continue
            p1_map[(d, pn)] = (float(act_arr[max(0, t - 5):t].sum()), float(zt_arr[t - 1]), mon5_map.get((d, pn), 0.0))

    # Cross-board 10cm stats using win=20 rolling KPL plate map (strictly <= T-1)
    cal_10 = sorted(df10_slim["dt"].unique().tolist())
    nxt_map = {cal_10[i]: cal_10[i + 1] for i in range(len(cal_10) - 1)}
    kmap_5y = load_kpl_rolling_map_from_jl(jl_path, cal_10, min_dt="2020-11-01", win=20)
    m10 = df10_slim.merge(kmap_5y, on=["dt", "c6"], how="inner")
    m10_zt = m10[m10["is_zt"].eq(True)].copy()
    m10_zt["is_2p"] = (m10_zt["streak"] >= 2).astype(int)
    g10 = m10_zt.groupby(["dt", "kpl_plate"], as_index=False).agg(c2p=("is_2p", "sum"), seal=("seal_ratio", "mean"))
    g10["dt"] = g10["dt"].map(nxt_map)
    g10 = g10.dropna(subset=["dt"])

    m10["is_yz"] = m10["is_yizi_open"].eq(True).astype(int)
    g09 = m10.groupby(["dt", "kpl_plate"], as_index=False).agg(yz09=("is_yz", "sum"))
    cb = g10.merge(g09, on=["dt", "kpl_plate"], how="outer").fillna(0.0)
    cb_map = {(str(r.dt), str(r.kpl_plate)): (float(r.c2p), float(r.seal), float(r.yz09)) for r in cb.itertuples(index=False)}
    return p1_map, cb_map


def build_kpl180_and_0925_for_jl(
    jl_path: Path,
    df_all_slim: pd.DataFrame,
    p20_slim: pd.DataFrame,
    cal_5y: list[str],
    max_dt: str = "2026-12-03",
) -> tuple[pd.DataFrame, set[tuple[str, str]]]:
    """Recompute rolling 180d KPL linkage, d10_plate/cli_plate, 09:25 plate breadth & kpl_yest_top3."""
    kpl_by_dt: dict[str, list[tuple[str, list[str]]]] = {}
    kpl_top3_map: dict[str, set[str]] = {}
    kpl_stk_day: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    with open(jl_path, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            dt_s = str(d.get("date", ""))[:10]
            if not dt_s or dt_s > max_dt:
                continue
            pls, p_cnt = [], defaultdict(int)
            for p in d.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                stks = [str(s[0]).strip()[:6].zfill(6) for s in p.get("stocks", []) if s]
                if not stks:
                    continue
                if pdl_pb.is_valid_theme(pn):
                    pls.append((pn, stks))
                # Track kpl_top3 identically to _three_way_theme_lib
                for tk in [pt.split("(")[0].strip() for pt in pn.split(",") if pt.split("(")[0].strip() and pt.split("(")[0].strip() != "其他"]:
                    p_cnt[tk] += len(stks)
                    for c6 in stks:
                        if tk not in kpl_stk_day[dt_s][c6]:
                            kpl_stk_day[dt_s][c6].append(tk)
            if pls:
                kpl_by_dt[dt_s] = pls
            kpl_top3_map[dt_s] = {k for k, _ in sorted(p_cnt.items(), key=lambda x: -x[1])[:3] if p_cnt[k] >= 2}

    sub_s = df_all_slim[df_all_slim["dt"] >= "2020-12-01"]
    cal_all = sorted(sub_s["dt"].unique().tolist())
    day_10_zt: dict[str, dict[str, int]] = defaultdict(dict)
    day_all_zt: dict[str, set[str]] = defaultdict(set)
    day_all_open: dict[str, dict[str, tuple[float, bool]]] = defaultdict(dict)
    for dt_v, c6_v, is20_v, izt_v, st_v, op_v, yz_v in zip(
        sub_s["dt"].to_numpy(), sub_s["c6"].to_numpy(), sub_s["is_20cm"].to_numpy(bool),
        sub_s["is_zt"].to_numpy(bool), sub_s["streak"].to_numpy(np.int32),
        sub_s["open_ret"].fillna(0.0).to_numpy(np.float64), sub_s["is_yizi_open"].to_numpy(bool),
    ):
        day_all_open[dt_v][c6_v] = (float(op_v), bool(yz_v))
        if izt_v:
            day_all_zt[dt_v].add(c6_v)
            if not is20_v:
                day_10_zt[dt_v][c6_v] = int(st_v)

    day_20_stats: dict[str, dict[str, float]] = defaultdict(dict)
    for dt_v, c6_v, r5m_v in zip(p20_slim["dt"].to_numpy(), p20_slim["c6"].to_numpy(), p20_slim["ret_5d"].fillna(-9.0).to_numpy(np.float64)):
        day_20_stats[dt_v][c6_v] = float(r5m_v)

    plate_last_180: dict[str, dict[str, int]] = defaultdict(dict)
    plate_last_365: dict[str, dict[str, int]] = defaultdict(dict)
    for dt_k in sorted(kpl_by_dt.keys()):
        if dt_k >= "2020-12-01":
            break
        o_k = datetime.date.fromisoformat(dt_k).toordinal()
        for pn, stks in kpl_by_dt[dt_k]:
            for c6 in stks:
                plate_last_180[pn][c6] = o_k
                plate_last_365[pn][c6] = o_k

    rows, yest_top3_set = [], set()
    for idx_d in range(1, len(cal_all)):
        sig_dt, buy_dt = cal_all[idx_d - 1], cal_all[idx_d]
        o_sig = datetime.date.fromisoformat(sig_dt).toordinal()
        pls_t1 = kpl_by_dt.get(sig_dt, [])
        for pn, stks in pls_t1:
            for c6 in stks:
                plate_last_180[pn][c6] = o_sig
                plate_last_365[pn][c6] = o_sig
        if buy_dt < "2021-01-04" or not pls_t1:
            continue
        top3_s = kpl_top3_map.get(sig_dt, set())
        for c6, pns in kpl_stk_day.get(sig_dt, {}).items():
            if any(p in top3_s for p in pns):
                yest_top3_set.add((buy_dt, c6))

        zt10_t1, zt_all_t1 = day_10_zt.get(sig_dt, {}), day_all_zt.get(sig_dt, set())
        st20_t1, op_t = day_20_stats.get(sig_dt, {}), day_all_open.get(buy_dt, {})
        stk_hits: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rk_idx, (pn, stks_day) in enumerate(sorted(pls_t1, key=lambda x: len(x[1]), reverse=True), 1):
            d180 = {c: od for c, od in plate_last_180[pn].items() if (o_sig - od) <= 180}
            d365 = {c: od for c, od in plate_last_365[pn].items() if (o_sig - od) <= 365}
            plate_last_180[pn], plate_last_365[pn] = d180, d365
            mem180, mem365 = set(d180.keys()), set(d365.keys())
            m20_365 = [(c, st20_t1[c]) for c in mem365 if c in st20_t1]
            if not m20_365:
                continue
            p_zt10 = [(c, zt10_t1[c]) for c in mem180 if c in zt10_t1]
            max_b10 = max((x[1] for x in p_zt10), default=0)
            if max_b10 > 0:
                tops = [x for x in p_zt10 if x[1] == max_b10]
                d10_op = max(op_t.get(x[0], (0.0, False))[0] for x in tops)
                d10_yz = int(any(op_t.get(x[0], (0.0, False))[1] for x in tops))
            else:
                d10_op, d10_yz = 0.0, 0
            str_cnt, n_act = 0, 0
            for c in mem180:
                rec = op_t.get(c)
                if rec is not None:
                    n_act += 1
                    if rec[1] or rec[0] >= 0.02:
                        str_cnt += 1
            p_prev_zt = sum(1 for c in mem180 if c in zt_all_t1)
            m20_180 = [x for x in m20_365 if x[0] in mem180]
            ret5_rk = {x[0]: i + 1 for i, x in enumerate(sorted(m20_180, key=lambda z: z[1], reverse=True))}
            for c6, _ in m20_365:
                stk_hits[c6].append({
                    "plate": pn, "in180": c6 in mem180, "p_sz": len(stks_day), "p_rk": rk_idx,
                    "max_b10": max_b10, "d10_op": d10_op, "d10_yz": d10_yz, "ret5_rk": ret5_rk.get(c6, 999),
                    "p_str": str_cnt, "p_mem": n_act, "p_zt": p_prev_zt,
                })
        for c6, hits in stk_hits.items():
            h180 = [h for h in hits if h["in180"]]
            pool = h180 if h180 else hits
            bd = max(pool, key=lambda h: (h["max_b10"], h["p_sz"], -h["p_rk"]))
            bc = max(pool, key=lambda h: (h["p_sz"], h["max_b10"], -h["p_rk"]))
            rows.append((
                buy_dt, c6, int(bool(h180)), bd["plate"], bc["plate"], bc["plate"].split(",")[0].strip(),
                float(bd["max_b10"]), float(bd["d10_op"]), float(bd["d10_yz"]), float(bd["ret5_rk"]),
                int(bd["p_str"]), int(bd["p_mem"]), float(bd["p_zt"]),
            ))
    cols = ["dt", "c6", "kpl180_hit", "d10_plate", "cli_plate", "p1", "d10_max_streak", "d10_open_ret",
            "d10_yizi_open", "d10_ret5_rk", "plate_0925_strong_cnt", "plate_mem_cnt", "plate_prev_zt_cnt"]
    return pd.DataFrame(rows, columns=cols), yest_top3_set


def build_plate_dyn_corr(
    p20_dt_c6_ret: pd.DataFrame,
    p1_df: pd.DataFrame,
    cal_5y: list[str],
    csi300_map: dict[str, float],
    us_df: pd.DataFrame,
) -> dict[tuple[str, str], tuple[float, float]]:
    """Compute strictly <= T-1 theme_us_corr_60d & theme_csi_corr_20d per (dt, p1)."""
    d2i = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)
    csi_px = np.array([csi300_map.get(d, np.nan) for d in cal_5y], dtype=np.float64)
    csi_ret = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        if np.isfinite(csi_px[i]) and np.isfinite(csi_px[i - 1]) and csi_px[i - 1] > 0:
            csi_ret[i] = csi_px[i] / csi_px[i - 1] - 1.0
    smh_map = dict(zip(us_df["dt"], us_df["smh_ret1"]))
    smh_ret = np.array([float(smh_map.get(d, 0.0)) for d in cal_5y], dtype=np.float64)

    sub = p20_dt_c6_ret.merge(p1_df[["dt", "c6", "p1"]], on=["dt", "c6"], how="inner")
    sub = sub[sub["p1"] != ""].copy()
    sub["ti"] = sub["dt"].map(d2i)
    sub = sub.dropna(subset=["ti"]).copy()
    sub["ti"] = sub["ti"].astype(int)
    p_grp = sub.groupby(["p1", "ti"], as_index=False)["ret"].mean()

    corr_map: dict[tuple[str, str], tuple[float, float]] = {}
    for pn, pg in p_grp.groupby("p1", sort=False):
        pr = np.full(T, np.nan, dtype=np.float64)
        pr[pg["ti"].to_numpy(int)] = pg["ret"].to_numpy(float)
        for t in range(1, T):
            lo60, lo20 = max(0, t - 60), max(0, t - 20)
            pw, sw = pr[lo60:t], smh_ret[lo60:t]
            mok = np.isfinite(pw) & np.isfinite(sw)
            uc = float(np.corrcoef(pw[mok], sw[mok])[0, 1]) if (mok.sum() >= 12 and np.std(pw[mok]) > 1e-6 and np.std(sw[mok]) > 1e-6) else 0.0
            p20, c20 = pr[lo20:t], csi_ret[lo20:t]
            m20 = np.isfinite(p20)
            dc = float(np.corrcoef(p20[m20], c20[m20])[0, 1]) if (m20.sum() >= 8 and np.std(p20[m20]) > 1e-6 and np.std(c20[m20]) > 1e-6) else 0.0
            if uc != 0.0 or dc != 0.0:
                corr_map[(cal_5y[t], str(pn))] = (uc, dc)
    return corr_map


def build_base_assets_5y() -> dict[str, Any]:
    """Load 5Y (2021-01-04..2026-12-03) raw panels, daily_idx20, benchmarks, ZSXQ zday_stk."""
    df_all = pdl_pb.load_merged_price_panel("2026-12-03")
    df_all = pdl_pb.attach_chip_and_rolling(df_all, "2026-12-03")
    df_all = df_all[df_all["c6"].str.startswith(("00", "60", "30", "688", "689")) & (~df_all["is_st"].eq(True))].copy()
    df_all_slim = df_all[[
        "dt", "c6", "is_20cm", "is_zt", "is_yizi_open", "is_dt_exact",
        "streak", "open_ret", "seal_ratio", "lhb_inst_net_yi",
    ]].copy().reset_index(drop=True)
    del df_all

    m20_dt = df_all_slim[df_all_slim["is_20cm"] & df_all_slim["is_dt_exact"]].groupby("dt").size().to_dict()
    m10_dt = df_all_slim[(~df_all_slim["is_20cm"]) & df_all_slim["is_dt_exact"]].groupby("dt").size().to_dict()
    mkt_risk_5y = {d: (m20_dt.get(d, 0) >= 3 or m10_dt.get(d, 0) >= 20) for d in set(df_all_slim["dt"])}
    stk_inst_5y = {
        (r.dt, r.c6): float(r.lhb_inst_net_yi)
        for r in df_all_slim[df_all_slim["lhb_inst_net_yi"].notna()][["dt", "c6", "lhb_inst_net_yi"]].itertuples(index=False)
    }

    _, exp = s1_ind.score_zsxq_overnight("2026-12-03")
    exp["msg_cnt"] = 1.0
    zday_stk = exp.groupby(["dt", "c6"], as_index=False)[
        ["w_pos_cat", "w_solid", "w_flaky", "w_risk", "w_solid_pts", "w_core_cat", "msg_cnt"]
    ].sum()

    csi300, csi1000, sz399107 = pdl_u.load_benchmarks("2026-12-03")
    c1k_s = pd.Series(csi1000).sort_index()
    c1k_below_pit = (c1k_s < c1k_s.rolling(20).mean()).shift(1).fillna(False).to_dict()

    return {
        "df_all_slim": df_all_slim,
        "mkt_risk_5y": mkt_risk_5y,
        "stk_inst_5y": stk_inst_5y,
        "zday_stk": zday_stk,
        "csi300": csi300,
        "csi1000": csi1000,
        "sz399107": sz399107,
        "c1k_below_pit": c1k_below_pit,
    }
