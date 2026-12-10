#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_fm_pit_audit.py — Wave 5B strict-PIT raw truth builders & Wave 4B fixes."""
from __future__ import annotations

import glob
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
MAR = CUR.parent
SIM = MAR.parent.parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ZDJK_DIR = SIM / "data/kpl/zdjk"
IDX5_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

for _p in (
    MAR / "wave4a_s44_final_showdown",
    MAR / "wave3a_live_parity_and_20cm_drill",
    MAR / "wave2c_high_special_ablation_merge",
    MAR / "wave2a_10cm_ladder_ablation",
    MAR / "wave1c_abn_and_s4_refine",
    SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209",
    SIM / "backtests_astock/rd_high_dragon_playbooks_20261209",
    SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204",
    SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204",
    SIM / "backtests_astock/rd_ice3_oldstrat_upgrade_20261209",
    SIM / "scripts",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _abn_engine as abn_eng  # noqa: E402
import _hd_common as hdc  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import s5_s43_integration as s5i  # noqa: E402


def enrich_missing_pit_features(
    dfs: list[pd.DataFrame],
    prev_all: dict[str, str],
    ice_3d_map: dict[str, int],
) -> list[pd.DataFrame]:
    """Fill any missing sig_date, mkt_ice_3d_max, or ABN features across full 2021..2026."""
    pairs_needed: set[tuple[str, str]] = set()
    for df in dfs:
        if df.empty:
            continue
        bd_arr = df["buy_date"].astype(str).str[:10].tolist()
        sd_raw = df["sig_date"].tolist() if "sig_date" in df.columns else [None] * len(df)
        sp10 = df["space_10d100_t1"].tolist() if "space_10d100_t1" in df.columns else [np.nan] * len(df)
        c6_arr = df["code6"].astype(str).tolist()
        for bd, sd, s10, c6s in zip(bd_arr, sd_raw, sp10, c6_arr):
            sd_s = str(sd)[:10] if (sd is not None and pd.notna(sd) and str(sd)[:4].isdigit()) else prev_all.get(bd, "")
            if sd_s and pd.isna(s10):
                for c in c6s.split("|"):
                    if c.strip():
                        pairs_needed.add((sd_s, c.strip().zfill(6)))

    abn_idx: dict[tuple[str, str], dict[str, Any]] = {}
    if pairs_needed:
        abn_df = wlib.compute_pit_abn_for_pairs(sorted(pairs_needed))
        for ar in abn_df.to_dict("records"):
            abn_idx[(str(ar["sig_date"])[:10], str(ar["code6"]).zfill(6))] = ar

    out_dfs = []
    for df in dfs:
        if df.empty:
            out_dfs.append(df)
            continue
        d = df.copy()
        bds = d["buy_date"].astype(str).str[:10].tolist()
        raw_sds = d["sig_date"].tolist() if "sig_date" in d.columns else [None] * len(d)
        sds = [
            str(sd)[:10] if (sd is not None and pd.notna(sd) and str(sd)[:4].isdigit()) else prev_all.get(bd, "")
            for bd, sd in zip(bds, raw_sds)
        ]
        d["sig_date"] = sds
        d["mkt_ice_3d_max"] = [int(ice_3d_map.get(sd, 0)) for sd in sds]

        for col, fn, default in [
            ("space_10d100_t1", min, 100.0),
            ("space_30d200_t1", min, 200.0),
            ("reg_letter_10d", max, 0),
            ("reg_risk_10d", max, 0),
        ]:
            cur_vals = d[col].tolist() if col in d.columns else [np.nan] * len(d)
            new_vals = []
            for sd, c6s, cv in zip(sds, d["code6"].astype(str).tolist(), cur_vals):
                if pd.notna(cv):
                    new_vals.append(cv)
                else:
                    recs = [abn_idx.get((sd, c.strip().zfill(6)), {}) for c in c6s.split("|") if c.strip()]
                    vals = [x[col] for x in recs if col in x and pd.notna(x[col])]
                    new_vals.append(fn(vals) if vals else default)
            d[col] = new_vals
        out_dfs.append(d)
    return out_dfs


def load_zdjk_records() -> pd.DataFrame:
    """Load all zdjk JSON rows with exact file_date, code6, start_date, end_date."""
    rows: list[tuple[str, str, str, str, str]] = []
    for fp in sorted(glob.glob(str(ZDJK_DIR / "*.json"))):
        stem = Path(fp).stem
        if len(stem) != 8 or not stem.isdigit():
            continue
        fdt = f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}"
        obj = json.loads(Path(fp).read_text(encoding="utf-8"))
        for it in obj.get("List", []):
            if isinstance(it, (list, tuple)) and len(it) >= 4:
                rows.append((fdt, str(it[0]).strip().zfill(6), str(it[1]), str(it[2])[:10], str(it[3])[:10]))
    return pd.DataFrame(rows, columns=["file_date", "code6", "name", "start_date", "end_date"])


def make_strict_zdjk_checker(zd_df: pd.DataFrame):
    """Return strictly causal checker: file_date <= sig_date AND start_date <= buy_date <= end_date."""
    by_code: dict[str, list[tuple[str, str, str]]] = {}
    for r in zd_df.itertuples(index=False):
        by_code.setdefault(r.code6, []).append((r.file_date, r.start_date, r.end_date))

    def _is_active(sig_date: str, buy_date: str, code6_raw: str) -> bool:
        for c6 in str(code6_raw).split("|"):
            c = c6.strip().zfill(6)
            for fdt, sdt, edt in by_code.get(c, ()):
                if fdt <= sig_date and sdt <= buy_date <= edt:
                    return True
        return False

    return _is_active


def recompute_causal_sfc_tables() -> dict[str, Any]:
    """Recompute mkt_ice_3d_max, mkt_amt_t1 (SH+SZ excl. BJ/ETF), and SFC calendar from SFC_PQ."""
    cols = ["date", "code6", "mkt", "is_st", "listed_days", "high", "pre_close", "ret", "amt_yi", "is_zt", "is_dt", "streak"]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    cal_all = sorted(df["date"].unique().tolist())
    shsz = df[df["mkt"].isin(["SH10", "SZ10", "20cm"])]
    mkt_amt_t = (shsz.groupby("date")["amt_yi"].sum() / 10000.0).to_dict()

    lim_raw = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.20,
              np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.30, 0.10))
    zt_px = np.round(df["pre_close"].astype(float) * (1.0 + lim_raw), 2)
    hit_zt = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (df["high"].astype(float) >= zt_px - 0.011) & (
        (df["high"].astype(float) / df["pre_close"].astype(float) - 1.0) >= (lim_raw - 0.006)
    )
    df["is_zb"] = hit_zt & (~df["is_zt"].astype(bool))
    same_prev = df["code6"] == df["code6"].shift(1)
    df["prev_lb"] = np.where(same_prev, df["streak"].shift(1).fillna(0) >= 2, False)
    df["up_flag"] = df["ret"] > 0

    dm = df.groupby("date").agg(
        mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"),
        mkt_zb=("is_zb", "sum"), mkt_up=("up_flag", "sum"),
    ).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_prev_lb_prem"] = df[df["prev_lb"]].groupby("date")["ret"].mean()
    ice_flag = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0) < -0.015)

    st_list, cur = [], 0
    for f in ice_flag.fillna(False).astype(bool):
        cur = cur + 1 if f else 0
        st_list.append(cur)
    dm["mkt_ice_streak"] = st_list
    dm["mkt_ice_3d_max"] = pd.Series(st_list, index=dm.index).rolling(3, min_periods=1).max().astype(int)

    hs300_raw = json.loads(IDX5_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs300_map = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in hs300_raw.items()}

    return {
        "cal_all": cal_all,
        "mkt_amt_t": {str(k): float(v) for k, v in mkt_amt_t.items()},
        "ice_3d_max": dm["mkt_ice_3d_max"].to_dict(),
        "hs300_map": hs300_map,
    }


def build_abn12_with_reset_fix(cal_5y_all: list[str]) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Rebuild s_abn12 (S4_Pure & S3_Pure) with Wave 4B causal 10d100%/30d200% trigger reset fix."""
    px_b = pickle.load(open(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    df_abn = pd.read_parquet(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/p1_abn12_trades_full.parquet")
    m_s3 = (
        (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0)
        & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    )
    m_s4 = m_s3 & df_abn["t1_days_since_last_zt"].between(1, 2)
    target_codes = set(df_abn.loc[m_s3, "code6"].astype(str).str.zfill(6))

    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "board_type", "listed_days", "adj_close", "ret", "float_mv_yi"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["board_type"].isin(["SH10", "SZ10", "20cm"]) & sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].copy()
    all_dts = sorted(sfc["date"].unique())
    d2pos = {d: i for i, d in enumerate(all_dts)}
    bms = abn_eng.load_benchmarks(sfc[["date", "code6", "ret", "float_mv_yi"]], all_dts)
    bm_arrs = {k: [bms[k].get(d, 0.0) for d in all_dts] for k in ("60", "00", "30", "68")}

    trig_map: dict[str, tuple[list[str], list[str]]] = {}
    sub_sfc = sfc[sfc["code6"].isin(target_codes)].sort_values(["code6", "date"], kind="mergesort")
    for c6, g in sub_sfc.groupby("code6", sort=False):
        pref = str(c6)[:2]
        dts = g["date"].tolist()
        ac = g["adj_close"].fillna(0.0).astype(float).tolist()
        ld = g["listed_days"].fillna(0.0).astype(float).tolist()
        mi = [d2pos[d] for d in dts]
        th_ord = 30.0 if pref in ("30", "68") else 20.0
        ab = abn_eng.compute_stock_pit_abnormal(dts, ac, ld, mi, bm_arrs[pref], th_ord, [True] * len(dts))
        trig_map[str(c6)] = ([dts[i] for i, v in enumerate(ab["trig10"]) if v], [dts[i] for i, v in enumerate(ab["trig30"]) if v])

    def _double_dev_px_93_reset(c6: str, dc: dict[str, Any], k: int, sh_map: dict[str, float], sz_map: dict[str, float]) -> float:
        if k < 1:
            return 99999.0
        imap = sh_map if str(c6).startswith("60") else sz_map
        dt_prev = dc["dates"][k - 1]
        ir = imap.get(dt_prev)
        if not ir:
            return 99999.0
        adj_k = float(dc["adjf"][k])
        if adj_k <= 0:
            return 99999.0
        t10, t30 = trig_map.get(str(c6).zfill(6), ([], []))
        f10 = max([d for d in t10 if d <= dt_prev], default="1900-01-01")
        f30 = max([d for d in t30 if d <= dt_prev], default="1900-01-01")
        bp = 99999.0
        for win, dev, fl in ((10, 0.93, f10), (30, 1.93, f30)):
            for m in range(1, min(win + 1, k + 1)):
                p = k - m
                dp = dc["dates"][p]
                if dp < fl:
                    break
                bi = imap.get(dp)
                bc = float(dc["ac"][p]) / adj_k
                if bi and bc > 0:
                    bp = min(bp, bc * (1.0 + dev + (ir / bi - 1.0)))
        return float(bp)

    orig_fn = hdc.double_dev_px_93
    try:
        hdc.double_dev_px_93 = _double_dev_px_93_reset
        abn_s4 = (
            s5i.build_abn_s4_records(df_abn[m_s4], px_b, cal_5y_all, "zt_ride_93", 0.0030),
            s5i.build_abn_s4_records(df_abn[m_s4], px_b, cal_5y_all, "zt_ride_93", 0.0080),
        )
        abn_s3 = (
            s5i.build_abn_s4_records(df_abn[m_s3], px_b, cal_5y_all, "zt_ride_93", 0.0030),
            s5i.build_abn_s4_records(df_abn[m_s3], px_b, cal_5y_all, "zt_ride_93", 0.0080),
        )
    finally:
        hdc.double_dev_px_93 = orig_fn

    for pair, src_m in ((abn_s4, m_s4), (abn_s3, m_s3)):
        sig_lu = dict(zip(
            df_abn.loc[src_m, "buy_d"].astype(str).str[:10] + "|" + df_abn.loc[src_m, "code6"].astype(str).str.zfill(6),
            df_abn.loc[src_m, "t1_date"].astype(str).str[:10],
        ))
        for adf in pair:
            if adf.empty:
                continue
            adf["sig_date"] = (adf["buy_date"].astype(str).str[:10] + "|" + adf["code6"].astype(str).str.zfill(6)).map(sig_lu)
            for col, val in [("space_10d100_t1", 5.0), ("space_30d200_t1", 20.0), ("reg_letter_10d", 0), ("zdjk_active", False), ("mkt_ice_3d_max", 0)]:
                if col not in adf.columns:
                    adf[col] = val
    return {"s4_fixed": abn_s4, "s3_fixed": abn_s3}
