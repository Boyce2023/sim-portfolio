"""Strictly PIT 5-dimension Capital Attention feature builders (Zero yfinance, Zero QoQ)."""
from __future__ import annotations

import bisect
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
ZSXQ_CLEAN_PQ = ROOT / "sim-portfolio/backtests_astock2/zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet"
LHB_PQ = DATA_DIR / "clean_lhb_5y.parquet"
BROK_PQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
SFC_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"

sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/fund_all_signals_l47_20261209"))
import fund_pit_lib as fpl  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
ZSXQ_SILENCE_START = "2025-05-15"


def _ord_arr(dates: np.ndarray) -> np.ndarray:
    u_ds = np.unique(dates)
    mp = {d: pd.Timestamp(d).toordinal() for d in u_ds}
    return np.array([mp[d] for d in dates], dtype=np.int32)


def query_zsxq_pit(dates: np.ndarray, code6s: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Strictly PIT ZSXQ mention recency (only active for date >= 2025-05-15)."""
    n = len(dates)
    out = {
        "zsxq_win": (dates >= ZSXQ_SILENCE_START) & (dates <= cutoff),
        "gap_any": np.full(n, 9999, dtype=np.int32),
        "cnt30_any": np.zeros(n, dtype=np.int32),
        "cnt90_any": np.zeros(n, dtype=np.int32),
        "gap_foc": np.full(n, 9999, dtype=np.int32),
        "cnt30_foc": np.zeros(n, dtype=np.int32),
        "cnt90_foc": np.zeros(n, dtype=np.int32),
    }
    if cutoff < ZSXQ_SILENCE_START:
        return out
    df = pd.read_parquet(
        ZSXQ_CLEAN_PQ,
        columns=["eod_trade_date", "pit_listed_tickers", "n_pit_tickers", "is_empty_or_ad", "is_recap", "is_cluster_head"],
    )
    df = df[(~df["is_empty_or_ad"].fillna(False)) & df["eod_trade_date"].notna() & (df["n_pit_tickers"] >= 1)].copy()
    df["eod"] = df["eod_trade_date"].astype(str).str[:10]
    df = df[df["eod"] <= cutoff]
    any_m: dict[str, list[int]] = defaultdict(list)
    foc_m: dict[str, list[int]] = defaultdict(list)
    d_ords = {d: pd.Timestamp(d).toordinal() for d in df["eod"].unique()}
    for eod, tks, ntk, rc, ch in zip(
        df["eod"], df["pit_listed_tickers"].astype(str), df["n_pit_tickers"].to_numpy(),
        df["is_recap"].fillna(False).to_numpy(), df["is_cluster_head"].fillna(False).to_numpy(),
    ):
        do = d_ords[eod]
        is_foc = (not rc) and bool(ch) and (1 <= ntk <= 6)
        for c in tks.split(","):
            cs = c.strip().zfill(6)
            if cs:
                any_m[cs].append(do)
                if is_foc:
                    foc_m[cs].append(do)
    for mp in (any_m, foc_m):
        for cs in mp:
            mp[cs].sort()
    ords = _ord_arr(dates)
    for i in np.flatnonzero(out["zsxq_win"]):
        cs, do = code6s[i], int(ords[i])
        for arr, gk, c30k, c90k in [
            (any_m.get(cs), "gap_any", "cnt30_any", "cnt90_any"),
            (foc_m.get(cs), "gap_foc", "cnt30_foc", "cnt90_foc"),
        ]:
            if not arr:
                continue
            idx = bisect.bisect_right(arr, do)
            if idx > 0:
                out[gk][i] = do - arr[idx - 1]
                out[c30k][i] = idx - bisect.bisect_left(arr, do - 30, 0, idx)
                out[c90k][i] = idx - bisect.bisect_left(arr, do - 90, 0, idx)
    return out


def query_lhb_pit(dates: np.ndarray, code6s: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Strictly PIT LHB 60d count & institutional seat 60d count from clean_lhb_5y.parquet."""
    lhb = pd.read_parquet(LHB_PQ, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME"])
    lhb["ds"] = pd.to_datetime(lhb["TRADE_DATE"]).dt.strftime("%Y-%m-%d")
    lhb = lhb[lhb["ds"] <= cutoff].copy()
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    lhb["is_inst"] = lhb["OPERATEDEPT_NAME"].astype(str).str.contains("机构专用", na=False)
    d_ords = {d: pd.Timestamp(d).toordinal() for d in lhb["ds"].unique()}

    any_m: dict[str, list[int]] = defaultdict(list)
    inst_m: dict[str, list[int]] = defaultdict(list)
    for (c6, ds), has_i in lhb.groupby(["c6", "ds"], sort=False)["is_inst"].any().items():
        do = d_ords[ds]
        any_m[c6].append(do)
        if has_i:
            inst_m[c6].append(do)
    for mp in (any_m, inst_m):
        for cs in mp:
            mp[cs].sort()

    n = len(dates)
    ords = _ord_arr(dates)
    lhb_gap = np.full(n, 9999, dtype=np.int32)
    lhb_cnt60 = np.zeros(n, dtype=np.int32)
    lhb_inst60 = np.zeros(n, dtype=np.int32)
    for i in range(n):
        cs, do = code6s[i], int(ords[i])
        arr = any_m.get(cs)
        if arr:
            idx = bisect.bisect_right(arr, do)
            if idx > 0:
                lhb_gap[i] = do - arr[idx - 1]
                lhb_cnt60[i] = idx - bisect.bisect_left(arr, do - 60, 0, idx)
        arri = inst_m.get(cs)
        if arri:
            idx = bisect.bisect_right(arri, do)
            if idx > 0:
                lhb_inst60[i] = idx - bisect.bisect_left(arri, do - 60, 0, idx)
    return {"lhb_gap": lhb_gap, "lhb_cnt60": lhb_cnt60, "lhb_inst_cnt60": lhb_inst60}


def query_zt_pit(dates: np.ndarray, code6s: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Strictly PIT zt_cnt_60d & zt_cnt_20d from stock_flow_chip_pit.parquet."""
    sf = pd.read_parquet(
        SFC_PQ, columns=["date", "code6", "zt_cnt_60d", "zt_cnt_20d"],
        filters=[("date", "<=", cutoff)],
    )
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    keys = pd.DataFrame({"date": dates.astype(str), "code6": code6s.astype(str)})
    m = keys.merge(sf.drop_duplicates(["date", "code6"]), on=["date", "code6"], how="left")
    return {
        "zt_cnt_60d": m["zt_cnt_60d"].fillna(0).to_numpy(np.int32),
        "zt_cnt_20d": m["zt_cnt_20d"].fillna(0).to_numpy(np.int32),
    }


def query_brok_pit(dates: np.ndarray, code6s: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Strictly PIT broker report coverage (publish_date <= sig_date <= cutoff)."""
    br = pd.read_parquet(BROK_PQ, columns=["publish_date", "code", "org_name"])
    br["ds"] = br["publish_date"].astype(str).str[:10]
    br = br[br["ds"] <= cutoff].copy()
    br["c6"] = br["code"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(6)
    br["org"] = br["org_name"].fillna("").astype(str)
    d_ords = {d: pd.Timestamp(d).toordinal() for d in br["ds"].unique()}
    br["do"] = br["ds"].map(d_ords).astype(np.int32)
    br = br.sort_values(["c6", "do"], kind="mergesort")

    br_map: dict[str, tuple[list[int], list[str]]] = {}
    for cs, g in br.groupby("c6", sort=False):
        br_map[cs] = (g["do"].tolist(), g["org"].tolist())

    n = len(dates)
    ords = _ord_arr(dates)
    gap = np.full(n, 9999, dtype=np.int32)
    c30 = np.zeros(n, dtype=np.int32)
    c90 = np.zeros(n, dtype=np.int32)
    orgs90 = np.zeros(n, dtype=np.int32)
    for i in range(n):
        rec = br_map.get(code6s[i])
        if not rec:
            continue
        dos, orgs = rec
        do = int(ords[i])
        idx = bisect.bisect_right(dos, do)
        if idx == 0:
            continue
        gap[i] = do - dos[idx - 1]
        i30 = bisect.bisect_left(dos, do - 30, 0, idx)
        i90 = bisect.bisect_left(dos, do - 90, 0, idx)
        c30[i] = idx - i30
        c90[i] = idx - i90
        orgs90[i] = len({o for o in orgs[i90:idx] if o})
    return {"brok_gap": gap, "brok_cnt30": c30, "brok_cnt90": c90, "brok_n_orgs_90d": orgs90}


def build_attention_bundle(ctx: dict[str, Any], sc0: np.ndarray, cutoff: str) -> dict[str, np.ndarray]:
    """Attach strictly PIT <= cutoff 5-dimension attention arrays aligned to ctx['b']['df']."""
    b = ctx["b"]
    df, px = b["df"], b["px"]
    cal, codes = px["dates"], px["codes"]
    T, N_all = int(px["T"]), len(df)
    ti_all = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)
    jj_all = df["j"].to_numpy(np.int32)

    elig_idx = np.flatnonzero(sc0 > -1e8)
    ds_e = df["date"].astype(str).to_numpy()[elig_idx]
    c6_e = df["code6"].astype(str).str.zfill(6).to_numpy()[elig_idx]

    zs = query_zsxq_pit(ds_e, c6_e, cutoff)
    lh = query_lhb_pit(ds_e, c6_e, cutoff)
    zt = query_zt_pit(ds_e, c6_e, cutoff)
    bk = query_brok_pit(ds_e, c6_e, cutoff)

    sf_m = fpl.load_sf_chip_mats(cal, codes, cutoff)
    fh_m = fpl.build_fh_daily_mats(cal, codes, sf_m["active"], sf_m["rfm"], cutoff)
    pm_m = fpl.build_pm_daily_mats(cal, codes, cutoff)

    bundle: dict[str, np.ndarray] = {}
    for src in (zs, lh, zt, bk):
        for k, arr in src.items():
            full_arr = np.zeros(N_all, dtype=arr.dtype)
            if "gap" in k:
                full_arr[:] = 9999
            full_arr[elig_idx] = arr
            bundle[k] = full_arr

    bundle["fc_full"] = fh_m["fc_full"][ti_all, jj_all].astype(np.float32)
    bundle["pm_hold"] = pm_m["pm_hold"][ti_all, jj_all].astype(np.float32)
    bundle["pm_nh"] = pm_m["pm_nh"][ti_all, jj_all].astype(np.float32)
    return bundle
