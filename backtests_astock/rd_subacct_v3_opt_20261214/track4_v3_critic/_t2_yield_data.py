#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t2_yield_data.py — Universal 10cm+20cm PIT price loader & Decimal ROUND_HALF_UP sellability check."""
from __future__ import annotations

import os, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"


def dt_px_half_up(pre_close: float, mkt: str, is_st: bool = False) -> float:
    """Exact A-share limit-down price via Decimal ROUND_HALF_UP (ST=5%, 20cm=20%, 10cm=10%)."""
    if is_st:
        lim = Decimal("0.95")
    elif str(mkt) == "20cm":
        lim = Decimal("0.80")
    else:
        lim = Decimal("0.90")
    return float((Decimal(str(round(float(pre_close), 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def zt_px_half_up(pre_close: float, mkt: str, is_st: bool = False) -> float:
    """Exact A-share limit-up price via Decimal ROUND_HALF_UP (ST=5%, 20cm=20%, 10cm=10%)."""
    if is_st:
        lim = Decimal("1.05")
    elif str(mkt) == "20cm":
        lim = Decimal("1.20")
    else:
        lim = Decimal("1.10")
    return float((Decimal(str(round(float(pre_close), 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_universal_stk_map(codes: set[str], min_date: str = "2021-10-01") -> dict[str, dict[str, Any]]:
    """Load minimal PIT OHLC + qfq_factor + is_st/mkt for 10cm+20cm codes from stock_flow_chip_pit.parquet."""
    clean_codes = sorted({str(c).zfill(6) for c in codes if str(c).strip() and str(c).strip().isdigit()})
    if not clean_codes:
        return {}
    cols = ["date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "qfq_factor", "is_st", "is_zt", "is_dt", "is_yizi"]
    tbl = pq.read_table(SFC_PQ, columns=cols, filters=[("code6", "in", clean_codes), ("date", ">=", min_date)])
    df = tbl.to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].tolist()
        qfq = g["qfq_factor"].to_numpy(float)
        op = g["open"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        out[str(c6)] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "mkt": g["mkt"].astype(str).to_numpy(),
            "is_st": g["is_st"].fillna(False).to_numpy(bool),
            "open": op,
            "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float),
            "close": cl,
            "pre_close": g["pre_close"].to_numpy(float),
            "qfq": qfq,
            "ao": np.where(qfq > 0, op / qfq, np.nan),
            "ac": np.where(qfq > 0, cl / qfq, np.nan),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool),
            "is_yizi": g["is_yizi"].fillna(False).to_numpy(bool),
        }
    return out


def is_sellable_0925_universal(stk: dict[str, Any] | None, dt: str) -> tuple[bool, str]:
    """Strictly causal 09:25 sellability check for both 10cm and 20cm (blocks halt & open<=dt_px)."""
    if stk is None or dt not in stk["d2i"]:
        return False, "halt"
    k = stk["d2i"][dt]
    op = float(stk["open"][k])
    hi = float(stk["high"][k])
    pc = float(stk["pre_close"][k])
    ao = float(stk["ao"][k])
    if not (np.isfinite(op) and op > 0 and np.isfinite(ao) and ao > 0 and np.isfinite(pc) and pc > 0):
        return False, "bad_px"
    dt_px = dt_px_half_up(pc, str(stk["mkt"][k]), bool(stk["is_st"][k]))
    if op <= dt_px + 1e-6:
        reason = "yizi_dt" if (np.isfinite(hi) and hi <= dt_px + 1e-6) else "open_dt"
        return False, reason
    return True, "ok"


def recompute_tier2_yield_0925(
    stk: dict[str, Any],
    rec: dict[str, Any],
    yield_dt: str,
    fee_bps: float,
    preempt_bps: float,
    d2i_cal: dict[str, int],
) -> tuple[float, list[tuple[int, float]]]:
    """Recompute exact MTM segments & net_ret when a Tier-2 stock yields at yield_dt 09:25 open."""
    import json
    bd = str(rec["buy_date"])[:10]
    bh = int(rec.get("buy_hhmm", 925))
    b0 = stk["d2i"][bd]
    k_ex = stk["d2i"][yield_dt]
    if bh <= 925:
        adj_entry = float(stk["ao"][b0])
    elif bh >= 1450:
        adj_entry = float(stk["ac"][b0])
    else:
        raw_p = json.loads(rec["mtm_pairs_json"]) if isinstance(rec["mtm_pairs_json"], str) else rec["mtm_pairs_json"]
        if raw_p and str(raw_p[0][0])[:10] == bd and float(raw_p[0][1]) > 0:
            adj_entry = float(stk["ac"][b0]) / float(raw_p[0][1])
        else:
            adj_entry = float(stk["ao"][b0])

    total_fee_rt = (float(fee_bps) + float(preempt_bps)) / 10000.0
    adj_sell = float(stk["ao"][k_ex])
    segs: list[tuple[int, float]] = []
    prev_adj = adj_entry
    for tk in range(b0, k_ex + 1):
        dt_s = stk["dates"][tk]
        ti = d2i_cal.get(dt_s)
        if tk < k_ex:
            ac_t = float(stk["ac"][tk]) if (np.isfinite(stk["ac"][tk]) and stk["ac"][tk] > 0) else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (adj_sell * (1.0 - total_fee_rt)) / prev_adj
        if ti is not None:
            segs.append((ti, float(m)))
    net_ret = (adj_sell / adj_entry) * (1.0 - total_fee_rt) - 1.0
    return float(net_ret), segs


def rescale_native_mtm(
    rec: dict[str, Any],
    d2i_cal: dict[str, int],
    target_fee_bps: float,
    cal_hi: str,
) -> tuple[float, list[tuple[int, float]], str]:
    """Scale native mtm_pairs_json to target_fee_bps (handles S5 80bps baseline & Tier-2 gross_ret)."""
    import json
    raw_p = json.loads(rec["mtm_pairs_json"]) if isinstance(rec["mtm_pairs_json"], str) else rec["mtm_pairs_json"]
    segs = [(d2i_cal[str(ds)[:10]], float(m)) for ds, m in raw_p if str(ds)[:10] in d2i_cal]
    ed = str(rec["exit_date"])[:10]
    if not segs:
        return 0.0, [], min(ed, cal_hi)
    if ed > cal_hi:
        ed = cal_hi
        nr = float(np.prod([m for _, m in segs]) - 1.0)
        return nr, segs, ed
    pr = float(np.prod([m for _, m in segs]))
    f_tgt = 1.0 - float(target_fee_bps) / 10000.0
    if "gross_ret" in rec and pd.notna(rec["gross_ret"]):
        target_mult = (1.0 + float(rec["gross_ret"])) * f_tgt
    else:
        src_fee_bps = float(rec.get("_src_fee_bps", 80.0))
        target_mult = pr * (f_tgt / (1.0 - src_fee_bps / 10000.0))
    sc = target_mult / max(pr, 1e-12)
    last_i, last_m = segs[-1]
    segs[-1] = (last_i, float(last_m * sc))
    return float(target_mult - 1.0), segs, ed
