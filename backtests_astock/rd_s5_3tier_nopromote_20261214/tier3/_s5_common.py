#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_common.py — Shared helpers for S5 3-tier liquidity switch & No-Promote evaluation."""
from __future__ import annotations

import os, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/tier3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ERA_G5 = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/gate5_critic"
ERA_INJ = SIM / "backtests_astock/rd_era_divergence_2025_2026_20261214/injector"
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
OLD_T3 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track3_gate5_and_standalone"
RELAY_G5 = SIM / "backtests_astock/rd_cross_ladder_relay_20261214/gate5_critic"
for _p in (ERA_G5, ERA_INJ, LINE23, OLD_T3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _era_common as ec  # noqa: E402
import _era_gate5_lib as eg5  # noqa: E402
from _era_feature_hub import EraFeatureHub  # noqa: E402
from _atomic_common import calc_120bps_daily_nav  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402

SCORING_SIDS = {
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high",
    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
}

STRAT_TO_SID = {
    "1to2": "s_1to2", "2to3": "s_2to3", "3to4_S45": "s_3to4", "4to5_S45": "s_4to5",
    "s_high_S45": "s_high", "L4_F061_S45": "s_20cm_l4_v11",
    "L2_C2": "s_20cm_l2_inst", "L1": "s_20cm_l1_lowopen",
}

REGIME_BUCKETS = [
    ("B1_lt1.3T", -1e9, 1.3),
    ("B2_1.3_1.7T", 1.3, 1.7),
    ("B3_1.7_2.0T", 1.7, 2.0),
    ("B4_ge2.0T", 2.0, 1e9),
]


def keep_rk1_pool(df: pd.DataFrame, rk_fn: Any) -> pd.DataFrame:
    """Lock exact baseline Rank #1 per (buy_date, sid) for all 8 scoring strategies."""
    d = df.drop_duplicates(
        subset=["buy_date", "sid", "code6", "is_untrig", "buy_hhmm"], keep="first"
    ).reset_index(drop=True)
    keep_idx: list[int] = []
    for (bd, sid), grp in d.groupby(["buy_date", "sid"], sort=False):
        if sid not in SCORING_SIDS or len(grp) == 1:
            keep_idx.extend(grp.index.tolist())
        else:
            best_i = min(grp.index.tolist(), key=lambda i: rk_fn(grp.loc[i].to_dict(), str(bd), None))
            keep_idx.append(best_i)
    return d.loc[sorted(keep_idx)].reset_index(drop=True)


def build_full_hub(st: dict[str, Any]) -> tuple[EraFeatureHub, dict[str, float]]:
    """Build PIT EraFeatureHub covering ALL pit tables + b2/b3 (including 4to5 & 1to2)."""
    prev_all = st["ctx"]["base"]["prev_all"]
    buy_k: set[tuple[str, str]] = set()
    sig_k: set[tuple[str, str]] = set()
    for df in st["ctx"]["pit"].values():
        bds = df["buy_date"].astype(str).str[:10].to_numpy()
        sds = df["sig_date"].astype(str).str[:10].to_numpy()
        c6s = df["code6"].astype(str).str.zfill(6).to_numpy()
        buy_k.update(zip(bds, c6s))
        sig_k.update(zip(sds, c6s))
    for df in (st["b2"], st["b3"]):
        for bd, sd_raw, c6 in zip(df["buy_date"], df["sig_date"], df["code6"]):
            bds = str(bd)[:10]
            c6s = str(c6).zfill(6)
            sds = str(sd_raw)[:10] if (pd.notna(sd_raw) and len(str(sd_raw)[:10]) == 10 and str(sd_raw)[:4].isdigit()) else prev_all.get(bds, "")
            buy_k.add((bds, c6s))
            if sds:
                sig_k.add((sds, c6s))
    return EraFeatureHub(buy_k, sig_k), ec.load_mkt_amt_map()


def stitch_y3(r2: dict[str, Any], r3: dict[str, Any]) -> dict[str, Any]:
    """Stitch 2024 (from M2 r2) + 2025..2026 OOS (from M3 r3) for Y3(24-26)."""
    cal2 = np.asarray(r2["cal"], dtype="<U10")
    m24 = cal2 >= "2024-01-01"
    t2 = r2["tdf"]
    t2_24 = t2[t2["buy_date"] >= "2024-01-01"].copy() if not t2.empty else t2.copy()
    t3 = r3["tdf"]
    tdf_y3 = pd.concat([t2_24, t3], ignore_index=True) if (not t2_24.empty or not t3.empty) else pd.DataFrame()
    return {
        "cal": np.concatenate([cal2[m24], np.asarray(r3["cal"], dtype="<U10")]),
        "dr": np.concatenate([np.asarray(r2["dr"], float)[m24], np.asarray(r3["dr"], float)]),
        "c300": np.concatenate([np.asarray(r2["c300"], float)[m24], np.asarray(r3["c300"], float)]),
        "tdf": tdf_y3,
    }


def compute_universal_trade_stats(sub: pd.DataFrame) -> dict[str, Any]:
    """Compute WR, DEW, exTop1_DEW, median, PLR, bl7, stripTop1_80x on a trade subset."""
    if sub is None or sub.empty:
        return {"n": 0, "wr%": 0.0, "dew_avg%": 0.0, "exTop1_dew%": 0.0, "median%": 0.0, "plr": 0.0, "bl7%": 0.0}
    rets = sub["net_ret"].to_numpy(float)
    w, l = rets[rets > 0], rets[rets <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.9 if len(w) else 0.0)
    dew = float(sub.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
    if len(sub) > 1 and np.max(rets) > 0:
        top_idx = int(np.argmax(rets))
        sub_ex1 = sub.drop(sub.index[top_idx])
        ex1_dew = float(sub_ex1.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
    else:
        ex1_dew = dew
    return {
        "n": int(len(rets)),
        "wr%": round(float((rets > 0).mean() * 100.0), 1),
        "dew_avg%": round(dew, 3),
        "exTop1_dew%": round(ex1_dew, 3),
        "median%": round(float(np.median(rets) * 100.0), 2),
        "plr": round(plr, 2),
        "bl7%": round(float((rets < -0.07).mean() * 100.0), 1),
    }
