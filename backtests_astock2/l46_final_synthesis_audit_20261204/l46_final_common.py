#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l46_final_common.py — Read-only unified adapter & feature builder for L4.6 Final Synthesis."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FINAL_DIR = Path(__file__).resolve().parent
FINAL_CACHE = FINAL_DIR / "_cache"
FINAL_CACHE.mkdir(parents=True, exist_ok=True)

BASE2 = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2")
L45_DIR = BASE2 / "l45_unified_synthesis_20261204"
L46_W1 = BASE2 / "l46_buwen_wave1_20261204"
L46_W2 = BASE2 / "l46_buwen_wave2_regime_20261204"
L46_W4A = BASE2 / "l46_buwen_wave4a_theme_defense_20261204"
L46_W4B = BASE2 / "l46_buwen_wave4b_active_pm_relay_20261204"
L46_W5 = BASE2 / "l46_buwen_wave5_filter_unlock_20261204"
W10_DIR = BASE2 / "v40_a1_plus_nested_rotation_20261203"
W8_DIR = BASE2 / "v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"

for _p in (str(L45_DIR), str(L46_W1), str(L46_W2), str(L46_W4A), str(L46_W4B), str(L46_W5), str(W10_DIR), str(W8_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l46_w1_common import (  # noqa: E402
    ANCHORS_12, B1_SPEC, CUTOFF_924_HI, CUTOFF_924_LO, DATA_DIR, E0_EXIT,
    FORBIDDEN_FWD_COLS, FORBIDDEN_OLD_SHELLS, IS_HI, IS_LO, US_DB,
    VAL_HI, VAL_LO, VLT_HI, VLT_LO, branch_breakdown, build_l45_bundle,
    build_l45_queue, build_paired_inputs_l45, build_row_maps,
    compute_cscv_pbo, eval_paired_diff_l43, eval_single_signal_l43, rss_mb,
    run_l43_sim, score_l41_scheme, slice_d15_metrics, verify_raw_trades,
)
from l46_w2_schemes import BASE_L45_CFG, apply_w2_scheme  # noqa: E402
from l46_w4a_features import CONS_NARROW, build_wave4a_features  # noqa: E402
from l46_w4a_schemes import run_w4a_sim  # noqa: E402
from l46_w4b_features import _load_full_fund_crowding, _load_top50_active_pm_pit  # noqa: E402
from l46_w5_notices import load_pit_notice_flags  # noqa: E402
from l46_w5_us_reb import load_us_short_cover_series  # noqa: E402
from w10_common import A_DAILY_PQ, A_DELIST_PQ, calc_fee_rates, pwl  # noqa: E402

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def build_final_context(cutoff: str, pool_mode: str) -> dict[str, Any]:
    """Build strictly causal <= cutoff unified context (L4.5 + W1 + W2 + W4A + W4B1 + W5BC)."""
    t0 = time.time()
    b = build_l45_bundle(cutoff, pool_mode)
    w4a = build_wave4a_features(b, cutoff)
    w2 = w4a["w2"]
    df, px = b["df"], b["px"]
    T = int(px["T"])
    cal = px["dates"]
    ds_all = df["date"].astype(str).to_numpy()
    c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
    ti_all = np.clip(df["sig_ti"].to_numpy(np.int32), 0, T - 1)

    thm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "chain"])
    thm["c6"] = thm["code6"].astype(str).str.zfill(6)
    c6_chain = dict(zip(thm["c6"], thm["chain"]))
    is_overseas = np.array([c6_chain.get(c, "") == "海外链" for c in c6_all], dtype=bool)

    def _df(col: str, default: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(default))

    ret_a, r20_a, dd20_a = _df("ret"), _df("ret_20d"), _df("dd_from_20d_high")
    abps_a, avm20_a = _df("stk_amt_mkt_bps"), _df("stk_amt_vs_ma20", 1.0)
    t4_a, sw_r20_a = _df("t2_dual_t4", 40.0), _df("sw2_r20")

    m_work = (b["sc0"] >= 75.0) | (is_overseas & (ret_a >= 0.025))
    work_idx = np.flatnonzero(m_work)
    target_c6 = set(c6_all[work_idx])

    full_fc, full_hp = _load_full_fund_crowding(ds_all, c6_all, work_idx, target_c6, cutoff)
    pm_d = _load_top50_active_pm_pit(ds_all, c6_all, work_idx, target_c6, cutoff)

    fc_df = pd.read_parquet(
        DATA_DIR / "feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "float_mv_yi"],
        filters=[("date", "<=", cutoff)],
    )
    fc_df = fc_df[fc_df["code6"].isin(target_c6)].drop_duplicates(["date", "code6"])
    m_fc = pd.DataFrame({"date": ds_all[work_idx], "code6": c6_all[work_idx]}).merge(fc_df, on=["date", "code6"], how="left")
    fmv = np.full(len(df), 50.0, dtype=np.float32)
    fmv[work_idx] = pd.to_numeric(m_fc["float_mv_yi"], errors="coerce").fillna(50.0).to_numpy(np.float32)

    pm_nhr = (pm_d["pm1_nh"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    pm_cr = (pm_d["pm1_cnt"] / np.log1p(np.maximum(full_fc, 1.0))).astype(np.float32)
    act_pure = np.clip(0.60 * np.clip(pm_nhr / 0.40, 0.0, 1.0) + 0.40 * np.clip(pm_cr / 0.55, 0.0, 1.0), 0.0, 1.0).astype(np.float32)
    act_sizable = (act_pure * np.clip((fmv - 60.0) / 100.0, 0.0, 1.0) * np.clip((w2["rt20"] - 1.8) / 2.2, 0.0, 1.0)).astype(np.float32)

    nf = load_pit_notice_flags(cal, work_idx, target_c6, c6_all, ti_all, cutoff)
    us_sc = load_us_short_cover_series(cal, cutoff)

    ov_surge = is_overseas & (ret_a >= 0.04) & (abps_a >= 6.0)
    ov_day_cnt = np.zeros(T, dtype=np.int32)
    for t_v, m_v in zip(ti_all, ov_surge):
        if m_v:
            ov_day_cnt[t_v] += 1

    w45_ext = {
        "T": T, "ti": ti_all,
        "full_fc": full_fc, "full_hp": full_hp, **pm_d,
        "act_pure": act_pure, "act_sizable": act_sizable,
        "tox_raw": _df("tox_90d_t1_0925") == 1, **nf,
        "is_overseas": is_overseas, "ov_day_cnt": ov_day_cnt[ti_all], "us_sc": us_sc,
        "clean_base": (_df("in_w8") == 1) & (_df("buyable_t1o") == 1) & (_df("reg_risk_10d") == 0) & (_df("is_yizi") == 0) & (_df("is_zt") == 0),
        "ret": ret_a, "r20": r20_a, "dd20": dd20_a, "abps": abps_a, "avm20": avm20_a,
        "t4": t4_a, "sw_r20": sw_r20_a,
    }
    rmaps = build_row_maps(b, b["sc0"] >= 75.0)
    print(f"[FinalContext] Built strictly PIT context in {time.time()-t0:.2f}s (cutoff={cutoff}, pool={pool_mode}).")
    return {"b": b, "w2": w2, "w4a": w4a, "w45": w45_ext, "rmaps": rmaps}
