#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_trunc_worker.py
Isolated 2024-12-31 physical truncation zero-lookahead proof worker.
Uses NF_TRUNC + BD_TRUNC + cache_30m_bars[date <= '2024-12-31'] to assert
exact 0.0 daily return & closed-trade parity vs full-sample run up to 2024-12-31.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_midday_extension_audit_20261202")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _midday_helpers as mh  # noqa: E402
import _midday_sim as ms  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402

CUTOFF = "2024-12-31"


def run_trunc_cfgs(ctx: dict, intraday: dict, amt20_yi: np.ndarray, c3_ret_1130: np.ndarray, sigs_055: dict | None = None, tags_055: dict | None = None, max_entry_t: int | None = None) -> dict[str, dict]:
    """Run all key midday audit configs on a given context/intraday tuple."""
    sp = vs.V32_SPEC
    pf_fn = mh.make_peak_fade_fn(ctx["env"], amt20_yi, surge_thr=0.06, fade_thr=0.03, vol_mult=1.5, am_frac=0.55)
    bk_fn = mh.make_breakdown_fn(ctx["env"], amt20_yi, c3_ret_1130, drop_thr=-0.04, vol_mult=1.2, req_below_prev_low=True, am_frac=0.55)

    cfgs: dict[str, tuple[dict, dict]] = {}
    cfgs["V32_BASE_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", max_entry_t=max_entry_t)
    cfgs["M2_D1_1300_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", entry_mode="D1_1300", max_entry_t=max_entry_t)
    cfgs["M2_COND_GAP2_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", entry_mode="D1_COND_GAP2", max_entry_t=max_entry_t)
    cfgs["M2_COND_GAP0_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", entry_mode="D1_COND_GAP0", max_entry_t=max_entry_t)
    cfgs["M2_COND_DIP3_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", entry_mode="D1_COND_PB3", max_entry_t=max_entry_t)
    cfgs["M3_EXPIRY_SAME_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", noon_exit_mode="EXPIRY_NOON_SAME", max_entry_t=max_entry_t)
    cfgs["M3_EXPIRY_NEXT_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", noon_exit_mode="EXPIRY_NOON_NEXT", max_entry_t=max_entry_t)
    cfgs["M3_PEAK_FADE_6_3_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", midday_exit_fn=pf_fn, max_entry_t=max_entry_t)
    cfgs["M3_BRK_M4_B"] = ms.sim_midday_v32(ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4", yield_rule="R2", midday_exit_fn=bk_fn, max_entry_t=max_entry_t)
    if sigs_055 is not None and tags_055 is not None:
        cfgs["M1_D0_1300_055_B"] = ms.sim_midday_v32(
            ctx, intraday=intraday, strat_spec=sp, mode="PURE_TIME_NO_SL", arbiter_mode="P_S1_S3_S2_S4",
            yield_rule="R2", entry_mode="D0_1300", sigs_override=sigs_055, v3_tags_override=tags_055, max_entry_t=max_entry_t,
        )
    return {k: v[0] for k, v in cfgs.items()}


def main() -> None:
    bars_tr = pd.read_parquet(OUT_DIR / "cache_30m_bars.parquet")
    bars_tr = bars_tr[bars_tr["date"].astype(str) <= CUTOFF].copy()
    sig_df = pd.read_parquet(OUT_DIR / "signals_1130.parquet")
    sig_tr = sig_df[sig_df["date"].astype(str) <= CUTOFF].copy()
    mac_df = pd.read_parquet(OUT_DIR / "macro_1130_states.parquet")
    mac_tr = mac_df[mac_df["date"].astype(str) <= CUTOFF].copy()

    ctx_tr = vs.load_v32_context(r0.NF_TRUNC, mh.BD_TRUNC, cutoff_str=CUTOFF)
    mh.extend_ctx_for_midday_signals(ctx_tr, sig_tr, r0.NF_TRUNC)
    intraday_tr = ms.build_intraday_lookup(ctx_tr, bars_tr, nf_dir=r0.NF_TRUNC)
    amt20_tr = mh.build_env_amt20_yi(ctx_tr["env"], r0.NF_TRUNC)
    c3_r_tr = (mac_tr["c3_1130"] / mac_tr["c3_lag1"] - 1.0).to_numpy(np.float64)
    sigs_055, tags_055 = mh.build_sigs_override_from_1130(ctx_tr, sig_tr, am_frac=0.55)

    res_map = run_trunc_cfgs(ctx_tr, intraday_tr, amt20_tr, c3_r_tr, sigs_055=sigs_055, tags_055=tags_055)
    daily = {k: [float(x) for x in r["daily_ret"]] for k, r in res_map.items()}
    closed = {}
    for k, r in res_map.items():
        ft = r["trades"]
        closed[k] = [
            [str(rw.signal_date), str(rw.entry_date), str(rw.exit_date), str(rw.ticker), round(float(rw.ret), 6)]
            for rw in ft[(ft["exit_date"] <= CUTOFF) & (ft["exit_reason"] != "HOLDING_OPEN_EOD")].itertuples(index=False)
        ] if not ft.empty else []

    out = {"T_tr": int(ctx_tr["env"].T), "rss_mb": vs.peak_rss_mb(), "daily_ret": daily, "closed_trades": closed}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
