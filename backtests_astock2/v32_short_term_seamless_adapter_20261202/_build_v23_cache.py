#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Build fast read-only local cache of V23.0 (282 trades) and V22.0 (277 trades) daily benchmarks."""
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

assert "yfinance" not in sys.modules
OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v32_short_term_seamless_adapter_20261202")
CACHE_DIR = OUT_DIR / "cache_v23_baseline"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
sys.path.insert(0, str(SIM / "backtests_astock/v22_fangong_scorecard_20261201"))
import _v22_fangong_bridge as br  # noqa: E402


def _serialize_trades(tr_df: pd.DataFrame, cal: list[str]) -> pd.DataFrame:
    d2i = {d: i for i, d in enumerate(cal)}
    rows = []
    for tid, r in tr_df.reset_index(drop=True).iterrows():
        segs = getattr(r, "mtm_use", None)
        segs_json = json.dumps([[int(i), float(m)] for i, m in segs]) if segs else "[]"
        rows.append({
            "tid": int(tid),
            "strategy": str(r.strategy),
            "tier": str(getattr(r, "tier", "")),
            "code6": str(r.code).zfill(6),
            "name": str(r.name),
            "buy_date": str(r.buy_date)[:10],
            "exit_date": str(r.exit_date)[:10],
            "bi": int(d2i[str(r.buy_date)[:10]]),
            "ei": int(d2i[str(r.exit_date)[:10]]),
            "buy_hhmm": float(r.buy_hhmm),
            "exit_hhmm": float(r.exit_hhmm),
            "net_ret": float(r.net_ret),
            "segs_json": segs_json,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ctx = br.load_bridge_context()
    cal = [str(d) for d in ctx["cal_5y"]]

    # V22.0 exact (277 trades)
    sr_v22 = ctx["base_sims"]["030"]
    df_v22 = _serialize_trades(sr_v22["trades_df"], cal)
    dr_v22 = np.asarray(sr_v22["dr_5y"], dtype=np.float64)

    # V23.0 exact (277 + 5 = 282 trades)
    w2 = pd.read_parquet(SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet")
    sub = w2[(~w2["is_live_holdout"]) & (w2["p_gate"] == 0) & (w2["in_tape17"])].copy()
    _, t0_list = br.resolve_trigger_dates("T0_TAPE", cal)
    picks = br._prepare_scored_picks(ctx, sub, "M4_PureTape_Integer", t0_list, top_k=3, ascending=False, enforce_gap_8pct=True)
    pool_v22, _ = br._build_fangong_pool_df(ctx, picks, t0_list, "H5_CLOSE", 0.0030, for_v22=True)
    sr_v23 = br.run_v22_merged_fast(ctx, pool_v22, merge_mode="Preempt_V22")
    df_v23 = _serialize_trades(sr_v23["trades_df"], cal)
    dr_v23 = np.asarray(sr_v23["dr_5y"], dtype=np.float64)

    # Intraday conditional candidate dates from wide & untriggered waits
    wide = pd.read_parquet(SIM / "backtests_astock/v22_cross_v3_fusion_20261201/data/v22_7strats_v3_wide.parquet", columns=["buy_date", "buy_hhmm", "v22_pass"])
    intra_pot = sorted(wide.loc[(wide["v22_pass"] == True) & (wide["buy_hhmm"] > 930), "buy_date"].astype(str).unique())

    # Benchmarks (CSI300, CSI1000) from daily_v22_v3_complement
    dc = pd.read_parquet(SIM / "backtests_astock/v22_cross_v3_fusion_20261201/data/daily_v22_v3_complement.parquet", columns=["date", "csi300_cc_ret", "csi1000_cc_ret", "csi300_close", "csi1000_close"])
    dc["date"] = dc["date"].astype(str).str[:10]
    dc = dc.set_index("date").reindex(cal).reset_index()

    df_v22.to_parquet(CACHE_DIR / "v22_trades.parquet", index=False)
    df_v23.to_parquet(CACHE_DIR / "v23_trades.parquet", index=False)
    dc.to_parquet(CACHE_DIR / "cal_benchmarks.parquet", index=False)
    np.save(CACHE_DIR / "dr_v22.npy", dr_v22)
    np.save(CACHE_DIR / "dr_v23.npy", dr_v23)

    meta = {
        "cal_start": cal[0],
        "cal_end": cal[-1],
        "T": len(cal),
        "v22_n_trades": int(len(df_v22)),
        "v22_nav_5y": float(np.prod(1.0 + dr_v22)),
        "v23_n_trades": int(len(df_v23)),
        "v23_nav_5y": float(np.prod(1.0 + dr_v23)),
        "intra_pot_dates": intra_pot,
        "v22_waits_dates": sorted({str(x)[:10] for x in sr_v22["waits"]}),
        "v23_waits_dates": sorted({str(x)[:10] for x in sr_v23["waits"]}),
        "tape17_buy_dates": sorted({str(x)[:10] for x in pool_v22["buy_date"]}) if not pool_v22.empty else [],
    }
    (CACHE_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[CACHE] V22={meta['v22_n_trades']} NAV={meta['v22_nav_5y']:.2f} | V23={meta['v23_n_trades']} NAV={meta['v23_nav_5y']:.2f}")


if __name__ == "__main__":
    main()
