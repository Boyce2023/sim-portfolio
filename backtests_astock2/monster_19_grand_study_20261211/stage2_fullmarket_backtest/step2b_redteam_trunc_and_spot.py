#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_redteam_trunc_and_spot.py — 50x +-10% joint param perturbation, 2024-12-31 physical truncation, 5-trade raw spot-check."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import A_DAILY_PQ, A_DELIST_PQ, load_px_hub, build_px_hub, calc_fee_rates  # noqa: E402
from m_pit_hub import load_pit_mats, build_pit_mats  # noqa: E402
from m_exec_eval import build_pool_by_ent, eval_ew_pool, slice_metrics  # noqa: E402
from m_track_specs import build_track_dfs, score_frozen_a, score_frozen_b, score_frozen_c  # noqa: E402


def run_50x_perturbation(px: dict, dfs: dict[str, pd.DataFrame], specs: dict[str, Any]) -> dict[str, Any]:
    dates, c300 = px["dates"], px["c300_c"]
    i1_full = len(dates) - 1
    c300_full = float(c300[-1] / c300[0])
    i0_26 = int(np.searchsorted(dates, "2026-01-01", side="left"))
    c300_26 = float(c300[-1] / c300[max(0, i0_26 - 1)])
    scorers = {"TrackA": score_frozen_a, "TrackB": score_frozen_b, "TrackC": score_frozen_c}
    rng = np.random.default_rng(20261211)
    out: dict[str, Any] = {}
    for tk in ("TrackA", "TrackB", "TrackC"):
        cfg0, df, ex = specs[tk], dfs[tk], specs[tk]["exit_mode"]
        m0, sc0, tie0 = scorers[tk](df, cfg0)
        p0 = build_pool_by_ent(df, m0, sc0, tie0, i1_full)
        dr0, h0, t0 = eval_ew_pool(px, df, p0, ex, 80.0, i1_full, 1, True)
        base_f = slice_metrics(dates, dr0, h0, c300, t0, "2021-01-04", str(dates[-1]), True)["mult"]
        base_26 = slice_metrics(dates, dr0, h0, c300, t0, "2026-01-01", str(dates[-1]), True)["mult"]

        mf_list, m26_list = [], []
        for _ in range(50):
            cp = copy.deepcopy(cfg0)
            for k in cp["w"]:
                cp["w"][k] *= float(rng.uniform(0.90, 1.10))
            for k in ("rfm_cap", "fc_cap", "thr"):
                cp[k] *= float(rng.uniform(0.90, 1.10))
            if "pos60_cap" in cp:
                cp["pos60_cap"] *= float(rng.uniform(0.90, 1.10))
            if "avpk_cap" in cp:
                cp["avpk_cap"] *= float(rng.uniform(0.90, 1.10))
            if "pavm_cap" in cp:
                cp["pavm_cap"] *= float(rng.uniform(0.90, 1.10))
            mp, scp, tiep = scorers[tk](df, cp)
            pp = build_pool_by_ent(df, mp, scp, tiep, i1_full)
            drp, hp, tp = eval_ew_pool(px, df, pp, ex, 80.0, i1_full, 1, True)
            mf_list.append(slice_metrics(dates, drp, hp, c300, tp, "2021-01-04", str(dates[-1]), True)["mult"])
            m26_list.append(slice_metrics(dates, drp, hp, c300, tp, "2026-01-01", str(dates[-1]), True)["mult"])
        af, a26 = np.asarray(mf_list), np.asarray(m26_list)
        out[tk] = {
            "base_full_80": round(base_f, 4), "med_full_80": round(float(np.median(af)), 4),
            "ret_pct_full": round(float(np.median(af) / max(base_f, 1e-6) * 100.0), 1),
            "pct_beat_c300_full": round(float((af > c300_full).mean() * 100.0), 1),
            "pct_gt1_full": round(float((af > 1.0).mean() * 100.0), 1),
            "base_oos26_80": round(base_26, 4), "med_oos26_80": round(float(np.median(a26)), 4),
            "pct_beat_c300_oos26": round(float((a26 > c300_26).mean() * 100.0), 1),
            "pct_gt1_oos26": round(float((a26 > 1.0).mean() * 100.0), 1),
        }
    return out


def run_physical_truncation_2024(px_full: dict, dfs_full: dict[str, pd.DataFrame], specs: dict[str, Any]) -> dict[str, Any]:
    """Rebuild everything from scratch at cutoff=2024-12-31 (no future data) and verify 0.0 score/pick drift."""
    px24 = build_px_hub("2024-12-31", use_cache=False)
    pit24 = build_pit_mats(px24, "2024-12-31", use_cache=False)
    dfs24 = build_track_dfs(px24, pit24, len(px24["dates"]), "2024-12-31", specs)
    scorers = {"TrackA": score_frozen_a, "TrackB": score_frozen_b, "TrackC": score_frozen_c}
    res: dict[str, Any] = {}
    for tk in ("TrackA", "TrackB", "TrackC"):
        cfg = specs[tk]
        # Note buy_date <= 2024-12-31 requires sig_date <= 2024-12-30!
        df_f = dfs_full[tk][dfs_full[tk]["buy_date"] <= "2024-12-31"].copy()
        df_t = dfs24[tk][dfs24[tk]["buy_date"] <= "2024-12-31"].copy()
        mf, scf, tief = scorers[tk](df_f, cfg)
        mt, sct, tiet = scorers[tk](df_t, cfg)
        df_f["sc"], df_f["m"] = scf, mf
        df_t["sc"], df_t["m"] = sct, mt
        mg = df_f[["date", "code6", "sc", "m"]].merge(df_t[["date", "code6", "sc", "m"]], on=["date", "code6"], how="outer", suffixes=("_f", "_t"))
        max_sc_diff = float(np.max(np.abs(mg["sc_f"].fillna(-999) - mg["sc_t"].fillna(-999)))) if len(mg) else 0.0
        n_m_diff = int((mg["m_f"].fillna(False) != mg["m_t"].fillna(False)).sum())
        pf = build_pool_by_ent(df_f, mf, scf, tief, int(np.searchsorted(px_full["dates"], "2024-12-31", side="right")))
        pt = build_pool_by_ent(df_t, mt, sct, tiet, len(px24["dates"]))
        pick_f = [(str(px_full["dates"][et]), str(df_f["code6"].iat[rs[0]])) for et, rs in sorted(pf.items())]
        pick_t = [(str(px24["dates"][et]), str(df_t["code6"].iat[rs[0]])) for et, rs in sorted(pt.items())]
        res[tk] = {
            "n_rows_full": len(df_f), "n_rows_trunc": len(df_t), "max_score_diff": round(max_sc_diff, 9),
            "n_mask_diff": n_m_diff, "top1_exact_equal": bool(pick_f == pick_t), "n_top1_picks": len(pick_f),
        }
    return res


def run_raw_5trade_spotcheck(specs: dict[str, Any]) -> list[dict[str, Any]]:
    """Verify 5 extreme winners/losers across Tracks A/B/C directly against raw a_daily + a_delisted_daily."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    picks = []
    for tk in ("TrackA", "TrackB", "TrackC"):
        tdf = pd.read_csv(OUT_DIR / f"{tk.lower()}_trades_80bps.csv", dtype={"code6": str})
        sub = tdf[(tdf["port"] == "EW_Top1") & (tdf["reason"] != "END_CUT")]
        picks.append((tk, sub.loc[sub["ret"].idxmax()]))
        if tk in ("TrackB", "TrackC"):
            picks.append((tk, sub.loc[sub["ret"].idxmin()]))
    picks = picks[:5]
    c6s = [str(r["code6"]).zfill(6) for _, r in picks]
    ticks = [f"{c}.{'SH' if c.startswith(('6','9')) else 'SZ'}" for c in c6s]
    cols = ["date", "ticker", "open", "close", "adj_close", "volume"]
    flt = pc.field("ticker").isin(ticks)
    p1 = ds.dataset(A_DAILY_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
    p1["dl"] = 0
    parts = [p1]
    if A_DELIST_PQ.exists():
        p2 = ds.dataset(A_DELIST_PQ).scanner(columns=cols, filter=flt).to_table().to_pandas()
        if not p2.empty:
            p2["dl"] = 1
            parts.append(p2)
    raw = pd.concat(parts, ignore_index=True)
    raw["ds"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw["hv"] = (raw["volume"].fillna(0) > 0).astype(int)
    raw = raw.sort_values(["ticker", "ds", "hv", "dl"], ascending=[True, True, False, True]).drop_duplicates(["ticker", "ds"])
    lk = {(r["ticker"][:6], r["ds"]): r for _, r in raw.iterrows()}
    cb, cs = calc_fee_rates(80.0)
    out = []
    for tk, tr in picks:
        c6, ed, xd = str(tr["code6"]).zfill(6), str(tr["entry_date"]), str(tr["exit_date"])
        ri, rx = lk[(c6, ed)], lk[(c6, xd)]
        ac_i = float(ri["adj_close"]) if pd.notna(ri["adj_close"]) and ri["adj_close"] > 0 else float(ri["close"])
        ac_x = float(rx["adj_close"]) if pd.notna(rx["adj_close"]) and rx["adj_close"] > 0 else float(rx["close"])
        pin = float(ri["open"]) * (ac_i / float(ri["close"]))
        pex = float(rx["open"]) * (ac_x / float(rx["close"]))
        raw_ret = (pex * (1.0 - cs)) / (pin * (1.0 + cb)) - 1.0
        diff = abs(float(tr["ret"]) - raw_ret)
        out.append({"track": tk, "code6": c6, "name": str(tr["name"]), "entry": ed, "exit": xd, "ledger_ret": round(float(tr["ret"]), 8), "raw_ret": round(raw_ret, 8), "abs_diff": float(diff), "pass": bool(diff < 1e-6)})
    return out


def main() -> None:
    t0 = time.time()
    specs = json.loads((OUT_DIR / "frozen_monster_specs.json").read_text())["tracks"]
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    dfs = build_track_dfs(px, pit, len(px["dates"]), "2026-12-10", specs)

    pert = run_50x_perturbation(px, dfs, specs)
    trunc = run_physical_truncation_2024(px, dfs, specs)
    spot = run_raw_5trade_spotcheck(specs)
    res = {"perturbation_50x": pert, "truncation_2024_12_31": trunc, "raw_spotcheck_5": spot}
    (OUT_DIR / "stage2_redteam.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== 50x JOINT PERTURBATION ===")
    print(json.dumps(pert, ensure_ascii=False, indent=2))
    print("=== 2024-12-31 PHYSICAL TRUNCATION ===")
    print(json.dumps(trunc, ensure_ascii=False, indent=2))
    print("=== 5-TRADE RAW SPOT CHECK ===")
    print(json.dumps(spot, ensure_ascii=False, indent=2))
    print(f"Elapsed: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
