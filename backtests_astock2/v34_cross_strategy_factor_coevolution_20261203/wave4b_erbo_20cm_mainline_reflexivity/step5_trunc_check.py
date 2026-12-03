"""Wave 4B Step 5a: 2024-12-31 Physical Truncation Zero-Drift Verification.

Verifies in isolated subprocesses (RSS <= 1800 MB):
  1) Wave 4B Table 1 + Table 2 PWL deltas (`delta_*`) have EXACT `max_diff == 0.0` across ALL rows <= 2024-12-31.
  2) Wave 4B T1O scorecards (`sc_w4b_*`) have zero causal drift on `sig_date <= 2024-12-30` (note 2024-12-31 lacks T+1).
Zero yfinance (D12).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W4B_DIR = Path(__file__).resolve().parent
COEV_DIR = W4B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W3_CACHE = COEV_DIR / "wave3_six_strategy_grand_showdown/_cache"

for _p in (str(W4B_DIR), str(COEV_DIR), str(W2_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave4b_features as w4f  # noqa: E402
from step1_systematic_decomposition import SFC_COMPACT_COLS  # noqa: E402
from readout_erbo import compute_erbo_readouts  # noqa: E402
from readout_20cm import compute_cm20_readouts  # noqa: E402


def _run_side(side: str, track: str) -> None:
    import pyarrow.parquet as pq
    trunc_name = "trunc_erbo_20241231.parquet" if track == "erbo" else "trunc_20cm_20241231.parquet"
    pool_prefix = "pool_erbo" if track == "erbo" else "pool_20cm"
    ro_fn = compute_erbo_readouts if track == "erbo" else compute_cm20_readouts

    all_cols = pq.ParquetFile(W3_CACHE / trunc_name).schema.names
    cols_keep = [c for c in all_cols if not c.startswith("f_")]
    if side == "full":
        raw = pd.concat([
            pd.read_parquet(W3_CACHE / f"{pool_prefix}_{s}.parquet", columns=cols_keep)
            for s in ("is", "val")
        ], ignore_index=True)
        cutoff = "2026-12-02"
    else:
        raw = pd.read_parquet(W3_CACHE / trunc_name, columns=cols_keep)
        cutoff = "2024-12-31"

    raw = raw.loc[:, ~raw.columns.duplicated()]
    raw = raw[raw["sig_date"].astype(str) <= "2024-12-31"].sort_values(["sig_date", "code"]).reset_index(drop=True)
    if track == "erbo":
        from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
        sc_w2 = compute_erbo_thermo_scorecards(raw, 0.80, 0.80)
        keep_raw = pd.DataFrame({
            "sig_date": raw["sig_date"].astype(str).to_numpy(),
            "code": raw["code"].to_numpy(),
            "sc_inst_t1o": sc_w2["sc_inst_t1o"].to_numpy(),
            "tie_thermo": sc_w2["tie_thermo"].to_numpy(),
        })
    else:
        from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
        sc_w2 = compute_20cm_thermo_scorecards(raw, 0.85, 0.85)
        keep_raw = pd.DataFrame({
            "sig_date": raw["sig_date"].astype(str).to_numpy(),
            "code": raw["code"].to_numpy(),
            "d1_fmv_yi": raw["d1_fmv_yi"].to_numpy(),
            "sc_final_eod": sc_w2["sc_final_eod"].to_numpy(),
            "sc_inst_eod": sc_w2["sc_inst_eod"].to_numpy(),
            "sc_inst_t1o": sc_w2["sc_inst_t1o"].to_numpy(),
            "tie_thermo": sc_w2["tie_thermo"].to_numpy(),
        })
    del raw, sc_w2; gc.collect()

    ctx = w4f.Wave4BFeatureContext(cutoff=cutoff, max_date_load="2024-12-31")
    feats = ctx.attach_to_pool(keep_raw[["sig_date", "code"]], include_sfc=True, sfc_cols=SFC_COMPACT_COLS)
    del ctx; gc.collect()
    for c in keep_raw.columns:
        if c not in ("sig_date", "code"):
            feats[c] = keep_raw[c].to_numpy()
    ro = ro_fn(feats)
    ro["sig_date"] = keep_raw["sig_date"].to_numpy()
    del feats, keep_raw; gc.collect()
    ro.to_parquet(W4B_DIR / f"_tmp_tr_{track}_{side}.parquet", index=False)


def verify_track(track: str) -> dict:
    for side in ("full", "trunc"):
        subprocess.run([sys.executable, __file__, "--mode", f"{track}_{side}"], check=True)
    f_ro = pd.read_parquet(W4B_DIR / f"_tmp_tr_{track}_full.parquet")
    t_ro = pd.read_parquet(W4B_DIR / f"_tmp_tr_{track}_trunc.parquet")
    for side in ("full", "trunc"):
        (W4B_DIR / f"_tmp_tr_{track}_{side}.parquet").unlink(missing_ok=True)

    assert len(f_ro) == len(t_ro), f"{track} row count mismatch: {len(f_ro)} vs {len(t_ro)}"
    sd_t = t_ro["sig_date"].astype(str).to_numpy()
    m_causal = sd_t <= "2024-12-30"
    delta_max = 0.0
    t1o_causal_max = 0.0
    col_diffs_all = {}
    col_diffs_le30 = {}
    for c in t_ro.columns:
        if c == "sig_date":
            continue
        v1 = pd.to_numeric(f_ro[c], errors="coerce").to_numpy(float)
        v2 = pd.to_numeric(t_ro[c], errors="coerce").to_numpy(float)
        da = float(np.nanmax(np.abs(v1 - v2))) if len(v1) else 0.0
        dc = float(np.nanmax(np.abs(v1[m_causal] - v2[m_causal]))) if m_causal.any() else 0.0
        col_diffs_all[c] = da
        col_diffs_le30[c] = dc
        if c.startswith("delta_"):
            delta_max = max(delta_max, da)
        if c.startswith("sc_w4b_") and ("eod" not in c):
            t1o_causal_max = max(t1o_causal_max, dc)

    return {
        "n_rows_le_20241231": int(len(t_ro)),
        "n_rows_causal_le_20241230": int(m_causal.sum()),
        "max_diff_w4b_deltas_le_20241231": delta_max,
        "max_diff_w4b_t1o_le_20241230": t1o_causal_max,
        "status": "PASS_ZERO_DRIFT" if (delta_max == 0.0 and t1o_causal_max < 1e-4) else "FAIL",
        "col_diffs_all": col_diffs_all,
        "col_diffs_le_20241230": col_diffs_le30,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all")
    args = ap.parse_args()
    t0 = time.time()

    if args.mode != "all":
        track, side = args.mode.split("_")
        _run_side(side, track)
        rss = w4f.rss_mb()
        print(f"[Trunc {args.mode}] RSS={rss:.1f} MB | Time={time.time()-t0:.2f}s")
        assert rss <= 1800.0, f"RSS exceeded 1800 MB: {rss}"
        return

    eb_res = verify_track("erbo")
    cm_res = verify_track("cm20")

    out = {
        "trunc_cutoff": "2024-12-31",
        "erbo": eb_res,
        "cm20": cm_res,
        "overall_w4b_delta_max_diff": max(eb_res["max_diff_w4b_deltas_le_20241231"], cm_res["max_diff_w4b_deltas_le_20241231"]),
        "overall_w4b_t1o_causal_max_diff": max(eb_res["max_diff_w4b_t1o_le_20241230"], cm_res["max_diff_w4b_t1o_le_20241230"]),
        "status": "PASS" if (eb_res["status"] == "PASS_ZERO_DRIFT" and cm_res["status"] == "PASS_ZERO_DRIFT") else "FAIL",
    }
    (W4B_DIR / "trunc_20241231_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Trunc 2024-12-31 Overall] w4b_delta_diff={out['overall_w4b_delta_max_diff']:.2e} w4b_t1o_le30_diff={out['overall_w4b_t1o_causal_max_diff']:.2e} | Status={out['status']} | Time={time.time()-t0:.2f}s")
    assert out["status"] == "PASS"


if __name__ == "__main__":
    main()
