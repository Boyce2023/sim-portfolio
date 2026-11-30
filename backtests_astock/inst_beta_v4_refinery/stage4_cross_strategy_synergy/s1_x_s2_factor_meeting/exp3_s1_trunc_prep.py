#!/usr/bin/env python3
"""Physical <= 2024-12-31 directory truncation prep for S1 (matches s1_v41_audit_helpers L855-950)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from meeting_common import OUT_DIR, S1_CD_DIR, S1_SEAL_DIR, S1_SUPP_DIR, S1_V4_DIR

for _p in (S1_SEAL_DIR, S1_SUPP_DIR, S1_V4_DIR, S1_CD_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3b_v41_seal_trunc_and_redteam as s3b  # noqa: E402
import s1_v41_audit_helpers as H  # noqa: E402


def prepare_s1_physical_trunc_dirs(tmp_root: Path, cutoff: str = "2024-12-31") -> dict[str, Path]:
    """Build physically truncated S1 caches <= 2024-12-31 without touching upstream caches."""
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    full_dates = pd.read_parquet(
        OUT_DIR.parent.parent / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet",
        columns=["date"],
    )["date"].astype(str).str[:10]
    n_tr24 = int((full_dates[full_dates <= "2026-11-26"] <= cutoff).sum())

    tr_w567a = tmp_root / "w567a"
    tr_w2 = tmp_root / "wave2"
    tr_w6 = tmp_root / "w6"
    tr_w2a = tmp_root / "w2a"
    tr_w2b = tmp_root / "w2b"
    tr_w2c = tmp_root / "w2c"
    tr_wk_p = tmp_root / "weekly_tr.parquet"
    tr_nt_p = tmp_root / "nt_tr.parquet"

    s3b.slice_dir_to_20241231(s3b.W567A_DIR / "_cache", tr_w567a, n_tr24)
    subprocess.run([sys.executable, str(s3b.W2_DIR / "wave2_cache_builder.py"), "--build-only", "--out", str(tr_w2), "--cutoff", cutoff], check=True)
    subprocess.run([sys.executable, str(s3b.A2M_DIR / "build_w6_cache.py"), "--build-only", "--out", str(tr_w6), "--cutoff", cutoff], check=True)
    s3b.slice_dir_to_20241231(s3b.W2A_DIR, tr_w2a, n_tr24)
    s3b.slice_dir_to_20241231(s3b.W2C_DIR, tr_w2c, n_tr24)

    wk = pd.read_parquet(H.WEEKLY_PARQ)
    wk[
        wk["entry_date"].notna()
        & (wk["date"].astype(str).str.slice(0, 10) <= cutoff)
        & (wk["entry_date"].astype(str).str.slice(0, 10) <= cutoff)
    ].to_parquet(tr_wk_p, index=False)
    del wk

    nt = pd.read_parquet(H.NT_DAILY_PARQ)
    nt[nt["date"].astype(str).str.slice(0, 10) <= cutoff].to_parquet(tr_nt_p, index=False)
    del nt

    tr_w2b.mkdir(parents=True, exist_ok=True)
    w2b_need = sorted(["h_S1_D3_07_Beta_Amplified_Oversold_Score", "d6_scis_us_minus_stk_20d", "d2_sw2_lmr_x_dd120"])
    keep_json = tmp_root / "_w2b_keep.json"
    keep_json.write_text(json.dumps(w2b_need, ensure_ascii=False))
    for script in ("w2b_factors_part1.py", "w2b_factors_part2.py", "w2b_factors_part3.py"):
        subprocess.run([sys.executable, str(s3b.W2B_SRC / script), "--cutoff", cutoff, "--mode", "cache_selected", "--out-dir", str(tr_w2b), "--keep-json", str(keep_json)], check=True)

    sys.path.insert(0, str(s3b.W2B_SRC))
    from w2b_common import load_grid_context
    ctx = load_grid_context(cutoff=cutoff)
    meta = {
        "dates_ev": ctx["dates_ev"].tolist(),
        "codes": ctx["codes"].tolist(),
        "tickers": ctx["tickers"].tolist(),
        "shape": [int(ctx["T_ev"]), int(ctx["N"])],
        "factors": w2b_need,
    }
    (tr_w2b / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    del ctx

    return {
        "tmp_root": tmp_root, "w567a": tr_w567a, "wave2": tr_w2, "w6": tr_w6,
        "w2a": tr_w2a, "w2b": tr_w2b, "w2c": tr_w2c, "wk": tr_wk_p, "nt": tr_nt_p,
        "n_tr24": n_tr24,
    }
