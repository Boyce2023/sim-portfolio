import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
import re
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
MM_DIR = ROOT / "sim-portfolio/data/mainline_master"
FS_DIR = ROOT / "sim-portfolio/data/feature_store"
FORBIDDEN_RE = re.compile(r"(?:^|_)(?:pe|pb|ps|pcf|roe|roa|eps|revenue|profit|fund_cnt_qoq|fwd_ew|fwd_oc|fwd_zt)(?:_|$)")


def _assert_no_bj_and_clean(df: pd.DataFrame, name: str) -> None:
    if "code6" in df.columns:
        c = df["code6"].astype(str).str.strip()
        assert not c.str.endswith(".BJ").any(), f"BJ leak in {name}"
        assert not c.str.startswith(("4", "8", "92")).any(), f"BJ code6 leak in {name}"
    bad = [col for col in df.columns if FORBIDDEN_RE.search(col.lower())]
    assert not bad, f"Forbidden cols in {name}: {bad}"


def build_monthly_pit_master(cutoff: str) -> pd.DataFrame:
    """Load all 4 mainline_master PIT tables strictly <= cutoff (strictly historical 5y PIT only)."""
    pit = pd.read_parquet(MM_DIR / "all_a_mainline_pit_5y.parquet")
    pit["as_of_date"] = pit["as_of_date"].astype(str).str[:10]
    pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    pit = pit[pit["as_of_date"] <= cutoff].copy()
    _assert_no_bj_and_clean(pit, "all_a_mainline_pit_5y")

    # Compute strictly PIT pct_rank_in_l2 within (as_of_date, l2_id)
    l2_max = pit.groupby(["as_of_date", "l2_id"])["rank_in_l2"].transform("max").astype(np.float64)
    pit["pct_rank_in_l2"] = (l2_max - pit["rank_in_l2"].astype(np.float64) + 1.0) / np.maximum(l2_max, 1.0)

    # Secondary mainline diagnostic (stock_ml_rank == 2)
    pit2 = pit[pit["stock_ml_rank"] == 2][["as_of_date", "code6", "core_tier", "total_score", "l2_id"]].rename(
        columns={"core_tier": "ml2_core_tier", "total_score": "ml2_total_score", "l2_id": "ml2_l2_id"}
    ).drop_duplicates(["as_of_date", "code6"])

    pit1 = pit[pit["stock_ml_rank"] == 1].copy()
    pit1 = pit1.merge(pit2, on=["as_of_date", "code6"], how="left")
    pit1["has_multi_ml"] = pit1["ml2_l2_id"].notna().astype(np.int8)

    # Wave regime L2 & L1 strictly <= cutoff
    wave = pd.read_parquet(MM_DIR / "mainline_wave_regime_pit.parquet")
    wave["as_of_date"] = wave["as_of_date"].astype(str).str[:10]
    wave = wave[wave["as_of_date"] <= cutoff].copy()
    w_l2 = wave[wave["level"] == "L2"][[
        "as_of_date", "track_id", "ret_1m", "ex_ret_1m", "ex_ret_3m", "ex_ret_vs_l1_1m",
        "amt_share_chg_1m_vs_3m", "zt_density_1m", "rank_in_market", "rank_delta_1m", "regime_tag",
    ]].rename(columns={
        "track_id": "l2_id", "ret_1m": "wave_ret_1m", "ex_ret_1m": "wave_ex_ret_1m",
        "ex_ret_3m": "wave_ex_ret_3m", "ex_ret_vs_l1_1m": "wave_ex_ret_vs_l1_1m",
        "amt_share_chg_1m_vs_3m": "wave_amt_share_chg", "zt_density_1m": "wave_zt_density_1m",
        "rank_in_market": "wave_rank_mkt", "rank_delta_1m": "wave_rank_delta_1m", "regime_tag": "wave_regime_tag",
    })
    pit1 = pit1.merge(w_l2, on=["as_of_date", "l2_id"], how="left")
    w_l1 = wave[wave["level"] == "L1"][["as_of_date", "l1_id", "ex_ret_1m", "regime_tag", "rank_in_market"]].rename(
        columns={"ex_ret_1m": "l1_ex_ret_1m", "regime_tag": "l1_regime_tag", "rank_in_market": "l1_rank_mkt"}
    )
    pit1 = pit1.merge(w_l1, on=["as_of_date", "l1_id"], how="left")
    w_mkt_max = w_l2.groupby("as_of_date", as_index=False)["wave_ex_ret_1m"].max().rename(columns={"wave_ex_ret_1m": "mkt_max_wave_ex1m"})
    pit1 = pit1.merge(w_mkt_max, on="as_of_date", how="left")

    # Stock x Track 3D corr strictly <= cutoff
    st3 = pd.read_parquet(
        MM_DIR / "stock_track_3d_corr_pit.parquet",
        columns=["as_of_date", "code6", "l2_id", "corr_composite", "corr_regime_shift", "corr_rank_in_stock", "up_follow_score"],
        filters=[("as_of_date", "<=", cutoff)],
    )
    st3["as_of_date"] = st3["as_of_date"].astype(str).str[:10]
    st3["code6"] = st3["code6"].astype(str).str.zfill(6)
    st3 = st3[st3["as_of_date"] <= cutoff].copy()
    st3_r1 = st3[st3["corr_rank_in_stock"] == 1][["as_of_date", "code6", "l2_id", "corr_composite", "corr_regime_shift", "up_follow_score"]].rename(
        columns={"l2_id": "st3_top1_l2", "corr_composite": "st3_top1_corr", "corr_regime_shift": "st3_top1_shift", "up_follow_score": "st3_top1_upf"}
    )
    st3_ex = st3[["as_of_date", "code6", "l2_id", "corr_composite", "corr_regime_shift", "corr_rank_in_stock", "up_follow_score"]].rename(
        columns={"corr_composite": "st3_l2_corr", "corr_regime_shift": "st3_l2_shift", "corr_rank_in_stock": "st3_l2_rk", "up_follow_score": "st3_l2_upf"}
    )
    pit1 = pit1.merge(st3_r1, on=["as_of_date", "code6"], how="left")
    pit1 = pit1.merge(st3_ex, on=["as_of_date", "code6", "l2_id"], how="left")
    pit1["st3_top1_l2_match"] = (pit1["st3_top1_l2"] == pit1["l2_id"]).astype(np.int8)

    # Track x Track 3D corr 1M dynamic cluster resonance strictly <= cutoff
    tt3 = pd.read_parquet(
        MM_DIR / "track_track_3d_corr_pit.parquet",
        columns=["as_of_date", "window", "track_a", "track_b", "corr", "co_up_rate", "same_dynamic_cluster", "cluster_a_avg_corr", "cluster_a_size"],
        filters=[("as_of_date", "<=", cutoff), ("window", "==", "1M")],
    )
    tt3["as_of_date"] = tt3["as_of_date"].astype(str).str[:10]
    tt3 = tt3[(tt3["as_of_date"] <= cutoff) & (tt3["window"] == "1M")].copy()
    tt3 = tt3.merge(
        w_l2[["as_of_date", "l2_id", "wave_ex_ret_1m", "wave_zt_density_1m"]].rename(
            columns={"l2_id": "track_b", "wave_ex_ret_1m": "b_ex1m", "wave_zt_density_1m": "b_zt1m"}
        ),
        on=["as_of_date", "track_b"], how="left",
    )
    tt_cl = tt3[tt3["same_dynamic_cluster"]].groupby(["as_of_date", "track_a"], as_index=False).agg(
        cl_size=("cluster_a_size", "first"),
        cl_avg_corr=("cluster_a_avg_corr", "first"),
        cl_peer_ex1m=("b_ex1m", "mean"),
        cl_peer_zt1m=("b_zt1m", "mean"),
        cl_max_peer_corr=("corr", "max"),
        cl_mean_co_up=("co_up_rate", "mean"),
    ).rename(columns={"track_a": "l2_id"})
    pit1 = pit1.merge(tt_cl, on=["as_of_date", "l2_id"], how="left")
    pit1["as_of_dt"] = pd.to_datetime(pit1["as_of_date"])
    return pit1.sort_values(["as_of_dt", "code6"], kind="mergesort").reset_index(drop=True)

KEEP_PIT_COLS = [
    "as_of_dt", "as_of_date", "code6", "l1_id", "l1_name", "l2_id", "l2_name",
    "core_tier", "total_score", "chain_score", "tape_score", "debunk_penalty",
    "dragon_decouple_flag", "pure_tape_discovery_flag", "rank_in_l1", "rank_in_l2",
    "pct_rank_in_l1", "pct_rank_in_l2", "shift_vs_3m", "shift_vs_1y",
    "has_multi_ml", "ml2_core_tier", "ml2_total_score",
    "wave_ret_1m", "wave_ex_ret_1m", "wave_ex_ret_3m", "wave_ex_ret_vs_l1_1m",
    "wave_amt_share_chg", "wave_zt_density_1m", "wave_rank_mkt", "wave_rank_delta_1m",
    "wave_regime_tag", "l1_ex_ret_1m", "l1_regime_tag", "mkt_max_wave_ex1m",
    "st3_top1_corr", "st3_top1_shift", "st3_top1_upf", "st3_top1_l2_match",
    "st3_l2_corr", "st3_l2_shift", "st3_l2_rk", "st3_l2_upf",
    "cl_size", "cl_avg_corr", "cl_peer_ex1m", "cl_peer_zt1m", "cl_max_peer_corr", "cl_mean_co_up",
]


def align_mainline_to_panel(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Strictly PIT backward merge_asof (as_of_date <= sig_date) aligned to df index."""
    _assert_no_bj_and_clean(df[["date", "code6"]], "panel_keys")
    pit_m = build_monthly_pit_master(cutoff)[KEEP_PIT_COLS].copy()
    keys = pd.DataFrame({
        "_orig_idx": np.arange(len(df), dtype=np.int32),
        "date_s": df["date"].astype(str).str[:10].to_numpy(),
        "code6": df["code6"].astype(str).str.zfill(6).to_numpy(),
    })
    keys["sig_dt"] = pd.to_datetime(keys["date_s"])
    keys = keys.sort_values(["sig_dt", "code6"], kind="mergesort")
    aligned = pd.merge_asof(
        keys, pit_m, left_on="sig_dt", right_on="as_of_dt", by="code6", direction="backward",
    )
    aligned = aligned.sort_values("_orig_idx", kind="mergesort").reset_index(drop=True)
    # Hard PIT assertion: every matched row strictly satisfies as_of_date <= sig_date
    matched = aligned["as_of_date"].notna()
    if matched.any():
        assert (aligned.loc[matched, "as_of_date"].astype(str) <= aligned.loc[matched, "date_s"].astype(str)).all(), "PIT LEAK!"
    aligned["tier_clean"] = aligned["core_tier"].fillna("无主线归属")

    # Attach T-1 market turnover (mkt_amt_yi on signal_date == trade_date, zero fwd_* read)
    mr = pd.read_parquet(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=["trade_date", "mkt_amt_yi"],
        filters=[("trade_date", "<=", cutoff)],
    )
    mr["trade_date"] = pd.to_datetime(mr["trade_date"]).dt.strftime("%Y-%m-%d")
    mr = mr[mr["trade_date"] <= cutoff].drop_duplicates("trade_date")
    mkt_map = dict(zip(mr["trade_date"], pd.to_numeric(mr["mkt_amt_yi"], errors="coerce")))
    aligned["mkt_amt_yi"] = aligned["date_s"].map(mkt_map).to_numpy(np.float64)
    aligned["stock_amt_yi"] = pd.to_numeric(df["amt_yi"], errors="coerce").to_numpy(np.float64)
    return aligned


def verify_truncation_invariance(df_full: pd.DataFrame, mdf_full: pd.DataFrame, trunc_date: str = "2024-12-31") -> float:
    """Physically truncate panel <= trunc_date, recompute alignment, assert max_abs_drift == 0.0."""
    m_24 = df_full["date"].astype(str).to_numpy() <= trunc_date
    df_24 = df_full.loc[m_24].reset_index(drop=True)
    mdf_24 = align_mainline_to_panel(df_24, cutoff=trunc_date)
    ref_24 = mdf_full.loc[m_24].reset_index(drop=True)
    assert (mdf_24["tier_clean"].to_numpy() == ref_24["tier_clean"].to_numpy()).all(), "Truncation tier drift!"
    assert (mdf_24["l2_id"].fillna("").to_numpy() == ref_24["l2_id"].fillna("").to_numpy()).all(), "Truncation l2_id drift!"
    max_drift = 0.0
    for col in ("total_score", "chain_score", "tape_score", "pct_rank_in_l2", "wave_ex_ret_1m", "st3_top1_upf", "cl_peer_ex1m", "mkt_amt_yi"):
        a = np.nan_to_num(pd.to_numeric(ref_24[col], errors="coerce").to_numpy(np.float64), nan=-999999.0)
        b = np.nan_to_num(pd.to_numeric(mdf_24[col], errors="coerce").to_numpy(np.float64), nan=-999999.0)
        max_drift = max(max_drift, float(np.max(np.abs(a - b))))
    assert max_drift <= 1e-10, f"Truncation drift != 0: {max_drift}"
    return max_drift
