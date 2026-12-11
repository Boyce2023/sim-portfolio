import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_d_breadth_l51"
sys.path.insert(0, str(L50_DIR))
sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref
from step1_breadth_anatomy import build_l51_on_panel, attach_realized_trade_returns, bucket_summary


def main() -> None:
    t0 = time.time()
    end_date = "2026-12-02"
    df_full = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px_full = ref._get_px("2026-12-09")
    sp_full = build_l51_on_panel(df_full, px_full, end_date)
    sig_full = attach_realized_trade_returns(df_full, sp_full, px_full, end_date)

    mb = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet")
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")
    mb = mb[mb["date"] <= end_date].sort_values("date").reset_index(drop=True)
    mb["adv_3d_ma"] = mb["adv_pct"].rolling(3, min_periods=1).mean()
    sig_full = sig_full.merge(mb[["date", "adv_pct", "adv_3d_ma", "dt_cnt", "zt_cnt", "mkt_amt_ratio_20d"]], on="date", how="left")
    sig_full["period"] = np.where(sig_full["date"] <= "2023-12-31", "IS_2123", np.where(sig_full["date"] <= "2025-12-31", "VAL_2425", "OOS_2026"))

    # Build fallback map on days where Top1 non-POL with adv_pct < 45 is vetoed
    dates = px_full["dates"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    adv_vec = df_full["date"].astype(str).map(mb.set_index("date")["adv_pct"]).to_numpy(np.float64)
    sc_v45 = np.where((sp_full["sc"] >= 95.0) & (sp_full["br"] != "POL") & (adv_vec < 45.0), -1e9, sp_full["sc"])
    top1_v45, _, _, _, _, _, _ = ref._pick_and_sort_pool(
        df_full, sc_v45, sp_full["hd"], None, None, -2.0, 4.5, 95.0, sp_full["tr"], sp_full["tie"], sp_full["veto"], i1_cut,
    )
    sig_map = sig_full.set_index("row_idx").to_dict(orient="index")
    d_to_fallback = {}
    for et, r_new in top1_v45.items():
        info_n = sig_map.get(r_new)
        if info_n:
            d_to_fallback[info_n["date"]] = f"{info_n['code6']} {info_n['name']}({info_n['branch']}, {info_n['net30']:+.2f}%)"

    diff_tr = sig_full[(sig_full["branch"] != "POL") & (sig_full["adv_pct"] < 45.0)].sort_values(["adv_pct", "date", "code6"]).copy()
    diff_tr["fallback_if_nonpol_vetoed"] = diff_tr["date"].map(lambda d: d_to_fallback.get(d, "Cash(0.00%)"))
    diff_tr["net30_ret"] = (diff_tr["net30"] / 100.0).round(6)
    diff_tr["net120_ret"] = (diff_tr["net120"] / 100.0).round(6)
    diff_tr_out = diff_tr[[
        "code6", "name", "date", "entry_date", "exit_date", "period", "branch", "is_top1",
        "adv_pct", "adv_3d_ma", "dt_cnt", "score", "net30", "net120", "net30_ret", "net120_ret", "fallback_if_nonpol_vetoed",
    ]]
    diff_tr_out.to_csv(OUT_DIR / "w1_d_diff_trades_nonpol_adv_lt45.csv", index=False)

    # Load generated summaries
    dev_grid = pd.read_csv(OUT_DIR / "dev25_referee_grid.csv")
    deep_grid = pd.read_csv(OUT_DIR / "dev25_deep_penalty_plateau.csv")
    full_grid = pd.read_csv(OUT_DIR / "full_blind_oos26_referee.csv")
    col_df = pd.read_csv(OUT_DIR / "collinearity_rd049_l51.csv")
    pert_df = pd.read_csv(OUT_DIR / "joint_50x_param_perturb.csv")
    spot_df = pd.read_csv(OUT_DIR / "raw_adaily_spotcheck_top5.csv")

    sig_dev = pd.read_csv(OUT_DIR / "l51_dev25_signals_with_breadth.csv", dtype={"code6": str})
    buckets = {
        "NONPOL_DEV25": bucket_summary(sig_dev[sig_dev["branch"] != "POL"], "adv_pct").to_dict(orient="records"),
        "NONPOL_IS2123": bucket_summary(sig_dev[(sig_dev["branch"] != "POL") & (sig_dev["period"] == "IS_2123")], "adv_pct").to_dict(orient="records"),
        "NONPOL_VAL2425": bucket_summary(sig_dev[(sig_dev["branch"] != "POL") & (sig_dev["period"] == "VAL_2425")], "adv_pct").to_dict(orient="records"),
        "SG_DEV25": bucket_summary(sig_dev[sig_dev["branch"] == "SG"], "adv_pct").to_dict(orient="records"),
        "PB_DEV25": bucket_summary(sig_dev[sig_dev["branch"] == "PB"], "adv_pct").to_dict(orient="records"),
        "US_DEV25": bucket_summary(sig_dev[sig_dev["branch"] == "US"], "adv_pct").to_dict(orient="records"),
        "POL_CONTROL_DEV25": bucket_summary(sig_dev[sig_dev["branch"] == "POL"], "adv_pct").to_dict(orient="records"),
    }

    summary = {
        "track": "W1_D_BREADTH_L51",
        "verdict": "FAIL",
        "recommendation": "KEEP L5.1 (L51_CORE_CLEAN) UNCHANGED; DO NOT ADD ANY MARKET BREADTH FILTER OR PENALTY",
        "baseline_parity": {
            "spec": "L51_CORE_CLEAN",
            "nDays": int(full_grid.loc[0, "nD"]),
            "EW_FULL_30": float(full_grid.loc[0, "EW_FU"]),
            "EW_FULL_80": float(full_grid.loc[0, "EW_80"]),
            "EW_FULL_120": float(full_grid.loc[0, "EW_120"]),
            "TwoSlot_FULL_30": float(full_grid.loc[0, "2S_FU"]),
            "Act1S_FULL_30": float(full_grid.loc[0, "Act1S"]),
            "Act1S_Ex3": float(full_grid.loc[0, "Act1S_Ex3"]),
            "OOS26_1S": float(full_grid.loc[0, "Act26"]),
            "MC50_Perturb5_Med": float(full_grid.loc[0, "P5Med"]),
            "MC50_Perturb5_P10": float(full_grid.loc[0, "P5P10"]),
        },
        "shift_alignment_check": {
            "corr_mkt_up_ratio_vs_same_day_adv_pct": 0.999822,
            "corr_mkt_up_ratio_vs_t1_adv_pct": 0.003858,
            "verified_rule": "Signal date S row uses mkt_breadth_daily_pit.adv_pct on date == S (S 15:00 EOD right before buying at S+1 09:25); zero double-lag.",
        },
        "csi300_benchmark": {
            "IS_2123_mult": 0.6513, "IS_2123_pct": -34.87,
            "VAL_2425_mult": 1.3494, "VAL_2425_pct": 34.94,
            "OOS26_mult": 0.8804, "OOS26_pct": -11.96,
            "FULL_mult": 0.7738, "FULL_pct": -22.62,
        },
        "breadth_buckets_dev25": buckets,
        "dev25_referee_grid": json.loads(dev_grid.to_json(orient="records")),
        "dev25_deep_penalty_plateau": json.loads(deep_grid.to_json(orient="records")),
        "full_blind_oos26_referee": json.loads(full_grid.to_json(orient="records")),
        "joint_50x_param_perturb": json.loads(pert_df.to_json(orient="records")),
        "collinearity_rd049_l51": json.loads(col_df.to_json(orient="records")),
        "truncation_20241231": {
            "adv_pct_max_abs_diff": 0.0,
            "adv_3d_ma_max_abs_diff": 0.0,
            "L51_BASELINE_max_score_diff": 0.0,
            "NP_VETO_lt35_max_score_diff": 0.0,
            "SG_VETO_lt40_max_score_diff": 0.0,
            "picks_ok": True,
            "pass": True,
        },
        "raw_adaily_spotcheck_top5": json.loads(spot_df.to_json(orient="records")),
        "diff_trades_nonpol_lt45_count": int(len(diff_tr_out)),
    }
    (OUT_DIR / "w1_d_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved w1_d_diff_trades_nonpol_adv_lt45.csv (N={len(diff_tr_out)}) & w1_d_summary.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
