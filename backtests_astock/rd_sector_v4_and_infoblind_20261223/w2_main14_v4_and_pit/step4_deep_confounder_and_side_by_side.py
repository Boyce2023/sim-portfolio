#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_deep_confounder_and_side_by_side.py — Test confounders on PIT signals (kpl_days_250d, rev_accel, rfm>=150, is_loss, biz_top1) + top-level prio override + V4-vs-PIT side-by-side."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
sys.path.insert(0, str(OUT))
from _eval_helpers import WINDOWS, build_s62_ctx, d15_stats, load_all_ssot_trades, load_s62_ssot, run_s62_5y, welch_p  # noqa: E402
from _s62_ssot_lib import p3  # noqa: E402


def _attach_both(df: pd.DataFrame, pit: pd.DataFrame, v4: pd.DataFrame, prev_all: dict) -> pd.DataFrame:
    d = df.copy()
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    bd = d["buy_date"].astype(str).str[:10]
    sd = d["sig_date"].astype(str).str[:10]
    p_prev = bd.map(lambda x: str(prev_all.get(x, x))[:10])
    d["pit_date"] = np.where(sd < bd, sd, p_prev)
    pcols = [c for c in pit.columns if c not in ("src", "buy_date", "sig_date")]
    m = d.merge(pit[pcols], on=["code6", "pit_date"], how="left")
    m = m.merge(v4, on="code6", how="left")
    m["v4_status"] = m["v4_status"].fillna("NOT_IN_V4")
    # Lagged KPL days EXCLUDING recent 60d (90 cal days) to decouple from current streak/wave!
    m["kpl_days_lagged"] = (m["pit_kpl_days_250d"].fillna(0) - m["pit_kpl_days_60d"].fillna(0)).clip(lower=0)
    return m


def _print_3win(df: pd.DataFrame, label: str, mask: pd.Series, col: str = "net_ret_120") -> dict:
    out = {"signal": label}
    for wn, lo, hi in WINDOWS:
        sw = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)]
        mw = mask.reindex(sw.index).fillna(False).astype(bool)
        s_in = d15_stats(sw[mw], ret_col=col)
        s_out = d15_stats(sw[~mw], ret_col=col)
        diff = round(s_in["mean%"] - s_out["mean%"], 2) if np.isfinite(s_in["mean%"]) and np.isfinite(s_out["mean%"]) else np.nan
        out[f"{wn}_in"] = f"n={s_in['n']} wr={s_in['wr%']} m={s_in['mean%']}"
        out[f"{wn}_diff"] = diff
    return out


def _strat_adjusted_diff(df: pd.DataFrame, mask: pd.Series) -> dict:
    """Within-strategy OLS / fixed-effect mean difference (controls for strategy mix!)."""
    d = df.copy()
    d["flag"] = mask.reindex(d.index).fillna(False).astype(int)
    d["r"] = d["net_ret_120"].astype(float)
    # Demean both r and flag by strategy mean (Frisch-Waugh-Lovell fixed-effects!)
    d["r_dm"] = d["r"] - d.groupby("strategy")["r"].transform("mean")
    d["f_dm"] = d["flag"] - d.groupby("strategy")["flag"].transform("mean")
    denom = float((d["f_dm"] ** 2).sum())
    if denom < 1e-6:
        return {"fe_diff_pp": np.nan, "fe_t": np.nan}
    beta = float((d["f_dm"] * d["r_dm"]).sum() / denom)
    resid = d["r_dm"] - beta * d["f_dm"]
    dof = max(1, len(d) - d["strategy"].nunique() - 1)
    se = float(np.sqrt((resid ** 2).sum() / dof / denom))
    t = beta / se if se > 1e-9 else np.nan
    return {"fe_diff_pp": round(beta * 100, 2), "fe_t": round(t, 2)}


def main() -> None:
    t0 = time.time()
    pkg = load_s62_ssot(verify_sha=True)
    ctx = build_s62_ctx(pkg)
    pit = pd.read_parquet(OUT / "pit_features_keyed.parquet")
    pit["code6"] = pit["code6"].astype(str).str.zfill(6)
    pit["pit_date"] = pit["pit_date"].astype(str).str[:10]
    v4 = pd.read_csv(OUT / "v4_stock_features.csv", dtype={"code6": str})
    v4["code6"] = v4["code6"].str.zfill(6)

    tr = _attach_both(load_all_ssot_trades(pkg), pit, v4, pkg["prev_all"])
    trig = tr[~tr["is_untrig"].fillna(False).astype(bool)].copy().reset_index(drop=True)

    # 1. Confounder + 3-window + strategy-FE check on ALL key signals (Track A & Track B)
    sig_tests = [
        ("A_V4_COREDUAL", trig["v4_status"].isin(["CORE", "DUAL"])),
        ("A_V4_YOUZI_LIANBAN", trig["v4_quant_style"] == "游资连板"),
        ("A_V4_BAIMA", trig["v4_quant_style"] == "白马大中军"),
        ("A_V4_EX60_ge065", trig["v4_ex_corr_60"] >= 0.65),
        ("A_V4_STAY6M_lt10", trig["v4_retention_rate"] < 10),
        ("B_KPL_DAYS250_ge6", trig["pit_kpl_days_250d"].fillna(0) >= 6),
        ("B_KPL_DAYS250_1to5", trig["pit_kpl_days_250d"].between(1, 5)),
        ("B_KPL_DAYS_LAGGED_ge1", trig["kpl_days_lagged"] >= 1),
        ("B_KPL_DAYS_LAGGED_ge3", trig["kpl_days_lagged"] >= 3),
        ("B_KPL_DAYS_LAGGED_ge5", trig["kpl_days_lagged"] >= 5),
        ("B_KPL_DAYS60_ge3", trig["pit_kpl_days_60d"].fillna(0) >= 3),
        ("B_KPL_DAYS60_ge5", trig["pit_kpl_days_60d"].fillna(0) >= 5),
        ("B_REV_ACCEL_gt10", trig["pit_rev_accel"] > 10),
        ("B_REV_ACCEL_lt_m10", trig["pit_rev_accel"] < -10),
        ("B_REV_ACCEL_lt0", trig["pit_rev_accel"] < 0),
        ("B_REV_ACCEL_YOY_gt10", trig["pit_rev_accel_yoy"] > 10),
        ("B_IS_LOSS_DIAG", trig["pit_is_loss"] == 1),
        ("B_NP_LOSS_NARROW", trig["pit_np_loss_narrow"] == 1),
        ("B_NP_TURNAROUND", trig["pit_np_turnaround"] == 1),
        ("B_RFM_ge100", trig["real_free_mcap_yi"] >= 100),
        ("B_RFM_ge150", trig["real_free_mcap_yi"] >= 150),
        ("B_RFM_ge200", trig["real_free_mcap_yi"] >= 200),
        ("B_RFM_lt20", trig["real_free_mcap_yi"] < 20),
        ("B_FMV_ge200", trig["float_mv_yi"] >= 200),
        ("B_BIZ_TOP1_ge08", trig["pit_biz_top1_pct"] >= 0.8),
        ("B_BIZ_TOP1_lt05", trig["pit_biz_top1_pct"] < 0.5),
        ("B_TOP50_PM_ge1", trig["top50_pm_curr_yr_cnt"] >= 1),
        ("B_CSRC_EX60_lt01", trig["pit_csrc_excorr_60d"] < 0.1),
        ("B_CSRC_EX60_ge04", trig["pit_csrc_excorr_60d"] >= 0.4),
        ("B_KPL_MAX60_lt02", trig["pit_kpl_max_excorr_60d"] < 0.2),
        ("B_KPL_MAX60_ge05", trig["pit_kpl_max_excorr_60d"] >= 0.5),
        ("B_GM_CHG_YOY_gt3", trig["pit_gm_chg_yoy"] > 3),
    ]
    rows = []
    for nm, mk in sig_tests:
        r3 = _print_3win(trig, nm, mk)
        fe = _strat_adjusted_diff(trig, mk)
        # Also FE separately in Dev1, Dev2, OOS
        fe_by_w = {}
        for wn, lo, hi in WINDOWS[:3]:
            sw = trig[(trig["buy_date"] >= lo) & (trig["buy_date"] <= hi)]
            fe_by_w[wn] = _strat_adjusted_diff(sw, mk.reindex(sw.index).fillna(False))["fe_diff_pp"]
        rows.append({**r3, **fe, "fe_Dev1": fe_by_w["Dev1_21_24"], "fe_Dev2": fe_by_w["Dev2_25"], "fe_OOS": fe_by_w["OOS_26"]})
    fe_df = pd.DataFrame(rows)
    fe_df.to_csv(OUT / "step4_fe_confounder_and_3win.csv", index=False)

    # 2. Check KPL_DAYS250 strategy distribution + within-strategy results!
    ps_kpl = []
    for s in sorted(trig["strategy"].unique()):
        sd = trig[trig["strategy"] == s]
        lo_m = sd["pit_kpl_days_250d"].between(1, 5)
        hi_m = sd["pit_kpl_days_250d"].fillna(0) >= 6
        lag_m = sd["kpl_days_lagged"] >= 3
        s_lo, s_hi, s_lag = d15_stats(sd[lo_m], "net_ret_120"), d15_stats(sd[hi_m], "net_ret_120"), d15_stats(sd[lag_m], "net_ret_120")
        ps_kpl.append({
            "strategy": s, "n_tot": len(sd), "med_kpl250": round(float(sd["pit_kpl_days_250d"].median()), 1),
            "n_1to5": s_lo["n"], "wr_1to5%": s_lo["wr%"], "m_1to5%": s_lo["mean%"],
            "n_ge6": s_hi["n"], "wr_ge6%": s_hi["wr%"], "m_ge6%": s_hi["mean%"],
            "n_lag3": s_lag["n"], "wr_lag3%": s_lag["wr%"], "m_lag3%": s_lag["mean%"],
        })
    pd.DataFrame(ps_kpl).to_csv(OUT / "step4_kpl_days_by_strategy.csv", index=False)

    # 3. Extra S6.2 single-slot ablations on the REAL survivors (vetoes + top-level tie-break via prio override!)
    pa = pkg["prev_all"]
    v2_m = _attach_both(pkg["v2_s62"], pit, v4, pa)
    v3_m = _attach_both(pkg["v3_s62"], pit, v4, pa)
    t2_m = _attach_both(pkg["t2_m3_s62"], pit, v4, pa)

    def _filt(orig: pd.DataFrame, keep: pd.Series) -> pd.DataFrame:
        return orig.loc[keep.to_numpy(bool)].copy().reset_index(drop=True)

    extra_specs = [
        ("00_S62_LIVE_BASE", lambda a: pd.Series(True, index=a.index)),
        ("B_Veto_RFM_ge120", lambda a: ~(a["real_free_mcap_yi"] >= 120)),
        ("B_Veto_RFM_ge150", lambda a: ~(a["real_free_mcap_yi"] >= 150)),
        ("B_Veto_RFM_ge200", lambda a: ~(a["real_free_mcap_yi"] >= 200)),
        ("B_Veto_RFM_ge300", lambda a: ~(a["real_free_mcap_yi"] >= 300)),
        ("B_Veto_FMV_ge200", lambda a: ~(a["float_mv_yi"] >= 200)),
        ("B_Veto_FMV_ge300", lambda a: ~(a["float_mv_yi"] >= 300)),
        ("B_Veto_REV_ACCEL_lt_m10", lambda a: ~(a["pit_rev_accel"] < -10)),
        ("B_Veto_REV_ACCEL_lt_m15", lambda a: ~(a["pit_rev_accel"] < -15)),
        ("B_Veto_REV_ACCEL_lt0", lambda a: ~(a["pit_rev_accel"] < 0)),
        ("B_Veto_REV_ACCEL_lt_m10_PROFIT_ONLY", lambda a: ~((a["pit_rev_accel"] < -10) & (a["pit_is_loss"] == 0))),
        ("B_Veto_KPL250_1to5", lambda a: ~a["pit_kpl_days_250d"].between(1, 5)),
        ("B_Veto_KPL_LAGGED_0", lambda a: ~(a["kpl_days_lagged"] == 0)),
        ("B_Veto_KPL_DAYS60_0", lambda a: ~(a["pit_kpl_days_60d"].fillna(0) == 0)),
        ("B_Veto_KPL60_0_AND_LAGGED_0", lambda a: ~((a["pit_kpl_days_60d"].fillna(0) == 0) & (a["kpl_days_lagged"] == 0))),
        ("B_Veto_PROFIT_DIAG_ONLY", lambda a: ~(a["pit_is_loss"] == 0)),
        ("B_Veto_TOP50_PM_ge1", lambda a: ~(a["top50_pm_curr_yr_cnt"] >= 1)),
    ]
    abl_rows = []
    for nm, fn in extra_specs:
        res = run_s62_5y(_filt(pkg["v2_s62"], fn(v2_m)), _filt(pkg["v3_s62"], fn(v3_m)), _filt(pkg["t2_m3_s62"], fn(t2_m)), pkg, ctx, fee_bps=120.0)
        abl_rows.append({"variant": nm, **res})

    # Also test TRUE cross-strategy rerank on 152 competing days (using custom rank_fn that bumps flag before strategy mid, keeping is_wide & grp<10 intact!)
    def _run_custom_rank(flag_col_v2: np.ndarray, flag_col_v3: np.ndarray, label: str) -> dict:
        v2c, v3c = pkg["v2_s62"].copy(), pkg["v3_s62"].copy()
        v2c["_rkf"] = flag_col_v2.astype(int)
        v3c["_rkf"] = flag_col_v3.astype(int)
        prio = {**p3.S45_PRIO, "s_duli_kayidong": 0.2}
        def rk_fn(r, dt="", m=None):
            sid = str(r["sid"])
            bh, sc = int(r["buy_hhmm"]), float(r["score"])
            tier, tie = str(r.get("tier", sid)), -float(r.get("tie_amt_bps", 0.0) or 0.0)
            pv = float(prio[sid])
            is_w = 1 if bool(r.get("is_wide", False)) else 0
            grp = 0.0 if pv < 10.0 else pv
            if sid in p3.RANGLU_SIDS: mid, ph = float(p3.S45_SUB[sid]), 0
            elif sid in ("s_4to5", "s_fangong"): mid, ph = pv, 0
            else: mid, ph = pv, (0 if (bh == 925 or tier in p3.T1_S_TIERS) else 1)
            ldr = 0 if pv < 1.0 else 1
            rkf = -int(r.get("_rkf", 0))
            return (is_w, grp, ldr, ph, rkf, mid, -sc, bh, tie)
        ctx2 = {**ctx, "rk": rk_fn}
        return {"variant": label, **run_s62_5y(v2c, v3c, pkg["t2_m3_s62"], pkg, ctx2, fee_bps=120.0)}

    for rnm, rfn in [
        ("B_XStratPrio_KPL250_ge6", lambda a: a["pit_kpl_days_250d"].fillna(0) >= 6),
        ("B_XStratPrio_KPL_LAG_ge3", lambda a: a["kpl_days_lagged"] >= 3),
        ("B_XStratPrio_REV_ACCEL_gt10", lambda a: a["pit_rev_accel"].fillna(-999) > 10),
        ("B_XStratPrio_RFM_lt50", lambda a: a["real_free_mcap_yi"].fillna(9999) < 50),
        ("B_XStratPrio_BIZ_PURE_ge08", lambda a: a["pit_biz_top1_pct"].fillna(0) >= 0.8),
        ("B_XStratPrio_LOSS_DIAG", lambda a: a["pit_is_loss"].fillna(0) == 1),
    ]:
        abl_rows.append(_run_custom_rank(rfn(v2_m).to_numpy(), rfn(v3_m).to_numpy(), rnm))

    # Also verify exact V4 Core+Dual cross-strategy priority (Track A!)
    abl_rows.append(_run_custom_rank(v2_m["v4_status"].isin(["CORE", "DUAL"]).to_numpy(), v3_m["v4_status"].isin(["CORE", "DUAL"]).to_numpy(), "A_XStratPrio_V4_COREDUAL"))

    abl_df = pd.DataFrame(abl_rows)
    abl_df.to_csv(OUT / "step4_extra_ablation_and_xstrat_prio.csv", index=False)

    # 4. Also check `track_a` quant_style `游资连板` across Dev1/Dev2/OOS (to quantify hindsight bias!)
    ta_ref = pd.read_csv(OUT / "track_a_core_reference_dims.csv")
    yz = ta_ref[(ta_ref["group"] == "quant_style") & (ta_ref["bucket"] == "游资连板")][["window", "n", "wr%", "mean%", "ew_day%"]]
    bm = ta_ref[(ta_ref["group"] == "quant_style") & (ta_ref["bucket"] == "白马大中军")][["window", "n", "wr%", "mean%", "ew_day%"]]

    # Print concise report
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_rows", 100)
    print("=== 1. FE CONFOUNDER & 3-WINDOW CHECK ===")
    print(fe_df[["signal", "ALL_diff", "fe_diff_pp", "fe_t", "fe_Dev1", "fe_Dev2", "fe_OOS", "Dev1_21_24_in", "Dev2_25_in", "OOS_26_in"]].to_string(index=False))
    print("\n=== 2. KPL_DAYS_250D BY STRATEGY (ALL 14!) ===")
    print(pd.DataFrame(ps_kpl).to_string(index=False))
    print("\n=== 3. EXTRA S6.2 ABLATION & X-STRAT PRIO ===")
    print(abl_df[["variant", "n_M2", "wr_M2%", "nav_M2", "mdd_M2%", "n_25", "nav_25", "n_26", "nav_26", "n_M3", "nav_M3", "trim2_M3", "mdd_M3%", "ex300_M3_pp"]].to_string(index=False))
    print("\n=== 4. TRACK A 游资连板 vs 白马大中军 ACROSS 3 WINDOWS ===")
    print("游资连板:\n", yz.to_string(index=False))
    print("白马大中军:\n", bm.to_string(index=False))
    print(f"[DONE Step 4] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
