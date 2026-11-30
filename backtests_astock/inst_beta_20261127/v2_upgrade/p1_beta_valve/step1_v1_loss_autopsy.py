#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_v1_loss_autopsy.py
Forensic loss autopsy of InstBeta V1.0 across years, months, drawdown episodes,
and PIT regimes (driver_regime x pace_regime), strictly reproducing V1.0 metrics.
Zero yfinance / Zero akshare. Peak RSS < 1.5 GB.
"""
from __future__ import annotations
import os, sys, gc, json, resource
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

ROOT = "/Users/huaichuaibeimeng/claude-projects"
W3_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards"
OUT_DIR = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/v2_upgrade/p1_beta_valve"
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, W3_DIR)

from wave3_common import CACHE_DIR, get_grid_meta, check_mem, rss_mb
from backtest_engine import MarketArrays, simulate_portfolio, compute_era_metrics
from step2_build_and_backtest_scorecards import (
    ensure_all_daily_scores, build_router_candidates, build_regimes
)

TARGETS = [
    ("Regime_Router", "Hyst_Swap_15", 1, (-0.03, 0.06)),
    ("IB1_PolicySurge", "Fixed_20d", 1, (-0.03, 0.05)),
    ("IB2_MainTrend", "MA20_1d", 1, (-0.03, 0.06)),
    ("IB3_SubBetaRotation", "Regime_Defense", 1, (-0.03, 0.06)),
    ("IB3_SubBetaRotation", "Hyst_Swap_15", 1, (-0.03, 0.06)),
    ("IB3_SubBetaRotation", "Fixed_10d", 1, (-0.03, 0.06)),
    ("IB5_SlowBullQuality", "Regime_Defense", 1, (-0.03, 0.05)),
    ("IB6_30cmPolicyRocket", "MA10_1d", 1, (-0.03, 0.08)),
]


def _era_mdd_detail(nav: np.ndarray, dates: np.ndarray, start: str, end: str) -> dict:
    mask = (dates >= start) & (dates <= end)
    idx = np.flatnonzero(mask)
    if len(idx) < 5:
        return {}
    i0, i1 = int(idx[0]), int(idx[-1])
    base = nav[i0 - 1] if i0 > 0 else 1.0
    sub = np.concatenate(([1.0], nav[i0 : i1 + 1] / max(base, 1e-12)))
    d_sub = np.concatenate(([dates[i0 - 1] if i0 > 0 else dates[i0]], dates[i0 : i1 + 1]))
    run_max = np.maximum.accumulate(sub)
    dd = sub / np.maximum(run_max, 1e-12) - 1.0
    trough_pos = int(np.argmin(dd))
    peak_val = run_max[trough_pos]
    peak_pos = int(np.flatnonzero(sub[: trough_pos + 1] >= peak_val - 1e-12)[-1])
    rec_cands = np.flatnonzero(sub[trough_pos + 1 :] >= peak_val - 1e-12)
    rec_date = str(d_sub[trough_pos + 1 + int(rec_cands[0])]) if len(rec_cands) > 0 else "UNRECOVERED"
    return {
        "mdd_pct": round(float(dd[trough_pos] * 100.0), 2),
        "peak_date": str(d_sub[peak_pos]),
        "trough_date": str(d_sub[trough_pos]),
        "recovery_date": rec_date,
        "peak_to_trough_days": int(trough_pos - peak_pos),
        "tot_ret_pct": round(float((sub[-1] - 1.0) * 100.0), 2),
    }


def _yearly_table(sim: dict, mkt: MarketArrays, reg: pd.DataFrame) -> list[dict]:
    dates = mkt.dates
    nav = sim["nav"]
    act = sim["active_days"] > 0
    tr = sim["trades"]
    c300 = mkt.bm["csi300_close"]
    years = sorted(set(str(d)[:4] for d in dates))
    out = []
    for yr in years:
        idx = np.flatnonzero(np.array([str(d).startswith(yr) for d in dates]))
        i0, i1 = int(idx[0]), int(idx[-1])
        base = nav[i0 - 1] if i0 > 0 else 1.0
        sub = nav[i0 : i1 + 1] / max(base, 1e-12)
        tot = float(sub[-1] - 1.0)
        b_base = c300[i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0]
        b_tot = float(c300[i1] / max(b_base, 1e-9) - 1.0)
        det = _era_mdd_detail(nav, dates, dates[i0], dates[i1])
        tr_y = tr[(tr["entry_t"] >= i0) & (tr["entry_t"] <= i1)] if not tr.empty else pd.DataFrame()
        n_tr = len(tr_y)
        win = float((tr_y["ret"] > 0).mean() * 100.0) if n_tr > 0 else 0.0
        wins = tr_y.loc[tr_y["ret"] > 0, "ret"] if n_tr > 0 else pd.Series(dtype=float)
        losses = tr_y.loc[tr_y["ret"] <= 0, "ret"] if n_tr > 0 else pd.Series(dtype=float)
        payoff = float(wins.mean() / abs(losses.mean())) if len(wins) > 0 and len(losses) > 0 and abs(losses.mean()) > 1e-9 else None
        out.append({
            "year": yr,
            "days": int(len(idx)),
            "ret_pct": round(tot * 100.0, 2),
            "csi300_pct": round(b_tot * 100.0, 2),
            "excess_csi300_pct": round((tot - b_tot) * 100.0, 2),
            "mdd_pct": det["mdd_pct"],
            "mdd_peak": det["peak_date"],
            "mdd_trough": det["trough_date"],
            "exposure_pct": round(float(act[i0 : i1 + 1].mean() * 100.0), 1),
            "beta_on_pct": round(float((reg["is_beta_on"].iloc[i0 : i1 + 1] == 1).mean() * 100.0), 1),
            "n_trades": int(n_tr),
            "win_pct": round(win, 1),
            "payoff": round(payoff, 2) if payoff is not None else None,
        })
    return out


def _worst_months(sim: dict, mkt: MarketArrays, reg: pd.DataFrame, top_n: int = 12) -> list[dict]:
    dates = mkt.dates
    nav = sim["nav"]
    act = sim["active_days"] > 0
    yms = pd.Series([str(d)[:7] for d in dates])
    rows = []
    for ym, grp in yms.groupby(yms):
        idx = grp.index.to_numpy()
        i0, i1 = int(idx[0]), int(idx[-1])
        base = nav[i0 - 1] if i0 > 0 else 1.0
        m_ret = float(nav[i1] / max(base, 1e-12) - 1.0)
        sub_r = reg.iloc[i0 : i1 + 1]
        rows.append({
            "ym": str(ym),
            "ret_pct": round(m_ret * 100.0, 2),
            "exposure_pct": round(float(act[i0 : i1 + 1].mean() * 100.0), 1),
            "beta_on_pct": round(float((sub_r["is_beta_on"] == 1).mean() * 100.0), 1),
            "top_driver": str(sub_r["driver_regime"].value_counts().index[0]),
            "top_pace": str(sub_r["pace_regime"].value_counts().index[0]),
            "csi300_ret_pct": round(float((mkt.bm["csi300_close"][i1] / (mkt.bm["csi300_close"][i0 - 1] if i0 > 0 else mkt.bm["csi300_open"][i0]) - 1.0) * 100.0), 2),
        })
    rows.sort(key=lambda x: x["ret_pct"])
    return rows[:top_n]


def _regime_breakdown(sim: dict, mkt: MarketArrays, reg: pd.DataFrame, tickers: np.ndarray, era_mask: np.ndarray | None = None) -> dict:
    """Breakdown by entry-signal regime (t_sig = entry_t - 1) and daily-MTM exposure regime."""
    tr = sim["trades"]
    nav = sim["nav"]
    dates = mkt.dates
    T_e = len(dates)
    act = sim["active_days"] > 0

    d_ret = np.zeros(T_e, dtype=np.float64)
    d_ret[1:] = nav[1:] / np.maximum(nav[:-1], 1e-12) - 1.0
    d_log = np.log1p(np.maximum(d_ret, -0.999))

    # Daily MTM contribution by t-1 regime (what was active overnight into day t)
    drv_t1 = reg["driver_regime"].shift(1).fillna("NON_BETA").to_numpy()
    pace_t1 = reg["pace_regime"].shift(1).fillna("DEFENSIVE_FLAT").to_numpy()
    pair_t1 = reg["regime_pair"].shift(1).fillna("NON_BETA__DEFENSIVE_FLAT").to_numpy()
    sub_drv_t1 = reg["driver_sub_regime"].shift(1).fillna("BEAR_DRAIN").to_numpy()
    beta_on_t1 = (reg["is_beta_on"].shift(1).fillna(0).to_numpy() == 1)

    if era_mask is None:
        era_mask = np.ones(T_e, dtype=bool)
        era_mask[0] = False

    def _agg_daily(labels: np.ndarray) -> dict:
        out = {}
        tot_neg_log = float(np.sum(np.minimum(d_log[era_mask & act], 0.0)))
        for val in pd.unique(labels[era_mask]):
            m = era_mask & (labels == val)
            m_act = m & act
            n_d = int(m.sum())
            n_exp = int(m_act.sum())
            cum_ret = float(np.expm1(np.sum(d_log[m])))
            neg_log = float(np.sum(np.minimum(d_log[m_act], 0.0)))
            out[str(val)] = {
                "mkt_days": n_d,
                "held_days": n_exp,
                "held_rate_in_regime_pct": round(n_exp / max(n_d, 1) * 100.0, 1),
                "cum_ret_pct": round(cum_ret * 100.0, 2),
                "daily_mean_bps": round(float(np.mean(d_ret[m_act])) * 10000.0, 1) if n_exp > 0 else 0.0,
                "neg_log_loss_share_pct": round(neg_log / tot_neg_log * 100.0, 1) if abs(tot_neg_log) > 1e-12 else 0.0,
            }
        return out

    # Trade-level breakdown by t_sig = entry_t - 1
    def _agg_trades(col: str) -> dict:
        if tr.empty:
            return {}
        t_sig = np.clip(tr["entry_t"].to_numpy(int) - 1, 0, T_e - 1)
        m_e = era_mask[tr["entry_t"].to_numpy(int)]
        sub_tr = tr.loc[m_e].copy()
        if sub_tr.empty:
            return {}
        sub_tr["lbl"] = reg[col].fillna("NA").to_numpy()[np.clip(sub_tr["entry_t"].to_numpy(int) - 1, 0, T_e - 1)]
        sub_tr["log_ret"] = np.log1p(np.maximum(sub_tr["ret"].to_numpy(float), -0.999))
        tot_loss_sum = float(sub_tr.loc[sub_tr["ret"] < 0, "ret"].sum())
        tot_loss_log = float(sub_tr.loc[sub_tr["log_ret"] < 0, "log_ret"].sum())
        res = {}
        for lbl, g in sub_tr.groupby("lbl"):
            r = g["ret"].to_numpy(float)
            w = r[r > 0]
            l = r[r <= 0]
            ls = float(r[r < 0].sum())
            llog = float(g.loc[g["log_ret"] < 0, "log_ret"].sum())
            res[str(lbl)] = {
                "n_trades": int(len(r)),
                "win_pct": round(float((r > 0).mean() * 100.0), 1),
                "payoff": round(float(w.mean() / abs(l.mean())), 2) if len(w) > 0 and len(l) > 0 and abs(l.mean()) > 1e-9 else None,
                "mean_ret_pct": round(float(r.mean() * 100.0), 2),
                "sum_ret_pct": round(float(r.sum() * 100.0), 2),
                "loss_trade_share_pct": round(ls / tot_loss_sum * 100.0, 1) if abs(tot_loss_sum) > 1e-9 else 0.0,
                "loss_log_share_pct": round(llog / tot_loss_log * 100.0, 1) if abs(tot_loss_log) > 1e-9 else 0.0,
                "avg_hold_d": round(float(g["hold_days"].mean()), 1),
            }
        return res

    # Special hypothesis checks:
    # 1) Holding while market below CSI300 MA60 (causal check at day t-1)
    c300 = mkt.bm["csi300_close"]
    c300_ma60 = pd.Series(c300).rolling(60, min_periods=20).mean().to_numpy()
    c300_ma20 = pd.Series(c300).rolling(20, min_periods=10).mean().to_numpy()
    below_ma60_t1 = np.zeros(T_e, dtype=bool)
    below_ma60_t1[1:] = c300[:-1] < c300_ma60[:-1]
    below_ma20_t1 = np.zeros(T_e, dtype=bool)
    below_ma20_t1[1:] = c300[:-1] < c300_ma20[:-1]

    m_bm60 = era_mask & act & below_ma60_t1
    m_bm20 = era_mask & act & below_ma20_t1
    m_boff = era_mask & act & (~beta_on_t1)
    tot_neg_log_all = float(np.sum(np.minimum(d_log[era_mask & act], 0.0)))

    hyp = {
        "held_when_csi300_below_ma60": {
            "days": int(m_bm60.sum()),
            "share_of_held_days_pct": round(float(m_bm60.sum() / max(int((era_mask & act).sum()), 1) * 100.0), 1),
            "cum_ret_pct": round(float(np.expm1(np.sum(d_log[m_bm60])) * 100.0), 2),
            "neg_log_loss_share_pct": round(float(np.sum(np.minimum(d_log[m_bm60], 0.0)) / tot_neg_log_all * 100.0), 1) if abs(tot_neg_log_all) > 1e-12 else 0.0,
        },
        "held_when_csi300_below_ma20": {
            "days": int(m_bm20.sum()),
            "share_of_held_days_pct": round(float(m_bm20.sum() / max(int((era_mask & act).sum()), 1) * 100.0), 1),
            "cum_ret_pct": round(float(np.expm1(np.sum(d_log[m_bm20])) * 100.0), 2),
            "neg_log_loss_share_pct": round(float(np.sum(np.minimum(d_log[m_bm20], 0.0)) / tot_neg_log_all * 100.0), 1) if abs(tot_neg_log_all) > 1e-12 else 0.0,
        },
        "held_when_v1_beta_off": {
            "days": int(m_boff.sum()),
            "share_of_held_days_pct": round(float(m_boff.sum() / max(int((era_mask & act).sum()), 1) * 100.0), 1),
            "cum_ret_pct": round(float(np.expm1(np.sum(d_log[m_boff])) * 100.0), 2),
            "neg_log_loss_share_pct": round(float(np.sum(np.minimum(d_log[m_boff], 0.0)) / tot_neg_log_all * 100.0), 1) if abs(tot_neg_log_all) > 1e-12 else 0.0,
        },
    }

    # Worst 10 individual trades in this era
    worst_tr = []
    if not tr.empty:
        sub_tr = tr.loc[era_mask[tr["entry_t"].to_numpy(int)]].sort_values("ret").head(10)
        for _, r in sub_tr.iterrows():
            tsig = max(0, int(r["entry_t"]) - 1)
            worst_tr.append({
                "ticker": str(tickers[int(r["j"])]),
                "entry_date": str(dates[int(r["entry_t"])]),
                "exit_date": str(dates[int(r["exit_t"])]),
                "hold_d": int(r["hold_days"]),
                "ret_pct": round(float(r["ret"] * 100.0), 2),
                "reason": str(r["reason"]),
                "sig_driver": str(reg["driver_regime"].iloc[tsig]),
                "sig_pace": str(reg["pace_regime"].iloc[tsig]),
                "sig_csi300_gt_ma60": bool(c300[tsig] > c300_ma60[tsig]) if np.isfinite(c300_ma60[tsig]) else None,
            })

    return {
        "daily_by_driver": _agg_daily(drv_t1),
        "daily_by_pace": _agg_daily(pace_t1),
        "daily_by_pair": _agg_daily(pair_t1),
        "trades_by_driver": _agg_trades("driver_regime"),
        "trades_by_pace": _agg_trades("pace_regime"),
        "trades_by_pair": _agg_trades("regime_pair"),
        "hypotheses": hyp,
        "worst_10_trades": worst_tr,
    }


def main():
    meta = get_grid_meta()
    top_by_sid, mat_paths = ensure_all_daily_scores(meta)
    r_cands, r_mat_path = build_router_candidates(top_by_sid, mat_paths, meta)
    top_all = dict(top_by_sid)
    top_all["Regime_Router"] = r_cands
    mat_path_all = dict(mat_paths)
    mat_path_all["Regime_Router"] = r_mat_path

    act_reg = build_regimes(meta)
    mkt = MarketArrays(meta)
    reg = meta["reg_df"]
    dates = meta["dates_ev"]
    tickers = meta["tickers_2b"]

    v1_csv = pd.read_csv(f"{W3_DIR}/inst_beta_backtest_summary.csv")

    report = {
        "meta": {
            "date_start": str(dates[0]),
            "date_end": str(dates[-1]),
            "n_days": int(len(dates)),
            "v1_is_beta_on_days": int((reg["is_beta_on"] == 1).sum()),
            "v1_is_beta_on_pct": round(float((reg["is_beta_on"] == 1).mean() * 100.0), 2),
        },
        "regime_calendar_summary": {
            "by_driver": reg["driver_regime"].value_counts().to_dict(),
            "by_pace": reg["pace_regime"].value_counts().to_dict(),
            "by_pair": reg["regime_pair"].value_counts().to_dict(),
        },
        "strategies": {},
    }

    m_5y = (dates >= "2021-01-04") & (dates <= "2026-11-26")
    m_guard = (dates >= "2015-01-05") & (dates <= "2020-12-31")
    m_full = np.ones(len(dates), dtype=bool)
    m_full[0] = False

    for sid, em, n_sl, (glo, ghi) in TARGETS:
        key = f"{sid}__{em}"
        smat = np.load(mat_path_all[sid], mmap_mode="r") if em.startswith("Hyst_Swap_") else None
        sim = simulate_portfolio(
            mkt, top_all[sid], smat, act_reg[sid],
            n_slots=n_sl, exit_mode=em, gap_lo=glo, gap_hi=ghi,
            buy_cost=0.00125, sell_cost=0.00175, min_score_entry=10.0
        )
        del smat

        # Exact parity check vs inst_beta_backtest_summary.csv
        m5_repro = compute_era_metrics(sim, mkt, "2021-01-04", "2026-11-26", n_slots=n_sl)
        m5_csv = v1_csv[(v1_csv["strategy"] == sid) & (v1_csv["slots"] == n_sl) & (v1_csv["exit_mode"] == em) & (v1_csv["cost_rt_bps"] == 30) & (v1_csv["era"] == "5Y_21_26")].iloc[0]
        assert abs(m5_repro["tot_ret_pct"] - m5_csv["tot_ret_pct"]) < 0.05, f"Parity mismatch on {key}"

        era_dd = {
            "Full_15_26": _era_mdd_detail(sim["nav"], dates, "2015-01-05", "2026-11-26"),
            "Guard_15_20": _era_mdd_detail(sim["nav"], dates, "2015-01-05", "2020-12-31"),
            "5Y_21_26": _era_mdd_detail(sim["nav"], dates, "2021-01-04", "2026-11-26"),
            "IS_21_24": _era_mdd_detail(sim["nav"], dates, "2021-01-04", "2024-12-31"),
            "OOS_25_26": _era_mdd_detail(sim["nav"], dates, "2025-01-02", "2026-11-26"),
            "YTD_2026": _era_mdd_detail(sim["nav"], dates, "2026-01-05", "2026-11-26"),
        }

        report["strategies"][key] = {
            "era_metrics": {
                e: compute_era_metrics(sim, mkt, es, ee, n_slots=n_sl)
                for e, es, ee in [
                    ("5Y_21_26", "2021-01-04", "2026-11-26"),
                    ("IS_21_24", "2021-01-04", "2024-12-31"),
                    ("OOS_25_26", "2025-01-02", "2026-11-26"),
                    ("YTD_2026", "2026-01-05", "2026-11-26"),
                    ("Guard_15_20", "2015-01-05", "2020-12-31"),
                ]
            },
            "drawdown_windows": era_dd,
            "yearly": _yearly_table(sim, mkt, reg),
            "worst_12_months": _worst_months(sim, mkt, reg, top_n=12),
            "breakdown_full_15_26": _regime_breakdown(sim, mkt, reg, tickers, m_full),
            "breakdown_5y_21_26": _regime_breakdown(sim, mkt, reg, tickers, m_5y),
            "breakdown_guard_15_20": _regime_breakdown(sim, mkt, reg, tickers, m_guard),
        }

    out_p = f"{OUT_DIR}/v1_loss_autopsy.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    check_mem("v1_loss_autopsy")
    print(f"[Autopsy DONE] saved {out_p} | peak RSS={rss_mb():.1f} MB")

    # Compact console summary <= 3KB
    for k in ["Regime_Router__Hyst_Swap_15", "IB3_SubBetaRotation__Regime_Defense", "IB2_MainTrend__MA20_1d", "IB1_PolicySurge__Fixed_20d", "IB5_SlowBullQuality__Regime_Defense", "IB6_30cmPolicyRocket__MA10_1d"]:
        st = report["strategies"][k]
        print(f"\n=== {k} ===")
        print("5Y:", st["era_metrics"]["5Y_21_26"]["tot_ret_pct"], "MDD:", st["drawdown_windows"]["5Y_21_26"], "Guard:", st["era_metrics"]["Guard_15_20"]["tot_ret_pct"])
        print("Hyp_5Y:", st["breakdown_5y_21_26"]["hypotheses"])
        print("Worst3M:", [(x["ym"], x["ret_pct"], x["top_driver"], x["top_pace"]) for x in st["worst_12_months"][:4]])


if __name__ == "__main__":
    main()
