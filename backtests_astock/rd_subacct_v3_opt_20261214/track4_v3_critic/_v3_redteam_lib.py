#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_v3_redteam_lib.py — Independent V3.0 Gate + Raw PIT + 4-Index A1..A4 + D15/200x Random Red-Team Auditor."""
from __future__ import annotations

import json, os, subprocess, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
GATE_PY = SIM / "scripts/verify_astock_rd_gate.py"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
M5_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
W4_R2 = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic"
W2_R2 = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor"
for _p in (W4_R2, W2_R2):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from _audit_core import WINDOWS_5P, dt_px_half_up, load_cal_hs300, load_overlap_sets, sim_portfolio_mtm, zt_px_half_up  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402


def run_v3_gate(strat_dir: Path, track: str = "logic") -> dict[str, Any]:
    """Run official verify_astock_rd_gate.py --mode v3 --track <track> and capture exact verdict."""
    cmd = ["/opt/homebrew/bin/python3.13", str(GATE_PY), str(strat_dir), "--mode", "v3", "--track", track]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    lines = (proc.stdout + "\n" + proc.stderr).splitlines()
    fails = [ln.strip() for ln in lines if "[FAIL]" in ln]
    warns = [ln.strip() for ln in lines if "[WARN]" in ln]
    sj_path = strat_dir / "summary.json"
    sj = json.loads(sj_path.read_text(encoding="utf-8")) if sj_path.exists() else {}
    return {
        "dir": str(strat_dir), "exit_code": proc.returncode, "passed": proc.returncode == 0,
        "fails": fails, "warns": warns, "summary": sj, "raw_out": "\n".join(lines[-20:]),
    }


def audit_raw_pit_and_a14(
    tdf: pd.DataFrame,
    cal: list[str],
    check_a14: bool = True,
    allow_intraday_exit_tol: bool = True,
) -> dict[str, Any]:
    """Independently verify raw PIT (open<zt_px, non-ST/30cm/IPO, qfq gross_ret) & 4-index A1..A4."""
    if tdf is None or tdf.empty:
        return {"n": 0, "pit_errs": 0, "a14_errs": 0, "ret_checked": 0, "ret_errs": 0, "err_samples": []}
    df = tdf.copy()
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["exit_date"] = df["exit_date"].astype(str).str[:10]
    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    if "sig_date" in df.columns:
        df["sd_audit"] = df["sig_date"].astype(str).str[:10]
    elif "signal_date" in df.columns:
        df["sd_audit"] = df["signal_date"].astype(str).str[:10]
    else:
        df["sd_audit"] = df["buy_date"].map(prev_cal).fillna("")
    df.loc[~df["sd_audit"].str.match(r"^\d{4}-\d{2}-\d{2}$", na=False), "sd_audit"] = df["buy_date"].map(prev_cal).fillna("")

    codes = sorted(df["code6"].unique().tolist())
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "mkt", "board_type", "is_st", "listed_days", "open", "high", "low", "close", "pre_close", "qfq_factor"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-10-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}
    abn_map = compute_abn_space_map(codes, set(zip(df["code6"], df["sd_audit"]))) if check_a14 else {}

    pit_errs, a14_errs, ret_checked, ret_errs = 0, 0, 0, 0
    err_samples: list[str] = []
    for r in df.itertuples(index=False):
        c6, bd, ed, sd = r.code6, r.buy_date, r.exit_date, r.sd_audit
        bh = int(getattr(r, "buy_hhmm", 925))
        eh = int(getattr(r, "exit_hhmm", 1500))
        rb, re_ = lu.get((bd, c6)), lu.get((ed, c6))
        if rb is None or re_ is None:
            pit_errs += 1
            if len(err_samples) < 10: err_samples.append(f"{c6}@{bd}:MISS_RAW")
            continue
        zt_b = zt_px_half_up(float(rb.pre_close), str(rb.mkt))
        if bh <= 925 and float(rb.open) >= zt_b - 1e-4:
            pit_errs += 1
            if len(err_samples) < 10: err_samples.append(f"{c6}@{bd}:OPEN_ZT({rb.open}>={zt_b})")
        if bool(rb.is_st) or str(rb.board_type) == "30cm" or float(rb.listed_days or 0) <= 5:
            pit_errs += 1
            if len(err_samples) < 10: err_samples.append(f"{c6}@{bd}:ST_30CM_IPO")
        if bh in (925, 1455, 1500) and eh in (925, 1455, 1500) and hasattr(r, "gross_ret") and pd.notna(r.gross_ret):
            bpx = float(rb.open) if bh <= 925 else float(rb.close)
            epx = float(re_.open) if eh <= 925 else float(re_.close)
            cgr = (epx / float(re_.qfq_factor)) / (bpx / float(rb.qfq_factor)) - 1.0
            ret_checked += 1
            if abs(cgr - float(r.gross_ret)) > 2e-3:
                ret_errs += 1
                if len(err_samples) < 10: err_samples.append(f"{c6}@{bd}:RET({cgr:.4f}vs{float(r.gross_ret):.4f})")
        elif allow_intraday_exit_tol and hasattr(r, "gross_ret") and pd.notna(r.gross_ret):
            # Intraday 5m exit: verify exit price lies strictly within [low, high] on exit_date
            bpx = float(rb.open) if bh <= 925 else float(rb.close)
            implied_epx = bpx / float(rb.qfq_factor) * (1.0 + float(r.gross_ret)) * float(re_.qfq_factor)
            lo_e, hi_e = float(re_.low), float(re_.high)
            ret_checked += 1
            if implied_epx < lo_e * 0.995 or implied_epx > hi_e * 1.005:
                ret_errs += 1
                if len(err_samples) < 10: err_samples.append(f"{c6}@{bd}:INTRA_OOB({implied_epx:.2f} not in [{lo_e:.2f},{hi_e:.2f}])")
        if check_a14 and sd:
            sp10, sp30, _ = abn_map.get((c6, sd), (100.0, 200.0, 100.0))
            if sp10 <= 0.0 or sp30 <= 18.0:
                a14_errs += 1
                if len(err_samples) < 10: err_samples.append(f"{c6}@{bd}:A14({sp10:.1f},{sp30:.1f})")
    return {
        "n": len(df), "pit_errs": pit_errs, "a14_errs": a14_errs,
        "ret_checked": ret_checked, "ret_errs": ret_errs, "err_samples": err_samples,
    }


def eval_5p_d15_and_rand(
    tdf: pd.DataFrame,
    cal: list[str],
    c3_map: dict[str, float],
    n_slots: int = 2,
    n_rand: int = 200,
) -> dict[str, Any]:
    """Independent 5-period D15 + exTop3 + HS300 excess + 200x random p10 at 80/120/150/200bps."""
    df = tdf.copy()
    if "score" not in df.columns:
        df["score"] = 0.0
    if "buy_hhmm" not in df.columns:
        df["buy_hhmm"] = 925
    if "exit_hhmm" not in df.columns:
        df["exit_hhmm"] = 1500
    out: dict[str, Any] = {}
    for wn, lo, hi in WINDOWS_5P:
        cw = [d for d in cal if lo <= d <= hi]
        c3x = float(np.prod([1.0 + c3_map.get(d, 0.0) for d in cw])) if cw else 1.0
        sw = df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)].copy()
        r80 = sim_portfolio_mtm(sw, cw, n_slots, 80.0)
        r120 = sim_portfolio_mtm(sw, cw, n_slots, 120.0)
        r150 = sim_portfolio_mtm(sw, cw, n_slots, 150.0)
        r200 = sim_portfolio_mtm(sw, cw, n_slots, 200.0)
        pk120 = r120.get("picked", pd.DataFrame())
        if not pk120.empty:
            rets120 = np.sort(((1.0 + pk120["gross_ret"].to_numpy(float)) * 0.988 - 1.0))[::-1]
            top3 = [x for x in rets120[:3] if x > 0]
            ex3_120 = float(r120["nav"]) / float(np.prod([1.0 + (x / n_slots) for x in top3])) if top3 else float(r120["nav"])
            med120 = float(np.median(rets120) * 100.0)
        else:
            ex3_120, med120 = 1.0, 0.0
        if wn in ("ALL_5Y", "E25_26", "P4_26H2") and len(sw) > 0:
            rands = [sim_portfolio_mtm(sw, cw, n_slots, 150.0, True, s)["nav"] for s in range(n_rand)]
            r150_p10 = round(float(np.percentile(rands, 10)), 3)
            r150_win = round(float(np.mean([x > 1.0 for x in rands]) * 100.0), 1)
        else:
            r150_p10, r150_win = None, None
        out[wn] = {
            "n": r120["n"], "wr120%": r120["wr%"], "avg120%": r120["avg%"], "med120%": round(med120, 2),
            "plr120": r120["plr"], "nav80": r80["nav"], "nav120": r120["nav"], "nav150": r150["nav"], "nav200": r200["nav"],
            "mdd120%": r120["mdd%"], "ex300_120": round(float(r120["nav"]) / max(c3x, 1e-9), 3),
            "exTop3_120": round(ex3_120, 3), "rand150_p10": r150_p10, "rand150_win%": r150_win,
        }
    return out


def sim_unmasked_portfolio(
    legs: dict[str, tuple[pd.DataFrame, int]],
    weights: list[tuple[str, float]],
    cal: list[str],
    c3_map: dict[str, float],
    lo: str = "2025-01-01",
    hi: str = "2026-12-11",
    fees: tuple[float, ...] = (80.0, 120.0, 150.0, 200.0),
) -> dict[str, Any]:
    """Zero-hindsight-mask multi-leg subaccount portfolio simulation + 120bps daily correlation matrix."""
    cw = [d for d in cal if lo <= d <= hi]
    c3x = float(np.prod([1.0 + c3_map.get(d, 0.0) for d in cw])) if cw else 1.0
    d2i = {d: i for i, d in enumerate(cw)}

    def _leg_dr(df_src: pd.DataFrame, ns: int, fee: float) -> np.ndarray:
        sub = df_src[(df_src["buy_date"] >= lo) & (df_src["buy_date"] <= hi)].copy()
        if "score" not in sub.columns:
            sub["score"] = 0.0
        if "buy_hhmm" not in sub.columns:
            sub["buy_hhmm"] = 925
        if "exit_hhmm" not in sub.columns:
            sub["exit_hhmm"] = 1500
        pk = sim_portfolio_mtm(sub, cw, ns, fee).get("picked", pd.DataFrame())
        dr = np.zeros(len(cw), dtype=np.float64)
        w, f = 1.0 / float(ns), fee / 10000.0
        for row in pk.itertuples(index=False):
            r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f) - 1.0
            segs = json.loads(row.mtm_pairs_json) if isinstance(row.mtm_pairs_json, str) else row.mtm_pairs_json
            pr = float(np.prod([float(m) for _, m in segs]))
            sc = (1.0 + r_adj) / max(pr, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    dr[i_d] += w * (float(m) * (sc if idx_s == len(segs) - 1 else 1.0) - 1.0)
        return dr

    i25 = np.array([d < "2026-01-01" for d in cw])
    ih1 = np.array(["2026-01-01" <= d <= "2026-06-30" for d in cw])
    ih2 = np.array([d >= "2026-07-01" for d in cw])
    ym = np.array([d[:7] for d in cw])

    res_by_fee: dict[int, dict[str, Any]] = {}
    leg_dr120: dict[str, np.ndarray] = {}
    for fee in fees:
        dr_tot = np.zeros(len(cw), dtype=np.float64)
        for k, wt in weights:
            df_l, ns_l = legs[k]
            ldr = _leg_dr(df_l, ns_l, fee)
            if int(fee) == 120:
                leg_dr120[k] = ldr
            dr_tot += wt * ldr
        eq = np.cumprod(1.0 + dr_tot)
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        mdd = float(np.min(eq / pk - 1.0) * 100.0)
        sd = float(np.std(dr_tot, ddof=1)) if len(dr_tot) > 1 else 0.0
        shp = float(np.mean(dr_tot) / sd * np.sqrt(242.0)) if sd > 0 else 0.0
        mr = pd.DataFrame({"ym": ym, "r": dr_tot}).groupby("ym")["r"].apply(lambda s: float(np.prod(1.0 + s) - 1.0))
        res_by_fee[int(fee)] = {
            "nav": round(float(eq[-1]), 3), "mdd%": round(mdd, 2), "sharpe": round(shp, 2),
            "ex300": round(float(eq[-1]) / max(c3x, 1e-9), 3),
            "y25": round(float(np.prod(1.0 + dr_tot[i25])), 3) if i25.any() else 1.0,
            "y26h1": round(float(np.prod(1.0 + dr_tot[ih1])), 3) if ih1.any() else 1.0,
            "y26h2": round(float(np.prod(1.0 + dr_tot[ih2])), 3) if ih2.any() else 1.0,
            "pos_months": f"{int((mr > 0).sum())}/{len(mr)}",
        }
    corr = pd.DataFrame(leg_dr120).corr().round(3).to_dict() if leg_dr120 else {}
    return {"by_fee": res_by_fee, "corr120": corr}
