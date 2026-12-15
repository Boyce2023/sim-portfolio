#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_buy_sell_matrix.py — Path anatomy + Full Buy x Sell 5m matrix (80/120bps, D15)."""
from __future__ import annotations

import gc, json, os, sys, time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_abn10d_t1_timing_and_line_20261215"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"

sys.path.insert(0, str(OUT_DIR))
import lib_5m_sim as l5  # noqa: E402

EPOCHS = [
    ("2021-2024", "2021-02-01", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("2026_OOS", "2026-01-01", "2026-12-14"),
    ("2026_H2", "2026-07-01", "2026-12-14"),
    ("2026_10p", "2026-10-01", "2026-12-14"),
    ("2025-2026", "2025-01-01", "2026-12-14"),
    ("5Y_ALL", "2021-02-01", "2026-12-14"),
]

SELL_RULES = [
    # Pure time rules
    "T_D1_0925",
    "T_D1_0945",
    "T_D1_1000",
    "T_D1_1030",
    "T_D1_1030_vwap",
    "T_D1_1030_vwap_hard",
    "T_D1_1345_all",
    "T_D1_1345_notzt",
    "T_D1_1455_notzt",
    "T_D1_1500_hard",
    "T_D2_0925",
    "T_D2_1455",
    # Anomaly line limit-sell + fallback rules
    "L_px93_fb_1030vwap",
    "L_px93_fb_1345",
    "L_px93_fb_1455notzt",
    "L_px93_fb_1455hard",
    "L_px95_fb_1030vwap",
    "L_px95_fb_1345",
    "L_px95_fb_1455notzt",
    "L_px95_fb_1455hard",
    "L_px97_fb_1030vwap",
    "L_px97_fb_1345",
    "L_px97_fb_1455notzt",
    "L_px97_fb_1455hard",
    "L_px99_fb_1455notzt",
    "L_px99_fb_1455hard",
    "L10_px95_fb_1455notzt",
]


def _run_path_anatomy(cand: pd.DataFrame) -> pd.DataFrame:
    df = cand[cand["clean_a14"] & cand["d1_close"].notna()].copy()
    df["d0_o2c"] = (df["close"] / df["open"] - 1.0) * 100.0
    df["d1_c2o"] = ((df["d1_open"] / df["d1_qfq_factor"]) / (df["close"] / df["qfq_factor"]) - 1.0) * 100.0
    df["d1_c2h"] = ((df["d1_high"] / df["d1_qfq_factor"]) / (df["close"] / df["qfq_factor"]) - 1.0) * 100.0
    df["d1_c2c"] = ((df["d1_close"] / df["d1_qfq_factor"]) / (df["close"] / df["qfq_factor"]) - 1.0) * 100.0
    df["d2_c2c"] = np.where(df["d2_close"].notna(), ((df["d2_close"] / df["d2_qfq_factor"]) / (df["d1_close"] / df["d1_qfq_factor"]) - 1.0) * 100.0, np.nan)
    df["d3_c2c"] = np.where(df["d3_close"].notna(), ((df["d3_close"] / df["d3_qfq_factor"]) / (df["d2_close"] / df["d2_qfq_factor"]) - 1.0) * 100.0, np.nan)

    rows = []
    pools = [
        ("5bp_sp10", (df["t1_streak"] >= 5) & (df["t1_sp10"] <= 10.0)),
        ("5bp_sp12", (df["t1_streak"] >= 5) & (df["t1_sp10"] <= 12.0)),
        ("4bp_sp12", (df["t1_streak"] >= 4) & (df["t1_sp10"] <= 12.0)),
    ]
    splits = [
        ("ALL_buy0925", lambda d: d["buyable_0925"]),
        ("PostHoc_D0_Seal_buy0925", lambda d: d["buyable_0925"] & d["is_zt"]),
        ("PostHoc_D0_Break_buy0925", lambda d: d["buyable_0925"] & (~d["is_zt"])),
        ("PostHoc_D0_Break_ALL", lambda d: ~d["is_zt"]),
    ]
    for p_nm, pm in pools:
        dp = df[pm]
        for sp_nm, sp_fn in splits:
            ds = dp[sp_fn(dp)]
            for ep_nm, lo, hi in EPOCHS:
                de = ds[(ds["date"] >= lo) & (ds["date"] <= hi)]
                if de.empty:
                    continue
                rows.append({
                    "pool": p_nm, "split": sp_nm, "epoch": ep_nm, "n": int(len(de)),
                    "d0_seal_rate%": round(float(de["is_zt"].mean() * 100.0), 1),
                    "d0_o2c_avg%": round(float(de["d0_o2c"].mean()), 2),
                    "d1_c2o_avg%": round(float(de["d1_c2o"].mean()), 2),
                    "d1_c2h_avg%": round(float(de["d1_c2h"].mean()), 2),
                    "d1_c2c_avg%": round(float(de["d1_c2c"].mean()), 2),
                    "d1_c2c_wr%": round(float((de["d1_c2c"] > 0).mean() * 100.0), 1),
                    "d2_c2c_avg%": round(float(de["d2_c2c"].dropna().mean()), 2) if de["d2_c2c"].notna().any() else np.nan,
                    "d3_c2c_avg%": round(float(de["d3_c2c"].dropna().mean()), 2) if de["d3_c2c"].notna().any() else np.nan,
                })
    return pd.DataFrame(rows)


def _get_buy_specs() -> list[tuple[str, int, str, Callable[[pd.DataFrame], pd.Series]]]:
    """Return (buy_id, buy_hhmm, px_col, mask_fn) — ALL strictly zero future leak."""
    return [
        # Buy 1: D0 09:25
        ("B1_0925_ALL", 925, "exec_0925", lambda d: d["buyable_0925"]),
        ("B1_0925_open_lt_m3", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["open_ret"] < -0.03)),
        ("B1_0925_open_m3_p2", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["open_ret"] >= -0.03) & (d["open_ret"] <= 0.02)),
        ("B1_0925_open_p2_p55", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["open_ret"] > 0.02) & (d["open_ret"] <= 0.055)),
        ("B1_0925_open_p55_p95", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["open_ret"] > 0.055) & (d["open_ret"] < 0.095)),
        ("B1_0925_open_le_p55", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["open_ret"] <= 0.055)),
        ("B1_0925_room100_ge5", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["room_100_0925"] >= 0.05)),
        ("B1_0925_room100_lt5", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["room_100_0925"] < 0.05)),
        ("B1_0925_sp10_lt5", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["t1_sp10"] < 5.0)),
        ("B1_0925_sp10_ge5", 925, "exec_0925", lambda d: d["buyable_0925"] & (d["t1_sp10"] >= 5.0)),
        # Buy 2: D0 10:30 / 13:30
        ("B2_1030_ALL", 1035, "exec_1030", lambda d: d["buyable_0925"] & d["buyable_1030"]),
        ("B2_1030_AboveVWAP_Red", 1035, "exec_1030", lambda d: d["buyable_0925"] & d["buyable_1030"] & d["above_vwap_1030"] & (d["pct_1030"] > 0.0)),
        ("B2_1030_AboveVWAP", 1035, "exec_1030", lambda d: d["buyable_0925"] & d["buyable_1030"] & d["above_vwap_1030"]),
        ("B2_1030_UnderVWAP", 1035, "exec_1030", lambda d: d["buyable_0925"] & d["buyable_1030"] & (~d["above_vwap_1030"])),
        ("B2_1030_Underwater_Hold", 1035, "exec_1030", lambda d: d["buyable_0925"] & d["buyable_1030"] & (d["pct_1030"] <= 0.0) & d["above_vwap_1030"]),
        ("B2_1030_Underwater_ALL", 1035, "exec_1030", lambda d: d["buyable_0925"] & d["buyable_1030"] & (d["pct_1030"] <= 0.0)),
        ("B2_1330_ALL", 1335, "exec_1330", lambda d: d["buyable_0925"] & d["buyable_1330"]),
        ("B2_1330_AboveVWAP_Red", 1335, "exec_1330", lambda d: d["buyable_0925"] & d["buyable_1330"] & d["above_vwap_1330"] & (d["pct_1330"] > 0.0)),
        ("B2_1330_Underwater_ALL", 1335, "exec_1330", lambda d: d["buyable_0925"] & d["buyable_1330"] & (d["pct_1330"] <= 0.0)),
        # Buy 3: D0 14:55 / 14:50 tail active control
        ("B3_1455_Ctrl_ALL", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"]),
        ("B3_1455_InclYizi_Ctrl", 1500, "exec_1455", lambda d: d["buyable_1455"] & d["under_px100_1455"]),
        ("B3_1455_NoCtrlFilter", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"]),
        ("B3_1455_Ctrl_Red", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (d["pct_1455"] > 0.0)),
        ("B3_1455_Ctrl_Red0_8", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (d["pct_1455"] > 0.0) & (d["pct_1455"] <= 0.08)),
        ("B3_1455_Ctrl_Yang", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & d["is_yang_1455"]),
        ("B3_1455_Ctrl_SmallGreen", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (d["pct_1455"] >= -0.05) & (d["pct_1455"] <= 0.0)),
        ("B3_1455_Ctrl_NoTouchZT", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (~d["touched_zt_1455"])),
        ("B3_1455_Ctrl_TouchedZT", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & d["touched_zt_1455"]),
        ("B3_1455_Ctrl_Amt5y", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (d["amt_1455_yi"] >= 5.0)),
        ("B3_1455_Ctrl_Amt8y", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (d["amt_1455_yi"] >= 8.0)),
        ("B3_1455_Ctrl_AboveVWAP", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & d["above_vwap_1455"]),
        ("B3_1455_Ctrl_T1Amt13T", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (d["t1_mkt_amt_t"] >= 1.3)),
        ("B3_1455_Ctrl_Red_Amt5y", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & (d["pct_1455"] > 0.0) & (d["amt_1455_yi"] >= 5.0)),
        ("B3_1455_Ctrl_Yang_Amt5y", 1500, "exec_1455", lambda d: d["buyable_0925"] & d["buyable_1455"] & d["under_px100_1455"] & d["is_yang_1455"] & (d["amt_1455_yi"] >= 5.0)),
        ("B3_1450_Ctrl_ALL", 1455, "exec_1450", lambda d: d["buyable_0925"] & d["buyable_1450"] & d["under_px100_1450"]),
    ]


def _eval_d15_trades(
    df_tr: pd.DataFrame, cal: list[str], c3_px: dict[str, float],
    lo: str, hi: str, fee_bps: float,
) -> dict[str, Any]:
    sub = df_tr[(df_tr["date"] >= lo) & (df_tr["date"] <= hi) & df_tr["ok"]].copy()
    if sub.empty:
        return {"n": 0, "days": 0, "wr%": np.nan, "avg%": np.nan, "med%": np.nan, "ex1_avg%": np.nan, "bl7%": np.nan, "plr": np.nan, "dew%": np.nan, "slot_n": 0, "nav": 1.0, "mdd%": 0.0, "c300": 1.0, "ex300_pp": 0.0}
    fee = fee_bps / 10000.0
    sub["nr"] = (1.0 + sub["gross_ret"].to_numpy(float)) * (1.0 - fee) - 1.0
    r = sub["nr"].to_numpy(float)
    w, l = r[r > 0.0], r[r <= 0.0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-12 else (99.0 if len(w) else 0.0)
    ex1 = np.delete(r, int(np.argmax(r))) if len(r) > 1 else r
    dew = float(sub.groupby("date")["nr"].mean().mean() * 100.0)

    # 1-slot sequential compounding with exact daily MTM
    cal_w = [d for d in cal if lo <= d <= hi]
    d2i = {d: i for i, d in enumerate(cal_w)}
    day_mult = np.ones(len(cal_w), dtype=np.float64)
    sub_s = sub.sort_values(["date", "t1_amt_yi", "code6"], ascending=[True, False, True], kind="mergesort")
    taken = []
    cur_ed, cur_eh = "", 0
    for tr in sub_s.itertuples(index=False):
        if (not cur_ed) or (tr.date > cur_ed) or (tr.date == cur_ed and int(tr.buy_hhmm) > cur_eh):
            taken.append(tr)
            cur_ed, cur_eh = str(tr.exit_date)[:10], int(tr.exit_hhmm)
            ek = int(tr.exit_k)
            prev_adj = float(tr.buy_px) / float(tr.qfq_factor)
            for k in range(0, ek + 1):
                dk = str(tr.date if k == 0 else getattr(tr, f"d{k}_date"))[:10]
                if k < ek:
                    cl_k = float(tr.close if k == 0 else getattr(tr, f"d{k}_close"))
                    qf_k = float(tr.qfq_factor if k == 0 else getattr(tr, f"d{k}_qfq_factor"))
                    cur_adj = cl_k / qf_k
                    m = cur_adj / prev_adj
                    prev_adj = cur_adj
                else:
                    m = ((1.0 + float(tr.gross_ret)) * (float(tr.buy_px) / float(tr.qfq_factor)) * (1.0 - fee)) / prev_adj
                ti = d2i.get(dk)
                if ti is not None:
                    day_mult[ti] *= m
    eq = np.cumprod(day_mult)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    nav = float(eq[-1]) if len(eq) else 1.0
    mdd = float(np.min(eq / pk - 1.0) * 100.0) if len(eq) else 0.0
    p0_idx = max(0, cal.index(cal_w[0]) - 1) if cal_w and cal_w[0] in cal else 0
    p0 = cal[p0_idx]
    c3 = (c3_px[cal_w[-1]] / c3_px[p0]) if (cal_w and p0 in c3_px and cal_w[-1] in c3_px and c3_px[p0] > 0) else 1.0
    return {
        "n": int(len(r)), "days": int(sub["date"].nunique()),
        "wr%": round(float((r > 0.0).mean() * 100.0), 1),
        "avg%": round(float(r.mean() * 100.0), 2),
        "med%": round(float(np.median(r) * 100.0), 2),
        "ex1_avg%": round(float(ex1.mean() * 100.0), 2),
        "bl7%": round(float((r <= -0.07).mean() * 100.0), 1),
        "plr": round(plr, 2), "dew%": round(dew, 2),
        "slot_n": int(len(taken)),
        "nav": round(nav, 4), "mdd%": round(mdd, 2),
        "c300": round(c3, 4), "ex300_pp": round((nav - c3) * 100.0, 2),
    }


def main() -> None:
    t0 = time.time()
    cand = pd.read_parquet(OUT_DIR / "cand_master.parquet")
    m5_df = pd.read_parquet(OUT_DIR / "_cache_5m_pool.parquet")
    lu_5m = l5.build_5m_lookup(m5_df)
    del m5_df
    gc.collect()

    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    c3_px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw["sh000300"].items()}
    cal = sorted(d for d in c3_px if "2021-01-04" <= d <= "2026-12-14")

    # 1. Path anatomy
    anat = _run_path_anatomy(cand)
    anat.to_csv(OUT_DIR / "path_anatomy.csv", index=False)
    print(f"[Path Anatomy] {len(anat)} rows written", flush=True)

    # 2. Extract D0 causal 5m features once
    d0_feats = [l5.extract_d0_causal_features(r._asdict() if hasattr(r, "_asdict") else r, lu_5m.get((str(r.date)[:10], str(r.code6).zfill(6)))) for r in cand.itertuples(index=False)]
    feat_df = pd.DataFrame(d0_feats)
    for col in feat_df.columns:
        cand[col] = feat_df[col].to_numpy()
    cand.to_parquet(OUT_DIR / "cand_enriched.parquet", index=False)

    # 3. Precompute sell outcomes for each unique px_col x sell_rule across all clean_a14 rows
    clean = cand[cand["clean_a14"]].copy().reset_index(drop=True)
    clean_recs = clean.to_dict("records")
    px_cols = ("exec_0925", "exec_1030", "exec_1330", "exec_1450", "exec_1455")
    sell_cache: dict[tuple[str, str], pd.DataFrame] = {}
    for pxc in px_cols:
        for s_rule in SELL_RULES:
            res_rows = []
            for r in clean_recs:
                bpx = float(r.get(pxc, np.nan) or np.nan)
                out = l5.sim_sell_rule(r, lu_5m, bpx, s_rule, strict_through=False)
                out["buy_px"] = bpx
                res_rows.append(out)
            sell_cache[(pxc, s_rule)] = pd.DataFrame(res_rows)
    print(f"[Sell Cache] {len(sell_cache)} (px_col x sell_rule) grids computed in {time.time()-t0:.1f}s", flush=True)

    # 4. Evaluate Pool x BuyFilter x SellRule x Epoch
    pools = [
        ("5bp_sp10", (clean["t1_streak"] >= 5) & (clean["t1_sp10"] <= 10.0)),
        ("5bp_sp12", (clean["t1_streak"] >= 5) & (clean["t1_sp10"] <= 12.0)),
        ("4bp_sp10", (clean["t1_streak"] >= 4) & (clean["t1_sp10"] <= 10.0)),
        ("4bp_sp12", (clean["t1_streak"] >= 4) & (clean["t1_sp10"] <= 12.0)),
        ("4b_only_sp12", (clean["t1_streak"] == 4) & (clean["t1_sp10"] <= 12.0)),
    ]
    buy_specs = _get_buy_specs()
    # Precompute buy masks
    mat_rows = []
    for p_nm, pm in pools:
        for b_id, b_hhmm, pxc, b_fn in buy_specs:
            bm = pm & b_fn(clean).fillna(False)
            if bm.sum() == 0:
                continue
            base_cols = clean.loc[bm, ["date", "code6", "name", "t1_amt_yi", "qfq_factor", "close", "d1_date", "d1_close", "d1_qfq_factor", "d2_date", "d2_close", "d2_qfq_factor", "d3_date", "d3_close", "d3_qfq_factor", "d4_date", "d4_close", "d4_qfq_factor", "d5_date", "d5_close", "d5_qfq_factor"]].copy()
            base_cols["buy_hhmm"] = b_hhmm
            for s_rule in SELL_RULES:
                sc = sell_cache[(pxc, s_rule)].loc[bm]
                df_tr = pd.concat([base_cols, sc[["ok", "gross_ret", "exit_k", "exit_date", "exit_hhmm", "tag", "buy_px"]]], axis=1)
                n_all = int(df_tr["ok"].sum())
                hit_line_pct = round(float(df_tr.loc[df_tr["ok"], "tag"].astype(str).str.contains("_PX").mean() * 100.0), 1) if n_all else 0.0
                for ep_nm, lo, hi in EPOCHS:
                    m80 = _eval_d15_trades(df_tr, cal, c3_px, lo, hi, 80.0)
                    m120 = _eval_d15_trades(df_tr, cal, c3_px, lo, hi, 120.0)
                    mat_rows.append({
                        "pool": p_nm, "buy_id": b_id, "sell_rule": s_rule, "epoch": ep_nm,
                        "hit_line%": hit_line_pct,
                        "n": m80["n"], "days": m80["days"],
                        "wr80%": m80["wr%"], "avg80%": m80["avg%"], "med80%": m80["med%"], "ex1_80%": m80["ex1_avg%"],
                        "bl7_80%": m80["bl7%"], "plr80": m80["plr"], "dew80%": m80["dew%"],
                        "slot_n": m80["slot_n"], "nav80x": m80["nav"], "mdd80%": m80["mdd%"],
                        "c300x": m80["c300"], "ex300_80pp": m80["ex300_pp"],
                        "wr120%": m120["wr%"], "avg120%": m120["avg%"], "nav120x": m120["nav"], "mdd120%": m120["mdd%"], "ex300_120pp": m120["ex300_pp"],
                    })

    mat_df = pd.DataFrame(mat_rows)
    mat_df.to_parquet(OUT_DIR / "buy_sell_matrix_full.parquet", index=False)
    mat_df[mat_df["pool"] == "5bp_sp10"].to_csv(OUT_DIR / "buy_sell_matrix_5bp_sp10.csv", index=False)
    mat_df[mat_df["pool"] == "5bp_sp12"].to_csv(OUT_DIR / "buy_sell_matrix_5bp_sp12.csv", index=False)
    print(f"[Step1 DONE] {len(mat_df):,} matrix rows saved in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
