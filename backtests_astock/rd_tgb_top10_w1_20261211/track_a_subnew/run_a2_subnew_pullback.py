#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_a2_subnew_pullback.py — Track A2 (d6..60 Shrink-Volume Deep Pullback 09:25 PIT, 2021-2026)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _subnew_data as sd  # noqa: E402
import _subnew_eval as se  # noqa: E402

A2_EPOCHS = [
    ("2021_2023_IS", "2021-01-04", "2023-12-31"),
    ("2024_2025_VAL", "2024-01-01", "2025-12-31"),
    ("2026_OOS", "2026-01-01", "2026-12-09"),
    ("2021_2024", "2021-01-04", "2024-12-31"),
    ("2025_ONLY", "2025-01-01", "2025-12-31"),
    ("ALL_21_26", "2021-01-04", "2026-12-09"),
]
EX_MODES = ("N1O", "N1C", "N2C", "N3C", "N1_cut_N2C", "N1_cut_N3C", "N1_cut_MA5")


def _precompute_all_exits(
    pool: pd.DataFrame, arrays: dict[str, dict[str, Any]], fee: float
) -> dict[str, pd.DataFrame]:
    """Simulate all exit modes once across the entire buyable d6..60 pool."""
    recs: dict[str, list[dict[str, Any]]] = {m: [] for m in EX_MODES}
    for r in pool.itertuples(index=False):
        dc = arrays.get(r.code6)
        if dc is None or r.date not in dc["d2i"]:
            continue
        res = se.sim_trade_exits(dc, r.date, fee=fee, modes=EX_MODES)
        if "N1C" not in res:
            continue
        base = {
            "row_id": int(r.row_id), "buy_date": r.date, "code6": r.code6,
            "name": r.name, "mkt": r.mkt, "tie_rank": float(r.tie_rank),
        }
        for m, ex in res.items():
            recs[m].append({**base, **ex})
    return {m: pd.DataFrame(v) for m, v in recs.items()}


def _fast_ew_scan(
    mask: np.ndarray, ex_df: pd.DataFrame, cal: list[str], hs300: dict[str, float]
) -> dict[str, Any]:
    """Fast Daily-EW and signal stats across A2 epochs from precomputed exits."""
    sub = ex_df[mask]
    if sub.empty:
        return {"n": 0}
    ew = sub.groupby("buy_date")["net_ret"].mean()
    out: dict[str, Any] = {"n": int(len(sub)), "n_days": int(len(ew))}
    for ep, lo, hi in A2_EPOCHS:
        s_ep = sub[(sub["buy_date"] >= lo) & (sub["buy_date"] <= hi)]
        ew_ep = ew[(ew.index >= lo) & (ew.index <= hi)]
        cal_ep = [d for d in cal if lo <= d <= hi]
        c3_x = float(np.prod([1.0 + hs300.get(d, 0.0) for d in cal_ep])) if cal_ep else 1.0
        nav = float(np.prod(1.0 + ew_ep.to_numpy(float))) if not ew_ep.empty else 1.0
        out[ep] = {
            "n": int(len(s_ep)), "nd": int(len(ew_ep)),
            "sig_avg%": round(float(s_ep["net_ret"].mean() * 100.0), 2) if not s_ep.empty else None,
            "wr%": round(float((s_ep["net_ret"] > 0).mean() * 100.0), 1) if not s_ep.empty else None,
            "day_avg%": round(float(ew_ep.mean() * 100.0), 2) if not ew_ep.empty else None,
            "ew_nav": round(nav, 4), "c300": round(c3_x, 4),
            "ex_pp": round((nav - c3_x) * 100.0, 2),
        }
    return out


def _build_grid_masks(p: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    d = p["listed_days"].to_numpy()
    m20 = (p["mkt"] == "20cm").to_numpy()
    m10 = p["mkt"].isin(["SH10", "SZ10"]).to_numpy()
    amt = p["t1_amt_yi"].fillna(0.0).to_numpy()
    rk = p["t1_amt_pct_rk"].fillna(0.0).to_numpy()
    dd20 = p["t1_dd_from_20d_high"].fillna(0.0).to_numpy()
    ddpk = p["t1_dd_from_peak"].fillna(0.0).to_numpy()
    r20 = (p["t1_amt_yi"] / p["t1_amt_20d_mean"].replace(0, np.nan)).fillna(99.0).to_numpy()
    r5 = (p["t1_amt_yi"] / p["t1_amt_5d_mean"].replace(0, np.nan)).fillna(99.0).to_numpy()
    opr = p["open_ret"].fillna(0.0).to_numpy()
    clean = (~p["t1_zdjk_active"].fillna(False).to_numpy()) & (p["t1_reg_letter_10d"].fillna(0).to_numpy() == 0) & (~p["t1_tox_90d"].fillna(False).to_numpy())
    no_zt = ~p["t1_is_zt"].fillna(False).to_numpy()
    zt20_0 = p["t1_zt_cnt_20d"].fillna(0).to_numpy() == 0
    neg_t1 = p["t1_ret"].fillna(0.0).to_numpy() < 0.0

    d6_60 = (d >= 6) & (d <= 60)
    d6_30 = (d >= 6) & (d <= 30)
    d31_60 = (d >= 31) & (d <= 60)
    specs: list[tuple[str, np.ndarray]] = [
        ("BASE_d6_60_ALL", d6_60),
        ("BASE_d6_30", d6_30),
        ("BASE_d31_60", d31_60),
        ("BASE_20cm", d6_60 & m20),
        ("BASE_10cm", d6_60 & m10),
        ("BASE_clean", d6_60 & clean),
        # Single-factor ladders
        ("F_amt3", d6_60 & (amt >= 3.0)), ("F_amt5", d6_60 & (amt >= 5.0)),
        ("F_amt8", d6_60 & (amt >= 8.0)), ("F_amt10", d6_60 & (amt >= 10.0)),
        ("F_rk85", d6_60 & (rk >= 0.85)), ("F_rk90", d6_60 & (rk >= 0.90)), ("F_rk93", d6_60 & (rk >= 0.93)),
        ("F_dd15", d6_60 & (dd20 <= -0.15)), ("F_dd20", d6_60 & (dd20 <= -0.20)),
        ("F_dd25", d6_60 & (dd20 <= -0.25)), ("F_dd30", d6_60 & (dd20 <= -0.30)),
        ("F_ddpk25", d6_60 & (ddpk <= -0.25)), ("F_ddpk35", d6_60 & (ddpk <= -0.35)),
        ("F_r20_90", d6_60 & (r20 <= 0.90)), ("F_r20_80", d6_60 & (r20 <= 0.80)),
        ("F_r20_70", d6_60 & (r20 <= 0.70)), ("F_r20_55", d6_60 & (r20 <= 0.55)),
        ("F_r5_75", d6_60 & (r5 <= 0.75)),
        ("F_open_m3_p2", d6_60 & (opr >= -0.03) & (opr <= 0.02)),
        ("F_open_m5_0", d6_60 & (opr >= -0.05) & (opr <= 0.0)),
        ("F_open_0_p3", d6_60 & (opr >= 0.0) & (opr <= 0.03)),
        ("F_open_m5_m1", d6_60 & (opr >= -0.05) & (opr <= -0.01)),
    ]

    liq_opts = [("a3", amt >= 3.0), ("a5", amt >= 5.0), ("a8", amt >= 8.0), ("a10", amt >= 10.0), ("rk90", rk >= 0.90), ("rk93", rk >= 0.93)]
    dd_opts = [("dd15", dd20 <= -0.15), ("dd20", dd20 <= -0.20), ("dd25", dd20 <= -0.25), ("dd30", dd20 <= -0.30)]
    sh_opts = [("r70", r20 <= 0.70), ("r80", r20 <= 0.80), ("r90", r20 <= 0.90), ("r5_75", r5 <= 0.75)]
    op_opts = [("allO", np.ones(len(p), bool)), ("om3p2", (opr >= -0.03) & (opr <= 0.02)), ("om5_0", (opr >= -0.05) & (opr <= 0.0)), ("o0p3", (opr >= 0.0) & (opr <= 0.03))]
    bd_opts = [("ALL", np.ones(len(p), bool)), ("20cm", m20), ("10cm", m10)]

    for ln, lm in liq_opts:
        for dn, dm in dd_opts:
            for sn, sm in sh_opts:
                for bn, bm in bd_opts:
                    specs.append((f"G_{ln}_{dn}_{sn}_{bn}", d6_60 & lm & dm & sm & bm))

    # Open window & day-bucket & clean/no-zt variants on core shrink-pullback archetypes
    core_bases = [
        ("a5_dd20_r70", d6_60 & (amt >= 5.0) & (dd20 <= -0.20) & (r20 <= 0.70)),
        ("a5_dd25_r70", d6_60 & (amt >= 5.0) & (dd20 <= -0.25) & (r20 <= 0.70)),
        ("a8_dd20_r80", d6_60 & (amt >= 8.0) & (dd20 <= -0.20) & (r20 <= 0.80)),
        ("a8_dd25_r70", d6_60 & (amt >= 8.0) & (dd20 <= -0.25) & (r20 <= 0.70)),
        ("a10_dd20_r70", d6_60 & (amt >= 10.0) & (dd20 <= -0.20) & (r20 <= 0.70)),
        ("rk90_dd20_r70", d6_60 & (rk >= 0.90) & (dd20 <= -0.20) & (r20 <= 0.70)),
        ("rk90_dd25_r80", d6_60 & (rk >= 0.90) & (dd20 <= -0.25) & (r20 <= 0.80)),
        ("rk93_dd20_r70", d6_60 & (rk >= 0.93) & (dd20 <= -0.20) & (r20 <= 0.70)),
    ]
    for cn, cm in core_bases:
        for on, om in op_opts[1:]:
            specs.append((f"OP_{cn}_{on}", cm & om))
            specs.append((f"OP20_{cn}_{on}", cm & om & m20))
        specs.append((f"D6_30_{cn}", cm & d6_30))
        specs.append((f"D31_60_{cn}", cm & d31_60))
        specs.append((f"CLN_{cn}", cm & clean))
        specs.append((f"NOZT_{cn}", cm & no_zt & neg_t1))
        specs.append((f"FG_style_{cn}", cm & m20 & zt20_0 & neg_t1))
    return specs


def main() -> None:
    cal, hs300 = sd.load_hs300()
    sub, arrays = sd.load_subnew_universe(max_listed_days=85)
    raw = sub[
        (sub["date"] >= "2021-01-04") & (sub["date"] <= "2026-12-09")
        & sub["listed_days"].between(6, 60) & sub["is_buyable"]
    ].copy()
    has_next = [r.code6 in arrays and r.date in arrays[r.code6]["d2i"] and arrays[r.code6]["d2i"][r.date] + 1 < len(arrays[r.code6]["dates"]) for r in raw.itertuples(index=False)]
    pool = raw.loc[has_next].reset_index(drop=True)
    pool["row_id"] = np.arange(len(pool), dtype=np.int32)
    pool["tie_rank"] = pool["t1_amt_yi"].fillna(0.0)
    print(f"A2 buyable pool rows={len(pool)}, unique_stocks={pool['code6'].nunique()}", flush=True)

    ex80 = _precompute_all_exits(pool, arrays, 0.0080)
    ex120 = _precompute_all_exits(pool, arrays, 0.0120)
    specs = _build_grid_masks(pool)
    print(f"Precomputed exits. Scanning {len(specs)} masks...", flush=True)

    scan_rows = []
    mask_map = {nm: m for nm, m in specs}
    for nm, m in specs:
        if int(m.sum()) == 0:
            continue
        r_n1c = _fast_ew_scan(m, ex80["N1C"], cal, hs300)
        r_cut2 = _fast_ew_scan(m, ex80["N1_cut_N2C"], cal, hs300)
        r_ma5 = _fast_ew_scan(m, ex80["N1_cut_MA5"], cal, hs300)
        row = {"name": nm, "n": r_n1c["n"], "nd": r_n1c["n_days"]}
        for pfx, rr in [("n1c", r_n1c), ("cut2", r_cut2), ("ma5", r_ma5)]:
            for ep in ("2021_2023_IS", "2024_2025_VAL", "2026_OOS", "ALL_21_26"):
                row[f"{pfx}_{ep}_day%"] = rr[ep]["day_avg%"]
                row[f"{pfx}_{ep}_nav"] = rr[ep]["ew_nav"]
                row[f"{pfx}_{ep}_wr%"] = rr[ep]["wr%"]
        scan_rows.append(row)

    scan_df = pd.DataFrame(scan_rows)
    scan_df.to_csv(sd.OUT_DIR / "a2_grid_scan.csv", index=False)

    # Pick core baselines, single factors, prompt archetypes, plus top IS+VAL & ALL candidates
    must_prefixes = ("BASE_", "F_", "D6_30_a5_dd20_r70", "D31_60_a5_dd20_r70", "D6_30_a8_dd20_r80", "D31_60_a8_dd20_r80")
    must_exact = {
        "G_a5_dd20_r70_ALL", "G_a5_dd20_r70_20cm", "G_a5_dd20_r70_10cm",
        "G_a8_dd20_r80_ALL", "G_a8_dd20_r80_20cm", "G_a8_dd20_r80_10cm",
        "G_a8_dd25_r70_ALL", "G_a8_dd25_r70_20cm", "G_a10_dd20_r70_ALL",
        "G_rk90_dd20_r70_ALL", "G_rk90_dd20_r70_20cm", "G_rk93_dd20_r70_ALL",
        "OP_a5_dd20_r70_om3p2", "OP_a5_dd20_r70_om5_0", "OP_a5_dd20_r70_o0p3",
        "OP_a8_dd20_r80_om3p2", "OP_a8_dd20_r80_om5_0", "OP_a8_dd20_r80_o0p3",
        "CLN_a8_dd20_r80", "NOZT_a8_dd20_r80", "FG_style_a8_dd20_r80",
    }
    elig_s = scan_df[scan_df["n"] >= 30].copy()
    top_n1c = set(elig_s.nlargest(10, "n1c_ALL_21_26_nav")["name"])
    top_cut2 = set(elig_s.nlargest(10, "cut2_ALL_21_26_nav")["name"])
    top_ma5 = set(elig_s.nlargest(10, "ma5_ALL_21_26_nav")["name"])
    isval_pos = set(elig_s[(elig_s["n1c_2021_2023_IS_day%"] > 0) & (elig_s["n1c_2024_2025_VAL_day%"] > 0)]["name"])
    isval_cut2 = set(elig_s[(elig_s["cut2_2021_2023_IS_day%"] > 0) & (elig_s["cut2_2024_2025_VAL_day%"] > 0)]["name"])
    sel_names = sorted({nm for nm in scan_df["name"] if nm.startswith(must_prefixes) or nm in must_exact or nm in top_n1c or nm in top_cut2 or nm in top_ma5 or nm in isval_pos or nm in isval_cut2})

    full_d15: dict[str, Any] = {}
    for nm in sel_names:
        m = mask_map[nm]
        entry: dict[str, Any] = {"name": nm, "n_raw": int(m.sum()), "f80": {}, "f120": {}, "paired_delta_80": {}}
        for fk, ex_src in [("f80", ex80), ("f120", ex120)]:
            for mode in EX_MODES:
                entry[fk][mode] = se.eval_d15_trades(ex_src[mode][m], cal, hs300, A2_EPOCHS)
        r_base = ex80["N1C"][m]["net_ret"].to_numpy(float)
        for mode in ("N1O", "N2C", "N3C", "N1_cut_N2C", "N1_cut_N3C", "N1_cut_MA5"):
            dr_m = (ex80[mode][m]["net_ret"].to_numpy(float) - r_base) * 100.0
            entry["paired_delta_80"][f"{mode}_vs_N1C_pp"] = round(float(dr_m.mean()), 3) if len(dr_m) else None
        full_d15[nm] = entry

    (sd.OUT_DIR / "a2_results.json").write_text(json.dumps(full_d15, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"A2 DONE. Scanned={len(scan_df)}, Full D15={len(full_d15)}, isval_pos(N1C)={len(isval_pos)}, isval_pos(cut2)={len(isval_cut2)}")


if __name__ == "__main__":
    main()
