#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""04_plateau_and_5m_deep.py — Neighborhood plateau, 5m exits, and de-extreme checks for Subaccounts A, B, C."""
from __future__ import annotations

import json, math, os, sys, time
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
OUT_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"
TRANS_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RP_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/regime_prio"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"

for _p in (TRANS_DIR, RP_DIR, RD1_W3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
import _jw_assembler as jwa  # noqa: E402


def norm_ledger(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if "sig_date" not in d.columns and "signal_date" in d.columns:
        d["sig_date"] = d["signal_date"]
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["sig_date"] = d["sig_date"].astype(str).str[:10]
    d["exit_date"] = d["exit_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    if "net_ret_080" not in d.columns:
        d["net_ret_080"] = d["net_ret"].astype(float)
    d["net_ret_080"] = d["net_ret_080"].astype(float)
    if "gross_ret" not in d.columns or d["gross_ret"].isna().any():
        calc_gr = (1.0 + d["net_ret_080"]) / 0.992 - 1.0
        d["gross_ret"] = d["gross_ret"].fillna(calc_gr) if "gross_ret" in d.columns else calc_gr
    if "buy_hhmm" not in d.columns:
        d["buy_hhmm"] = 925
    if "exit_hhmm" not in d.columns:
        d["exit_hhmm"] = 1500
    if "score" not in d.columns:
        d["score"] = 0.0
    return d


def eval_w(df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float], lo: str, hi: str, n_slots: int = 1) -> dict[str, Any]:
    d = norm_ledger(df)
    m = w3s.compute_sub_window_metrics(d, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
    cal_w = [x for x in cal if lo <= x <= hi]
    picked = w3s.pick_nslot_fifo(d[(d["buy_date"] >= lo) & (d["buy_date"] <= hi)], n_slots=n_slots, lock_same_stock=True)
    nav200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
    m["nav_200x"] = round(nav200, 4)
    return m


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]
    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]

    # === 1. SUBACCOUNT A: Check A1 lasa trade & Combo priority ===
    abn_raw = norm_ledger(pd.read_parquet(TRANS_DIR / "abn12_purify_trades.parquet"))
    abn_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in abn_raw.itertuples(index=False)]
    a1 = norm_ledger(abn_raw[abn_raw["ds_zt"].between(1, 2) & abn_raw["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9) & (~abn_raw["zdjk_ext"])].copy())
    cand = pd.read_parquet(RD1_W3 / "final_candidates_ledger.parquet")
    c3_raw = norm_ledger(cand[cand["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy())
    c3_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c3_raw.itertuples(index=False)]
    a2 = norm_ledger(c3_raw[c3_raw["a14_pass"] & (~c3_raw["zdjk_ext"])].copy())

    sfc_a1 = pq.read_table(c26.SFC_PQ, columns=["date", "code6", "lhb_lasa_buy_pct", "lhb_youzi_net_yi", "amt_yi"],
                           filters=[("code6", "in", sorted(a1["code6"].unique()))]).to_pandas()
    sfc_a1["date"] = sfc_a1["date"].astype(str).str[:10]
    sfc_a1["code6"] = sfc_a1["code6"].astype(str).str.zfill(6)
    a1_lasa = a1.merge(sfc_a1, left_on=["sig_date", "code6"], right_on=["date", "code6"], how="left")
    print("=== A1 trades with lhb_lasa_buy_pct >= 10% ===")
    print(a1_lasa[a1_lasa["lhb_lasa_buy_pct"].fillna(0) >= 10.0][["buy_date", "code6", "name", "net_ret_080", "lhb_lasa_buy_pct", "lhb_youzi_net_yi"]].to_string(index=False))

    # Check A1 + A2 slot collisions in 2025-2026
    a1_25 = a1[a1["buy_date"] >= "2025-01-01"].copy()
    a2_25 = a2[a2["buy_date"] >= "2025-01-01"].copy()
    a1_25["engine"] = "A1_S4Pure"
    a2_25["engine"] = "A2_C3_A14"
    combo = pd.concat([a1_25, a2_25], ignore_index=True)
    # Test priority: A1_first vs A2_first vs score_desc
    for ptag, df_p in [
        ("Combo_score_desc", combo.assign(score=combo["score"])),
        ("Combo_A1_first", combo.assign(score=np.where(combo["engine"] == "A1_S4Pure", 1e6 + combo["score"], combo["score"]))),
        ("Combo_A2_first", combo.assign(score=np.where(combo["engine"] == "A2_C3_A14", 1e6 + combo["score"], combo["score"]))),
    ]:
        m1 = eval_w(df_p, cal, c3_ret, "2025-01-01", "2026-12-14", 1)
        m2 = eval_w(df_p, cal, c3_ret, "2025-01-01", "2026-12-14", 2)
        print(f"  {ptag:18s} | 1s: n={m1['exec_n']} 80x={m1['nav_80x']:.3f} 120x={m1['nav_120x']:.3f} 150x={m1['nav_150x']:.3f} ex1={m1['exTop1_80x']:.3f} mdd={m1['mdd_80%']}% | 2s: n={m2['exec_n']} 80x={m2['nav_80x']:.3f} 120x={m2['nav_120x']:.3f} mdd={m2['mdd_80%']}%")

    # === 2. SUBACCOUNT B: Inspect sc_6pt==3 & amt<15 in 26H1 vs 26H2, plus exit plateau ===
    t0_all = pd.read_parquet(RP_DIR / "tier0_full_25_26_pit.parquet")
    b20_t0 = norm_ledger(t0_all[t0_all["strategy"] == "s_duli_20cm"].copy())
    d20_full = norm_ledger(pd.read_parquet(TRANS_DIR / "duli20cm_trades.parquet"))
    jcols = [c for c in d20_full.columns if c not in b20_t0.columns and c not in ("net_ret", "mtm_pairs_080_json")]
    b20 = b20_t0.merge(d20_full[["buy_date", "code6"] + jcols], on=["buy_date", "code6"], how="left")

    print("\n=== SUBACCOUNT B: sc_6pt==3 trades across 2025, 26H1, 26H2 (>=1.7T) ===")
    b20_ge17 = b20[b20["amt_t1_T"] >= 1.7].copy()
    print(b20_ge17[b20_ge17["sc_6pt"] == 3][["buy_date", "code6", "name", "amt_yi", "sc_6pt", "net_ret_080"]].to_string(index=False))

    print("\n=== SUBACCOUNT B: amt_yi < 15 vs >= 15 across 2025, 26H1, 26H2 (>=1.7T) ===")
    for pnm, lo, hi in [("2025", "2025-01-01", "2025-12-31"), ("26H1", "2026-01-01", "2026-06-30"), ("26H2", "2026-07-01", "2026-12-14")]:
        sub = b20_ge17[(b20_ge17["buy_date"] >= lo) & (b20_ge17["buy_date"] <= hi)]
        for thr in [0.0, 10.0, 12.0, 15.0, 18.0]:
            s = sub[sub["amt_yi"] >= thr]
            print(f"  {pnm} amt>={thr:4.1f}: n={len(s):2d} wr={(s['net_ret_080']>0).mean()*100:5.1f}% avg={s['net_ret_080'].mean()*100:+6.2f}%")

    # Load SFC + 5m for b20 to build clean exit plateau (D3C / D4C / TRAIL / 5m D1 weak)
    b20_codes = sorted(b20["code6"].unique())
    sfc_20 = pq.read_table(
        c26.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", b20_codes), ("date", ">=", "2024-12-01")],
    ).to_pandas()
    sfc_20["date"] = sfc_20["date"].astype(str).str[:10]
    sfc_20["code6"] = sfc_20["code6"].astype(str).str.zfill(6)
    sfc_20 = sfc_20.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    stk20 = {}
    for c6, g in sfc_20.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        stk20[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "adj_c": g["adj_close"].to_numpy(float), "qfs": g["qfq_factor"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    def run_b20_grid(df_in: pd.DataFrame, cap_off: int, trail_trig: float, trail_dd: float, d1w_thr: float = -0.04, daily_cap: int = 99) -> pd.DataFrame:
        d = df_in.copy()
        if daily_cap < 99:
            d = d.sort_values(["buy_date", "sc_6pt", "rank_score", "amt_yi"], ascending=[True, False, False, False])
            d = d.groupby("buy_date", sort=False).head(daily_cap).copy()
        rows = []
        for r in d.itertuples(index=False):
            s = stk20.get(r.code6)
            if not s:
                continue
            ei = s["d2i"].get(r.buy_date)
            if ei is None:
                continue
            n = len(s["dates"])
            q0 = s["qfs"][ei] if s["qfs"][ei] > 0 else 1.0
            e_adj = s["open"][ei] / q0
            d1_intra = s["adj_c"][ei] / e_adj - 1.0

            def resolve_dt(kd_start: int, reason_ok: str) -> tuple[int, float, int, str]:
                for kd in range(kd_start, n):
                    if not (s["is_dt"][kd] and s["is_yz"][kd]):
                        qk = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                        return kd, s["open"][kd] / qk, 925, ("dt_defer_open" if kd > kd_start else reason_ok)
                return n - 1, s["adj_c"][-1], 1500, "Pending"

            if d1_intra <= d1w_thr:
                xk, xpx, xhh, xrs = resolve_dt(ei + 1, "D1Weak_D2Open")
            else:
                pk = max(0.0, (s["high"][ei] / q0) / e_adj - 1.0)
                xk = None
                for k in range(ei + 1, min(n, ei + 8)):
                    qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
                    pk = max(pk, (s["high"][k] / qk) / e_adj - 1.0)
                    ret_k = s["adj_c"][k] / e_adj - 1.0
                    if k < ei + cap_off:
                        if pk >= trail_trig and ret_k <= pk - trail_dd and not s["is_zt"][k]:
                            if s["is_dt"][k]:
                                xk, xpx, xhh, xrs = resolve_dt(k + 1, "dt_defer_open")
                            else:
                                xk, xpx, xhh, xrs = k, s["adj_c"][k], 1500, f"D{k-ei+1}_TrailLock"
                            break
                        continue
                    if s["is_zt"][k] and k < ei + 7:
                        continue
                    if s["is_dt"][k]:
                        xk, xpx, xhh, xrs = resolve_dt(k + 1, "dt_defer_open")
                    else:
                        xk, xpx, xhh, xrs = k, s["adj_c"][k], 1500, f"D{k-ei+1}_Close"
                    break
                if xk is None:
                    xk, xpx, xhh, xrs = n - 1, s["adj_c"][-1], 1500, "Pending"
            gr = xpx / e_adj - 1.0
            nr80 = (xpx / e_adj) * 0.992 - 1.0
            segs = c26.build_daily_mtm_segs(s["dates"], s["adj_c"], ei, xk, e_adj, xpx, 0.0080)
            row = r._asdict() if hasattr(r, "_asdict") else dict(zip(d.columns, r))
            row.update({"exit_date": s["dates"][xk], "exit_hhmm": xhh, "exit_reason": xrs, "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs)})
            rows.append(row)
        return norm_ledger(pd.DataFrame(rows))

    print("\n=== SUBACCOUNT B: EXIT + AMT + CAP PLATEAU (26H1 & 26H2 >=1.7T) ===")
    grid_b = [
        ("BASE_D4C_all", 3, 99.0, 0.06, -0.04, 99, 0.0, 3),
        ("D3C_all", 2, 99.0, 0.06, -0.04, 99, 0.0, 3),
        ("TR6_DD5_D3C_all", 2, 0.06, 0.05, -0.04, 99, 0.0, 3),
        ("TR8_DD5_D3C_all", 2, 0.08, 0.05, -0.04, 99, 0.0, 3),
        ("TR8_DD6_D3C_all", 2, 0.08, 0.06, -0.04, 99, 0.0, 3),
        ("TR10_DD6_D3C_all", 2, 0.10, 0.06, -0.04, 99, 0.0, 3),
        ("TR8_DD6_D4C_all", 3, 0.08, 0.06, -0.04, 99, 0.0, 3),
        ("AMT12_CAP2_TR8_D3C", 2, 0.08, 0.06, -0.04, 2, 12.0, 3),
        ("AMT15_CAP2_TR8_D3C", 2, 0.08, 0.06, -0.04, 2, 15.0, 3),
        ("AMT12_CAP2_D3C", 2, 99.0, 0.06, -0.04, 2, 12.0, 3),
        ("AMT15_CAP2_D3C", 2, 99.0, 0.06, -0.04, 2, 15.0, 3),
        ("AMT15_CAP2_BASE", 3, 99.0, 0.06, -0.04, 2, 15.0, 3),
        ("SC4_CAP2_TR8_D3C", 2, 0.08, 0.06, -0.04, 2, 0.0, 4),
    ]
    for gnm, coff, trt, trd, d1w, dcap, amin, scmin in grid_b:
        sub_in = b20_ge17[(b20_ge17["amt_yi"] >= amin) & (b20_ge17["sc_6pt"] >= scmin)].copy()
        ex_df = run_b20_grid(sub_in, coff, trt, trd, d1w, dcap)
        m25 = eval_w(ex_df, cal, c3_ret, "2025-01-01", "2025-12-31", 2)
        m1 = eval_w(ex_df, cal, c3_ret, "2026-01-01", "2026-06-30", 2)
        m2_2s = eval_w(ex_df, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
        m2_1s = eval_w(ex_df, cal, c3_ret, "2026-07-01", "2026-12-14", 1)
        h2_sub = ex_df[ex_df["buy_date"] >= "2026-07-01"]
        n1201 = h2_sub[h2_sub["buy_date"] == "2026-12-01"]
        print(f"  {gnm:20s} | 26H2 n={len(h2_sub):2d} wr={(h2_sub['net_ret_080']>0).mean()*100:5.1f}% avg={h2_sub['net_ret_080'].mean()*100:+5.2f}% | 2s: 80x={m2_2s['nav_80x']:.3f} 120x={m2_2s['nav_120x']:.3f} 150x={m2_2s['nav_150x']:.3f} ex1={m2_2s['exTop1_80x']:.3f} mdd={m2_2s['mdd_80%']:6.2f}% | 1s={m2_1s['nav_80x']:.3f} | 26H1_2s={m1['nav_80x']:.3f} 25_2s={m25['nav_80x']:.3f} | 1201_n={len(n1201)} avg={n1201['net_ret_080'].mean()*100 if len(n1201) else 0:+5.2f}%")

    # === 3. SUBACCOUNT C: PLATEAU GRID FOR s_duli_4b (B7 & B8) ===
    c4b = norm_ledger(pd.read_parquet(TRANS_DIR / "duli4b_trades.parquet"))
    d4b_25 = pd.read_csv(RP_DIR / "step4_duli4b_25_26_trades.csv")
    d4b_25["buy_date"] = d4b_25["buy_date"].astype(str).str[:10]
    d4b_25["code6"] = d4b_25["code6"].astype(str).str.zfill(6)
    c4b = c4b.merge(d4b_25[["buy_date", "code6", "amt_T", "a14_ok"]], on=["buy_date", "code6"], how="left")
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]
    c4_clean = c4b[~c4b["zdjk_ext"]].copy()

    sfc_m = pq.read_table(c26.SFC_PQ, columns=["date", "amt_yi", "streak", "zdjk_active"], filters=[("date", ">=", "2021-01-01")]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    mkt_reg = sfc_m.groupby("date").agg(mkt_max_stk=("streak", "max"), mkt_zdjk_cnt=("zdjk_active", "sum"), mkt_amt_T=("amt_yi", lambda s: s.sum() / 10000.0)).sort_index()
    mkt_reg["t1_mkt_amt_T"] = mkt_reg["mkt_amt_T"].shift(1)
    mkt_reg["t1_mkt_zdjk_cnt"] = mkt_reg["mkt_zdjk_cnt"].shift(1)
    mkt_reg["t1_mkt_max_stk"] = mkt_reg["mkt_max_stk"].shift(1)
    mkt_reg = mkt_reg.reset_index()

    c4_e = c4_clean.merge(mkt_reg, left_on="buy_date", right_on="date", how="left").merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))
    c4_e["t1_amt"] = c4_e["t1_mkt_amt_T"].fillna(c4_e["t1_mkt_t"])

    print("\n=== SUBACCOUNT C: ALL 2025-2026 TRADES IN [1.2T, 2.0T] ===")
    print(c4_e[(c4_e["buy_date"] >= "2025-01-01") & c4_e["t1_amt"].between(1.2, 2.0)][
        ["buy_date", "code6", "name", "net_ret_080", "t1_amt", "t1_mkt_amt_ratio_20d", "t1_adv_pct", "t1_mkt_zdjk_cnt", "t1_mkt_max_stk"]
    ].sort_values("buy_date").round(3).to_string(index=False))

    print("\n=== SUBACCOUNT C: NEIGHBORHOOD PLATEAU (t1_amt range x mkt_amt_ratio_20d x t1_adv_pct) ===")
    for hi_t in [1.75, 1.80, 1.85, 1.90, 2.00]:
        for rat in [1.10, 1.15, 1.20, 99.0]:
            sub = c4_e[c4_e["t1_amt"].between(1.30, hi_t) & (c4_e["t1_mkt_amt_ratio_20d"].fillna(1.0) <= rat)].copy()
            m25 = eval_w(sub, cal, c3_ret, "2025-01-01", "2025-12-31", 1)
            m26 = eval_w(sub, cal, c3_ret, "2026-01-01", "2026-12-14", 1)
            m2526 = eval_w(sub, cal, c3_ret, "2025-01-01", "2026-12-14", 1)
            print(f"  [1.30,{hi_t:.2f}T] rat<={rat:4.2f} | 25={m25['nav_80x']:.3f}(n={m25['exec_n']:2d}) | 26={m26['nav_80x']:.3f}(n={m26['exec_n']:2d}) | E25_26: 80x={m2526['nav_80x']:.3f} 120x={m2526['nav_120x']:.3f} 150x={m2526['nav_150x']:.3f} ex1={m2526['exTop1_80x']:.3f} ex3={m2526['exTop3_80x']:.3f}")

    print(f"\n[04_plateau_and_5m_deep DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
