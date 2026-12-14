#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05_verify_abc_details_and_5m.py — Detailed 12.01 / 5m / exit / 200x-random-sort checks for Subaccounts A, B, C."""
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


def random_sort_test(df: pd.DataFrame, cal_w: list[str], n_slots: int, fee_bps: float = 80.0, n_iter: int = 200) -> dict[str, float]:
    d = norm_ledger(df)
    if d.empty:
        return {"p10": 1.0, "p50": 1.0, "p90": 1.0, "win_pct": 0.0}
    rng = np.random.default_rng(42)
    navs = []
    for _ in range(n_iter):
        d["_rnd"] = rng.random(len(d))
        p = w3s.pick_nslot_fifo(d, n_slots=n_slots, lock_same_stock=True, sort_cols=["buy_date", "buy_hhmm", "_rnd", "code6"], asc=[True, True, True, True])
        nav, _, _ = w3s._daily_mtm_nav_mdd(p, cal_w, n_slots, fee_bps)
        navs.append(nav)
    arr = np.array(navs)
    return {
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "win_pct": round(float((arr > 1.0).mean() * 100.0), 1),
    }


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]
    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]

    # 1. Subaccount A: 200x random sort on Combo_b35_C3A14 (1-slot & 2-slot)
    abn_raw = norm_ledger(pd.read_parquet(TRANS_DIR / "abn12_purify_trades.parquet"))
    abn_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in abn_raw.itertuples(index=False)]
    a1 = norm_ledger(abn_raw[abn_raw["ds_zt"].between(1, 2) & abn_raw["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9) & (~abn_raw["zdjk_ext"])].copy())
    cand = pd.read_parquet(RD1_W3 / "final_candidates_ledger.parquet")
    c3_raw = norm_ledger(cand[cand["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy())
    c3_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c3_raw.itertuples(index=False)]
    a2 = norm_ledger(c3_raw[c3_raw["a14_pass"] & (~c3_raw["zdjk_ext"])].copy())

    a1_25 = a1[a1["buy_date"] >= "2025-01-01"].assign(engine="A1_S4Pure")
    a2_25 = a2[a2["buy_date"] >= "2025-01-01"].assign(engine="A2_C3_A14")
    combo = pd.concat([a1_25, a2_25], ignore_index=True)
    cal_2526 = [d for d in cal if "2025-01-01" <= d <= "2026-12-14"]
    print("=== SUBACCOUNT A 200x RANDOM SORT (E25_26) ===")
    for ns in (1, 2):
        r80 = random_sort_test(combo, cal_2526, ns, 80.0, 200)
        r120 = random_sort_test(combo, cal_2526, ns, 120.0, 200)
        print(f"  Combo_A1_A2 {ns}s | 80bps={r80} | 120bps={r120}")

    # Check A1 vs A2 overlapping dates
    ov_dates = set(a1_25["buy_date"]) & set(a2_25["buy_date"])
    print("A1 vs A2 overlapping buy_dates in 2025-2026:", ov_dates)
    for dt in sorted(ov_dates):
        print("  A1:", a1_25[a1_25["buy_date"] == dt][["buy_date", "code6", "name", "net_ret_080", "exit_date"]].to_dict("records"))
        print("  A2:", a2_25[a2_25["buy_date"] == dt][["buy_date", "code6", "name", "net_ret_080", "exit_date"]].to_dict("records"))

    # 2. Subaccount B: Inspect 12.01 & 08.18 trade-by-trade under BASE vs TR8_DD6_D3C vs AMT15_CAP2_TR8_D3C
    t0_all = pd.read_parquet(RP_DIR / "tier0_full_25_26_pit.parquet")
    b20_t0 = norm_ledger(t0_all[t0_all["strategy"] == "s_duli_20cm"].copy())
    d20_full = norm_ledger(pd.read_parquet(TRANS_DIR / "duli20cm_trades.parquet"))
    jcols = [c for c in d20_full.columns if c not in b20_t0.columns and c not in ("net_ret", "mtm_pairs_080_json")]
    b20 = b20_t0.merge(d20_full[["buy_date", "code6"] + jcols], on=["buy_date", "code6"], how="left")
    b20_ge17 = b20[b20["amt_t1_T"] >= 1.7].copy()

    b20_codes = sorted(b20_ge17["code6"].unique())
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

    # Also check 5m coverage for b20_ge17
    m5_p = pq.read_table(SIM / "data/wave2_paofu_20cm_5m_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"]).to_pandas()
    m5_a = pq.read_table(SIM / "data/all_strategies_5m_complete_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"]).to_pandas()
    m5 = pd.concat([m5_p, m5_a], ignore_index=True)
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    m5["date"] = m5["date"].astype(str).str[:10]
    m5 = m5[m5["c6"].isin(b20_codes)].drop_duplicates(["c6", "date", "hhmm_int"], keep="last")
    m5_keys = set(zip(m5["date"], m5["c6"]))
    print("\n=== SUBACCOUNT B 5m COVERAGE (26H2 >=1.7T) ===")
    h2_20 = b20_ge17[b20_ge17["buy_date"] >= "2026-07-01"]
    print(f"  26H2 buy_date 5m cov: {sum((r.buy_date, r.code6) in m5_keys for r in h2_20.itertuples())}/{len(h2_20)}")

    def run_b20(df_in: pd.DataFrame, cap_off: int, trail_trig: float, trail_dd: float) -> pd.DataFrame:
        rows = []
        for r in df_in.itertuples(index=False):
            s = stk20.get(r.code6)
            ei = s["d2i"].get(r.buy_date)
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

            if d1_intra <= -0.04:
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
            row = r._asdict() if hasattr(r, "_asdict") else dict(zip(df_in.columns, r))
            row.update({"exit_date": s["dates"][xk], "exit_hhmm": xhh, "exit_reason": xrs, "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs)})
            rows.append(row)
        return norm_ledger(pd.DataFrame(rows))

    b20_tr = run_b20(b20_ge17, 2, 0.08, 0.06)
    comp = h2_20[["buy_date", "code6", "name", "amt_yi", "sc_6pt", "net_ret_080", "exit_reason"]].merge(
        b20_tr[["buy_date", "code6", "net_ret_080", "exit_reason"]], on=["buy_date", "code6"], suffixes=("_base", "_tr8d3c")
    )
    print("\n=== SUBACCOUNT B: 2026-08-18 & 2026-12-01 BASE vs TR8_DD6_D3C ===")
    print(comp[comp["buy_date"].isin(["2026-08-18", "2026-12-01"])].round(4).to_string(index=False))

    cal_h2 = [d for d in cal if "2026-07-01" <= d <= "2026-12-14"]
    print("\n=== SUBACCOUNT B 200x RANDOM SORT (26H2 >=1.7T, 2-slot) ===")
    for tag, df_s in [
        ("BASE_D4C_all", b20_ge17[b20_ge17["buy_date"] >= "2026-07-01"]),
        ("TR8_DD6_D3C_all", b20_tr[b20_tr["buy_date"] >= "2026-07-01"]),
        ("AMT12_CAP2_TR8_D3C", b20_tr[(b20_tr["buy_date"] >= "2026-07-01") & (b20_tr["amt_yi"] >= 12.0)].sort_values(["buy_date", "sc_6pt", "rank_score", "amt_yi"], ascending=[True, False, False, False]).groupby("buy_date", sort=False).head(2)),
        ("AMT15_CAP2_TR8_D3C", b20_tr[(b20_tr["buy_date"] >= "2026-07-01") & (b20_tr["amt_yi"] >= 15.0)].sort_values(["buy_date", "sc_6pt", "rank_score", "amt_yi"], ascending=[True, False, False, False]).groupby("buy_date", sort=False).head(2)),
    ]:
        r80 = random_sort_test(df_s, cal_h2, 2, 80.0, 200)
        r120 = random_sort_test(df_s, cal_h2, 2, 120.0, 200)
        print(f"  {tag:22s} | 80bps={r80} | 120bps={r120}")

    # 3. Subaccount C: Check exit optimization INSIDE [1.30T, 1.85T] & rat <= 1.15
    c4b = norm_ledger(pd.read_parquet(TRANS_DIR / "duli4b_trades.parquet"))
    d4b_25 = pd.read_csv(RP_DIR / "step4_duli4b_25_26_trades.csv")
    d4b_25["buy_date"] = d4b_25["buy_date"].astype(str).str[:10]
    d4b_25["code6"] = d4b_25["code6"].astype(str).str.zfill(6)
    c4b = c4b.merge(d4b_25[["buy_date", "code6", "amt_T", "a14_ok"]], on=["buy_date", "code6"], how="left")
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]
    sfc_m = pq.read_table(c26.SFC_PQ, columns=["date", "amt_yi"], filters=[("date", ">=", "2021-01-01")]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    mkt_reg = sfc_m.groupby("date")["amt_yi"].sum().div(10000.0).shift(1).rename("t1_mkt_amt_T").reset_index()
    c4_e = c4b[~c4b["zdjk_ext"]].merge(mkt_reg, left_on="buy_date", right_on="date", how="left").merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))
    c4_e["t1_amt"] = c4_e["t1_mkt_amt_T"].fillna(c4_e["t1_mkt_t"])
    c4_opt = c4_e[(c4_e["buy_date"] >= "2025-01-01") & c4_e["t1_amt"].between(1.30, 1.85) & (c4_e["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)].copy()
    print("\n=== SUBACCOUNT C: OPTIMAL REGIME TRADES (2025-2026, n=16 pool / 15 exec) ===")
    print(c4_opt[["buy_date", "exit_date", "code6", "name", "net_ret_080", "t1_amt", "t1_mkt_amt_ratio_20d", "t1_adv_pct"]].sort_values("buy_date").round(3).to_string(index=False))

    print(f"\n[05_verify_abc_details_and_5m DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
