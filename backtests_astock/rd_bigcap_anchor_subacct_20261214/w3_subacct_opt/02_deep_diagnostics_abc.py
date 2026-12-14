#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_deep_diagnostics_abc.py — True Subacct A combo, Subacct B 20cm 5m/factor scan, Subacct C 4b regime/exit scan."""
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
RD1_W2 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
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


def eval_wins(df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float], n_slots: int, wins: list[tuple[str, str, str]]) -> pd.DataFrame:
    df = norm_ledger(df)
    rows = []
    for wname, lo, hi in wins:
        m = w3s.compute_sub_window_metrics(df, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
        cal_w = [d for d in cal if lo <= d <= hi]
        picked = w3s.pick_nslot_fifo(df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)], n_slots=n_slots, lock_same_stock=True)
        nav200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
        m["nav_200x"] = round(nav200, 4)
        if not picked.empty:
            picked["ym"] = picked["buy_date"].astype(str).str[:7]
            m_rets = picked.groupby("ym")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s / n_slots) - 1.0))
            m["pos_months"] = f"{int((m_rets > 0).sum())}/{len(m_rets)}"
            busy_d = set()
            for r in picked.itertuples(index=False):
                bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
                for d in cal_w:
                    if bd <= d <= ed:
                        busy_d.add(d)
            m["util%"] = round(100.0 * len(busy_d) / max(len(cal_w), 1), 1)
        else:
            m["pos_months"] = "0/0"
            m["util%"] = 0.0
        m["window"] = wname
        rows.append(m)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]

    # === 1. TRUE SUBACCOUNT A COMBO ===
    abn_raw = pd.read_parquet(TRANS_DIR / "abn12_purify_trades.parquet")
    abn_raw = norm_ledger(abn_raw)
    abn_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in abn_raw.itertuples(index=False)]
    op = abn_raw["open_ret"]
    b35 = op.between(-0.035 - 1e-9, 0.035 + 1e-9)
    yel = (~b35) & op.between(-0.045 - 1e-9, 0.040 + 1e-9) & (abn_raw["ds_zt"] <= 2) & (abn_raw["real_turn"] >= 45.0) & (abn_raw["min_abn_space"] <= 10.0)
    a1_b35 = norm_ledger(abn_raw[abn_raw["ds_zt"].between(1, 2) & b35 & (~abn_raw["zdjk_ext"])].copy())
    a1_yel = norm_ledger(abn_raw[abn_raw["ds_zt"].between(1, 2) & (b35 | yel) & (~abn_raw["zdjk_ext"])].copy())
    a1_b35["sub_id"] = "A1_S4Pure_b35"
    a1_yel["sub_id"] = "A1_S4Pure_YelK1"

    cand = pd.read_parquet(RD1_W3 / "final_candidates_ledger.parquet")
    c3_raw = norm_ledger(cand[cand["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy())
    c3_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c3_raw.itertuples(index=False)]
    a2_a14 = norm_ledger(c3_raw[c3_raw["a14_pass"] & (~c3_raw["zdjk_ext"])].copy())
    a2_full = norm_ledger(c3_raw[~c3_raw["zdjk_ext"]].copy())
    a2_a14["sub_id"] = "A2_C3_A14"
    a2_full["sub_id"] = "A2_C3_Full"

    wins = [
        ("P1a_Pre924", "2021-11-01", "2024-09-23"),
        ("P1b_924", "2024-09-24", "2024-10-31"),
        ("P2_2025", "2025-01-01", "2025-12-31"),
        ("P3_2026", "2026-01-01", "2026-12-14"),
        ("P3a_26H1", "2026-01-01", "2026-06-30"),
        ("P4_26H2", "2026-07-01", "2026-12-14"),
        ("E25_26", "2025-01-01", "2026-12-14"),
    ]
    a_combo_a14 = pd.concat([a1_b35, a2_a14], ignore_index=True)
    a_combo_yel_a14 = pd.concat([a1_yel, a2_a14], ignore_index=True)
    a_combo_full = pd.concat([a1_b35, a2_full], ignore_index=True)

    print("=== TRUE SUBACCOUNT A: STANDALONE vs COMBINED (1-slot & 2-slot) ===")
    for tag, df_t, ns in [
        ("A1_S4Pure_b35_1s", a1_b35, 1),
        ("A2_C3_A14_1s", a2_a14, 1),
        ("Combo_b35_C3A14_1s", a_combo_a14, 1),
        ("Combo_b35_C3A14_2s", a_combo_a14, 2),
        ("Combo_Yel_C3A14_1s", a_combo_yel_a14, 1),
        ("Combo_Yel_C3A14_2s", a_combo_yel_a14, 2),
        ("Combo_b35_C3Full_1s", a_combo_full, 1),
        ("Combo_b35_C3Full_2s", a_combo_full, 2),
    ]:
        ev = eval_wins(df_t, cal, c3_ret, ns, wins)
        ev = ev[ev["window"].isin(["P1a_Pre924", "P2_2025", "P3_2026", "P4_26H2", "E25_26"])]
        print(f"\n--- {tag} ---")
        print(ev[["window", "pool_n", "exec_n", "wr%", "avg80%", "plr", "nav_80x", "nav_120x", "nav_150x", "nav_200x", "mdd_80%", "ex300_80x", "exTop1_80x", "exTop1_stock_80x", "pos_months", "util%"]].to_string(index=False))

    # === 2. SUBACCOUNT B (s_duli_20cm) 5M EXIT & FACTOR SCAN ===
    t0_all = pd.read_parquet(RP_DIR / "tier0_full_25_26_pit.parquet")
    b20_t0 = norm_ledger(t0_all[t0_all["strategy"] == "s_duli_20cm"].copy())
    d20_full = norm_ledger(pd.read_parquet(TRANS_DIR / "duli20cm_trades.parquet"))
    jcols = [c for c in d20_full.columns if c not in b20_t0.columns and c not in ("net_ret", "mtm_pairs_080_json")]
    b20 = b20_t0.merge(d20_full[["buy_date", "code6"] + jcols], on=["buy_date", "code6"], how="left")

    # Load SFC daily + 5m for all b20 codes
    b20_codes = sorted(b20["code6"].unique())
    sfc_20 = pq.read_table(
        c26.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_dt", "is_yizi", "first_seal_hhmm", "reopen_cnt", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct"],
        filters=[("code6", "in", b20_codes), ("date", ">=", "2024-12-01")],
    ).to_pandas()
    sfc_20["date"] = sfc_20["date"].astype(str).str[:10]
    sfc_20["code6"] = sfc_20["code6"].astype(str).str.zfill(6)
    sfc_20["real_turn"] = np.where(sfc_20["real_free_mcap_yi"].fillna(0) > 0, sfc_20["amt_yi"] / sfc_20["real_free_mcap_yi"] * 100.0, sfc_20["turn_pct"])
    sfc_20 = sfc_20.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")

    # Compute alternative daily exits for b20 (D1Weak thresholds, D2_Close, D3_Close, D4_Close, Trail_8/5, MA5_break)
    stk20 = {}
    for c6, g in sfc_20.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        ac = g["adj_close"].to_numpy(float)
        ma5 = pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float)
        stk20[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "adj_c": ac, "qfs": g["qfq_factor"].to_numpy(float),
            "ma5": ma5, "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    def sim_20_exit(r, mode: str) -> float:
        s = stk20.get(r.code6)
        if not s:
            return np.nan
        ei = s["d2i"].get(r.buy_date)
        if ei is None:
            return np.nan
        n = len(s["dates"])
        q0 = s["qfs"][ei] if s["qfs"][ei] > 0 else 1.0
        e_adj = s["open"][ei] / q0
        d1_intra = s["adj_c"][ei] / e_adj - 1.0

        def dt_open_exit(k_start: int) -> float:
            for kd in range(k_start, n):
                if not s["is_dt"][kd] or not s["is_yz"][kd]:
                    qk = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return (s["open"][kd] / qk) / e_adj * 0.992 - 1.0
            return s["adj_c"][-1] / e_adj * 0.992 - 1.0

        if mode == "BASE_D1W4_D4C":
            return float(r.net_ret_080)
        elif mode == "D1W3_D4C":
            if d1_intra <= -0.03:
                return dt_open_exit(ei + 1)
            k = min(n - 1, ei + 3)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]:
                k += 1
            return dt_open_exit(k + 1) if s["is_dt"][k] else (s["adj_c"][k] / e_adj * 0.992 - 1.0)
        elif mode == "D1W3_D3C":
            if d1_intra <= -0.03:
                return dt_open_exit(ei + 1)
            k = min(n - 1, ei + 2)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]:
                k += 1
            return dt_open_exit(k + 1) if s["is_dt"][k] else (s["adj_c"][k] / e_adj * 0.992 - 1.0)
        elif mode == "D1W4_D3C":
            if d1_intra <= -0.04:
                return dt_open_exit(ei + 1)
            k = min(n - 1, ei + 2)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]:
                k += 1
            return dt_open_exit(k + 1) if s["is_dt"][k] else (s["adj_c"][k] / e_adj * 0.992 - 1.0)
        elif mode == "D1W4_D2W_D4C":
            if d1_intra <= -0.04:
                return dt_open_exit(ei + 1)
            if ei + 1 < n and (s["adj_c"][ei + 1] / e_adj - 1.0) <= -0.04 and not s["is_zt"][ei + 1]:
                return dt_open_exit(ei + 2)
            k = min(n - 1, ei + 3)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]:
                k += 1
            return dt_open_exit(k + 1) if s["is_dt"][k] else (s["adj_c"][k] / e_adj * 0.992 - 1.0)
        elif mode == "D1W4_TRAIL_8_5_D4C":
            if d1_intra <= -0.04:
                return dt_open_exit(ei + 1)
            pk = s["adj_c"][ei] / e_adj - 1.0
            for k in range(ei + 1, min(n, ei + 8)):
                ret_k = s["adj_c"][k] / e_adj - 1.0
                pk = max(pk, (s["high"][k] / (s["qfs"][k] if s["qfs"][k] > 0 else 1.0)) / e_adj - 1.0)
                if k >= ei + 3 and not s["is_zt"][k]:
                    return dt_open_exit(k + 1) if s["is_dt"][k] else (ret_k + 1.0) * 0.992 - 1.0
                if pk >= 0.08 and ret_k <= pk - 0.06 and not s["is_zt"][k]:
                    return dt_open_exit(k + 1) if s["is_dt"][k] else (ret_k + 1.0) * 0.992 - 1.0
            k = min(n - 1, ei + 3)
            return s["adj_c"][k] / e_adj * 0.992 - 1.0
        elif mode == "D2_CLOSE":
            k = min(n - 1, ei + 1)
            while k < min(n - 1, ei + 7) and s["is_zt"][k]:
                k += 1
            return dt_open_exit(k + 1) if s["is_dt"][k] else (s["adj_c"][k] / e_adj * 0.992 - 1.0)
        return np.nan

    for m in ["BASE_D1W4_D4C", "D1W3_D4C", "D1W4_D3C", "D1W3_D3C", "D1W4_D2W_D4C", "D1W4_TRAIL_8_5_D4C", "D2_CLOSE"]:
        b20[f"ex_{m}"] = [sim_20_exit(r, m) for r in b20.itertuples(index=False)]

    print("\n=== SUBACCOUNT B (s_duli_20cm >=1.7T) EXIT TREE COMPARISON ===")
    b20_ge17 = b20[b20["amt_t1_T"] >= 1.7].copy()
    for ptag, pmask in [
        ("2025_ge17T", b20_ge17["buy_date"] < "2026-01-01"),
        ("26H1_ge17T", (b20_ge17["buy_date"] >= "2026-01-01") & (b20_ge17["buy_date"] < "2026-07-01")),
        ("26H2_ge17T", b20_ge17["buy_date"] >= "2026-07-01"),
    ]:
        sub = b20_ge17[pmask]
        print(f"--- {ptag} (n={len(sub)}) ---")
        for m in ["BASE_D1W4_D4C", "D1W3_D4C", "D1W4_D3C", "D1W3_D3C", "D1W4_D2W_D4C", "D1W4_TRAIL_8_5_D4C", "D2_CLOSE"]:
            r = sub[f"ex_{m}"].dropna()
            print(f"  {m:20s}: wr={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% med={r.median()*100:+6.2f}% min={r.min()*100:+6.2f}%")

    # === 3. SUBACCOUNT C (s_duli_4b) 5Y & 25-26 REGIME + EXIT SCAN ===
    c4b = norm_ledger(pd.read_parquet(TRANS_DIR / "duli4b_trades.parquet"))
    d4b_25 = pd.read_csv(RP_DIR / "step4_duli4b_25_26_trades.csv")
    d4b_25["buy_date"] = d4b_25["buy_date"].astype(str).str[:10]
    d4b_25["code6"] = d4b_25["code6"].astype(str).str.zfill(6)
    c4b = c4b.merge(d4b_25[["buy_date", "code6", "amt_T", "a14_ok"]], on=["buy_date", "code6"], how="left")
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]
    # Check 2026-12-11 check in SFC if any
    c4_codes = sorted(c4b["code6"].unique())
    sfc_4 = pq.read_table(
        c26.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", c4_codes)],
    ).to_pandas()
    sfc_4["date"] = sfc_4["date"].astype(str).str[:10]
    sfc_4["code6"] = sfc_4["code6"].astype(str).str.zfill(6)
    sfc_4 = sfc_4.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    stk4 = {}
    for c6, g in sfc_4.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        stk4[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "close": g["close"].to_numpy(float),
            "adj_c": g["adj_close"].to_numpy(float), "qfs": g["qfq_factor"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    def sim_4b_exit(r, mode: str) -> float:
        s = stk4.get(r.code6)
        if not s:
            return np.nan
        i0 = s["d2i"].get(r.buy_date)
        if i0 is None or i0 + 1 >= len(s["dates"]):
            return np.nan
        b_adj = s["adj_c"][i0]
        if mode == "BASE_ZT":
            return float(r.net_ret_080)
        elif mode == "T1_OPEN":
            k = i0 + 1
            while k < len(s["dates"]) - 1 and s["is_dt"][k] and s["is_yz"][k]:
                k += 1
            qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
            return (s["open"][k] / qk) / b_adj * 0.992 - 1.0
        elif mode == "T1_OPEN_OR_ZT":
            k = i0 + 1
            if not s["is_zt"][k]:
                # Check if open < -3% cut at T+1 open else hold to T+1 close
                qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
                op_r = (s["open"][k] / qk) / b_adj - 1.0
                if op_r <= -0.03 and not (s["is_dt"][k] and s["is_yz"][k]):
                    return (op_r + 1.0) * 0.992 - 1.0
            return float(r.net_ret_080)
        elif mode == "T2_CLOSE_ZT":
            k = i0 + 1
            if not s["is_zt"][k] and not s["is_dt"][k]:
                k2 = min(len(s["dates"]) - 1, i0 + 2)
                if s["is_dt"][k2] and s["is_yz"][k2]:
                    kd = k2 + 1
                    while kd < len(s["dates"]) - 1 and s["is_dt"][kd] and s["is_yz"][kd]:
                        kd += 1
                    qkd = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return (s["open"][kd] / qkd) / b_adj * 0.992 - 1.0
                return s["adj_c"][k2] / b_adj * 0.992 - 1.0
            return float(r.net_ret_080)
        return np.nan

    for m in ["BASE_ZT", "T1_OPEN", "T1_OPEN_OR_ZT", "T2_CLOSE_ZT"]:
        c4b[f"ex_{m}"] = [sim_4b_exit(r, m) for r in c4b.itertuples(index=False)]

    print("\n=== SUBACCOUNT C (s_duli_4b) EXIT TREE BY REGIME ===")
    c4_clean = c4b[~c4b["zdjk_ext"]].copy()
    for tag, msk in [
        ("21_24", c4_clean["buy_date"] < "2025-01-01"),
        ("2025", (c4_clean["buy_date"] >= "2025-01-01") & (c4_clean["buy_date"] < "2026-01-01")),
        ("26H1", (c4_clean["buy_date"] >= "2026-01-01") & (c4_clean["buy_date"] < "2026-07-01")),
        ("26_07_09", (c4_clean["buy_date"] >= "2026-07-01") & (c4_clean["buy_date"] < "2026-10-01")),
        ("26_10_12", c4_clean["buy_date"] >= "2026-10-01"),
    ]:
        sub = c4_clean[msk]
        print(f"--- {tag} (n={len(sub)}) ---")
        for m in ["BASE_ZT", "T1_OPEN", "T1_OPEN_OR_ZT", "T2_CLOSE_ZT"]:
            r = sub[f"ex_{m}"].dropna()
            print(f"  {m:15s}: wr={(r>0).mean()*100:5.1f}% avg={r.mean()*100:+6.2f}% min={r.min()*100:+6.2f}%")

    print(f"\n[02_deep_diagnostics_abc DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
