#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_optimize_abc_tgb.py — Systematic TGB-factor & exit-tree optimization + plateau/de-extreme audit for Subaccounts A, B, C."""
from __future__ import annotations

import json, math, os, sys, time
from pathlib import Path
from typing import Any, Callable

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


def eval_slice(df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float], lo: str, hi: str, n_slots: int = 1) -> dict[str, Any]:
    d = norm_ledger(df)
    m = w3s.compute_sub_window_metrics(d, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
    cal_w = [x for x in cal if lo <= x <= hi]
    picked = w3s.pick_nslot_fifo(d[(d["buy_date"] >= lo) & (d["buy_date"] <= hi)], n_slots=n_slots, lock_same_stock=True)
    nav200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
    m["nav_200x"] = round(nav200, 4)
    if not picked.empty:
        picked["ym"] = picked["buy_date"].astype(str).str[:7]
        m_rets = picked.groupby("ym")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s / n_slots) - 1.0))
        m["pos_m"] = f"{int((m_rets > 0).sum())}/{len(m_rets)}"
    else:
        m["pos_m"] = "0/0"
    return m


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]

    # Load market-wide daily features (SFC + Breadth + WaveElo + Univ)
    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]

    # Load SFC for all codes in A1, A2, B20, C4b
    abn_raw = norm_ledger(pd.read_parquet(TRANS_DIR / "abn12_purify_trades.parquet"))
    abn_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in abn_raw.itertuples(index=False)]
    op = abn_raw["open_ret"]
    b35 = op.between(-0.035 - 1e-9, 0.035 + 1e-9)
    a1_b35 = norm_ledger(abn_raw[abn_raw["ds_zt"].between(1, 2) & b35 & (~abn_raw["zdjk_ext"])].copy())
    a1_b35["sub_id"] = "A1_S4Pure_b35"

    cand = pd.read_parquet(RD1_W3 / "final_candidates_ledger.parquet")
    c3_raw = norm_ledger(cand[cand["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy())
    c3_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c3_raw.itertuples(index=False)]
    a2_a14 = norm_ledger(c3_raw[c3_raw["a14_pass"] & (~c3_raw["zdjk_ext"])].copy())
    a2_full = norm_ledger(c3_raw[~c3_raw["zdjk_ext"]].copy())
    a2_a14["sub_id"] = "A2_C3_A14"
    a2_full["sub_id"] = "A2_C3_Full"

    t0_all = pd.read_parquet(RP_DIR / "tier0_full_25_26_pit.parquet")
    b20_t0 = norm_ledger(t0_all[t0_all["strategy"] == "s_duli_20cm"].copy())
    d20_full = norm_ledger(pd.read_parquet(TRANS_DIR / "duli20cm_trades.parquet"))
    jcols = [c for c in d20_full.columns if c not in b20_t0.columns and c not in ("net_ret", "mtm_pairs_080_json")]
    b20 = b20_t0.merge(d20_full[["buy_date", "code6"] + jcols], on=["buy_date", "code6"], how="left")
    b20["sub_id"] = "B_s_duli_20cm"

    c4b = norm_ledger(pd.read_parquet(TRANS_DIR / "duli4b_trades.parquet"))
    d4b_25 = pd.read_csv(RP_DIR / "step4_duli4b_25_26_trades.csv")
    d4b_25["buy_date"] = d4b_25["buy_date"].astype(str).str[:10]
    d4b_25["code6"] = d4b_25["code6"].astype(str).str.zfill(6)
    c4b = c4b.merge(d4b_25[["buy_date", "code6", "amt_T", "a14_ok"]], on=["buy_date", "code6"], how="left")
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]
    c4b_clean = c4b[~c4b["zdjk_ext"]].copy()
    c4b_clean["sub_id"] = "C_s_duli_4b"

    all_codes = sorted(set(a1_b35["code6"]) | set(a2_full["code6"]) | set(b20["code6"]) | set(c4b_clean["code6"]))

    # Load SFC for all codes + market max streak / zdjk count per day
    sfc_all = pq.read_table(
        c26.SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
                 "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "dist_ma20",
                 "is_zt", "is_dt", "is_yizi", "streak", "first_seal_hhmm", "reopen_cnt",
                 "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
                 "zdjk_active", "reg_letter_10d"],
        filters=[("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc_all["date"] = sfc_all["date"].astype(str).str[:10]
    sfc_all["code6"] = sfc_all["code6"].astype(str).str.zfill(6)
    # Market daily regulatory & height stats (T and T-1)
    mkt_reg = sfc_all.groupby("date").agg(
        mkt_max_stk=("streak", "max"),
        mkt_zdjk_cnt=("zdjk_active", "sum"),
        mkt_reglet_cnt=("reg_letter_10d", lambda s: (s.fillna(0) > 0).sum()),
        mkt_amt_T=("amt_yi", lambda s: s.sum() / 10000.0),
    ).sort_index()
    mkt_reg_t1 = mkt_reg.shift(1).add_prefix("t1_")
    mkt_ctx_df = mkt_reg.join(mkt_reg_t1).reset_index()

    sfc = sfc_all[sfc_all["code6"].isin(all_codes)].sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last").copy()
    sfc["real_turn"] = np.where(sfc["real_free_mcap_yi"].fillna(0) > 0, sfc["amt_yi"] / sfc["real_free_mcap_yi"] * 100.0, sfc["turn_pct"])

    we = pq.read_table(
        SIM / "backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_name", "l2_name", "core_tier", "wave_elo_score", "lead_cnt", "miss_streak", "fatigue_stage"],
        filters=[("code6", "in", all_codes)],
    ).to_pandas()
    we["as_of_date"] = we["as_of_date"].astype(str).str[:10]
    we["code6"] = we["code6"].astype(str).str.zfill(6)
    we = we.drop_duplicates(["as_of_date", "code6"], keep="last")

    u = pd.read_parquet(
        RD1_W2 / "_cache/univ_full_pit.parquet",
        columns=["date", "code6", "t1_lhb_lasa_pct_calc", "t1_yz_all_net_w", "t1_yz_reentry_cnt", "t1_yz_repeat15_cnt",
                 "tgb_mention_cnt", "tgb_kol_cnt", "tgb_bull_cnt", "tgb_bear_cnt",
                 "t1_sw2_amt_surge20", "t1_sw2_t4_reflex", "t1_sw2_spiral_brk", "we_miss_streak"],
    )
    u["date"] = u["date"].astype(str).str[:10]
    u["code6"] = u["code6"].astype(str).str.zfill(6)
    u = u.drop_duplicates(["date", "code6"], keep="last")

    # ==========================================================
    # PART A: SUBACCOUNT A (A1_S4Pure_b35 & A2_C3_A14) TGB AUDIT
    # ==========================================================
    print("=== PART A: INSPECT ALL A1 & A2 LOSERS & FACTOR FILTERS (2025-2026) ===")
    a1_e = a1_b35.merge(sfc.add_prefix("s_"), left_on=["sig_date", "code6"], right_on=["s_date", "s_code6"], how="left")
    a1_e = a1_e.merge(we, left_on=["sig_date", "code6"], right_on=["as_of_date", "code6"], how="left")
    a1_e = a1_e.merge(u, left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left")
    a1_e = a1_e.merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))

    a2_e = a2_a14.merge(sfc.add_prefix("s_"), left_on=["sig_date", "code6"], right_on=["s_date", "s_code6"], how="left")
    a2_e = a2_e.merge(we, left_on=["sig_date", "code6"], right_on=["as_of_date", "code6"], how="left")
    a2_e = a2_e.merge(u, left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left")
    a2_e = a2_e.merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))

    a2_f_e = a2_full.merge(sfc.add_prefix("s_"), left_on=["sig_date", "code6"], right_on=["s_date", "s_code6"], how="left")
    a2_f_e = a2_f_e.merge(we, left_on=["sig_date", "code6"], right_on=["as_of_date", "code6"], how="left")
    a2_f_e = a2_f_e.merge(u, left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left")
    a2_f_e = a2_f_e.merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))

    print("--- A1_S4Pure_b35 2025-2026 losers (net_ret_080 <= 0) ---")
    print(a1_e[(a1_e["buy_date"] >= "2025-01-01") & (a1_e["net_ret_080"] <= 0)][
        ["buy_date", "code6", "name", "net_ret_080", "open_ret", "ds_zt", "real_turn", "min_abn_space", "t1_mkt_t", "s_lhb_lasa_buy_pct", "s_lhb_youzi_net_yi", "s_first_seal_hhmm", "miss_streak", "t1_adv_pct"]
    ].round(3).to_string(index=False))

    print("\n--- A2_C3_A14 2025-2026 all 20 rows ---")
    print(a2_e[a2_e["buy_date"] >= "2025-01-01"][
        ["buy_date", "code6", "name", "net_ret_080", "t1_ds_zt", "t1_min_abn_space", "t1_mkt_t", "s_lhb_lasa_buy_pct", "s_lhb_youzi_net_yi", "miss_streak", "t1_adv_pct", "picked_1slot"]
    ].round(3).to_string(index=False))

    # Test TGB factors B1, B3, and >=1.3T on A1, A2_A14, A2_Full, and Combo (2025-2026)
    print("\n--- PART A FACTOR ABLATIONS (E25_26, 120bps & 150bps & exTop1) ---")
    a_tests = [
        ("A1_base", a1_e, lambda d: pd.Series(True, index=d.index)),
        ("A1_ge1.3T", a1_e, lambda d: d["t1_mkt_t"] >= 1.3),
        ("A1_lasa_lt20", a1_e, lambda d: d["s_lhb_lasa_buy_pct"].fillna(0) < 20.0),
        ("A1_miss_le1", a1_e, lambda d: d["miss_streak"].fillna(0) <= 1),
        ("A1_sp_ge2.5", a1_e, lambda d: d["min_abn_space"] >= 2.5),
        ("A2_A14_base", a2_e, lambda d: pd.Series(True, index=d.index)),
        ("A2_A14_sp_ge2.0", a2_e, lambda d: d["t1_min_abn_space"] >= 2.0),
        ("A2_A14_sp_ge2.5", a2_e, lambda d: d["t1_min_abn_space"] >= 2.5),
        ("A2_A14_sp_ge3.0", a2_e, lambda d: d["t1_min_abn_space"] >= 3.0),
        ("A2_A14_ge1.3T", a2_e, lambda d: d["t1_mkt_t"] >= 1.3),
        ("A2_A14_lasa_lt20", a2_e, lambda d: d["s_lhb_lasa_buy_pct"].fillna(0) < 20.0),
        ("A2_Full_base", a2_f_e, lambda d: pd.Series(True, index=d.index)),
        ("A2_Full_sp_ge2.5", a2_f_e, lambda d: d["t1_min_abn_space"] >= 2.5),
        ("A2_Full_lasa_lt20", a2_f_e, lambda d: d["s_lhb_lasa_buy_pct"].fillna(0) < 20.0),
        ("A2_Full_miss_le1", a2_f_e, lambda d: d["miss_streak"].fillna(0) <= 1),
    ]
    for nm, df_src, fn in a_tests:
        sub = df_src[fn(df_src)].copy()
        m25 = eval_slice(sub, cal, c3_ret, "2025-01-01", "2025-12-31", 1)
        m26 = eval_slice(sub, cal, c3_ret, "2026-01-01", "2026-12-14", 1)
        mall = eval_slice(sub, cal, c3_ret, "2025-01-01", "2026-12-14", 1)
        print(f"  {nm:18s} | E25_26 n={mall['exec_n']:2d}/{mall['pool_n']:2d} wr={mall['wr%']:5.1f}% 80x={mall['nav_80x']:6.3f} 120x={mall['nav_120x']:6.3f} 150x={mall['nav_150x']:6.3f} ex1={mall['exTop1_80x']:6.3f} mdd={mall['mdd_80%']:6.2f}% | P2={m25['nav_80x']:5.3f} P3={m26['nav_80x']:5.3f}")

    # ==========================================================
    # PART B: SUBACCOUNT B (s_duli_20cm) TGB + EXIT OPTIMIZATION
    # ==========================================================
    print("\n=== PART B: s_duli_20cm TGB FACTORS & EXIT TREES (2025, 26H1, 26H2) ===")
    b20_e = b20.merge(sfc.add_prefix("s_"), left_on=["sig_date", "code6"], right_on=["s_date", "s_code6"], how="left")
    b20_e = b20_e.merge(we, left_on=["sig_date", "code6"], right_on=["as_of_date", "code6"], how="left")
    b20_e = b20_e.merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))
    b20_e = b20_e.merge(u, left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left", suffixes=("", "_u"))

    # Compute D1W4_D3C & D1W4_TRAIL_8_5_D4C & D1W4_TRAIL_8_5_D3C exact MTM & returns
    stk20 = {}
    for c6, g in sfc[sfc["code6"].isin(b20_e["code6"].unique())].groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        stk20[c6] = {
            "dates": dts, "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "adj_c": g["adj_close"].to_numpy(float), "qfs": g["qfq_factor"].to_numpy(float),
            "is_zt": g["is_zt"].fillna(False).to_numpy(bool), "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }

    def build_20_exit_df(df_in: pd.DataFrame, exit_mode: str, daily_cap: int = 99) -> pd.DataFrame:
        d = df_in.copy()
        if daily_cap < 99:
            d = d.sort_values(["buy_date", "sc_6pt", "rank_score", "amt_yi"], ascending=[True, False, False, False])
            d = d.groupby("buy_date", sort=False).head(daily_cap).copy()
        if exit_mode == "BASE":
            return norm_ledger(d)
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

            if d1_intra <= -0.04:
                xk, xpx, xhh, xrs = resolve_dt(ei + 1, "D1Weak_D2Open")
            else:
                cap_off = 2 if "D3C" in exit_mode else 3  # D3_Close is ei+2, D4_Close is ei+3
                trail_trig = 0.08 if "TRAIL8" in exit_mode else (0.10 if "TRAIL10" in exit_mode else 99.0)
                trail_dd = 0.05 if "DD5" in exit_mode else 0.06
                pk = max(0.0, (s["high"][ei] / q0) / e_adj - 1.0)
                xk, xpx, xhh, xrs = None, None, None, None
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
                    # k >= ei + cap_off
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
            row.update({
                "exit_date": s["dates"][xk], "exit_hhmm": xhh, "exit_reason": xrs,
                "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs),
            })
            rows.append(row)
        return norm_ledger(pd.DataFrame(rows))

    b20_ge17 = b20_e[b20_e["amt_t1_T"] >= 1.7].copy()
    b_tests = [
        ("B0_BASE_ge17T", b20_ge17, "BASE", 99, lambda d: pd.Series(True, index=d.index)),
        ("B1_sc4plus", b20_ge17, "BASE", 99, lambda d: d["sc_6pt"] >= 4),
        ("B2_amt12plus", b20_ge17, "BASE", 99, lambda d: d["amt_yi"] >= 12.0),
        ("B3_amt15plus", b20_ge17, "BASE", 99, lambda d: d["amt_yi"] >= 15.0),
        ("B4_sc4_cap2", b20_ge17, "BASE", 2, lambda d: d["sc_6pt"] >= 4),
        ("B5_sc4_cap1", b20_ge17, "BASE", 1, lambda d: d["sc_6pt"] >= 4),
        ("B6_cap2_noFilter", b20_ge17, "BASE", 2, lambda d: pd.Series(True, index=d.index)),
        ("B7_cap1_noFilter", b20_ge17, "BASE", 1, lambda d: pd.Series(True, index=d.index)),
        ("B8_sp10d_ge12", b20_ge17, "BASE", 99, lambda d: d["space_10d100_t1"] >= 12.0),
        ("B9_instNeg_le1", b20_ge17, "BASE", 99, lambda d: d["n_inst_neg"].fillna(0) <= 1),
        ("B10_distMA20_le28", b20_ge17, "BASE", 99, lambda d: d["s_dist_ma20"].fillna(0) <= 0.28),
        ("B11_gap_ge_m25", b20_ge17, "BASE", 99, lambda d: (d["entry_gap_pct"] >= -2.5) | (d["amt_yi"] >= 30.0)),
        ("B12_lasa_lt15", b20_ge17, "BASE", 99, lambda d: d["s_lhb_lasa_buy_pct"].fillna(0) < 15.0),
        ("B13_miss_le1", b20_ge17, "BASE", 99, lambda d: d["miss_streak"].fillna(0) <= 1),
        ("B14_EXIT_D3C", b20_ge17, "D3C", 99, lambda d: pd.Series(True, index=d.index)),
        ("B15_EXIT_TRAIL8_DD6_D4C", b20_ge17, "TRAIL8_DD6_D4C", 99, lambda d: pd.Series(True, index=d.index)),
        ("B16_EXIT_TRAIL8_DD6_D3C", b20_ge17, "TRAIL8_DD6_D3C", 99, lambda d: pd.Series(True, index=d.index)),
        ("B17_sc4_cap2_D3C", b20_ge17, "D3C", 2, lambda d: d["sc_6pt"] >= 4),
        ("B18_sc4_cap2_TR8_D4C", b20_ge17, "TRAIL8_DD6_D4C", 2, lambda d: d["sc_6pt"] >= 4),
        ("B19_sc4_sp12_cap2_D3C", b20_ge17, "D3C", 2, lambda d: (d["sc_6pt"] >= 4) & (d["space_10d100_t1"] >= 12.0)),
    ]
    for nm, df_src, exm, dcap, fn in b_tests:
        sub = df_src[fn(df_src)].copy()
        ex_df = build_20_exit_df(sub, exm, dcap)
        # Print BOTH pool-level DEW and 2-slot FIFO across 26H1 and 26H2
        h1 = ex_df[(ex_df["buy_date"] >= "2026-01-01") & (ex_df["buy_date"] <= "2026-06-30")]
        h2 = ex_df[ex_df["buy_date"] >= "2026-07-01"]
        m_h1 = eval_slice(h1, cal, c3_ret, "2026-01-01", "2026-06-30", 2)
        m_h2_1s = eval_slice(h2, cal, c3_ret, "2026-07-01", "2026-12-14", 1)
        m_h2_2s = eval_slice(h2, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
        h2_wr = (h2["net_ret_080"] > 0).mean() * 100 if len(h2) else 0
        h2_avg = h2["net_ret_080"].mean() * 100 if len(h2) else 0
        h2_dew = m_h2_2s["dew_avg80%"]
        print(f"  {nm:23s} | 26H2 pool n={len(h2):2d} wr={h2_wr:5.1f}% avg={h2_avg:+5.2f}% dew={h2_dew:+5.2f}% | 2s: 80x={m_h2_2s['nav_80x']:.3f} 120x={m_h2_2s['nav_120x']:.3f} ex1={m_h2_2s['exTop1_80x']:.3f} mdd={m_h2_2s['mdd_80%']:6.2f}% | 1s: 80x={m_h2_1s['nav_80x']:.3f} | 26H1_2s={m_h1['nav_80x']:.3f}(n={len(h1)})")

    # ==========================================================
    # PART C: SUBACCOUNT C (s_duli_4b) REGIME SWITCH & EXIT AUDIT
    # ==========================================================
    print("\n=== PART C: s_duli_4b FULL 21-26 & 25-26 REGIME / TGB / EXIT SCAN ===")
    c4_e = c4b_clean.merge(mkt_ctx_df, left_on="buy_date", right_on="date", how="left")
    c4_e = c4_e.merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))
    c4_e = c4_e.merge(sfc.add_prefix("s_"), left_on=["buy_date", "code6"], right_on=["s_date", "s_code6"], how="left")
    c4_e["amt_T_use"] = c4_e["amt_T"].fillna(c4_e["mkt_amt_T"])
    c4_e["t1_amt_T_use"] = c4_e["t1_mkt_amt_T"].fillna(c4_e["t1_mkt_t"])
    # Check same-day count of duli4b
    day_cnt = c4_e.groupby("buy_date")["code6"].transform("count")
    c4_e["same_day_cnt"] = day_cnt
    # Also attach T-1 zdjk/reg_letter & T-1 mkt_amt_ratio_20d
    print("--- 2025 vs 2026_01_06 vs 2026_07_09 vs 2026_10_12 Summary Stats ---")
    for tg, msk in [
        ("21_24", c4_e["buy_date"] < "2025-01-01"),
        ("2025_all", (c4_e["buy_date"] >= "2025-01-01") & (c4_e["buy_date"] < "2026-01-01")),
        ("2025_1.3_1.85T", (c4_e["buy_date"] >= "2025-01-01") & (c4_e["buy_date"] < "2026-01-01") & c4_e["t1_amt_T_use"].between(1.30, 1.85)),
        ("26H1_all", (c4_e["buy_date"] >= "2026-01-01") & (c4_e["buy_date"] < "2026-07-01")),
        ("26_07_09", (c4_e["buy_date"] >= "2026-07-01") & (c4_e["buy_date"] < "2026-10-01")),
        ("26_10_12", c4_e["buy_date"] >= "2026-10-01"),
    ]:
        s = c4_e[msk]
        if s.empty:
            continue
        print(f"  {tg:15s}: n={len(s):2d} wr={(s['net_ret_080']>0).mean()*100:5.1f}% avg={s['net_ret_080'].mean()*100:+6.2f}% med_t1_amt={s['t1_amt_T_use'].median():.2f}T med_adv={s['t1_adv_pct'].median():.1f}% med_zdjk={s['t1_mkt_zdjk_cnt'].median():.0f} med_maxstk={s['t1_mkt_max_stk'].median():.0f}")

    # Test B7, B8 & physical regime switches across IS(21-25), 25-26, 26H1, 26H2
    print("\n--- PART C REGIME SWITCH ABLATIONS (Strict T-1 only vs 14:55 same-day breadth) ---")
    c_tests = [
        ("C0_RAW_ALL", lambda d: pd.Series(True, index=d.index)),
        ("C1_t1_1.3_1.85T", lambda d: d["t1_amt_T_use"].between(1.30, 1.85)),
        ("C2_t1_1.3_1.80T", lambda d: d["t1_amt_T_use"].between(1.30, 1.80)),
        ("C3_t1_1.3_1.90T", lambda d: d["t1_amt_T_use"].between(1.30, 1.90)),
        ("C4_t1_1.2_1.85T", lambda d: d["t1_amt_T_use"].between(1.20, 1.85)),
        ("C5_t1_adv_lt55", lambda d: d["t1_adv_pct"] < 55.0),
        ("C6_t1_1.3_1.85T_adv55", lambda d: d["t1_amt_T_use"].between(1.30, 1.85) & (d["t1_adv_pct"] < 55.0)),
        ("C7_t1_1.3_1.85T_sday2", lambda d: d["t1_amt_T_use"].between(1.30, 1.85) & (d["same_day_cnt"] <= 2)),
        ("C8_t1_1.3_1.85T_rat115", lambda d: d["t1_amt_T_use"].between(1.30, 1.85) & (d["t1_mkt_amt_ratio_20d"] <= 1.15)),
        ("C9_t1_1.3_1.85T_zdjk_ge1", lambda d: d["t1_amt_T_use"].between(1.30, 1.85) & (d["t1_mkt_zdjk_cnt"] >= 1)),
        ("C10_t1_1.3_1.85T_maxstk_le5", lambda d: d["t1_amt_T_use"].between(1.30, 1.85) & (d["t1_mkt_max_stk"] <= 5)),
        ("C11_today_1.3_1.85T", lambda d: d["amt_T_use"].between(1.30, 1.85)),
        ("C12_today_1.3_1.85T_sday2", lambda d: d["amt_T_use"].between(1.30, 1.85) & (d["same_day_cnt"] <= 2)),
    ]
    for nm, fn in c_tests:
        sub = c4_e[fn(c4_e)].copy()
        m_is = eval_slice(sub, cal, c3_ret, "2021-01-01", "2025-12-31", 1)
        m_25 = eval_slice(sub, cal, c3_ret, "2025-01-01", "2025-12-31", 1)
        m_26 = eval_slice(sub, cal, c3_ret, "2026-01-01", "2026-12-14", 1)
        m_h2 = eval_slice(sub, cal, c3_ret, "2026-07-01", "2026-12-14", 1)
        m_2526 = eval_slice(sub, cal, c3_ret, "2025-01-01", "2026-12-14", 1)
        print(f"  {nm:26s} | IS={m_is['nav_80x']:5.3f}(n={m_is['exec_n']:2d}) | 25={m_25['nav_80x']:5.3f}(n={m_25['exec_n']:2d}) | 26={m_26['nav_80x']:5.3f}(n={m_26['exec_n']:2d}) | H2={m_h2['nav_80x']:5.3f}(n={m_h2['exec_n']:2d},wr={m_h2['wr%']:4.1f}%) | E25_26={m_2526['nav_80x']:5.3f}/120x={m_2526['nav_120x']:5.3f}(ex1={m_2526['exTop1_80x']:5.3f})")

    print(f"\n[03_optimize_abc_tgb DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
