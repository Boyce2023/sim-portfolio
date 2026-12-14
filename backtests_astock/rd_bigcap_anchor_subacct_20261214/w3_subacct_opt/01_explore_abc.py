#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_explore_abc.py — Align 2021-2026 PIT baselines for Subaccounts A, B, C and inspect TGB/microstructure features."""
from __future__ import annotations

import json, os, sys, time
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
OUT_DIR.mkdir(parents=True, exist_ok=True)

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


def eval_windows(df: pd.DataFrame, cal: list[str], c3_ret: dict[str, float], n_slots: int, windows: list[tuple[str, str, str]]) -> pd.DataFrame:
    rows = []
    for wname, lo, hi in windows:
        m = w3s.compute_sub_window_metrics(df, cal, c3_ret, lo, hi, n_slots=n_slots, lock_same_stock=True)
        cal_w = [d for d in cal if lo <= d <= hi]
        picked = w3s.pick_nslot_fifo(df[(df["buy_date"] >= lo) & (df["buy_date"] <= hi)], n_slots=n_slots, lock_same_stock=True)
        nav200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
        m["nav_200x"] = round(nav200, 4)
        # Monthly positive rate
        if not picked.empty:
            picked["ym"] = picked["buy_date"].astype(str).str[:7]
            m_rets = picked.groupby("ym")["net_ret_080"].apply(lambda s: float(np.prod(1.0 + s / n_slots) - 1.0))
            m["pos_months"] = f"{int((m_rets > 0).sum())}/{len(m_rets)}"
            # Utilization: active days / cal_w days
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

    # 1. Load Subaccount A1: s_abn12 S4_Pure
    abn_raw = pd.read_parquet(TRANS_DIR / "abn12_purify_trades.parquet")
    abn_raw["buy_date"] = abn_raw["buy_date"].astype(str).str[:10]
    abn_raw["sig_date"] = abn_raw["sig_date"].astype(str).str[:10]
    abn_raw["code6"] = abn_raw["code6"].astype(str).str.zfill(6)
    abn_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in abn_raw.itertuples(index=False)]
    op = abn_raw["open_ret"]
    b35 = op.between(-0.035 - 1e-9, 0.035 + 1e-9)
    yel = (~b35) & op.between(-0.045 - 1e-9, 0.040 + 1e-9) & (abn_raw["ds_zt"] <= 2) & (abn_raw["real_turn"] >= 45.0) & (abn_raw["min_abn_space"] <= 10.0)
    a1_b35 = abn_raw[abn_raw["ds_zt"].between(1, 2) & b35 & (~abn_raw["zdjk_ext"])].copy()
    a1_yel = abn_raw[abn_raw["ds_zt"].between(1, 2) & (b35 | yel) & (~abn_raw["zdjk_ext"])].copy()
    a1_b35["sub_id"] = "A1_S4Pure_b35"
    a1_yel["sub_id"] = "A1_S4Pure_YelK1"

    # 2. Load Subaccount A2: C3_AbnCtrl_A14 & C3_Full
    cand = pd.read_parquet(RD1_W3 / "final_candidates_ledger.parquet")
    c3_raw = cand[cand["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy()
    c3_raw["buy_date"] = c3_raw["buy_date"].astype(str).str[:10]
    c3_raw["sig_date"] = c3_raw["sig_date"].astype(str).str[:10]
    c3_raw["code6"] = c3_raw["code6"].astype(str).str.zfill(6)
    c3_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c3_raw.itertuples(index=False)]
    a2_a14 = c3_raw[c3_raw["a14_pass"] & (~c3_raw["zdjk_ext"])].copy()
    a2_full = c3_raw[~c3_raw["zdjk_ext"]].copy()
    a2_a14["sub_id"] = "A2_C3_A14"
    a2_full["sub_id"] = "A2_C3_Full"

    print(f"A1_b35: n={len(a1_b35)} (zdjk_dropped={int((abn_raw['ds_zt'].between(1,2) & b35 & abn_raw['zdjk_ext']).sum())})")
    print(f"A1_yel: n={len(a1_yel)}")
    print(f"A2_C3_A14: n={len(a2_a14)} (2025+={(a2_a14['buy_date']>='2025-01-01').sum()}, zdjk_dropped={int((c3_raw['a14_pass'] & c3_raw['zdjk_ext']).sum())})")
    print(f"A2_C3_Full: n={len(a2_full)} (2025+={(a2_full['buy_date']>='2025-01-01').sum()})")

    # Check exact overlap between A1 and A2
    p_a1 = set(zip(a1_b35["buy_date"], a1_b35["code6"]))
    p_a2 = set(zip(a2_a14["buy_date"], a2_a14["code6"]))
    p_a2f = set(zip(a2_full["buy_date"], a2_full["code6"]))
    print("Overlap pairs A1_b35 vs A2_A14:", len(p_a1 & p_a2), "vs A2_Full:", len(p_a1 & p_a2f))
    print("Overlap dates 2025+ A1_b35 vs A2_A14:", len(set(a1_b35.loc[a1_b35["buy_date"]>="2025-01-01","buy_date"]) & set(a2_a14.loc[a2_a14["buy_date"]>="2025-01-01","buy_date"])))

    # Combine A1 + A2 (2025-2026) and compare 1-slot vs 2-slot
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

    print("\n=== SUBACCOUNT A: STANDALONE vs COMBINED (1-slot & 2-slot) ===")
    for tag, df_t, ns in [
        ("A1_S4Pure_b35_1s", a1_b35, 1),
        ("A1_S4Pure_YelK1_1s", a1_yel, 1),
        ("A2_C3_A14_1s", a2_a14, 1),
        ("A2_C3_Full_1s", a2_full, 1),
        ("Combo_b35_C3A14_1s", a_combo_a14, 1),
        ("Combo_b35_C3A14_2s", a_combo_a14, 2),
        ("Combo_Yel_C3A14_1s", a_combo_yel_a14, 1),
        ("Combo_Yel_C3A14_2s", a_combo_yel_a14, 2),
        ("Combo_b35_C3Full_1s", a_combo_full, 1),
        ("Combo_b35_C3Full_2s", a_combo_full, 2),
    ]:
        ev = eval_windows(df_t, cal, c3_ret, ns, wins)
        ev = ev[ev["window"].isin(["P2_2025", "P3_2026", "P4_26H2", "E25_26"])]
        print(f"\n--- {tag} ---")
        print(ev[["window", "pool_n", "exec_n", "wr%", "avg80%", "plr", "nav_80x", "nav_120x", "nav_150x", "nav_200x", "mdd_80%", "ex300_80x", "exTop1_80x", "exTop1_stock_80x", "pos_months", "util%"]].to_string(index=False))

    # 3. Load Subaccount B: s_duli_20cm (from tier0_full_25_26_pit.parquet + duli20cm_trades.parquet)
    t0_all = pd.read_parquet(RP_DIR / "tier0_full_25_26_pit.parquet")
    b20_t0 = t0_all[t0_all["strategy"] == "s_duli_20cm"].copy()
    b20_t0["buy_date"] = b20_t0["buy_date"].astype(str).str[:10]
    b20_t0["sig_date"] = b20_t0["sig_date"].astype(str).str[:10]
    b20_t0["code6"] = b20_t0["code6"].astype(str).str.zfill(6)
    b20_t0["net_ret_080"] = b20_t0["net_ret"].astype(float)

    d20_full = pd.read_parquet(TRANS_DIR / "duli20cm_trades.parquet")
    d20_full["buy_date"] = d20_full["buy_date"].astype(str).str[:10]
    d20_full["code6"] = d20_full["code6"].astype(str).str.zfill(6)
    join_cols = [c for c in d20_full.columns if c not in b20_t0.columns and c not in ("net_ret", "mtm_pairs_080_json")]
    b20 = b20_t0.merge(d20_full[["buy_date", "code6"] + join_cols], on=["buy_date", "code6"], how="left")

    # 4. Load Subaccount C: s_duli_4b (from duli4b_trades.parquet + A14/zdjk)
    c4b = pd.read_parquet(TRANS_DIR / "duli4b_trades.parquet")
    c4b["buy_date"] = c4b["buy_date"].astype(str).str[:10]
    c4b["sig_date"] = c4b["sig_date"].astype(str).str[:10]
    c4b["code6"] = c4b["code6"].astype(str).str.zfill(6)
    d4b_25 = pd.read_csv(RP_DIR / "step4_duli4b_25_26_trades.csv")
    d4b_25["buy_date"] = d4b_25["buy_date"].astype(str).str[:10]
    d4b_25["code6"] = d4b_25["code6"].astype(str).str.zfill(6)
    c4b = c4b.merge(d4b_25[["buy_date", "code6", "amt_T", "a14_ok", "bnd2_idle_eod", "bnd2_no_blk_t1"]], on=["buy_date", "code6"], how="left")
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]

    # Enrich A1, A2, B20, C4b with univ_full_pit + stock_flow_chip_pit + wave_elo + mkt_breadth
    all_codes = sorted(set(a1_yel["code6"]) | set(a2_full["code6"]) | set(b20["code6"]) | set(c4b["code6"]))
    sfc_cols = [
        "date", "code6", "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "dd_from_20d_high", "dist_ma5", "dist_ma20",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
    ]
    sfc = pq.read_table(c26.SFC_PQ, columns=sfc_cols, filters=[("code6", "in", all_codes), ("date", ">=", "2021-01-01")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc["real_turn_calc"] = np.where(sfc["real_free_mcap_yi"].fillna(0) > 0, sfc["amt_yi"] / sfc["real_free_mcap_yi"] * 100.0, sfc["turn_pct"])
    sfc = sfc.drop_duplicates(["date", "code6"], keep="last")

    we = pq.read_table(
        SIM / "backtests_astock2/rd064_wave_leader_engine_20261214/stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "code6", "l1_name", "l2_name", "core_tier", "wave_elo_score", "lead_cnt", "miss_streak", "fatigue_stage", "wave_elo_rank_in_l2"],
        filters=[("code6", "in", all_codes)],
    ).to_pandas()
    we["as_of_date"] = we["as_of_date"].astype(str).str[:10]
    we["code6"] = we["code6"].astype(str).str.zfill(6)
    we = we.drop_duplicates(["as_of_date", "code6"], keep="last")

    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]

    u = pd.read_parquet(
        RD1_W2 / "_cache/univ_full_pit.parquet",
        columns=[
            "date", "code6", "t1_lhb_lasa_pct_calc", "t1_yz_all_net_w", "t1_yz_reentry_cnt", "t1_yz_repeat15_cnt",
            "t1_fyz_net_w", "t1_fyz_cnt", "t1_zydl_net_w", "t1_lhb_prev15_days",
            "tgb_mention_cnt", "tgb_kol_cnt", "tgb_core4_cnt", "tgb_conv_core_cnt", "tgb_bull_cnt", "tgb_pure_bull_cnt", "tgb_bear_cnt",
            "t1_sw2_amt_surge20", "t1_sw2_zt1d", "t1_sw2_t4_reflex", "t1_sw2_spiral_brk",
            "t1_mkt_max_streak", "t1_mkt_zt_cnt", "t1_mkt_dt_cnt",
        ],
    )
    u["date"] = u["date"].astype(str).str[:10]
    u["code6"] = u["code6"].astype(str).str.zfill(6)
    u = u.drop_duplicates(["date", "code6"], keep="last")

    # Inspect B (duli20cm >=1.7T in 26H2) with enriched T-1 features
    b20_h2 = b20[(b20["buy_date"] >= "2026-07-01") & (b20["amt_t1_T"] >= 1.7)].copy()
    b20_h2 = b20_h2.merge(sfc.add_prefix("sig_"), left_on=["sig_date", "code6"], right_on=["sig_date", "sig_code6"], how="left")
    b20_h2 = b20_h2.merge(we, left_on=["sig_date", "code6"], right_on=["as_of_date", "code6"], how="left")
    b20_h2 = b20_h2.merge(mb, left_on="buy_date", right_on="date", how="left")
    b20_h2 = b20_h2.merge(u, left_on=["buy_date", "code6"], right_on=["date", "code6"], how="left")

    print("\n=== SUBACCOUNT B: duli20cm 26H2 >=1.7T (n=34) DETAILED DIAGNOSTICS ===")
    dcols = [
        "buy_date", "code6", "name", "net_ret_080", "exit_reason", "entry_gap_pct",
        "lhb_inst_net_1d_yi", "sig_lhb_youzi_net_yi", "sig_lhb_quant_net_yi", "sig_lhb_lasa_buy_pct",
        "sig_first_seal_hhmm", "sig_reopen_cnt", "sig_real_turn_calc", "space_10d100_t1", "space_30d200_t1",
        "miss_streak", "fatigue_stage", "core_tier", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt",
        "tgb_mention_cnt", "tgb_bull_cnt", "tgb_bear_cnt", "sub_rk_spread_2d", "sub_ext_zt_amt_share", "sc_6pt",
    ]
    print(b20_h2[dcols].round(3).to_string(index=False))

    # Inspect C (duli4b 2025-2026) with market breadth & streak context
    c4b_25 = c4b[c4b["buy_date"] >= "2025-01-01"].copy()
    c4b_25 = c4b_25.merge(mb, left_on="buy_date", right_on="date", how="left")
    c4b_25 = c4b_25.merge(sfc.add_prefix("sig_"), left_on=["buy_date", "code6"], right_on=["sig_date", "sig_code6"], how="left")
    c4b_25 = c4b_25.merge(we, left_on=["buy_date", "code6"], right_on=["as_of_date", "code6"], how="left")
    # Also attach T-1 market max streak from SFC
    stk_max = sfc[~sfc["is_zt"].isna()].groupby("date")["streak"].max().rename("mkt_max_stk").reset_index()
    stk_max["t1_mkt_max_stk"] = stk_max["mkt_max_stk"].shift(1)
    c4b_25 = c4b_25.merge(stk_max, left_on="buy_date", right_on="date", how="left", suffixes=("", "_stk"))
    # Also count daily zdjk & reg_letter across market as regulatory heat proxy
    print("\n=== SUBACCOUNT C: duli4b 2026H2 (n=13) DETAILED DIAGNOSTICS ===")
    c4_h2 = c4b_25[c4b_25["buy_date"] >= "2026-07-01"].sort_values("buy_date")
    c4_cols = [
        "buy_date", "exit_date", "code6", "name", "amt_T", "a14_ok", "zdjk_ext", "net_ret_080",
        "adv_pct", "t1_adv_pct", "zt_cnt", "dt_cnt", "t1_zt_cnt", "t1_dt_cnt", "mkt_max_stk", "t1_mkt_max_stk",
        "sig_real_turn_calc", "sig_open_ret", "sig_ret", "miss_streak", "l1_name",
    ]
    print(c4_h2[c4_cols].round(3).to_string(index=False))
    print(f"\n[01_explore_abc DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
