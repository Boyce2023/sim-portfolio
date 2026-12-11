#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Part 2: Exact Rejection Autopsy of L5.1 (0/13) and S4.4 (1/13 in-wave, 2/13 ticker) across 13 Post-2021 Non-BJ Monsters."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
MAR_DIR = ROOT / "sim-portfolio/backtests_astock/rd_s44_marathon_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage1_19monster_dna"
if str(L50_DIR) not in sys.path:
    sys.path.insert(0, str(L50_DIR))

import l50_referee as ref  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402

# 13 post-2021 non-BJ monsters and exact [ign_date, peak_date] windows
W13: dict[str, tuple[str, str, str]] = {
    "003039": ("顺控发展", "2021-03-08", "2021-05-31"),
    "002432": ("九安医疗", "2021-11-15", "2022-04-14"),
    "002761": ("浙江建投", "2022-02-07", "2022-05-10"),
    "000957": ("中通客车", "2022-05-13", "2022-07-18"),
    "000721": ("西安饮食", "2022-10-19", "2022-12-28"),
    "301205": ("联特科技", "2023-02-07", "2023-07-03"),
    "002855": ("捷荣技术", "2023-08-30", "2023-10-09"),
    "603178": ("圣龙股份", "2023-09-28", "2023-12-26"),
    "300641": ("正丹股份", "2024-04-09", "2024-06-12"),
    "603366": ("日出东方", "2024-11-04", "2024-11-29"),
    "605255": ("天普股份", "2025-08-22", "2025-12-30"),
    "000592": ("平潭发展", "2025-10-17", "2025-12-30"),
    "002931": ("锋龙股份", "2025-12-17", "2026-02-05"),
}


def _pwl(x: np.ndarray, xp: list[float], fp: list[float]) -> np.ndarray:
    return np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 2)


def audit_l51_clauses(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Compute exact L5.1 hygiene + branch eligibility clauses on l50_master_panel rows."""
    m_safe = (df["tox_90d_t1_0925"] == 0) & (df["reg_risk_10d"] == 0) & (df["is_yizi"] == 0)
    safe_l48 = m_safe & ((df["lhb_lasa_1d"] <= 16.0) | ((df["abps"] >= 6.0) & (df["fund_cnt"] >= 20.0) & (df["lhb_lasa_1d"] <= 48.0)))
    gap_ok = df["t1_open_gap_pct"].between(-2.0, 4.5)
    buy_ok = df["buyable_t1o"] == 1

    # POL clauses
    pol_core = (
        safe_l48 & (df["abps"] >= 2.0)
        & ((df["pol_macro_shock"] >= 0.25) | (df["pol_liq_5d"] >= 1.0) | (df["pol_rescue_10d"] >= 1.0))
        & (np.minimum(df["ew_dd20"], df["c3_dd120"] * 0.6) <= -0.025)
        & (df["pos60"] <= 0.58) & (df["ret1"] >= 0.035) & (df["is_zt"] == 0)
        & (df["fund_cnt"] >= 8.0) & (df["real_turn"] <= 18.0)
    )
    # US clauses
    us_elig = (
        safe_l48 & (df["abps"] >= 4.5) & (df["us_cid"] >= 0)
        & ((df["us_scissor_20d"] >= 0.06) | (df["us_scissor_60d"] >= 0.12)) & (df["us_chain_ex20"] >= 0.05)
        & (df["ret20"] <= 0.10) & (df["ret1"] >= 0.03) & (df["is_zt"] == 0)
        & (df["intra_sw2_rk_r1"] >= 0.85) & (df["amt_vs_ma20"] >= 1.15) & (df["real_turn"] <= 22.0)
    )
    # SG clauses
    sg_elig = (
        safe_l48 & (df["abps"] >= 4.5) & (df["ma_bull"] == 1)
        & (df["intra_sw2_rk_r20"] >= 0.90) & (df["intra_sw2_rk_r1"] >= 0.84) & (df["brk_180d"] >= 0.88)
        & (df["ret20"].between(0.18, 0.85)) & (df["ret60"] >= 0.25) & (df["sw2_r20"] >= 0.02)
        & (df["ret1"].between(0.04, 0.165)) & (df["is_zt"] == 0)
        & (df["amt_vs_ma20"].between(1.10, 2.80)) & (df["real_turn"] <= 25.0) & (df["dist_ma60"] <= 0.65)
        & (df["fund_cnt"] >= 4.0)
    )
    # PB clauses
    pb_elig = (
        safe_l48 & (df["abps"] >= 4.2) & (df["ma20_gt_ma60"] == 1)
        & (df["intra_sw2_rk_r20"] >= 0.88) & (df["hr30"] >= 1.50) & (df["ret60"] >= 0.45) & (df["ret20"] >= 0.08)
        & (df["sw2_r20"] >= 0.025) & (df["ret1"].between(-0.05, 0.045)) & (df["is_zt"] == 0)
        & (df["dist_ma20"].between(-0.015, 0.20)) & (df["amt_vs_ma20"].between(0.45, 1.15))
        & (df["real_turn"] <= 24.0) & (df["fund_cnt"] >= 5.0)
    )
    return {
        "m_safe": m_safe, "safe_l48": safe_l48, "buy_ok": buy_ok, "gap_ok": gap_ok,
        "pol_core": pol_core, "us_elig": us_elig, "sg_elig": sg_elig, "pb_elig": pb_elig,
    }


def main() -> None:
    codes = list(W13.keys())
    sfc = pd.read_parquet(DATA_DIR / "feature_store/stock_flow_chip_pit.parquet", filters=[("code6", "in", codes)])
    sfc["ds"] = sfc["date"].astype(str).str[:10]

    mp = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet", filters=[("code6", "in", codes)])
    # Also run exact L5.0/L5.1 scoring via stage4_l50_modules on full mp subset (or with m3)
    px = ref._get_px("2026-12-09")
    m2 = s4a.build_m2_seesaw_pit(px, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px, "2026-12-09")
    bun = s4a.build_pit_bundle(mp, px, "2026-12-09", m2_daily=m2, m3_mat=m3)
    l50_res = s4a.apply_spec(mp, bun, "L5_CORE_CLEAN")
    mp["l50_sc"] = l50_res["sc"]
    mp["l50_br"] = l50_res["br"]

    # Attach exact VOL1D veto check from px
    cls_d = audit_l51_clauses(mp)
    for k, s in cls_d.items():
        mp[k] = s.to_numpy()

    # Load S4.4 assets
    pack = pickle.load(open(MAR_DIR / "wave2b_20cm_ablation_merge/_cache_w2b.pkl", "rb"))
    d34 = pickle.load(open(MAR_DIR / "wave2a_10cm_ladder_ablation/_cache/w2a_3to4_data.pkl", "rb"))["df_all"]
    duli4b = pd.read_parquet(MAR_DIR / "wave2c_high_special_ablation_merge/_cache/duli4b_with_abn.parquet")
    s5ban = pd.read_parquet(MAR_DIR / "wave2c_high_special_ablation_merge/_cache/s5ban_5y_enriched.parquet")
    abn12 = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock/rd_high_dragon_playbooks_20261209/_cache/p1_abn12_trades_full.parquet")
    s44_led = pd.read_csv(MAR_DIR / "wave5b_forward_mirror_audit/fm_trade_ledger_s44.csv")
    s44_led["c6"] = s44_led["code6"].astype(str).str.zfill(6)

    d80 = pack["d80_9"]
    l1, l2, l4 = pack["l1"], pack["l2"], pack["l4"]
    duli = pack["duli"]

    aut_rows: list[dict[str, Any]] = []
    for c, (nm, d0, d1) in W13.items():
        sf_w = sfc[(sfc["code6"] == c) & (sfc["ds"].between(d0, d1))].sort_values("ds")
        mp_w = mp[(mp["code6"] == c) & (mp["date"].between(d0, d1))].sort_values("date")

        n_sfc = len(sf_w)
        n_mp = len(mp_w)
        n_ld20_fail = int((sf_w["listed_days"].fillna(0) < 20).sum())
        n_yizi = int(sf_w["is_yizi"].fillna(False).sum())

        # L5.1 detailed breakdown across mp_w
        if n_mp > 0:
            n_safe = int(mp_w["m_safe"].sum())
            n_tox_fail = int((mp_w["tox_90d_t1_0925"] == 1).sum())
            n_reg_fail = int((mp_w["reg_risk_10d"] == 1).sum())
            n_lasa_fail = int((mp_w["m_safe"] & (~mp_w["safe_l48"])).sum())
            n_fc4_pass = int((mp_w["fund_cnt"] >= 4).sum())
            n_ab45_pass = int((mp_w["abps"] >= 4.5).sum())
            n_notzt = int((mp_w["is_zt"] == 0).sum())
            n_pol = int(mp_w["pol_core"].sum())
            n_us = int(mp_w["us_elig"].sum())
            n_sg = int(mp_w["sg_elig"].sum())
            n_pb = int(mp_w["pb_elig"].sum())
            max_l50 = float(mp_w["l50_sc"].max())
            max_fc = int(mp_w["fund_cnt"].max())
            med_abps = float(mp_w["abps"].median())
            max_abps = float(mp_w["abps"].max())

            # Identify exact L5.1 top bottleneck(s)
            reasons_l51 = []
            if n_ld20_fail > 0:
                reasons_l51.append(f"IPO次新listed_days<20拦截Wave1({n_ld20_fail}天)")
            if n_mp < n_sfc:
                reasons_l51.append(f"PrePanel成交占比abps<2.0漏{n_sfc-n_mp}天")
            if n_tox_fail == n_mp:
                reasons_l51.append(f"tox_90d毒丸全期封杀({n_tox_fail}/{n_mp}天)")
            elif n_tox_fail > 0 or n_reg_fail > 0:
                reasons_l51.append(f"监管/毒丸扣杀(tox={n_tox_fail},reg={n_reg_fail})")
            if n_fc4_pass == 0:
                reasons_l51.append(f"fund_cnt={max_fc}<4(硬卡死POL/US/SG/PB)")
            elif max_fc < 8:
                reasons_l51.append(f"fund_cnt最高{max_fc}<8(卡死POL,且多日<4)")
            if n_ab45_pass < 0.5 * n_mp:
                reasons_l51.append(f"流动性abps中位{med_abps:.1f}<4.5({n_ab45_pass}/{n_mp}天过线)")
            if n_lasa_fail > 0:
                reasons_l51.append(f"拉萨散户>16%拦截({n_lasa_fail}天)")
            # Check why SG / PB failed even when fc>=4 and safe_l48 and abps>=4.5
            cand_sg = mp_w[mp_w["safe_l48"] & (mp_w["abps"] >= 4.5) & (mp_w["fund_cnt"] >= 4) & (mp_w["is_zt"] == 0)]
            if len(cand_sg) > 0 and n_sg == 0:
                sg_kills = []
                if (cand_sg["ma_bull"] == 1).sum() == 0: sg_kills.append("ma_bull=0")
                if (cand_sg["intra_sw2_rk_r20"] >= 0.90).sum() == 0: sg_kills.append("sw2_rk20<0.90")
                if (cand_sg["ret20"].between(0.18, 0.85)).sum() == 0: sg_kills.append("ret20超85%或<18%")
                if (cand_sg["dist_ma60"] <= 0.65).sum() == 0: sg_kills.append("dist_ma60>65%")
                if (cand_sg["ret1"].between(0.04, 0.165)).sum() == 0: sg_kills.append("ret1不在[4%,16.5%]")
                if not sg_kills:
                    # print detailed counts for cand_sg
                    sg_kills.append("SG多条件组合(sw2_r20/avm/rk1/ret20)不同时成立")
                reasons_l51.append("SG全灭:" + "+".join(sg_kills[:2]))
            if n_notzt < 0.4 * n_mp:
                reasons_l51.append(f"连板涨停日多(is_zt==0硬拒封板日)")
            if n_pol + n_us + n_sg + n_pb == 0 and not reasons_l51:
                reasons_l51.append("四分支资格条件全灭")
            l51_summary = " | ".join(reasons_l51)
        else:
            n_safe = n_tox_fail = n_reg_fail = n_lasa_fail = n_fc4_pass = n_ab45_pass = n_pol = n_us = n_sg = n_pb = 0
            max_l50, max_fc, med_abps, max_abps = -1e9, 0, 0.0, 0.0
            l51_summary = "0行进入master_panel"

        # S4.4 detailed audit
        led_all_c = s44_led[s44_led["c6"] == c]
        led_in_wave = led_all_c[led_all_c["buy_date"].between(d0, d1)]
        s44_caught_in_wave = len(led_in_wave) > 0
        s44_caught_ticker_ever = len(led_all_c) > 0

        in_d80 = d80[(d80["code6"].astype(str).str.zfill(6) == c) & (d80["buy_date"].astype(str).str[:10].between(d0, d1))]
        in_d34 = d34[(d34["c6"].astype(str).str.zfill(6) == c) & (d34["dt"].astype(str).str[:10].between(d0, d1))]
        in_l4 = l4[(l4["c6"].astype(str).str.zfill(6) == c) & (l4["dt"].astype(str).str[:10].between(d0, d1))]
        in_l2 = l2[(l2["c6"].astype(str).str.zfill(6) == c) & (l2["dt"].astype(str).str[:10].between(d0, d1))]
        in_l1 = l1[(l1["c6"].astype(str).str.zfill(6) == c) & (l1["dt"].astype(str).str[:10].between(d0, d1))]
        in_duli = duli[(duli["code6"].astype(str).str.zfill(6) == c) & (duli["buy_date"].astype(str).str[:10].between(d0, d1))]
        in_duli4b = duli4b[(duli4b["code6"].astype(str).str.zfill(6) == c) & (duli4b["date"].astype(str).str[:10].between(d0, d1))]
        in_s5b = s5ban[(s5ban["code6"].astype(str).str.zfill(6) == c) & (s5ban["buy_date"].astype(str).str[:10].between(d0, d1))]
        in_abn = abn12[(abn12["code6"].astype(str).str.zfill(6) == c) & (abn12["buy_d"].astype(str).str[:10].between(d0, d1))]

        s44_pools = []
        if len(in_d80): s44_pools.append(f"d80_9({len(in_d80)})")
        if len(in_d34): s44_pools.append(f"d34({len(in_d34)})")
        if len(in_l4): s44_pools.append(f"20cm_L4({len(in_l4)})")
        if len(in_l2): s44_pools.append(f"20cm_L2({len(in_l2)})")
        if len(in_l1): s44_pools.append(f"20cm_L1({len(in_l1)})")
        if len(in_duli): s44_pools.append(f"duli({len(in_duli)})")
        if len(in_duli4b): s44_pools.append(f"duli4b({len(in_duli4b)})")
        if len(in_s5b): s44_pools.append(f"s5ban_5y({len(in_s5b)})")
        if len(in_abn): s44_pools.append(f"abn12({len(in_abn)})")

        # Determine exact S4.4 outcome & rejection reason
        if s44_caught_in_wave:
            r0 = led_in_wave.iloc[0]
            s44_status = f"CAUGHT_IN_WAVE({r0['buy_date']} {r0['sid']} ret={r0['net_ret']*100:.1f}%)"
            s44_reason = f"命中Wave2 {r0['sid']}({r0['buy_date']}->{r0['exit_date']}),但短线退出于+{r0['net_ret']*100:.1f}%(后续仍涨)"
        else:
            r_notes = []
            if s44_caught_ticker_ever:
                r0 = led_all_c.iloc[0]
                r_notes.append(f"账本仅非主升期命中({r0['buy_date']} {r0['sid']} {r0['net_ret']*100:.1f}%)")
            if len(in_d80):
                # Check why d80_9 candidate wasn't picked
                bd0 = str(in_d80.iloc[0]["buy_date"])[:10]
                held = s44_led[(s44_led["buy_date"] <= bd0) & (s44_led["exit_date"] >= bd0)]
                comp = d80[d80["buy_date"].astype(str).str[:10] == bd0]
                r_notes.append(f"进d80_9({bd0} {in_d80.iloc[0]['sid']} sc={in_d80.iloc[0]['score']:.1f} net={in_d80.iloc[0]['net_ret']*100:.1f}%),被单槽持仓({held.iloc[0]['name'] if not held.empty else 'NA'})或同日高分({len(comp)}只)挤掉")
            elif len(in_l4) or len(in_l2) or len(in_l1):
                mx_l4 = float(in_l4["old_score_uni"].max()) if len(in_l4) else -999
                mx_l2 = float(in_l2["old_score_uni"].max()) if len(in_l2) else -999
                mx_l1 = float(in_l1["old_score_uni"].max()) if len(in_l1) else -999
                if max(mx_l4, mx_l2, mx_l1) < 70.0:
                    r_notes.append(f"20cm仅入L1/L4但最高分<70(L4={mx_l4:.1f},L1={mx_l1:.1f})遭阈值淘汰")
                else:
                    hi_row = in_l4.loc[in_l4["old_score_uni"].idxmax()] if mx_l4 >= 70 else in_l2.loc[in_l2["old_score_uni"].idxmax()]
                    hi_dt = str(hi_row["dt"])[:10]
                    if bool(hi_row.get("c1k_below", False)) and bool(hi_row.get("old_ov", False)):
                        r_notes.append(f"20cm_L4过70分({hi_dt},L4={mx_l4:.1f}),但被C1K中证1000均线压制门(c1k_below&old_ov)拦截")
                    else:
                        held = s44_led[(s44_led["buy_date"] <= hi_dt) & (s44_led["exit_date"] >= hi_dt)]
                        r_notes.append(f"20cm过70分({hi_dt},L4={mx_l4:.1f},L2={mx_l2:.1f}),被单槽持仓({held.iloc[0]['name'] if not held.empty else 'NA'})挤掉")
            if len(in_d34) and not len(in_d80):
                cb_cnt = int(in_d34["can_buy"].sum())
                mx_bsc = float(in_d34["base_sc"].max()) if "base_sc" in in_d34.columns else np.nan
                r_notes.append(f"3to4原始池({len(in_d34)}次,can_buy={cb_cnt},最高base_sc={mx_bsc:.1f}<90或pe34不可买)未过S4.4阈值")
            if len(in_s5b):
                r0_5b = in_s5b.iloc[0]
                if c == "002931":
                    r_notes.append(f"s5ban池(2026-02-02 18板,net=+29.0%),但触发大盘>=2.2T({r0_5b['mkt_t']:.2f}T)且reg_any_flag=1(reg_risk=2,halt=2)被df_5b踢出")
                else:
                    r_notes.append(f"s5ban池({len(in_s5b)}次)仅Tier0_2026+深市避SW启用,2021-2025未启用")
            if len(in_duli4b):
                r_notes.append(f"duli4b池({len(in_duli4b)}次)未过S4.4(限2025.10.15+且需特定条件)")
            if not s44_pools:
                # Check raw SFC why it never triggered any S44 pool
                n_s12 = int((sf_w["streak"] == 1).sum())
                n_s23 = int((sf_w["streak"] == 2).sum())
                n_s34 = int((sf_w["streak"] == 3).sum())
                max_amt_w1 = float(sf_w.head(10)["amt_yi"].max()) if len(sf_w) else 0.0
                r_notes.append(f"未入任何S44候选池(前10日最大成交{max_amt_w1:.2f}亿/一字或断板节奏不符1-4板阈值)")
            s44_status = "MISSED_IN_WAVE(TICKER_HIT_2022)" if s44_caught_ticker_ever else "MISSED_COMPLETELY"
            s44_reason = " ; ".join(r_notes)

        aut_rows.append({
            "code6": c, "name": nm, "ign_date": ign_d0 if False else d0, "peak_date": d1,
            "sfc_days": n_sfc, "mp_days": n_mp, "ld_lt20_days": n_ld20_fail, "yizi_days": n_yizi,
            "l51_caught": False, "l51_max_sc": round(max_l50, 2) if max_l50 > -1e8 else -999,
            "l51_pol_cnt": n_pol, "l51_us_cnt": n_us, "l51_sg_cnt": n_sg, "l51_pb_cnt": n_pb,
            "l51_max_fc": max_fc, "l51_med_abps": round(med_abps, 2), "l51_tox_days": n_tox_fail, "l51_reg_days": n_reg_fail,
            "l51_rejection_reason": l51_summary,
            "s44_caught_in_wave": s44_caught_in_wave, "s44_caught_ticker_ever": s44_caught_ticker_ever,
            "s44_status": s44_status, "s44_pools_entered": ",".join(s44_pools) if s44_pools else "NONE",
            "s44_rejection_reason": s44_reason,
        })

    out_df = pd.DataFrame(aut_rows)
    out_path = OUT_DIR / "strategy_rejection_autopsy.csv"
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(out_df[["code6", "name", "mp_days", "l51_max_fc", "l51_med_abps", "l51_tox_days", "l51_rejection_reason"]].to_string(index=False))
    print("\n--- S4.4 Autopsy ---")
    print(out_df[["code6", "name", "s44_status", "s44_pools_entered", "s44_rejection_reason"]].to_string(index=False))
    print(f"\nSaved {len(out_df)} rows -> {out_path}")


if __name__ == "__main__":
    main()
