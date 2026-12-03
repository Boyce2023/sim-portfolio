#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round5_scorecard.py — Round 5: 0-100 Orthogonal Multi-Factor Scorecard Reconstruction
& Frequency x Odds x ex3 Compound Frontier Scan (STRICTLY IS: 2020-08-24..2023-12-31 ONLY!).
Never touches VAL or VAULT!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _exits_10r import IS_SUBPERIODS, eval_d15_modern

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"

SCORECARD_13F_SPEC = [
    ("F1 [D6]", "d6_real_turn_pct_t", "真实自由流通换手率收缩", "<5%: +15 | <8%: +10 | <12%: +4 | >=18%: -15"),
    ("F2 [D2]", "d2_vol_ratio_pk", "买日成交量比一波波峰", "<0.25: +11 | <0.35: +6 | >=0.60: -10"),
    ("F3 [D2]", "d2_pull_lsh_mean", "调整期日均下影线承接吸收度", ">=0.35: +10 | >=0.28: +5 | <0.15: -4"),
    ("F4 [D2]", "d2_touch_ma20 + d2_dist_ma20", "强势区承接(未破位至MA20且未过远)", "未破至MA20且偏离<=12%: +7 | 破至MA20或偏离>=25%: -6"),
    ("F5 [D2]", "d2_amp_t + d2_ret1_t", "买日振幅收敛且温和企稳不追高", "振幅<=5.5%且涨幅[-1%,+3.5%]: +7 | 振幅>=9.5%或跌>2.5%: -8"),
    ("F6 [D5]", "d5_min_hr10_wave + d5_hr10_t + d5_hr30_t", "压异动节奏与安全释放空间", "前逼<=0.22且现10d>=0.25或缩量hr30<0.50: +8 | 紧空间<=0.35&>=0.20: +4 | 10d<0.20: -8"),
    ("F7 [D6]", "d6_rzye_vs_amt", "融资余额比买日成交额锁仓强度", ">=2.0x: +5 | >=1.0x: +2 | <0.5x: -3 (非两融0)"),
    ("F8 [D3]", "d3_lhasa_max_eod + d3_fam_in_pull", "龙虎榜知名游资承接与拉萨散户排斥", "调整期游资现身或上榜拉萨<10%: +6 | 拉萨>=22%: -10"),
    ("F9 [D1]", "d1_pk_min_seal_min + d1_big_yang_20", "一波早盘分歧换手封板与未透支计数", "5-45分封板:+4 | 20日大阳2-3次:+3 | 大阳>=6次:-5"),
    ("F10 [D4]", "d4_sw2_zt_10d", "SW2主线板块10日涨停梯队甜区", "[18,50): +4 | >=55过热拥挤: -6"),
    ("F11 [D7]", "d7_top50_pm_cnt + d7_earn_pre_neg_90d", "Top50基金经理加持与90日预亏排雷", "Top50>=2:+4 / ==1:+2 | 90日预亏预减:-8"),
    ("F12 [D6]", "d6_amt_rank_ratio_pk", "全市场成交额排名相对波峰冷却倍数", ">=4.5x: +4 | <2.0x: -4"),
    ("F13 [D8]", "d8_mkt_amt_vs_20d + d8_mkt_zhaban_rate_t", "全市场放量氛围与低炸板环境", "量>=20日均且炸板<=28%: +5 | 炸板>=38%: -8"),
]


def compute_scorecard_13f(df: pd.DataFrame, perturb: dict[str, float] | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    Compute 0-100 W2_13F_10R scorecard (Base=28, max raw ~104 clipped [0,100]).
    Zero hard gates inside scorecard. `perturb` supports +-20% robustness testing.
    """
    p = perturb or {}
    m_turn = p.get("turn", 1.0)
    m_vpk = p.get("vpk", 1.0)
    m_lsh = p.get("lsh", 1.0)
    m_amp = p.get("amp", 1.0)
    m_hr = p.get("hr10", 1.0)
    m_zb = p.get("zb", 1.0)
    m_rk = p.get("rank_rat", 1.0)

    rturn = df["d6_real_turn_pct_t"].to_numpy(float)
    vpk = df["d2_vol_ratio_pk"].to_numpy(float)
    lsh = df["d2_pull_lsh_mean"].to_numpy(float)
    t_m20 = df["d2_touch_ma20"].to_numpy(float)
    dma20 = df["d2_dist_ma20"].to_numpy(float)
    amp = df["d2_amp_t"].to_numpy(float)
    r1 = df["d2_ret1_t"].to_numpy(float)
    min_h10 = df["d5_min_hr10_wave"].to_numpy(float)
    h10 = df["d5_hr10_t"].to_numpy(float)
    h30 = df["d5_hr30_t"].to_numpy(float)
    rz_rat = df["d6_rzye_vs_amt"].to_numpy(float)
    lhd = df["d3_lhb_days_eod"].to_numpy(float)
    lhm = df["d3_lhasa_max_eod"].to_numpy(float)
    fam_p = df["d3_fam_in_pull"].to_numpy(float)
    seal_m = df["d1_pk_min_seal_min"].to_numpy(float)
    by20 = df["d1_big_yang_20"].to_numpy(float)
    sw2zt = df["d4_sw2_zt_10d"].fillna(0.0).to_numpy(float)
    pm50 = df["d7_top50_pm_cnt"].fillna(0.0).to_numpy(float)
    epneg = df["d7_earn_pre_neg_90d"].fillna(0.0).to_numpy(float)
    rk_rat = df["d6_amt_rank_ratio_pk"].to_numpy(float)
    mamt = df["d8_mkt_amt_vs_20d"].fillna(1.0).to_numpy(float)
    zb = df["d8_mkt_zhaban_rate_t"].to_numpy(float)

    f1 = np.where(rturn < 5.0 * m_turn, 15.0, np.where(rturn < 8.0 * m_turn, 10.0, np.where(rturn < 12.0 * m_turn, 4.0, np.where(rturn >= 18.0 * m_turn, -15.0, 0.0))))
    f2 = np.where(vpk < 0.25 * m_vpk, 11.0, np.where(vpk < 0.35 * m_vpk, 6.0, np.where(vpk >= 0.60 * m_vpk, -10.0, 0.0)))
    f3 = np.where(lsh >= 0.35 * m_lsh, 10.0, np.where(lsh >= 0.28 * m_lsh, 5.0, np.where(lsh < 0.15 * m_lsh, -4.0, 0.0)))
    f4 = np.where((t_m20 < 0.5) & (dma20 <= 0.12), 7.0, np.where((t_m20 >= 0.5) | (dma20 >= 0.25), -6.0, 0.0))
    f5 = np.where((amp <= 0.055 * m_amp) & (r1 >= -0.01) & (r1 <= 0.035), 7.0, np.where((amp >= 0.095 * m_amp) | (r1 < -0.025), -8.0, 0.0))
    f6 = np.where((h10 < 0.20 * m_hr), -8.0, np.where(((min_h10 <= 0.22) & (h10 >= 0.25 * m_hr)) | ((h30 < 0.50) & (rturn < 8.0 * m_turn)), 8.0, np.where((min_h10 <= 0.35) & (h10 >= 0.20 * m_hr), 4.0, 0.0)))
    f7 = np.where(np.isfinite(rz_rat) & (rz_rat >= 2.0), 5.0, np.where(np.isfinite(rz_rat) & (rz_rat >= 1.0), 2.0, np.where(np.isfinite(rz_rat) & (rz_rat < 0.5), -3.0, 0.0)))
    f8 = np.where(lhm >= 0.22, -10.0, np.where((fam_p > 0.5) | ((lhd > 0) & (lhm < 0.10)), 6.0, 0.0))
    f9 = np.where(np.isfinite(seal_m) & (seal_m >= 3.0) & (seal_m <= 45.0), 4.0, 0.0) + np.where((by20 >= 2.0) & (by20 <= 3.0), 3.0, np.where(by20 >= 6.0, -5.0, 0.0))
    f10 = np.where((sw2zt >= 18.0) & (sw2zt < 50.0), 4.0, np.where(sw2zt >= 55.0, -6.0, 0.0))
    f11 = np.where(epneg > 0.5, -8.0, 0.0) + np.where(pm50 >= 2.0, 4.0, np.where(pm50 >= 1.0, 2.0, 0.0))
    f12 = np.where(rk_rat >= 4.5 * m_rk, 4.0, np.where(rk_rat < 2.0 * m_rk, -4.0, 0.0))
    f13 = np.where((mamt >= 1.00) & (zb <= 0.28 * m_zb), 5.0, np.where(zb >= 0.38 * m_zb, -8.0, 0.0))

    raw = 28.0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 + f9 + f10 + f11 + f12 + f13
    sc = pd.Series(np.clip(raw, 0.0, 100.0), index=df.index, name="sc_w2_13f")
    comp = pd.DataFrame({f"f{k}": v for k, v in enumerate([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13], 1)}, index=df.index)
    return sc, comp


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    is_df = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0) & (df["is_20"] == 0)].copy()
    is_df["buy_ti"] = is_df["ti"]

    sc, comp = compute_scorecard_13f(is_df)
    is_df["sc_w2_13f"] = sc

    # 1. Orthogonality Check in IS (amt >= 1.5yi)
    sub_liq = is_df[is_df["amt_t_yi"] >= 1.5]
    cmat = comp.loc[sub_liq.index].corr().to_numpy().copy()
    np.fill_diagonal(cmat, 0.0)
    max_corr = float(np.max(np.abs(cmat)))
    print(f"=== ROUND 5: 13F SCORECARD IN IS (max |corr| = {max_corr:.4f}, hard limit <= 0.65) ===")

    # 2. 6-bin Monotonicity in IS (amt >= 1.5yi) across X_TP16_D7STALL & X_TP15_D7STALL
    print("\n--- 6-Bin Monotonicity in IS (10cm, amt>=1.5yi, 30bps) ---")
    bins = [(-99, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]
    mono_rows = []
    for lo, hi, lbl in bins:
        g = sub_liq[(sub_liq["sc_w2_13f"] >= lo) & (sub_liq["sc_w2_13f"] < hi)]
        if len(g) == 0:
            continue
        nr16 = (1.0 + g["r4_X_TP16_D7STALL_ret"].to_numpy(float)) * 0.997 - 1.0
        ew16 = (1.0 + g.groupby("date")["r4_X_TP16_D7STALL_ret"].mean().to_numpy(float)) * 0.997 - 1.0
        aw = float(nr16[nr16 > 0].mean()) if (nr16 > 0).any() else 0.0
        al = float(-nr16[nr16 <= 0].mean()) if (nr16 <= 0).any() else 0.0
        mono_rows.append({
            "bin": lbl, "n": len(g), "days": len(ew16),
            "mean%": round(float(nr16.mean() * 100), 2),
            "ew_mean%": round(float(ew16.mean() * 100), 2),
            "wr%": round(float((nr16 > 0).mean() * 100), 1),
            "plr": round(aw / al, 2) if al > 1e-9 else 99.0,
            "med_amt": round(float(g["amt_t_yi"].median()), 2),
        })
    print(pd.DataFrame(mono_rows).to_string(index=False))

    # 3. Threshold x Exit x Liquidity Frontier Scan in IS
    print("\n--- Frequency x Odds x ex3 Compound Frontier in IS (2020-08-24..2023-12-31 & 2021-2023) ---")
    is_pds = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}
    front_rows = []
    for min_a in (1.0, 1.5):
        base_a = is_df[is_df["amt_t_yi"] >= min_a]
        for ex_nm, rc, ec in [
            ("X_TP16_D7STALL", "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
            ("X_TP15_D7STALL", "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
            ("X_TP15", "r4_X_TP15_ret", "r4_X_TP15_ex"),
        ]:
            for thr in (74, 76, 78, 80, 82, 84, 86, 88, 90):
                sub = base_a[base_a["sc_w2_13f"] >= thr]
                if len(sub) < 15:
                    continue
                ev = eval_d15_modern(sub, rc, ec, "sc_w2_13f", dates, csi, is_pds, costs_bps=(30, 50))
                c20 = ev["IS_20_23"]["costs"]["30bps"]
                c21 = ev["IS_21_23"]["costs"]["30bps"]
                front_rows.append({
                    "min_amt": min_a, "exit": ex_nm, "thr": thr,
                    "n_cand": len(sub), "ew20": c20["ew_mult"], "ew21": c21["ew_mult"],
                    "s1_n": c20["s1"]["n"], "wr%": c20["s1"]["wr_pct"], "plr": c20["s1"]["plr"],
                    "mdd%": c20["s1"]["mdd_pct"], "hold": c20["s1"]["avg_hold"],
                    "s1_20": c20["s1"]["mult"], "ex3_20": c20["s1"]["ex3_mult"], "ex5_20": c20["s1"]["ex5_mult"],
                    "s1_21": c21["s1"]["mult"], "ex3_21": c21["s1"]["ex3_mult"],
                    "s2_20": c20["s2"]["mult"],
                })
    fdf = pd.DataFrame(front_rows)
    print(fdf[fdf["exit"] == "X_TP16_D7STALL"].to_string(index=False))
    print("\n--- Comparison across Exits for min_amt=1.5yi (thr=76..86) ---")
    print(fdf[(fdf["min_amt"] == 1.5) & (fdf["thr"].isin([76, 78, 80, 82, 84, 86]))].sort_values(["thr", "s1_20"], ascending=[True, False]).to_string(index=False))

    # Year-by-year stability of top candidate (e.g. min_amt=1.5, thr=78/80/82, X_TP16_D7STALL)
    print("\n--- Yearly IS Breakdown (2020H2, 2021, 2022, 2023) ---")
    for thr in (78, 80, 82, 84):
        sub = is_df[(is_df["amt_t_yi"] >= 1.5) & (is_df["sc_w2_13f"] >= thr)]
        ev_y = eval_d15_modern(sub, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex", "sc_w2_13f", dates, csi, IS_SUBPERIODS, costs_bps=(30,))
        parts = []
        for yk in ("Y2020H2", "Y2021", "Y2022", "Y2023"):
            w = ev_y[yk]
            if w.get("days", 0) == 0:
                parts.append(f"{yk}:0tr")
            else:
                s1 = w["costs"]["30bps"]["s1"]
                parts.append(f"{yk}:{s1['mult']:.2f}x(n={s1['n']},wr={s1['wr_pct']}%)")
        print(f"  thr>={thr}: " + " | ".join(parts))

    # Log Round 5
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 5]
    ledger["rounds"].append({
        "round": 5,
        "name": "W2_13F_10R 0-100 Scorecard Reconstruction & Compound Frontier (IS ONLY)",
        "max_abs_corr_is": round(max_corr, 4),
        "scorecard_spec": [{"id": a, "cols": b, "desc": c, "rules": e} for a, b, c, e in SCORECARD_13F_SPEC],
        "monotonicity_is_30bps": mono_rows,
        "frontier_top": fdf[(fdf["min_amt"] == 1.5) & (fdf["exit"] == "X_TP16_D7STALL")].to_dict(orient="records"),
    })
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 5 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()
