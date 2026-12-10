#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_h8_5y_and_s43_merge.py — H8 Stress Tests 4-5: 5Y standalone compounding & S4.3+VetoL4+AbnFilters merge + chain-luck strip."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _wave1c_lib as wlib  # noqa: E402
import _hd_common as hdc  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import s5_s43_integration as s5i  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def run_standalone_5y_slot(
    sub_df: pd.DataFrame, px_bundle: dict, cal_5y: list[str], hs_map: dict[str, float],
    rank_col: str = "t1_amt_yi", exit_mode: str = "zt_ride_93",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run strictly causal single-slot daily MTM simulation over full 2021-2026 calendar."""
    px_dict, sh_map, sz_map = px_bundle["px_dict"], px_bundle["sh_map"], px_bundle["sz_map"]
    cal_set = set(cal_5y)
    d2i = {d: i for i, d in enumerate(cal_5y)}
    T = len(cal_5y)
    c300 = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        p0, p1 = hs_map.get(cal_5y[i - 1], 0.0), hs_map.get(cal_5y[i], 0.0)
        if p0 > 0 and p1 > 0:
            c300[i] = p1 / p0 - 1.0

    def _sim_fee(fee_rt: float) -> dict[str, Any]:
        by_dt: dict[str, list[Any]] = {}
        for r in sub_df.sort_values(["buy_d", rank_col, "code6"], ascending=[True, False, True], kind="mergesort").itertuples(index=False):
            by_dt.setdefault(str(r.buy_d)[:10], []).append(r)
        taken, cur_ed, cur_eh = [], "", 0
        for dt in cal_5y:
            cands = by_dt.get(dt, [])
            elig = [r for r in cands if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and 925 > cur_eh)]
            if not elig:
                continue
            ch = elig[0]
            dc = px_dict.get(ch.code6)
            if dc is None or dt not in dc["d2i"]:
                continue
            ex = hdc.sim_causal_exit(dc, dc["d2i"][dt], exit_mode, fee_rt=fee_rt, sh_map=sh_map, sz_map=sz_map, cal_set=cal_set)
            if not ex["ok"]:
                continue
            segs = [(d2i[str(ds)[:10]], float(m)) for ds, m in ex["mtm"] if str(ds)[:10] in d2i]
            taken.append({"buy_date": dt, "exit_date": str(ex["exit_date"])[:10], "code6": ch.code6, "name": ch.name, "net_ret": float(ex["net_ret"]), "mtm_segs": segs})
            cur_ed, cur_eh = str(ex["exit_date"])[:10], int(ex["exit_hhmm"])
        dm = np.ones(T, dtype=np.float64)
        for rec in taken:
            for it, m in rec["mtm_segs"]:
                dm[it] *= m
        dr = dm - 1.0
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k != "mtm_segs"} for r in taken])
        return {"cal": np.array(cal_5y, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf}

    return _sim_fee(0.0030), _sim_fee(0.0080)


def eval_5y_standalone(df_abn: pd.DataFrame, px_bundle: dict, hs_map: dict[str, float]) -> pd.DataFrame:
    cal_5y = sorted([d for d in hs_map.keys() if "2021-01-04" <= d <= "2026-12-08"])
    m_s4_nolet = (df_abn["t1_min_abn_space"] > 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s4_pure = m_s4_nolet & (df_abn["t1_reg_letter_10d"] == 0)
    m_wide = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 3) & (df_abn["t1_real_turn_pct"] > 30.0) & df_abn["open_ret"].between(-0.04, 0.03)
    m_s3 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_base = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0)

    wins = [
        ("Y2021", "2021-01-04", "2021-12-31"), ("Y2022", "2022-01-01", "2022-12-31"),
        ("Y2023", "2023-01-01", "2023-12-31"), ("Y2024", "2024-01-01", "2024-12-31"),
        ("Y2025", "2025-01-01", "2025-12-31"), ("Y2026", "2026-01-01", "2026-12-08"),
        ("P1_21_24", "2021-01-04", "2024-12-31"), ("P3_26_01_09", "2026-01-01", "2026-09-30"),
        ("P4_26_1015", "2026-10-15", "2026-12-08"), ("IS_21_25", "2021-01-04", "2025-12-31"),
        ("ALL_21_26", "2021-01-04", "2026-12-08"),
    ]
    rows = []
    for vname, mask in [("S4_Pure", m_s4_pure), ("S4_NoLetFilter", m_s4_nolet), ("S4_Wide_ds13_RT30", m_wide), ("S3_Pure", m_s3), ("Abn0_12_Pure", m_base)]:
        r30, r80 = run_standalone_5y_slot(df_abn[mask], px_bundle, cal_5y, hs_map)
        for wn, lo, hi in wins:
            s80 = wlib.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
            s30 = wlib.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], lo, hi)
            rows.append({
                "variant": vname, "window": wn, "n": s80["n"], "nav80_x": s80["nav_x"], "nav30_x": s30["nav_x"],
                "c300_x": s80["c300_x"], "ex300_x": s80["ex300_x"], "ex3_80x": s80["ex3_x"],
                "mdd80%": s80["mdd%"], "cal80": s80["calmar"], "wr80%": s80["wr%"], "avg80%": s80["avg%"],
            })
    return pd.DataFrame(rows)


def eval_s43_merge(df_abn: pd.DataFrame, px_bundle: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    enr = pickle.load(open(wlib.CACHE_DIR / "s41_enriched_with_abn.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    def _prep(df_in: pd.DataFrame) -> pd.DataFrame:
        d = s5.apply_live_c2(s5.attach_live_helper_daybyday(df_in, prev_m), 8.0)
        mcols = ["sid", "buy_date", "code6", "space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt"]
        src = df_in[mcols].drop_duplicates(["sid", "buy_date", "code6"])
        d = d.drop(columns=[c for c in mcols[3:] if c in d.columns]).merge(src, on=["sid", "buy_date", "code6"], how="left")
        im = d[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left")
        d["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
        return d

    d30_9, d80_9 = _prep(enr["df30_9"]), _prep(enr["df80_9"])
    d5_sz = enr["df_5b"][enr["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = enr["df_d20"][enr["df_d20"]["l6b_switch_on"]].copy()
    d30_t0 = pd.concat([d30_9, h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    d80_t0 = pd.concat([d80_9, h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                        h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)

    win_rules = ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"]
    m_s4_nolet = (df_abn["t1_min_abn_space"] > 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s4_pure = m_s4_nolet & (df_abn["t1_reg_letter_10d"] == 0)
    m_wide = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 3) & (df_abn["t1_real_turn_pct"] > 30.0) & df_abn["open_ret"].between(-0.04, 0.03)

    variants = [
        ("S4_Pure", df_abn[m_s4_pure]),
        ("S4_NoLetFilter", df_abn[m_s4_nolet]),
        ("S4_Pure_NoZFKJ", df_abn[m_s4_pure & (df_abn["code6"] != "688596")]),
        ("S4_Wide_Plateau", df_abn[m_wide]),
        ("S4_Wide_NoZFKJ", df_abn[m_wide & (df_abn["code6"] != "688596")]),
    ]

    rows, diff_rows, sleeve_rows = [], [], []
    for scope, raw30, raw80, base_prio in [
        ("S43_9Strat", d30_9, d80_9, dict(s4.S42_PRIO)),
        ("S43_WithTier0_SZ", d30_t0, d80_t0, {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}),
    ]:
        # Baseline 0: pure S4.3; Baseline 1: S4.3 + VetoL4_Ice>=3 + A1..A4
        m_v_30, m_v_80 = h7.build_filter_mask(raw30, win_rules, True), h7.build_filter_mask(raw80, win_rules, True)
        b30_f, b80_f = raw30[~m_v_30].copy(), raw80[~m_v_80].copy()
        rk_b = s2b.make_custom_rank_key(base_prio, "s4_default", None)
        r0_30, r0_80 = s2b.run_9strat_slot_sim(assets, raw30, raw80, rk_b, "2025-01-02", "2026-12-03")
        rf_30, rf_80 = s2b.run_9strat_slot_sim(assets, b30_f, b80_f, rk_b, "2025-01-02", "2026-12-03")
        rows.append(h7.eval_windows(r0_30, r0_80, scope, "00_BASE_S43", {"abn_n": 0, "drop_n": 0, "add_n": 0}))
        rows.append(h7.eval_windows(rf_30, rf_80, scope, "01_BASE_VetoL4_AbnA1to4", {"abn_n": 0, "drop_n": 0, "add_n": 0}))
        f_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in rf_80["tdf"].itertuples(index=False)}

        busy = set()
        for r in rf_80["tdf"].itertuples(index=False):
            bd, ed = str(r.buy_date)[:10], str(r.exit_date)[:10]
            for dt in cal_full:
                if bd <= dt < ed or (dt == ed and int(r.exit_hhmm) > 925):
                    busy.add(dt)

        for vnm, vdf in variants:
            a30 = s5i.build_abn_s4_records(vdf, px_bundle, cal_full, "zt_ride_93", 0.0030)
            a80 = s5i.build_abn_s4_records(vdf, px_bundle, cal_full, "zt_ride_93", 0.0080)
            if scope == "S43_9Strat" and not vnm.endswith("NoZFKJ"):
                rk_s = s2b.make_custom_rank_key({"s_abn12": 1.0}, "s4_default", None)
                rs30, rs80 = s2b.run_9strat_slot_sim(assets, a30, a80, rk_s, "2025-01-02", "2026-12-03")
                ri30, ri80 = s2b.run_9strat_slot_sim(assets, a30[~a30["buy_date"].isin(busy)], a80[~a80["buy_date"].isin(busy)], rk_s, "2025-01-02", "2026-12-03")
                for sl_nm, w4, wa, ra30, ra80 in [
                    ("Sleeve_80Base_20Solo", 0.80, 0.20, rs30, rs80),
                    ("Sleeve_100Base_p20Idle", 1.00, 0.20, ri30, ri80),
                    ("Sleeve_100Base_p30Idle", 1.00, 0.30, ri30, ri80),
                ]:
                    dr30_c, dr80_c = w4 * rf_30["dr"] + wa * ra30["dr"], w4 * rf_80["dr"] + wa * ra80["dr"]
                    m25 = wlib.calc_nav_metrics(dr80_c, rf_80["c300"], pd.DataFrame(), rf_80["cal"], "2025-01-02", "2025-12-31")
                    m26 = wlib.calc_nav_metrics(dr80_c, rf_80["c300"], pd.DataFrame(), rf_80["cal"], "2026-01-01", "2026-12-03")
                    m2y = wlib.calc_nav_metrics(dr80_c, rf_80["c300"], pd.DataFrame(), rf_80["cal"], "2025-01-02", "2026-12-03")
                    sleeve_rows.append({"variant": vnm, "mode": sl_nm, "abn_n": len(ra80["tdf"]), "25_80x": m25["nav_x"], "26_80x": m26["nav_x"], "2Y_80x": m2y["nav_x"], "2Y_ex300x": m2y["ex300_x"], "2Y_mdd": m2y["mdd%"], "2Y_cal": m2y["calmar"]})

            d30_m, d80_m = pd.concat([b30_f, a30], ignore_index=True), pd.concat([b80_f, a80], ignore_index=True)
            for p_lbl, p_val in [("P14", 14.0), ("P5.5", 5.5), ("P2.5", 2.5)]:
                rk_m = s2b.make_custom_rank_key({**base_prio, "s_abn12": p_val}, "s4_default", None)
                r30, r80 = s2b.run_9strat_slot_sim(assets, d30_m, d80_m, rk_m, "2025-01-02", "2026-12-03")
                ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
                dr, ad = sorted(set(f_keys) - set(ck)), sorted(set(ck) - set(f_keys))
                abn_taken = int((r80["tdf"]["sid"] == "s_abn12").sum())
                rows.append(h7.eval_windows(r30, r80, scope, f"{vnm}__{p_lbl}", {"abn_n": abn_taken, "drop_n": len(dr), "add_n": len(ad)}))
                for k in dr:
                    diff_rows.append({"scope": scope, "scheme": f"{vnm}__{p_lbl}", "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": f_keys[k][0], "ret80%": f_keys[k][1]})
                for k in ad:
                    diff_rows.append({"scope": scope, "scheme": f"{vnm}__{p_lbl}", "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})

    return pd.DataFrame(rows), pd.DataFrame(diff_rows), pd.DataFrame(sleeve_rows)


def main() -> None:
    t0 = time.time()
    df_abn = pd.read_parquet(wlib.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    px_bundle = pickle.load(open(wlib.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    hs_map, _, _ = hdc.load_hs300_nav()

    df_5y = eval_5y_standalone(df_abn, px_bundle, hs_map)
    df_5y.to_csv(wlib.OUT_DIR / "h8_5y_standalone_compounding.csv", index=False)

    df_m, df_d, df_sl = eval_s43_merge(df_abn, px_bundle)
    df_m.to_csv(wlib.OUT_DIR / "h8_s43_merge_results.csv", index=False)
    df_d.to_csv(wlib.OUT_DIR / "h8_s43_trade_diffs.csv", index=False)
    df_sl.to_csv(wlib.OUT_DIR / "h8_s43_sleeve_results.csv", index=False)
    print(f"[step2b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
