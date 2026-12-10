#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_merge_and_portfolio_audit.py — 20cm overlap, Drop-One-Leg, 3->2/1 merge, unified scoring & dual-baseline S4.3 audit."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2b_lib as w2b  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402


def overlap_and_collision_audit(pack: dict[str, Any]) -> pd.DataFrame:
    """Measure exact (dt, c6) stock overlap & same-day collision across L4, L2, L1, Duli on 5Y and 2Y."""
    l4 = pack["l4"]
    l2 = pack["l2"]
    l1 = pack["l1"]
    duli = pack["duli"]

    def _leg_pass(df: pd.DataFrame, nm: str) -> pd.DataFrame:
        if nm == "L4":
            m = (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))) & (df["old_score_uni"] >= 70.0) & df["ret_use"].notna()
            s = df.loc[m, ["dt", "c6", "name", "old_score_uni", "ret_use", "open_ret"]].copy()
        elif nm == "L2":
            m = (df["old_score_uni"] >= 70.0) & df["ret_use"].notna()
            s = df.loc[m, ["dt", "c6", "name", "old_score_uni", "ret_use", "open_ret"]].copy()
        elif nm == "L1":
            m = (df["old_elig_a"] | df["old_elig_b"]) & (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))) & (df["old_score_uni"] >= 70.0) & df["ret_use"].notna()
            s = df.loc[m, ["dt", "c6", "name", "old_score_uni", "ret_use", "open_ret"]].copy()
        else:
            m = df["p1_has_1d"] & df["p1_mkt1t_ge05"] & df["p2_amt_ge5"] & df["p3_sub_unbroken"] & (df["sc_6pt"] >= 3) & df["d4_net_080"].notna()
            s = df.loc[m, ["dt", "c6", "name", "rank_score", "d4_net_030", "t1_open_ret"]].rename(columns={"rank_score": "old_score_uni", "d4_net_030": "ret_use", "t1_open_ret": "open_ret"}).copy()
        s["r80"] = (1.0 + s["ret_use"].astype(float)) / 0.997 * 0.992 - 1.0
        s["leg"] = nm
        return s.drop_duplicates(["dt", "c6"])

    dfs = {nm: _leg_pass(df, nm) for nm, df in [("L4", l4), ("L2", l2), ("L1", l1), ("DULI", duli)]}
    rows = []
    for ep, lo, hi in [("5Y(21-26)", "2021-01-04", "2026-12-03"), ("2Y(25-26)", "2025-02-13", "2026-12-03")]:
        sub = {k: v[(v["dt"] >= lo) & (v["dt"] <= hi)] for k, v in dfs.items()}
        names = ["L4", "L2", "L1", "DULI"]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                da, db = sub[a], sub[b]
                ka = set(zip(da["dt"], da["c6"]))
                kb = set(zip(db["dt"], db["c6"]))
                dt_a, dt_b = set(da["dt"]), set(db["dt"])
                same_stk = ka & kb
                same_dt = dt_a & dt_b
                m_stk = da.merge(db, on=["dt", "c6"], suffixes=("_a", "_b"))
                a_win_sc = int((m_stk["old_score_uni_a"] > m_stk["old_score_uni_b"]).sum()) if len(m_stk) else 0
                rows.append({
                    "epoch": ep, "pair": f"{a}_vs_{b}",
                    "n_a": len(da), "n_b": len(db),
                    "same_stock_day_n": len(same_stk),
                    "same_day_n": len(same_dt),
                    "a_beats_b_rawscore": a_win_sc,
                    "a_avg80%": round(float(da["r80"].mean() * 100), 2) if len(da) else np.nan,
                    "b_avg80%": round(float(db["r80"].mean() * 100), 2) if len(db) else np.nan,
                    "overlap_a_avg80%": round(float(m_stk["r80_a"].mean() * 100), 2) if len(m_stk) else np.nan,
                    "overlap_b_avg80%": round(float(m_stk["r80_b"].mean() * 100), 2) if len(m_stk) else np.nan,
                })
    return pd.DataFrame(rows)


def run_5y_merge_experiments(pack: dict[str, Any]) -> pd.DataFrame:
    """Test 5Y standalone 20cm merging: raw score vs 6 priority perms vs IS-ECDF pct vs L1+L4 merge."""
    l4, l2, l1 = pack["l4"].copy(), pack["l2"].copy(), pack["l1"].copy()
    km4 = (~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))).to_numpy(bool)
    km2 = np.ones(len(l2), bool)
    km2_c2 = (l2["fund_same_chg"].fillna(0.0) < 8.0).to_numpy(bool)
    km1 = (l1["old_elig_a"] | l1["old_elig_b"]).to_numpy(bool) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False))).to_numpy(bool)

    sc4 = l4["old_score_uni"].to_numpy(float)
    sc2 = l2["old_score_uni"].to_numpy(float)
    sc2_c2 = np.where((l2["hn_chg_pct"].fillna(0) >= 10) | (l2["brok_orgs90"].fillna(0) >= 2), np.maximum(70.01, sc2 - 5.0), sc2)
    sc1 = l1["old_score_uni"].to_numpy(float)

    def _ecdf_map(df: pd.DataFrame, sc: np.ndarray, km: np.ndarray, cut: str = "2024-12-31") -> np.ndarray:
        is_m = km & (sc >= 70.0) & df["ret_use"].notna() & (df["dt"] <= cut)
        ref = np.sort(sc[is_m])
        if len(ref) < 5:
            return sc
        ranks = np.searchsorted(ref, sc, side="right") / float(len(ref))
        return np.where(sc >= 70.0, 70.0 + 30.0 * np.clip(ranks, 0.0, 1.0), sc)

    p4, p2, p1 = _ecdf_map(l4, sc4, km4), _ecdf_map(l2, sc2, km2), _ecdf_map(l1, sc1, km1)

    def _mk(df: pd.DataFrame, sc: np.ndarray, km: np.ndarray, leg: str) -> pd.DataFrame:
        m = km & (sc >= 70.0) & df["ret_use"].notna()
        s = df.loc[m]
        return pd.DataFrame({
            "dt": s["dt"], "exit_dt": s["ed_use"], "hhmm": 925, "c6": s["c6"], "name": s["name"],
            "ret_gross": (1.0 + s["ret_use"].astype(float)) / 0.997 - 1.0,
            "score": sc[m], "tie_bps": s["tie_bps"].fillna(0.0).astype(float),
            "buy_ao": s["adj_open"].astype(float), "leg": leg,
        })

    def _eval_uni(tag: str, parts: list[pd.DataFrame], dedup_order: str = "score") -> dict[str, Any]:
        u = pd.concat(parts, ignore_index=True)
        if dedup_order == "score":
            u = u.sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
        else:
            u = u.sort_values(["dt", "c6", "leg_rank", "score", "tie_bps"], ascending=[True, True, True, False, False], kind="mergesort")
        u = u.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
        # Note simulate_unified_slots mode='fifo' sorts by ["dt", "hhmm", "score", "tie_bps", "buy_ao"]
        # So to enforce priority across legs, encode priority into score: 1000*(10 - leg_rank) + score
        if "leg_rank" in u.columns and dedup_order == "prio":
            u["score"] = (10.0 - u["leg_rank"]) * 1000.0 + u["score"]
        ev = w2b.calc_slot1_5y_metrics(u, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"])
        row: dict[str, Any] = {"scope": "5Y_MERGED_20CM", "scheme": tag}
        for ep in ("Y21_24", "Y2025", "IS_21_25", "OOS_2026", "LAST_2Y", "FULL_5Y"):
            for k, v in ev[ep].items():
                row[f"{ep}_{k}"] = v
        return row

    rows = [
        _eval_uni("M0_RawScore_3Leg", [_mk(l4, sc4, km4, "L4"), _mk(l2, sc2, km2, "L2"), _mk(l1, sc1, km1, "L1")]),
        _eval_uni("M0_RawScore_3Leg_L2C2", [_mk(l4, sc4, km4, "L4"), _mk(l2, sc2_c2, km2_c2, "L2"), _mk(l1, sc1, km1, "L1")]),
        _eval_uni("M1_IS24_ECDF_3Leg", [_mk(l4, p4, km4, "L4"), _mk(l2, p2, km2, "L2"), _mk(l1, p1, km1, "L1")]),
        _eval_uni("M1_IS24_ECDF_3Leg_L2C2", [_mk(l4, p4, km4, "L4"), _mk(l2, p2, km2_c2, "L2"), _mk(l1, p1, km1, "L1")]),
        _eval_uni("Drop_L1(L4+L2)", [_mk(l4, sc4, km4, "L4"), _mk(l2, sc2, km2, "L2")]),
        _eval_uni("Drop_L2(L4+L1)", [_mk(l4, sc4, km4, "L4"), _mk(l1, sc1, km1, "L1")]),
        _eval_uni("Drop_L4(L2+L1)", [_mk(l2, sc2, km2, "L2"), _mk(l1, sc1, km1, "L1")]),
        _eval_uni("Drop_L2_ECDF(L14)", [_mk(l4, p4, km4, "L4"), _mk(l1, p1, km1, "L1")]),
        _eval_uni("Only_L4", [_mk(l4, sc4, km4, "L4")]),
        _eval_uni("Only_L2", [_mk(l2, sc2, km2, "L2")]),
        _eval_uni("Only_L1", [_mk(l1, sc1, km1, "L1")]),
    ]
    # Clean L14 split: L4 owns [-10%, -3%], L1 owns >-3% or Branch B
    km1_mild = km1 & ((l1["open_ret"] > -0.03) | (~l1["old_elig_a"])).to_numpy(bool)
    rows.append(_eval_uni("CleanSplit_L4Deep_L1MildB", [_mk(l4, sc4, km4, "L4"), _mk(l1, sc1, km1_mild, "L1")]))
    rows.append(_eval_uni("CleanSplit_L4Deep_L1MildB_p_L2C2", [_mk(l4, p4, km4, "L4"), _mk(l1, p1, km1_mild, "L1"), _mk(l2, p2, km2_c2, "L2")]))

    import itertools
    for perm in itertools.permutations(["L1", "L4", "L2"]):
        rm = {perm[0]: 1, perm[1]: 2, perm[2]: 3}
        parts = [
            _mk(l4, sc4, km4, "L4").assign(leg_rank=rm["L4"]),
            _mk(l2, sc2_c2, km2_c2, "L2").assign(leg_rank=rm["L2"]),
            _mk(l1, sc1, km1, "L1").assign(leg_rank=rm["L1"]),
        ]
        rows.append(_eval_uni(f"Prio_{'>'.join(perm)}_L2C2", parts, dedup_order="prio"))
    return pd.DataFrame(rows)


def run_s43_merge_and_ablation(pack: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Drop-One-Leg, Sync-Live, 6 Priority Perms, ECDF Unified Score, and CleanSplit on S4.3 Dual Baselines."""
    assets = ydl.load_all_assets()
    d30_9, d80_9 = pack["d30_9"].copy(), pack["d80_9"].copy()
    d5_sz = pack["df_5b"][pack["df_5b"]["actionable_sz_avoid_sw"]].copy()
    dd20 = pack["df_d20"][pack["df_d20"]["l6b_switch_on"]].copy()
    dm = il.build_or_load_ice_table()
    t0_30 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)], ignore_index=True)
    t0_80 = pd.concat([h7._attach_t0_with_abn(d5_sz, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True),
                       h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)], ignore_index=True)
    d30_t0 = pd.concat([d30_9, t0_30], ignore_index=True)
    d80_t0 = pd.concat([d80_9, t0_80], ignore_index=True)

    # Precompute strictly IS (2021-2024) ECDF references per leg from 5Y pack
    l4, l2, l1 = pack["l4"], pack["l2"], pack["l1"]
    ecdf_refs = {}
    for sid, df, km in [
        ("s_20cm_l4_v11", l4, ~(l4["c1k_below"].fillna(False) & l4["old_ov"].fillna(False))),
        ("s_20cm_l2_inst", l2, pd.Series(True, index=l2.index)),
        ("s_20cm_l1_lowopen", l1, (l1["old_elig_a"] | l1["old_elig_b"]) & (~(l1["c1k_below"].fillna(False) & l1["old_ov"].fillna(False)))),
    ]:
        ref = np.sort(df.loc[km & (df["old_score_uni"] >= 70.0) & df["ret_use"].notna() & (df["dt"] <= "2024-12-31"), "old_score_uni"].to_numpy(float))
        ecdf_refs[sid] = ref

    def _apply_variant(df: pd.DataFrame, base_w1: bool, vtag: str) -> pd.DataFrame:
        d = df.copy()
        if base_w1:
            m_w1 = h7.build_filter_mask(d, ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"], True)
            d = d[~m_w1].copy().reset_index(drop=True)
        st = d["sid"].astype(str).to_numpy()
        sc = d["score"].astype(float).to_numpy(copy=True)
        keep = np.ones(len(d), dtype=bool)
        if vtag == "Drop_L1":
            keep &= (st != "s_20cm_l1_lowopen")
        elif vtag == "Drop_L2":
            keep &= (st != "s_20cm_l2_inst")
        elif vtag == "Drop_L4":
            keep &= (st != "s_20cm_l4_v11")
        elif vtag == "Only_L4":
            keep &= (~np.isin(st, ["s_20cm_l1_lowopen", "s_20cm_l2_inst"]))
        elif vtag == "Only_L2":
            keep &= (~np.isin(st, ["s_20cm_l1_lowopen", "s_20cm_l4_v11"]))
        elif vtag == "Only_L1":
            keep &= (~np.isin(st, ["s_20cm_l2_inst", "s_20cm_l4_v11"]))
        elif vtag == "Drop_All20cm":
            keep &= (~np.isin(st, ["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11"]))
        elif vtag == "Sync_Live_L4_B1B2C1K":
            is_l4 = st == "s_20cm_l4_v11"
            sc[is_l4] -= d["b1_pen"].fillna(0.0).to_numpy(float)[is_l4]
            keep &= ~(is_l4 & d["b2_clean"].fillna(False).to_numpy(bool))
            keep &= ~(is_l4 & d["c1k_below"].fillna(False).to_numpy(bool) & d["old_ov"].fillna(False).to_numpy(bool))
            keep &= (~is_l4) | (sc >= 70.0)
        elif vtag.startswith("ECDF_"):
            for sid_u, ref in ecdf_refs.items():
                ms = st == sid_u
                if ms.any():
                    rks = np.searchsorted(ref, sc[ms], side="right") / float(len(ref))
                    sc[ms] = 70.0 + 30.0 * np.clip(rks, 0.0, 1.0)
            if vtag == "ECDF_L1p5":
                sc[st == "s_20cm_l1_lowopen"] += 5.0
            elif vtag == "ECDF_L1p5_L2m5":
                sc[st == "s_20cm_l1_lowopen"] += 5.0
                sc[st == "s_20cm_l2_inst"] -= 5.0
        elif vtag == "CleanSplit_L4Deep_L1MildB":
            # In d80_9, L1 rows with open_pct in [-10, -3] overlap L4; remove L1 deep-open duplicate
            op_pct = d["open_pct"].fillna(0.0).to_numpy(float)
            keep &= ~((st == "s_20cm_l1_lowopen") & (op_pct <= -3.0) & (d["d1_is_zt"].notna().to_numpy(bool)))
        d["score"] = sc
        return d[keep].reset_index(drop=True)

    import itertools
    variants: list[tuple[str, dict[str, float] | None]] = [
        ("00_BASE", None),
        ("Drop_L1", None), ("Drop_L2", None), ("Drop_L4", None),
        ("Only_L4", None), ("Only_L2", None), ("Only_L1", None), ("Drop_All20cm", None),
        ("Sync_Live_L4_B1B2C1K", None),
        ("ECDF_Unif", None), ("ECDF_L1p5", None), ("ECDF_L1p5_L2m5", None),
        ("CleanSplit_L4Deep_L1MildB", None),
    ]
    for perm in itertools.permutations(["s_20cm_l1_lowopen", "s_20cm_l4_v11", "s_20cm_l2_inst"]):
        short_nm = ">".join(p.split("_")[2].upper() for p in perm)
        variants.append((f"Prio_{short_nm}", {perm[0]: 1.0, perm[1]: 2.0, perm[2]: 3.0}))

    rows, diff_rows = [], []
    prio_9 = dict(s4.S42_PRIO)
    prio_t0 = {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}
    for scope, src30, src80, pmap, bw1 in [
        ("BASE_S43_LIVE", d30_9, d80_9, prio_9, False),
        ("BASE_S43_W1", d30_9, d80_9, prio_9, True),
        ("W1_WithTier0_SZ", d30_t0, d80_t0, prio_t0, True),
    ]:
        b_keys = None
        for vtag, sub_p in variants:
            if scope == "W1_WithTier0_SZ" and vtag not in (
                "00_BASE", "Drop_L1", "Drop_L2", "Drop_L4", "Drop_All20cm", "Sync_Live_L4_B1B2C1K",
                "ECDF_Unif", "ECDF_L1p5_L2m5", "Prio_L1>L4>L2", "Prio_L4>L1>L2", "Prio_L4>L2>L1", "Prio_L2>L4>L1",
            ):
                continue
            rk = s2b.make_custom_rank_key(pmap, "s4_default", sub_p)
            x30, x80 = _apply_variant(src30, bw1, vtag), _apply_variant(src80, bw1, vtag)
            r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            if b_keys is None:
                b_keys = ck
            dr, ad = sorted(set(b_keys) - set(ck)), sorted(set(ck) - set(b_keys))
            rows.append(h7.eval_windows(r30, r80, scope, vtag, {"drop_n": len(dr), "add_n": len(ad)}))
            for k in dr:
                diff_rows.append({"scope": scope, "scheme": vtag, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": b_keys[k][0], "ret80%": b_keys[k][1]})
            for k in ad:
                diff_rows.append({"scope": scope, "scheme": vtag, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})

    # Chained-luck check: identify top ADD trades in winning variants & test removing top-1 ADD bridge trade
    res_df = pd.DataFrame(rows)
    diff_df = pd.DataFrame(diff_rows)
    luck_rows = []
    for scope, src30, src80, pmap, bw1 in [("BASE_S43_W1", d30_9, d80_9, prio_9, True)]:
        base_2y = float(res_df.loc[(res_df["scope"] == scope) & (res_df["scheme"] == "00_BASE"), "2Y_80x"].iloc[0])
        wins = res_df[(res_df["scope"] == scope) & (res_df["2Y_80x"] > base_2y) & (res_df["scheme"] != "00_BASE")]["scheme"].tolist()
        for wtag in wins:
            adds = diff_df[(diff_df["scope"] == scope) & (diff_df["scheme"] == wtag) & (diff_df["act"] == "ADD")].sort_values("ret80%", ascending=False)
            if adds.empty:
                continue
            top_add = adds.iloc[0]
            sub_p = next((sp for vt, sp in variants if vt == wtag), None)
            rk = s2b.make_custom_rank_key(pmap, "s4_default", sub_p)
            x30, x80 = _apply_variant(src30, bw1, wtag), _apply_variant(src80, bw1, wtag)
            m_blk30 = (x30["buy_date"] == top_add["buy_date"]) & (x30["code6"] == top_add["code6"])
            m_blk80 = (x80["buy_date"] == top_add["buy_date"]) & (x80["code6"] == top_add["code6"])
            r30_n, r80_n = s2b.run_9strat_slot_sim(assets, x30[~m_blk30], x80[~m_blk80], rk, lo_dt="2025-01-02", hi_dt="2026-12-03")
            ev_n = h7.eval_windows(r30_n, r80_n, scope, f"{wtag}|StripTopAdd({top_add['buy_date']}_{top_add['name']})", {})
            ev_n["stripped_trade_ret%"] = top_add["ret80%"]
            luck_rows.append(ev_n)
    return res_df, diff_df, pd.DataFrame(luck_rows)


def main() -> None:
    t0 = time.time()
    pack = pickle.load(open(w2b.OUT_DIR / "_cache_w2b.pkl", "rb"))
    ov = overlap_and_collision_audit(pack)
    ov.to_csv(w2b.OUT_DIR / "part3_20cm_overlap_matrix.csv", index=False)
    m5 = run_5y_merge_experiments(pack)
    m5.to_csv(w2b.OUT_DIR / "part3_5y_merge_results.csv", index=False)
    s4_res, s4_diff, s4_luck = run_s43_merge_and_ablation(pack)
    s4_res.to_csv(w2b.OUT_DIR / "part3_4_s43_merge_results.csv", index=False)
    s4_diff.to_csv(w2b.OUT_DIR / "part3_4_s43_trade_diffs.csv", index=False)
    s4_luck.to_csv(w2b.OUT_DIR / "part4_chained_luck_audit.csv", index=False)
    print(f"[Part3&4 DONE in {time.time() - t0:.1f}s]")
    print("=== OVERLAP ===")
    print(ov.to_string(index=False))
    print("=== 5Y MERGE ===")
    print(m5[["scheme", "Y21_24_nav80x", "Y2025_nav80x", "OOS_2026_nav80x", "FULL_5Y_nav80x", "FULL_5Y_ex3_80x", "LAST_2Y_nav80x"]].to_string(index=False))
    print("=== S4.3 MERGE & DROP-ONE-LEG ===")
    print(s4_res[["scope", "scheme", "drop_n", "add_n", "25_80x", "26_80x", "26_ex3x", "2Y_80x", "2Y_ex300x", "2Y_mdd", "2Y_cal"]].to_string(index=False))


if __name__ == "__main__":
    main()
