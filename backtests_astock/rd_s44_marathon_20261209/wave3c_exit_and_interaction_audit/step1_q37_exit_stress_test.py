#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_q37_exit_stress_test.py — Q3.7 Full-Strategy Exit Stress Test (ZTRide93/95 & 13:45 early exits)."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w3c_lib as w3c  # noqa: E402
import _w3c_exit_sim as wes  # noqa: E402
import _ice_lib as il  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402

STRATS_5 = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high"]
MODES_MAIN = [
    "NATIVE", "ZTRide93", "ZTRide93_NoReset", "ZTRide95",
    "1345_NotZT_RedDay", "1345_NotZT_RedDay_D2Only",
    "1345_NotZT_Loss", "1345_NotZT_RedOrLoss", "1345_NotZT_All",
    "Combo_ZTR93_1345Red",
]
MODES_5BAN = [
    "NATIVE", "DEV93_Day4Cap", "DEV93_NoReset_Day4Cap", "ZTRide93_Unbounded",
    "1345_NotZT_RedDay", "1345_NotZT_Loss", "1345_NotZT_RedOrLoss", "1345_NotZT_All",
]


def _sim_standalone_slot(
    df_in: pd.DataFrame, cal: list[str], hs_map: dict[str, float],
) -> tuple[dict[str, Any], dict[str, Any]]:
    d2i = {d: i for i, d in enumerate(cal)}
    T = len(cal)
    c300 = np.zeros(T, dtype=np.float64)
    for i in range(1, T):
        p0, p1 = hs_map.get(cal[i - 1], 0.0), hs_map.get(cal[i], 0.0)
        if p0 > 0 and p1 > 0:
            c300[i] = p1 / p0 - 1.0

    def _run(fee_tag: str) -> dict[str, Any]:
        col_r = "net_ret_080" if fee_tag == "080" else "net_ret_030"
        col_m = "mtm_080" if fee_tag == "080" else "mtm_030"
        sub = df_in.sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
        by_dt: dict[str, list[dict[str, Any]]] = {}
        for rec in sub.to_dict("records"):
            by_dt.setdefault(str(rec["buy_date"])[:10], []).append(rec)
        taken, cur_ed, cur_eh = [], "", 0
        for dt in cal:
            elig = [r for r in by_dt.get(dt, []) if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if not elig:
                continue
            ch = elig[0]
            if bool(ch.get("is_untrig", False)):
                cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                continue
            segs = ch[col_m] if isinstance(ch[col_m], list) else json.loads(ch[col_m])
            taken.append({
                "buy_date": dt, "exit_date": str(ch["exit_date"])[:10], "code6": ch["code6"],
                "name": ch["name"], "net_ret": float(ch[col_r]),
                "segs": [(d2i[str(ds)[:10]], float(m)) for ds, m in segs if str(ds)[:10] in d2i],
            })
            cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
        dm = np.ones(T, dtype=np.float64)
        for t in taken:
            for ti, mv in t["segs"]:
                dm[ti] *= mv
        tdf = pd.DataFrame([{k: v for k, v in t.items() if k != "segs"} for t in taken])
        return {"cal": np.array(cal, dtype="<U10"), "dr": dm - 1.0, "c300": c300, "tdf": tdf}

    return _run("030"), _run("080")


def _transform_rows(
    df30: pd.DataFrame, df80: pd.DataFrame, px_map: dict[str, Any], lu_5m: dict,
    sh_map: dict, sz_map: dict, resets_map: dict, cal_set: set[str], mode: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r30_l, r80_l = [], []
    for r3, r8 in zip(df30.to_dict("records"), df80.to_dict("records")):
        c6 = str(r8["code6"]).zfill(6)
        dc = px_map.get(c6)
        n3 = wes.apply_exit_variant_to_trade(r3, dc, lu_5m, sh_map, sz_map, resets_map, cal_set, mode, 0.0030)
        n8 = wes.apply_exit_variant_to_trade(r8, dc, lu_5m, sh_map, sz_map, resets_map, cal_set, mode, 0.0080)
        r30_l.append(n3); r80_l.append(n8)
    return pd.DataFrame(r30_l), pd.DataFrame(r80_l)


def _pair_and_slot_metrics(
    sid: str, mode: str, base80: pd.DataFrame, var30: pd.DataFrame, var80: pd.DataFrame,
    cal_5y: list[str], hs_map: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    # Align slot dataframe columns
    slot_df = var80.copy()
    slot_df["net_ret_080"] = var80["net_ret"]
    slot_df["net_ret_030"] = var30["net_ret"]
    slot_df["mtm_080"] = var80["mtm_pairs_json"]
    slot_df["mtm_030"] = var30["mtm_pairs_json"]
    r30, r80 = _sim_standalone_slot(slot_df, cal_5y, hs_map)

    wins = [("5Y", cal_5y[0], "2026-12-03"), ("21_24", cal_5y[0], "2024-12-31"),
            ("2025", "2025-01-01", "2025-12-31"), ("2026", "2026-01-01", "2026-12-03"),
            ("25_26", "2025-01-01", "2026-12-03")]
    if sid.startswith("s_5ban_26"):
        wins = [("26", "2026-01-01", "2026-12-03"), ("26H2", "2026-07-01", "2026-12-03")]

    rows, diffs = [], []
    # Compute paired trade diffs across all non-untrig rows
    b_sub = base80[~base80["is_untrig"].fillna(False)].reset_index(drop=True)
    v_sub = var80[~var80["is_untrig"].fillna(False)].reset_index(drop=True)
    if mode != "NATIVE":
        for br, vr in zip(b_sub.to_dict("records"), v_sub.to_dict("records")):
            if bool(vr.get("is_changed", False)):
                d_pp = (float(vr["net_ret"]) - float(br["net_ret"])) * 100.0
                diffs.append({
                    "sid": sid, "mode": mode, "buy_date": br["buy_date"], "code6": br["code6"], "name": br["name"],
                    "nat_ed": br["exit_date"], "nat_hhmm": int(br["exit_hhmm"]), "nat_ret80%": round(float(br["net_ret"]) * 100, 2),
                    "new_ed": vr["exit_date"], "new_hhmm": int(vr["exit_hhmm"]), "new_ret80%": round(float(vr["net_ret"]) * 100, 2),
                    "delta_pp": round(d_pp, 2), "tag": str(vr.get("exit_tag", "")),
                })

    for wn, lo, hi in wins:
        m80 = w1c.calc_nav_metrics(r80["dr"], r80["c300"], r80["tdf"], r80["cal"], lo, hi)
        m30 = w1c.calc_nav_metrics(r30["dr"], r30["c300"], r30["tdf"], r30["cal"], lo, hi)
        pv = v_sub[(v_sub["buy_date"] >= lo) & (v_sub["buy_date"] <= hi)]
        pb = b_sub[(b_sub["buy_date"] >= lo) & (b_sub["buy_date"] <= hi)]
        r_pv = pv["net_ret"].to_numpy(float) if not pv.empty else np.array([])
        r_pb = pb["net_ret"].to_numpy(float) if not pb.empty else np.array([])
        chg_m = pv["is_changed"].fillna(False).to_numpy(bool) if not pv.empty else np.array([], bool)
        rows.append({
            "sid": sid, "mode": mode, "window": wn,
            "ew_n": int(len(r_pv)), "chg_n": int(chg_m.sum()),
            "used5m_n": int(pv["used_5m"].fillna(False).sum()) if not pv.empty else 0,
            "has5m_d2_n": int(pv["has_5m_d2"].fillna(False).sum()) if not pv.empty else 0,
            "ew_wr80%": round(float((r_pv > 0).mean() * 100), 1) if len(r_pv) else 0.0,
            "ew_avg80%": round(float(r_pv.mean() * 100), 2) if len(r_pv) else 0.0,
            "ew_delta_pp": round(float((r_pv.mean() - r_pb.mean()) * 100), 2) if len(r_pv) else 0.0,
            "ew_bl7%": round(float((r_pv < -0.07).mean() * 100), 1) if len(r_pv) else 0.0,
            "chg_avg_delta_pp": round(float((r_pv[chg_m] - r_pb[chg_m]).mean() * 100), 2) if chg_m.any() else 0.0,
            "slot_n": m80["n"], "slot_nav80x": m80["nav_x"], "slot_nav30x": m30["nav_x"],
            "slot_c300x": m80["c300_x"], "slot_ex300x": m80["ex300_x"], "slot_ex3_80x": m80["ex3_x"],
            "slot_mdd80%": m80["mdd%"], "slot_cal80": m80["calmar"], "slot_wr80%": m80["wr%"],
        })
    return rows, diffs


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    enr = pickle.load(open(w3c.W1C_DIR / "_cache/s41_enriched_with_abn.pkl", "rb"))
    px_b = pickle.load(open(w3c.SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    hs_map, _, _ = w3c.hdc.load_hs300_nav()
    px_map = w3c.build_unified_px_map(assets, px_b)
    sh_map, sz_map = px_b["sh_map"], px_b["sz_map"]
    resets_map = w3c.load_severe_resets_map()
    cal_5y = sorted([d for d in hs_map.keys() if "2021-11-16" <= d <= "2026-12-03"])
    cal_set = set(px_b["sh_map"].keys()) | set(assets["cal_full"])

    # Prep S4.3 base df30/df80 with C2 + abn
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    def _prep(df_in: pd.DataFrame) -> pd.DataFrame:
        d = s5.apply_live_c2(s5.attach_live_helper_daybyday(df_in, prev_m), 8.0)
        mcols = ["sid", "buy_date", "code6", "space_10d100_t1", "space_30d200_t1",
                 "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt"]
        src = df_in[mcols].drop_duplicates(["sid", "buy_date", "code6"])
        d = d.drop(columns=[c for c in mcols[3:] if c in d.columns]).merge(src, on=["sid", "buy_date", "code6"], how="left")
        im = d[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left")
        d["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
        return d

    d30_9, d80_9 = _prep(enr["df30_9"]), _prep(enr["df80_9"])

    # Prep s_5ban 5Y SZ + 2026.07+ SZ
    df5_5y = pd.read_parquet(w3c.W2C_DIR / "_cache/s5ban_5y_enriched.parquet")
    df5_sz_5y = df5_5y[(df5_5y["mkt"] == "SZ") & (df5_5y["buy_date"] >= "2021-11-16") & (df5_5y["buy_date"] <= "2026-12-03") & (df5_5y["reg_any_flag"] == 0)].copy()
    df5_sz_5y["sid"] = "s_5ban"
    df5_sz_5y["score"] = df5_sz_5y["sig_streak"].astype(float)
    df5_sz_5y["tie_amt_bps"] = df5_sz_5y["amt_yi_sig"].astype(float)
    df5_sz_5y["buy_hhmm"] = 925
    df5_sz_5y["is_untrig"] = False
    df5_5y_30 = df5_sz_5y.copy()
    df5_5y_80 = df5_sz_5y.copy()
    df5_5y_80["net_ret"] = df5_5y_80["net_ret_080"]
    df5_5y_80["mtm_pairs_json"] = df5_5y_80["mtm_pairs_080_json"]

    d5_26 = enr["df_5b"][enr["df_5b"]["actionable_sz_avoid_sw"]].copy()
    t5_26_30 = h7._attach_t0_with_abn(d5_26, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", False)
    t5_26_80 = h7._attach_t0_with_abn(d5_26, "s_5ban", "sig_streak", dm, "2026-07-01", "2026-12-03", True)

    need_codes = set(d80_9.loc[d80_9["sid"].isin(STRATS_5), "code6"].astype(str).str.zfill(6)) | set(df5_sz_5y["code6"].astype(str).str.zfill(6)) | set(t5_26_80["code6"].astype(str).str.zfill(6))
    lu_5m = w3c.load_unified_5m_bars(assets, need_codes)
    print(f"[Q3.7] Loaded px_map={len(px_map)}, lu_5m={len(lu_5m)} pairs in {time.time()-t0:.1f}s", flush=True)

    # Sanity check 5m vs daily open scale across all target trades
    scale_warns = 0
    for r in d80_9[d80_9["sid"].isin(STRATS_5) & (~d80_9["is_untrig"])].itertuples(index=False):
        c6, bd, ed = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10]
        dc = px_map.get(c6)
        if dc and bd in dc["d2i"] and ed in dc["d2i"]:
            for k in range(dc["d2i"][bd] + 1, dc["d2i"][ed] + 1):
                arr = lu_5m.get((c6, dc["dates"][k]))
                if arr is not None and len(arr) > 0 and dc["open"][k] > 0:
                    if abs(arr[0, 1] / dc["open"][k] - 1.0) > 0.03:
                        scale_warns += 1
    print(f"[Q3.7] 5m raw scale check warnings: {scale_warns}", flush=True)

    all_rows, all_diffs = [], []
    # Part A: Standalone & EW on 5 strategies
    trans_cache: dict[tuple[str, str], tuple[pd.DataFrame, pd.DataFrame]] = {}
    for sid in STRATS_5:
        s30 = d30_9[d30_9["sid"] == sid].copy().reset_index(drop=True)
        s80 = d80_9[d80_9["sid"] == sid].copy().reset_index(drop=True)
        for mode in MODES_MAIN:
            v30, v80 = _transform_rows(s30, s80, px_map, lu_5m, sh_map, sz_map, resets_map, cal_set, mode)
            trans_cache[(sid, mode)] = (v30, v80)
            rs, ds = _pair_and_slot_metrics(sid, mode, s80, v30, v80, cal_5y, hs_map)
            all_rows.extend(rs); all_diffs.extend(ds)

    # Part B: s_5ban (5Y SZ & 2026.07+ SZ)
    for sid_5b, b30_5, b80_5 in [("s_5ban_5y_sz", df5_5y_30, df5_5y_80), ("s_5ban_26h2_sz", t5_26_30, t5_26_80)]:
        for mode in MODES_5BAN:
            v30, v80 = _transform_rows(b30_5, b80_5, px_map, lu_5m, sh_map, sz_map, resets_map, cal_set, mode)
            trans_cache[(sid_5b, mode)] = (v30, v80)
            rs, ds = _pair_and_slot_metrics(sid_5b, mode, b80_5, v30, v80, cal_5y, hs_map)
            all_rows.extend(rs); all_diffs.extend(ds)

    pd.DataFrame(all_rows).to_csv(w3c.OUT_DIR / "q37_standalone_exits.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(w3c.OUT_DIR / "q37_trade_diffs.csv", index=False)

    # Part C: Merged S4.3 impact (on W1_9 and W1_Tier0_SZ)
    dd20 = enr["df_d20"][enr["df_d20"]["l6b_switch_on"]].copy()
    t0_d20_30 = h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", False)
    t0_d20_80 = h7._attach_t0_with_abn(dd20, "s_duli_20cm", "rank_score", dm, "2026-07-01", "2026-12-03", True)
    d30_t0 = pd.concat([d30_9, t5_26_30, t0_d20_30], ignore_index=True)
    d80_t0 = pd.concat([d80_9, t5_26_80, t0_d20_80], ignore_index=True)

    w1_rules = ["A1_zdjk", "A2_letter_all", "A3_10d100_le0", "A4_30d200_le15"]
    s43_rows, s43_diffs = [], []
    for scope, b30_s, b80_s, pmap in [
        ("W1_9", d30_9, d80_9, dict(s4.S42_PRIO)),
        ("W1_T0_SZ", d30_t0, d80_t0, {**s4.S42_PRIO, "s_5ban": 0.1, "s_duli_20cm": 0.2}),
    ]:
        rk = s2b.make_custom_rank_key(pmap, "s4_default", None)
        base_m30 = b30_s[~h7.build_filter_mask(b30_s, w1_rules, True)].copy()
        base_m80 = b80_s[~h7.build_filter_mask(b80_s, w1_rules, True)].copy()
        r0_30, r0_80 = s2b.run_9strat_slot_sim(assets, base_m30, base_m80, rk, "2025-01-02", "2026-12-03")
        s43_rows.append(w3c.eval_d15_s43(r0_30, r0_80, scope, "00_W1_BASE", {"drop_n": 0, "add_n": 0}))
        b_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r0_80["tdf"].itertuples(index=False)}

        tests: list[tuple[str, dict[str, str]]] = []
        for sid in STRATS_5:
            for md in ("ZTRide93", "1345_NotZT_RedDay", "1345_NotZT_Loss"):
                tests.append((f"{sid}__{md}", {sid: md}))
        tests.append(("All10cm__ZTRide93", {s: "ZTRide93" for s in ("s_1to2", "s_2to3", "s_3to4", "s_4to5")}))
        tests.append(("All10cm__1345_RedDay", {s: "1345_NotZT_RedDay" for s in ("s_1to2", "s_2to3", "s_3to4", "s_4to5")}))
        tests.append(("All10cm__1345_Loss", {s: "1345_NotZT_Loss" for s in ("s_1to2", "s_2to3", "s_3to4", "s_4to5")}))
        if scope == "W1_T0_SZ":
            for md in ("DEV93_Day4Cap", "ZTRide93_Unbounded", "1345_NotZT_RedDay", "1345_NotZT_Loss"):
                tests.append((f"s_5ban__{md}", {"s_5ban": md}))

        for tnm, ov_map in tests:
            x30, x80 = b30_s.copy(), b80_s.copy()
            for sid_ov, md_ov in ov_map.items():
                key_t = "s_5ban_26h2_sz" if sid_ov == "s_5ban" else sid_ov
                v30, v80 = trans_cache[(key_t, md_ov)]
                v30c = v30.drop(columns=[c for c in v30.columns if c in ("is_changed", "used_5m", "has_5m_d2", "exit_tag")], errors="ignore")
                v80c = v80.drop(columns=[c for c in v80.columns if c in ("is_changed", "used_5m", "has_5m_d2", "exit_tag")], errors="ignore")
                x30 = pd.concat([x30[x30["sid"] != sid_ov], v30c], ignore_index=True)
                x80 = pd.concat([x80[x80["sid"] != sid_ov], v80c], ignore_index=True)
            x30 = x30[~h7.build_filter_mask(x30, w1_rules, True)].copy()
            x80 = x80[~h7.build_filter_mask(x80, w1_rules, True)].copy()
            r30, r80 = s2b.run_9strat_slot_sim(assets, x30, x80, rk, "2025-01-02", "2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            dr, ad = sorted(set(b_keys) - set(ck)), sorted(set(ck) - set(b_keys))
            s43_rows.append(w3c.eval_d15_s43(r30, r80, scope, tnm, {"drop_n": len(dr), "add_n": len(ad)}))
            for k in dr:
                s43_diffs.append({"scope": scope, "scheme": tnm, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": b_keys[k][0], "ret80%": b_keys[k][1]})
            for k in ad:
                s43_diffs.append({"scope": scope, "scheme": tnm, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})

    pd.DataFrame(s43_rows).to_csv(w3c.OUT_DIR / "q37_s43_merged_exits.csv", index=False)
    pd.DataFrame(s43_diffs).to_csv(w3c.OUT_DIR / "q37_s43_merged_diffs.csv", index=False)
    print(f"[Q3.7 DONE in {time.time()-t0:.1f}s] standalone_rows={len(all_rows)}, s43_rows={len(s43_rows)}", flush=True)


if __name__ == "__main__":
    main()
