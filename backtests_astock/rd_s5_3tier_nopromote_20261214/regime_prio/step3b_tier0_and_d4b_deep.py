#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3b_tier0_and_d4b_deep.py — Deep Tier-0 position ablation, exact S5-26H2 check, & duli4b joint injection."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402


def _t0_buckets_and_collisions(t0_df: pd.DataFrame) -> dict[str, Any]:
    bkts = [("<1.3T", -1e9, 1.3), ("[1.3,1.7)", 1.3, 1.7), ("[1.7,2.0)", 1.7, 2.0), ("[2.0,2.2)", 2.0, 2.2), (">=2.2T", 2.2, 1e9)]
    pds = [("2025", "2025-01-01", "2025-12-31"), ("2026H1", "2026-01-01", "2026-06-30"), ("2026H2", "2026-07-01", "2026-12-10"), ("ALL_25_26", "2025-01-01", "2026-12-10")]
    bkt_rows = []
    for sid in ("s_5ban", "s_duli_20cm"):
        ds = t0_df[t0_df["sid"] == sid]
        for pnm, lo_d, hi_d in pds:
            dp = ds[(ds["buy_date"] >= lo_d) & (ds["buy_date"] <= hi_d)]
            for bnm, lo_a, hi_a in bkts:
                sub = dp[(dp["amt_t1_T"] >= lo_a) & (dp["amt_t1_T"] < hi_a)]
                r = sub["net_ret"].to_numpy(float)
                if len(r) == 0:
                    continue
                bkt_rows.append({"sid": sid, "period": pnm, "bkt": bnm, "n": int(len(r)), "wr%": round(float((r > 0).mean() * 100), 1), "avg%": round(float(r.mean() * 100), 2), "med%": round(float(np.median(r) * 100), 2)})
    # 5ban vs duli20cm same-day collisions
    s5 = t0_df[t0_df["sid"] == "s_5ban"].sort_values(["buy_date", "score"], ascending=[True, False]).groupby("buy_date", as_index=False).first()
    s20 = t0_df[t0_df["sid"] == "s_duli_20cm"].sort_values(["buy_date", "score"], ascending=[True, False]).groupby("buy_date", as_index=False).first()
    mg = s5.merge(s20, on="buy_date", suffixes=("_5b", "_d20")).sort_values("buy_date")
    cols_list = []
    for r in mg.itertuples(index=False):
        cols_list.append({"dt": r.buy_date, "amtT": round(float(r.amt_t1_T_5b), 3), "5b": f"{r.name_5b}({r.net_ret_5b*100:+.2f}%)", "d20": f"{r.name_d20}({r.net_ret_d20*100:+.2f}%)"})
    return {"bucket_stats": bkt_rows, "t0_h2h": cols_list}


def _run_t0_pool(st: dict[str, Any], v2: pd.DataFrame, v3_pool: pd.DataFrame, ref_r2: dict, ref_r3: dict, bname: str, suite: str, specs: list[tuple]) -> list[dict[str, Any]]:
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]
    all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in all_dts}
    v3_main = v3_pool[~v3_pool["sid"].isin(["s_5ban", "s_duli_20cm"])].copy()
    t0_src = v3_pool[v3_pool["sid"].isin(["s_5ban", "s_duli_20cm"])].copy()
    out = []
    for tg, lo5, hi5, lo20, p5, p20, use5, use20 in specs:
        parts = [v3_main]
        if use5:
            parts.append(t0_src[(t0_src["sid"] == "s_5ban") & (t0_src["amt_t1_T"] >= lo5) & (t0_src["amt_t1_T"] < hi5)])
        if use20:
            parts.append(t0_src[(t0_src["sid"] == "s_duli_20cm") & (t0_src["amt_t1_T"] >= lo20)])
        v3_v = pd.concat(parts, ignore_index=True)
        pm = {**rpc.S45_PRIO_DEFAULT, "s_5ban": float(p5), "s_duli_20cm": float(p20)}
        rk = rpe.make_regime_rank_fn(amt_t1_by_dt, pm, rpc.S45_SUB_DEFAULT, [], True)
        res = rpe.eval_rank_variant(st, v2, v3_v, ref_r2, ref_r3, tg, rk, rk, u6_5ban=False)
        w = res["w8"]
        t3 = res["r3"]["tdf"]
        t1015 = t3[t3["buy_date"] >= "2026-10-15"] if not t3.empty else t3
        n1015 = float(np.prod(1.0 + t1015["net_ret"].to_numpy(float))) if not t1015.empty else 1.0
        out.append({
            "suite": suite, "bundle": bname, "tag": tg,
            "n5": int((t3["sid"] == "s_5ban").sum()) if not t3.empty else 0,
            "n20": int((t3["sid"] == "s_duli_20cm").sum()) if not t3.empty else 0,
            "P2_25_80x": w["P2_2025"]["nav_80x"],
            "H1_26_80x": round(w["P3_2026_OOS"]["nav_80x"] / max(w["P4_26H2"]["nav_80x"], 1e-9), 2),
            "P3_26_80x": w["P3_2026_OOS"]["nav_80x"], "P4_H2_80x": w["P4_26H2"]["nav_80x"],
            "O1015_80x": round(n1015, 2), "M3_wr": w["M3_Live2Y"]["wr%"], "M3_ex1": w["M3_Live2Y"]["exTop1_dew%"],
            "M3_med": w["M3_Live2Y"]["median%"], "M3_mdd": w["M3_Live2Y"]["mdd_80%"],
            "M3_80x": w["M3_Live2Y"]["nav_80x"], "M3_120x": w["M3_Live2Y"]["nav_120x"],
            "M3_stC": res["stCasc_80x"]["M3_Live2Y"], "M3_st1m": res["stTop1_marg_80x"]["M3"], "casc": res["casc_n"]["M3"],
        })
    return out


def _duli4b_4bkt_and_joint(st: dict[str, Any], cache: dict[str, Any], ref_r2: dict, ref_r3: dict) -> dict[str, Any]:
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]
    all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in all_dts}
    t4 = pd.read_parquet(rpc.TRANS / "duli4b_trades.parquet")
    t4["amt_T"] = [mkt_amt_t.get(prev_all.get(str(d)[:10], ""), float(t4.loc[i, "t1_mkt_t"])) for i, d in enumerate(t4["buy_date"])]
    # Remove the 2 reg_letter violations identified in step4 (keep A1-A4 clean)
    d4_tr = pd.read_csv(rpc.OUT_DIR / "step4_duli4b_25_26_trades.csv")
    bad_2526 = set(zip(d4_tr[~d4_tr["a14_ok"]]["buy_date"], d4_tr[~d4_tr["a14_ok"]]["code6"].astype(str).str.zfill(6)))
    bad_mask = np.array([(str(r.buy_date)[:10], str(r.code6).zfill(6)) in bad_2526 or (str(r.buy_date)[:10] == "2022-06-02" and str(r.code6).zfill(6) == "000151") for r in t4.itertuples(index=False)], dtype=bool)
    t4_ok = t4[~bad_mask].copy()
    bkts = [("<1.3T", -1e9, 1.3), ("[1.3,1.7)", 1.3, 1.7), ("[1.7,2.0)", 1.7, 2.0), (">=2.0T", 2.0, 1e9)]
    pds = [("IS_21_25", "2021-01-01", "2025-12-31"), ("2026H1", "2026-01-01", "2026-06-30"), ("2026H2", "2026-07-01", "2026-12-10"), ("ALL_21_26", "2021-01-01", "2026-12-10")]
    b4_rows = []
    for pnm, ld, hd in pds:
        dp = t4_ok[(t4_ok["buy_date"] >= ld) & (t4_ok["buy_date"] <= hd)]
        for bnm, la, ha in bkts:
            sub = dp[(dp["amt_T"] >= la) & (dp["amt_T"] < ha)]
            r = sub["net_ret_080"].to_numpy(float)
            b4_rows.append({"period": pnm, "bkt": bnm, "n": int(len(r)), "wr%": round(float((r > 0).mean() * 100), 1) if len(r) else 0.0, "avg%": round(float(r.mean() * 100), 2) if len(r) else 0.0, "med%": round(float(np.median(r) * 100), 2) if len(r) else 0.0})

    # Joint injection of s_duli_4b into BND2_TIERED_HYBRID (M2+M3) at p=14.0 (idle) and p=5.5
    v2, v3 = cache["pools"]["BND2_TIERED_HYBRID"]["v2"], cache["pools"]["BND2_TIERED_HYBRID"]["v3"]
    cal_h_s, cal_l_s = set(base["cal_h"]), set(base["cal_l"])
    d4_rows = []
    for r in t4_ok.itertuples(index=False):
        bd10 = str(r.buy_date)[:10]
        zd_k = prev_all.get(bd10, str(r.sig_date)[:10])
        d4_rows.append({
            "buy_date": bd10, "sig_date": str(r.sig_date)[:10], "buy_hhmm": int(r.buy_hhmm),
            "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
            "code6": str(r.code6).zfill(6), "name": str(r.name), "sid": "s_duli_4b", "strategy": "s_duli_4b", "tier": "s_duli_4b",
            "score": float(r.score), "net_ret": float(r.net_ret_080), "is_untrig": False,
            "mtm_pairs_json": str(r.mtm_pairs_json), "tie_amt_bps": float(getattr(r, "amt_yi_sig", 0.0) or 0.0),
            "is_wide": False, "mkt_ice_3d_max": int(rp["ice_3d_max"].get(zd_k, 0)),
            "amt_T": float(r.amt_T),
        })
    d4_df = pd.DataFrame(d4_rows)
    j_rows = []
    for gnm, lo, hi, p4b in [("ALL_p14", -1e9, 1e9, 14.0), ("lt20T_p14", -1e9, 2.0, 14.0), ("1.3_2.0_p14", 1.3, 2.0, 14.0), ("1.3_2.0_p55", 1.3, 2.0, 5.5), ("ge1.3_p14", 1.3, 1e9, 14.0)]:
        sub4 = d4_df[(d4_df["amt_T"] >= lo) & (d4_df["amt_T"] < hi)]
        v2_i = pd.concat([v2, sub4[sub4["buy_date"].isin(cal_h_s)]], ignore_index=True)
        v3_i = pd.concat([v3, sub4[sub4["buy_date"].isin(cal_l_s)]], ignore_index=True)
        pm = {**rpc.S45_PRIO_DEFAULT, "s_duli_4b": p4b}
        rk = rpe.make_regime_rank_fn(amt_t1_by_dt, pm, rpc.S45_SUB_DEFAULT, [], True)
        res = rpe.eval_rank_variant(st, v2_i, v3_i, ref_r2, ref_r3, gnm, rk, rk)
        w = res["w8"]
        n_m2 = int((res["r2"]["tdf"]["sid"] == "s_duli_4b").sum())
        n_m3 = int((res["r3"]["tdf"]["sid"] == "s_duli_4b").sum())
        j_rows.append({"tag": gnm, "nM2": n_m2, "nM3": n_m3, "P1a_80x": w["P1a_21_24Q3"]["nav_80x"], "M2_80x": w["M2_Hist9S"]["nav_80x"], "P2_25_80x": w["P2_2025"]["nav_80x"], "P3_26_80x": w["P3_2026_OOS"]["nav_80x"], "P4_H2_80x": w["P4_26H2"]["nav_80x"], "M3_80x": w["M3_Live2Y"]["nav_80x"], "M3_stC": res["stCasc_80x"]["M3_Live2Y"]})
    return {"b4_matrix": b4_rows, "joint_bnd2": j_rows}


def main() -> None:
    t0 = time.time()
    st, cache = rpe.load_fast_state()
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]
    all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in all_dts}
    rk_def = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)

    t0_df = pd.read_parquet(rpc.OUT_DIR / "tier0_full_25_26_pit.parquet")
    t0_cal = t0_df[t0_df["buy_date"].isin(set(base["cal_l"]))].copy()
    t0_meta = _t0_buckets_and_collisions(t0_df)

    full_specs = [
        ("T0_OFF", -1e9, 1e9, -1e9, 0.1, 0.2, False, False),
        ("T0_5BAN_P01", 1.3, 2.2, -1e9, 0.1, 0.2, True, False),
        ("T0_5BAN_P12_aft34", 1.3, 2.2, -1e9, 1.2, 0.2, True, False),
        ("T0_5BAN_P55_aft12", 1.3, 2.2, -1e9, 5.5, 0.2, True, False),
        ("T0_5BAN_P125_aftFG", 1.3, 2.2, -1e9, 12.5, 0.2, True, False),
        ("T0_5B_P01_D20_P55", 1.3, 2.2, 1.7, 0.1, 5.5, True, True),
        ("T0_5B_P01_D20_P125", 1.3, 2.2, 1.7, 0.1, 12.5, True, True),
        ("T0_5B_P01_D20_P140", 1.3, 2.2, 1.7, 0.1, 14.0, True, True),
        ("T0_DUAL_P125", 1.3, 2.2, 1.7, 12.5, 12.6, True, True),
        ("T0_DUAL_P140", 1.3, 2.2, 1.7, 14.0, 14.1, True, True),
    ]
    s5_specs = [
        ("S5_OFF", -1e9, 1e9, -1e9, 0.1, 0.2, False, False),
        ("S5_RAW_DEF", -1e9, 2.2, -1e9, 0.1, 0.2, True, True),
        ("S5_5BAN_13_22_ONLY", 1.3, 2.2, -1e9, 0.1, 0.2, True, False),
        ("S5_D20_GE17_ONLY", -1e9, 2.2, 1.7, 0.1, 0.2, False, True),
        ("S5_DUAL_5BAN_FIRST", 1.3, 2.2, 1.7, 0.1, 0.2, True, True),
        ("S5_DUAL_D20_FIRST", 1.3, 2.2, 1.7, 0.2, 0.1, True, True),
        ("S5_DUAL_P55_aft10", 1.3, 2.2, 1.7, 5.5, 5.6, True, True),
        ("S5_5B_P01_D20_P55", 1.3, 2.2, 1.7, 0.1, 5.5, True, True),
    ]
    all_rows = []
    ref_b2 = {}
    for bname in ("00_BASE", "BND2_TIERED_HYBRID"):
        v2, v3 = cache["pools"][bname]["v2"], cache["pools"][bname]["v3"]
        v3_not0 = v3[~v3["sid"].isin(["s_5ban", "s_duli_20cm"])].copy()
        v3_full = pd.concat([v3_not0, t0_cal], ignore_index=True)
        # Ensure S5 pool t0 rows carry amt_t1_T
        v3_s5 = v3.copy()
        v3_s5["amt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(d)[:10], ""), float("nan"))) for d in v3_s5["buy_date"]]
        r2_ref = rpc.fe.run_daybyday_forward_mirror(base["assets"], v2, rk_def, base["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
        r3_off = rpc.fe.run_daybyday_forward_mirror(base["assets"], v3_not0, rk_def, base["cal_l"], prev_all, rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=False, mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"])
        r3_s5def = rpc.fe.run_daybyday_forward_mirror(base["assets"], v3, rk_def, base["cal_l"], prev_all, rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"])
        all_rows.extend(_run_t0_pool(st, v2, v3_full, r2_ref, r3_off, bname, "FULL_M3", full_specs))
        all_rows.extend(_run_t0_pool(st, v2, v3_s5, r2_ref, r3_s5def, bname, "S5_26H2", s5_specs))
        if bname == "BND2_TIERED_HYBRID":
            ref_b2 = {"r2": r2_ref, "r3": r3_s5def}

    d4_extra = _duli4b_4bkt_and_joint(st, cache, ref_b2["r2"], ref_b2["r3"])
    # Extra: non-tie L4 vs L1, s_1to2 buy_hhmm, and 1to2 vs L4 full dates on BND2
    pb2 = pd.concat([cache["pools"]["BND2_TIERED_HYBRID"]["v2"], cache["pools"]["BND2_TIERED_HYBRID"]["v3"]], ignore_index=True)
    pb2 = pb2[~pb2["is_untrig"].fillna(False)].copy()
    pb2["amtT"] = pb2["buy_date"].astype(str).str[:10].map(amt_t1_by_dt)
    l4_d = pb2[pb2["sid"] == "s_20cm_l4_v11"].sort_values(["buy_date", "score"], ascending=[True, False]).groupby("buy_date", as_index=False).first()
    l1_d = pb2[pb2["sid"] == "s_20cm_l1_lowopen"].sort_values(["buy_date", "score"], ascending=[True, False]).groupby("buy_date", as_index=False).first()
    s12_d = pb2[pb2["sid"] == "s_1to2"].sort_values(["buy_date", "score"], ascending=[True, False]).groupby("buy_date", as_index=False).first()
    m14 = l4_d.merge(l1_d, on="buy_date", suffixes=("_l4", "_l1"))
    m14_nt = [{"dt": r.buy_date, "amtT": round(float(r.amtT_l4), 2), "L4": f"{r.name_l4}({r.net_ret_l4*100:+.2f}%)", "L1": f"{r.name_l1}({r.net_ret_l1*100:+.2f}%)"} for r in m14[m14["code6_l4"] != m14["code6_l1"]].itertuples()]
    m124 = [{"dt": r.buy_date, "amtT": round(float(r.amtT_12), 2), "s12": f"{r.name_12}({r.net_ret_12*100:+.2f}%)", "L4": f"{r.name_l4}({r.net_ret_l4*100:+.2f}%)"} for r in s12_d.merge(l4_d, on="buy_date", suffixes=("_12", "_l4")).itertuples()]
    atlas_deep = {"s1to2_bh": pb2[pb2["sid"] == "s_1to2"]["buy_hhmm"].value_counts().to_dict(), "l4_l1_total": int(len(m14)), "l4_l1_nontie": m14_nt, "s12_l4_all": m124}
    df_t0 = pd.DataFrame(all_rows)
    df_t0.to_csv(rpc.OUT_DIR / "step3b_tier0_ablation.csv", index=False)
    extra = {"t0_meta": t0_meta, "duli4b_extra": d4_extra, "atlas_deep": atlas_deep}
    (rpc.OUT_DIR / "step3b_extra_summary.json").write_text(json.dumps(extra, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STEP3B DONE in {time.time()-t0:.1f}s]")
    print(df_t0[["suite", "bundle", "tag", "n5", "n20", "P2_25_80x", "H1_26_80x", "P4_H2_80x", "O1015_80x", "M3_wr", "M3_ex1", "M3_80x", "M3_stC", "M3_st1m"]].to_string(index=False))


if __name__ == "__main__":
    main()
