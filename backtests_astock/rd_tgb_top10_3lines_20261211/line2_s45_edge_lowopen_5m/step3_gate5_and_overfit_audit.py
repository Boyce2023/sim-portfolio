#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_gate5_and_overfit_audit.py — Gate 5 S4.5 empty-day multi-watch, perturbation & raw top5 reconciliation."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
SIM = CUR.parent.parent.parent
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
for _p in (CUR, JW_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_assembler as jwa  # noqa: E402
import _jw_eval as jwe  # noqa: E402
import _l2_common as lc  # noqa: E402
import _l2_signals_and_exits as lse  # noqa: E402

LIST1_FLAGS = {"G_A4_18", "L4_F05_sr", "L4_F08_yz20", "L2_rk_slope", "S34_pos20_50"}


def _make_gate5_rk(pm: dict[str, float], sp: dict[str, float]):
    base_rk = jwc.make_joint_rank_key(pm, sp, "arch_a")

    def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        sid = str(r["sid"])
        if sid.startswith("s_intra_"):
            return (2, int(r["buy_hhmm"]), float(r.get("intra_prio", 50.0)), -float(r.get("score", 0.0)), str(r["code6"]))
        k = base_rk(r, dt, m)
        return (int(k[0]),) + k[1:]

    return _rk


def _to_gate5_rows(df_tr: pd.DataFrame, rules: list[tuple[str, str, str]], prio_map: dict[str, float]) -> pd.DataFrame:
    if df_tr.empty or not rules:
        return pd.DataFrame()
    parts = []
    for leg, er, xr in rules:
        m = (df_tr["leg"] == leg) & (df_tr["entry_rule"] == er) & (df_tr["exit_rule"] == xr)
        sub = df_tr.loc[m].copy()
        if sub.empty:
            continue
        sub["intra_prio"] = prio_map.get(leg, 50.0)
        parts.append(sub)
    if not parts:
        return pd.DataFrame()
    sel = pd.concat(parts, ignore_index=True)
    sel = sel.sort_values(["buy_date", "code6", "buy_hhmm", "intra_prio", "entry_rule"]).drop_duplicates(["buy_date", "code6"], keep="first")
    rows = []
    for r in sel.itertuples(index=False):
        rows.append({
            "buy_date": str(r.buy_date)[:10], "buy_hhmm": int(r.buy_hhmm),
            "exit_date": str(r.exit_date)[:10], "exit_hhmm": int(r.exit_hhmm),
            "code6": str(r.code6).zfill(6), "name": str(r.name),
            "sid": f"s_intra_{r.leg}", "strategy": f"intra_{r.entry_rule}",
            "tier": f"{r.entry_rule}_{r.exit_rule}", "leg": str(r.leg),
            "score": float(r.score), "net_ret": float(r.net_ret_080),
            "is_untrig": False, "mtm_pairs_json": json.dumps(r.mtm_080),
            "tie_amt_bps": 0.0, "sig_date": str(r.sig_date)[:10],
            "mkt_ice_3d_max": np.nan, "is_wide": True, "k_wide": 1, "k_nec": 1,
            "wide_tags": f"{r.entry_rule}|{r.exit_rule}", "intra_prio": float(r.intra_prio),
        })
    return pd.DataFrame(rows)


def _busy_dates(df_base: pd.DataFrame, tdf_base: pd.DataFrame, cal: list[str], prev_map: dict[str, str], zdjk_fn: Any, apply_zdjk: bool, apply_u6: bool, mkt_amt_map: dict[str, float]) -> set[str]:
    busy: set[str] = set()
    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in df_base.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)
    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        for r in by_dt.get(buy_d, ()):
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            if apply_zdjk and zdjk_fn is not None and zdjk_fn(sd, buy_d, str(r["code6"])):
                continue
            if apply_u6 and str(r["sid"]) == "s_5ban" and mkt_amt_map.get(sd, 0.0) >= 2.2:
                continue
            busy.add(buy_d)
            break
    if not tdf_base.empty:
        fg = tdf_base[tdf_base["sid"] == "s_fangong"]
        for r in fg.itertuples(index=False):
            busy.update(pd.date_range(str(r.buy_date)[:10], str(r.exit_date)[:10]).strftime("%Y-%m-%d").tolist())
    return busy


def _calc_120bps_nav(r_res: dict[str, Any], lo: str, hi: str) -> tuple[float, float]:
    cal = r_res["cal"]
    d2i = {d: i for i, d in enumerate(cal)}
    dm120 = 1.0 + np.array(r_res["dr"], dtype=np.float64)
    scale = 0.988 / 0.992
    tdf = r_res["tdf"]
    if not tdf.empty:
        for ed in tdf["exit_date"].astype(str).str[:10]:
            idx = d2i.get(ed)
            if idx is not None:
                dm120[idx] *= scale
    sl = [i for i, d in enumerate(cal) if lo <= d <= hi]
    if not sl:
        return 1.0, 0.0
    nav = np.cumprod(dm120[sl])
    peak = np.maximum.accumulate(np.concatenate(([1.0], nav)))[1:]
    return round(float(nav[-1]), 2), round(float(np.min(nav / peak - 1.0) * 100.0), 2)


def _eval_gate5(
    tag: str, base: dict[str, Any], b2_nar: pd.DataFrame, b3_nar: pd.DataFrame,
    base_t2: pd.DataFrame, base_t3: pd.DataFrame, busy2: set[str], busy3: set[str],
    df_intra: pd.DataFrame, empty_only: bool = True,
) -> dict[str, Any]:
    rp = base["raw_pit"]
    if df_intra.empty:
        v2, v3 = b2_nar.copy(), b3_nar.copy()
    else:
        di2 = df_intra[df_intra["buy_date"] < "2025-01-01"].copy()
        di3 = df_intra[df_intra["buy_date"] >= "2025-01-01"].copy()
        if empty_only:
            di2 = di2[~di2["buy_date"].isin(busy2)].copy()
            di3 = di3[~di3["buy_date"].isin(busy3)].copy()
        v2 = pd.concat([b2_nar, di2], ignore_index=True) if not di2.empty else b2_nar.copy()
        v3 = pd.concat([b3_nar, di3], ignore_index=True) if not di3.empty else b3_nar.copy()

    rk2, rk3 = _make_gate5_rk(base["pm_h"], base["sp_h"]), _make_gate5_rk(base["pm_l"], base["sp_l"])
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    lk2 = jwe._strip_luck_joint(base["assets"], b2_nar, base_t2, v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3_nar, base_t3, v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    m2_120, _ = _calc_120bps_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = _calc_120bps_nav(r3, "2025-02-13", "2026-12-03")
    o26_120, _ = _calc_120bps_nav(r3, "2026-01-01", "2026-12-03")
    in2 = int(r2["tdf"]["sid"].astype(str).str.startswith("s_intra_").sum()) if not r2["tdf"].empty else 0
    in3 = int(r3["tdf"]["sid"].astype(str).str.startswith("s_intra_").sum()) if not r3["tdf"].empty else 0
    in26 = int((r3["tdf"]["sid"].astype(str).str.startswith("s_intra_") & (r3["tdf"]["buy_date"] >= "2026-01-01")).sum()) if not r3["tdf"].empty else 0
    return {
        "tag": tag, "empty_only": empty_only,
        "m2_n": m2["n"], "m2_in": in2, "m2_wr%": m2["wr%"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_mdd%": m2["mdd%"], "m2_stCasc": lk2["stripCasc_80x"], "m2_stTop1": lk2["stripTop1_80x"],
        "m3_n": m3["n"], "m3_in": in3, "m3_wr%": m3["wr%"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_mdd%": m3["mdd%"], "m3_stCasc": lk3["stripCasc_80x"], "m3_stTop1": lk3["stripTop1_80x"],
        "o26_n": m26["n"], "o26_in": in26, "o26_wr%": m26["wr%"], "o26_80x": m26["nav_80x"], "o26_120x": o26_120, "o26_mdd%": m26["mdd%"],
    }


def _reconcile_extremes(tdf: pd.DataFrame, rules: list[tuple[str, str, str]], sfc_idx: dict[str, Any], bars_all: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    if tdf.empty or not rules:
        return pd.DataFrame()
    parts = [tdf[(tdf["leg"] == lg) & (tdf["entry_rule"] == er) & (tdf["exit_rule"] == xr)] for lg, er, xr in rules]
    sub = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if sub.empty:
        return pd.DataFrame()
    sub = sub.drop_duplicates(["leg", "entry_rule", "exit_rule", "buy_date", "code6"])
    top5 = sub.sort_values("net_ret_080", ascending=False).head(5)
    bot5 = sub.sort_values("net_ret_080", ascending=True).head(5)
    chk = pd.concat([top5.assign(kind="TOP5_WIN"), bot5.assign(kind="WORST5_LOSS")], ignore_index=True)

    stk = sfc_idx["stk"]
    recs = []
    for r in chk.itertuples(index=False):
        c6, bd, ed = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10]
        arr = bars_all.get((c6, bd))
        sc = stk[c6]
        i0, i1 = sc["d2i"][bd], sc["d2i"][ed]
        bhh, ehh = int(r.buy_hhmm), int(r.exit_hhmm)
        if bhh == 925:
            raw_bpx = float(sc["open"][i0])
        else:
            idx_b = int(np.flatnonzero(arr[:, 0] == bhh)[0])
            raw_bpx = float(arr[idx_b, 1])
        if ehh == 925:
            raw_epx = float(sc["open"][i1])
        elif ehh == 1500:
            raw_epx = float(sc["close"][i1])
        else:
            arr_e = bars_all.get((c6, ed))
            idx_e = int(np.flatnonzero(arr_e[:, 0] == 1035)[0])
            raw_epx = float(arr_e[idx_e, 1])
        recomp = (raw_epx * float(sc["adj_mult"][i1])) / (raw_bpx * float(sc["adj_mult"][i0])) * (1.0 - 0.0080) - 1.0
        recs.append({
            "kind": r.kind, "leg": r.leg, "entry_rule": r.entry_rule, "exit_rule": r.exit_rule,
            "buy_date": bd, "code6": c6, "name": r.name, "buy_hhmm": bhh, "buy_px": float(r.buy_px),
            "raw_buy_px": raw_bpx, "exit_date": ed, "exit_hhmm": ehh, "exit_px": float(r.exit_px),
            "raw_exit_px": raw_epx, "net_ret_080": round(float(r.net_ret_080) * 100.0, 4),
            "recomp_080%": round(float(recomp) * 100.0, 4), "diff_abs": abs(float(r.net_ret_080) - float(recomp)),
        })
    return pd.DataFrame(recs)


def _perturbation_audit(pools: dict[str, pd.DataFrame], sfc_idx: dict[str, Any], bars_sh: dict[tuple[str, str], np.ndarray]) -> pd.DataFrame:
    """Test neighborhood parameter perturbation around best intraday concepts (e.g., E2_2to3 & E3_3to4 & E4_4to5)."""
    stk_map = sfc_idx["stk"]
    specs = [
        ("E3c_3to4_Miss1030_Sc90", "N1_Halfway_pct", [(0.055, "5.5%"), (0.060, "6.0%_base"), (0.065, "6.5%")]),
        ("E2a_2to3_OutWin_OpLe3_Sc80", "N2_Push3_thr", [(0.020, "+2.0%"), (0.030, "+3.0%_base"), (0.040, "+4.0%")]),
        ("E2c_2to3_NearMiss_InWin_Sc80_89", "D1_Drop_thr", [(-0.020, "-2.0%"), (-0.030, "-3.0%_base"), (-0.040, "-4.0%")]),
        ("E4a_4to5_LowOpen_Sc114", "N1_RedVWAP_end", [(955, "0955"), (1015, "1015_base"), (1035, "1035")]),
        ("E4d_SHigh_Op2Neg_Sc80", "N2_Push3_thr", [(0.020, "+2.0%"), (0.030, "+3.0%_base"), (0.040, "+4.0%")]),
    ]
    rows = []
    for leg, ptype, grid in specs:
        df_p = pools.get(leg, pd.DataFrame())
        if df_p.empty:
            continue
        sub = df_p[df_p["pit_a1_a4_ok"].astype(bool)]
        for val, v_lbl in grid:
            tr_rows = []
            mz, md = defaultdict(int), defaultdict(int)
            for r in sub.itertuples(index=False):
                c6, bd = str(r.code6).zfill(6), str(r.buy_date)[:10]
                arr = bars_sh.get((c6, bd))
                if arr is None or c6 not in stk_map:
                    continue
                opx, pc, i20 = float(r.open_px), float(r.pre_close), bool(r.is_20cm)
                cl, op, hi, lo, amt, vol, hh = arr[:, 4], arr[:, 1], arr[:, 2], arr[:, 3], arr[:, 6], arr[:, 5], arr[:, 0]
                vw = np.where(np.cumsum(vol) > 0, np.cumsum(amt) / np.maximum(np.cumsum(vol), 1e-12), cl)
                zt_c = lse.calc_zt_px(pc, i20) - 0.005
                dt_c = lse.calc_dt_px(pc, i20) + 0.005
                hit_t = None
                for t in range(47):
                    ht = int(hh[t])
                    ct, vt = float(cl[t]), float(vw[t])
                    if ptype == "N1_Halfway_pct" and 935 <= ht <= 1015 and ct >= pc * (1.0 + val) and ct > vt:
                        hit_t = t; break
                    if ptype == "N2_Push3_thr" and 935 <= ht <= 1015 and ct >= opx * (1.0 + val) and ct > vt:
                        hit_t = t; break
                    if ptype == "D1_Drop_thr" and 935 <= ht <= 1450 and ct <= opx * (1.0 + val) and ct > dt_c:
                        hit_t = t; break
                    if ptype == "N1_RedVWAP_end" and 935 <= ht <= int(val) and ct > pc and ct > vt:
                        hit_t = t; break
                if hit_t is None:
                    continue
                o1 = float(op[hit_t + 1])
                if float(cl[hit_t]) >= zt_c or o1 <= 0.0 or o1 >= zt_c:
                    mz[bd] += 1; continue
                ex = lse.sim_4_exits(stk_map[c6], c6, bd, o1, bars_sh)
                if ex is None:
                    continue
                e3 = ex["X3_T1Close"]
                tr_rows.append({
                    "buy_date": bd, "code6": c6, "buy_hhmm": int(hh[hit_t + 1]), "score": float(r.score),
                    "exit_date": e3["exit_date"], "exit_hhmm": int(e3["exit_hhmm"]),
                    "net_ret_080": e3["net_ret_080"], "net_ret_120": e3["net_ret_120"],
                    "vs_open_pct": o1 / opx - 1.0, "t0_c_to_ex80": e3["t0_c_to_ex80"],
                    "t1_5m_used": e3["t1_5m_used"], "mtm_080": e3["mtm_080"], "mtm_120": e3["mtm_120"],
                })
            df_t = pd.DataFrame(tr_rows)
            rec = {"leg": leg, "param": ptype, "val": v_lbl}
            for sp_lbl, lo_d, hi_d in lc.SPLITS_A + [("ALL", "2021-01-01", "2026-12-10")]:
                m = lse.calc_d15_split_metrics(df_t, mz, md, sfc_idx["cal_all"], sfc_idx["hs300_map"], lo_d, hi_d)
                rec[f"{sp_lbl}_n"] = m["n"]
                rec[f"{sp_lbl}_wr%"] = m["wr%"]
                rec[f"{sp_lbl}_avg80%"] = m["avg80%"]
                rec[f"{sp_lbl}_slot80x"] = m["slot_80x"]
            rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    print("[Step 3] Loading joint base, step1 pools & step2 trades...", flush=True)
    base = jwa.load_joint_base()
    rp = base["raw_pit"]
    s1 = pickle.load(open(lc.OUT_DIR / "step1_cache.pkl", "rb"))
    s2 = pickle.load(open(lc.OUT_DIR / "step2_results.pkl", "rb"))
    mdf, tdf = s2["metrics_df"], s2["trades_df"]

    b2_nar, b3_nar = jwa.assemble_joint_dfs(base, LIST1_FLAGS, set(), sh_cb_mode="CB_thresh5_preW1")
    rk2, rk3 = _make_gate5_rk(base["pm_h"], base["sp_h"]), _make_gate5_rk(base["pm_l"], base["sp_l"])
    base_r2 = fe.run_daybyday_forward_mirror(base["assets"], b2_nar, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    base_r3 = fe.run_daybyday_forward_mirror(base["assets"], b3_nar, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    busy2 = _busy_dates(b2_nar, base_r2["tdf"], base["cal_h"], base["prev_all"], base["zdjk_fn"], False, False, rp["mkt_amt_t"])
    busy3 = _busy_dates(b3_nar, base_r3["tdf"], base["cal_l"], base["prev_all"], base["zdjk_fn"], True, True, rp["mkt_amt_t"])

    # Select top 5 distinct single-leg configs (ALL_n >= 5, non-B0) + best 20cm config
    cand_m = mdf[(mdf["entry_rule"] != "B0_0925_OpenDirect") & (mdf["ALL_n"] >= 5)].sort_values("ALL_slot_80x", ascending=False)
    top5_rules, seen_legs = [], set()
    for r in cand_m.itertuples(index=False):
        if len(top5_rules) < 5 and r.leg not in seen_legs and "UNB" not in r.leg:
            top5_rules.append((r.leg, r.entry_rule, r.exit_rule))
            seen_legs.add(r.leg)
    # Best 20cm edge config
    m20 = cand_m[cand_m["leg"].str.contains("20cm") & cand_m["leg"].str.contains("UNB")]
    top20_rule = [(m20.iloc[0]["leg"], m20.iloc[0]["entry_rule"], m20.iloc[0]["exit_rule"])] if not m20.empty else []

    # Best chase vs dip configs on Gate-0 clean legs (2to3, 3to4, 4to5, shigh)
    clean_legs = ["E2a_2to3_OutWin_OpLe3_Sc80", "E2c_2to3_NearMiss_InWin_Sc80_89", "E3a_3to4_LowOpen_Sc90", "E3c_3to4_Miss1030_Sc90", "E4a_4to5_LowOpen_Sc114", "E4d_SHigh_Op2Neg_Sc80"]
    m_clean = cand_m[cand_m["leg"].isin(clean_legs)]
    top_chase = [(r.leg, r.entry_rule, r.exit_rule) for r in m_clean[m_clean["entry_rule"].str.startswith("N")].drop_duplicates("leg").head(5).itertuples(index=False)]
    top_dip = [(r.leg, r.entry_rule, r.exit_rule) for r in m_clean[m_clean["entry_rule"].str.startswith("D")].drop_duplicates("leg").head(5).itertuples(index=False)]

    prio = {lg: float(i + 1) for i, (lg, _, _) in enumerate(top5_rules)}
    specs: list[tuple[str, list[tuple[str, str, str]], bool]] = [("00_S45_Narrow_BASE", [], True)]
    for i, rl in enumerate(top5_rules, 1):
        specs.append((f"G5_Top{i}_{rl[0][:12]}_{rl[1][:8]}", [rl], True))
    if top20_rule:
        rl = top20_rule[0]
        specs.append((f"G5_Top20cm_{rl[0][:10]}_{rl[1][:8]}", [rl], True))
    specs.append(("G5_MultiWatch_Top5Basket", top5_rules, True))
    specs.append(("G5_MultiWatch_Top5_Plus20cm", top5_rules + top20_rule, True))
    specs.append(("G5_MultiWatch_CleanChase", top_chase, True))
    specs.append(("G5_MultiWatch_CleanDip", top_dip, True))

    g5_rows = []
    for tag, rules, emp_only in specs:
        df_i = _to_gate5_rows(tdf, rules, prio) if rules else pd.DataFrame()
        row = _eval_gate5(tag, base, b2_nar, b3_nar, base_r2["tdf"], base_r3["tdf"], busy2, busy3, df_i, emp_only)
        g5_rows.append(row)
        print(f"  [{tag:30s}] M2={row['m2_80x']}x(in={row['m2_in']},stC={row['m2_stCasc']}x) | M3={row['m3_80x']}x(in={row['m3_in']},stC={row['m3_stCasc']}x) | 26OOS={row['o26_80x']}x(in={row['o26_in']})", flush=True)

    pd.DataFrame(g5_rows).to_csv(lc.OUT_DIR / "gate5_multiwatch_results.csv", index=False)

    print("[Step 4] Running neighborhood perturbation & top-5 raw reconciliation...", flush=True)
    sfc_idx = lc.load_sfc_index()
    need_c6 = {str(r.code6).zfill(6) for df in s1["pools"].values() for r in df.itertuples(index=False)}
    wh = lc.load_5m_warehouses(sfc_idx["open_map"], sfc_idx["close_map"], need_c6=need_c6)
    bars_all = {**wh["w2m5"], **wh["sub2"], **wh["extra_unb"]}

    pert_df = _perturbation_audit(s1["pools"], sfc_idx, {**wh["w2m5"], **wh["sub2"]})
    pert_df.to_csv(lc.OUT_DIR / "perturbation_audit.csv", index=False)
    ext_df = _reconcile_extremes(tdf, top5_rules + top20_rule, sfc_idx, bars_all)
    ext_df.to_csv(lc.OUT_DIR / "extreme_top5_audit.csv", index=False)
    max_diff = float(ext_df["diff_abs"].max()) if not ext_df.empty else 0.0
    print(f"  Extreme reconciliation rows={len(ext_df)}, max_abs_diff={max_diff:.12f}", flush=True)

    tri_pass_n = int((mdf["tri_split_pass"] & (mdf["entry_rule"] != "B0_0925_OpenDirect")).sum())
    verdict = "PASS" if (tri_pass_n > 0 and any(r["m2_80x"] > 25294.93 and r["m3_80x"] > 121352.46 and r["o26_80x"] > 474.67 for r in g5_rows[1:])) else "FAIL"
    out_json = {
        "verdict": verdict,
        "tri_split_pass_count": tri_pass_n,
        "gate0_coverage": s1["cov_df"].to_dict("records"),
        "warehouse_hygiene": s1["audit"],
        "gate5_multiwatch": g5_rows,
        "top5_single_rules": top5_rules + top20_rule,
        "perturbation_audit": pert_df.to_dict("records"),
        "extreme_top5_max_diff": max_diff,
        "per_leg_highlights": mdf.sort_values("ALL_slot_80x", ascending=False).head(40).to_dict("records"),
    }
    (lc.OUT_DIR / "s45_edge_5m_metrics.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  Saved s45_edge_5m_metrics.json (verdict={verdict})", flush=True)


if __name__ == "__main__":
    main()
