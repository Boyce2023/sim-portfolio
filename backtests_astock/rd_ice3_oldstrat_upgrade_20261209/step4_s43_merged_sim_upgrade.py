#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_s43_merged_sim_upgrade.py — Exact S4.3 single-slot merged simulation of ice>=2/3/4 upgrades (2025-01-02..2026-12-03)."""
from __future__ import annotations
import json, os, pickle, sys, time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable
import numpy as np, pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
PH_CSV = SIM / "backtests_astock/mkt_water_scoring_audit_20261123/part1_3to4_high/pool_high_full_clean.csv"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _yf_sim_engine as yse  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402
import step4_layer3_merged_s42_and_stress as s4  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def run_s43_sim(
    assets: dict[str, Any], df30: pd.DataFrame, df80: pd.DataFrame,
    rank_fn: Callable[[dict[str, Any], str, Any], tuple],
    lo_dt: str = "2025-01-02", hi_dt: str = "2026-12-03",
    fg_ice_preempt: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    cal = [d for d in assets["cal_full"] if lo_dt <= d <= hi_dt]
    T = len(cal)
    d2i_cal = {d: i for i, d in enumerate(cal)}
    t1_s_set = {"3to4_S(>=102)", "high_S(>=96)"}
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}

    def _sim_one(df_src: pd.DataFrame, fee_mode: str) -> dict[str, Any]:
        fee_rt = 0.0030 if fee_mode == "030" else 0.0080
        preempt_extra_bps = 0.0 if fee_mode == "030" else 30.0
        sub = df_src[(df_src["buy_date"] >= lo_dt) & (df_src["buy_date"] <= hi_dt)].copy()
        by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sub.to_dict("records"):
            by_dt[str(r["buy_date"])[:10]].append(r)

        taken, cur_hold, cur_ed, cur_eh = [], None, "", 0
        for dt in cal:
            cands_raw = by_dt.get(dt, [])
            if cur_hold is not None and (cur_ed < dt or (cur_ed == dt and cur_eh <= 925)):
                cur_hold = None

            if cur_hold is not None and cur_hold["sid"] == "s_fangong" and dt > cur_hold["buy_date"]:
                held_codes = set(str(cur_hold["code6"]).split("|"))
                pre_pool = [
                    c for c in cands_raw
                    if c["sid"] not in ({"s_fangong", "s_fangong_ice"} | ranglu_sids)
                    and str(c["code6"]) not in held_codes
                    and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in t1_s_set))
                ]
                if pre_pool:
                    pre_pool.sort(key=lambda r: rank_fn(r, dt, None))
                    pc = pre_pool[0]
                    bh_new = int(pc["buy_hhmm"])
                    is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in t1_s_set)
                    eh_ex = 925 if is_0925_k else bh_new
                    if dt <= "2026-11-11":
                        ok_s, n_ret, n_segs = yse.sim._recompute_jiushi_preempt(
                            ra_full["c_assets_aug"]["px"], cur_hold, dt, eh_ex,
                            fee_rt=fee_rt, preempt_extra_bps=preempt_extra_bps, cal_target=cal, require_open_sellable=True)
                    else:
                        ok_s, n_ret, n_segs = yse._recompute_jiushi_tf_preempt(
                            cur_hold, dt, eh_ex, P["tf_data_full"], fee_rt, preempt_extra_bps, d2i_cal)
                    if ok_s:
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, int(eh_ex)
                        cur_hold = None
                        cur_ed, cur_eh = dt, (924 if is_0925_k else bh_new - 1)
            if fg_ice_preempt and cur_hold is not None and cur_hold["sid"] == "s_fangong_ice" and dt > cur_hold["buy_date"]:
                if bool(cur_hold.get("nxt_ok", False)) and str(cur_hold.get("nxt_dt", "")) == dt:
                    held_c6 = str(cur_hold["code6"]).zfill(6)
                    pre_pool = [
                        c for c in cands_raw
                        if c["sid"] not in ({"s_fangong", "s_fangong_ice"} | ranglu_sids)
                        and str(c["code6"]).zfill(6) != held_c6
                        and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set)
                        and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in t1_s_set))
                    ]
                    if pre_pool:
                        n_ret = float(cur_hold["nxt_pre30"] if fee_mode == "030" else cur_hold["nxt_pre80"])
                        d0_m = cur_hold["mtm_segs"][0][1] if cur_hold["mtm_segs"] else 1.0
                        cur_hold["net_ret"] = n_ret
                        cur_hold["mtm_segs"] = [cur_hold["mtm_segs"][0], (d2i_cal[dt], float((1.0 + n_ret) / max(1e-9, d0_m)))]
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, 925
                        cur_hold = None
                        cur_ed, cur_eh = dt, 924

            if cur_hold is not None and cur_hold["sid"] in ranglu_sids and dt > cur_hold["buy_date"]:
                rk_cur = rank_fn(cur_hold, dt, None)
                held_c6 = str(cur_hold["code6"]).zfill(6)
                s4_cands = [
                    c for c in cands_raw
                    if c["sid"] not in ranglu_sids and str(c["code6"]).zfill(6) != held_c6
                    and rank_fn(c, dt, None)[:3] < rk_cur[:3]
                    and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set)
                ]
                if s4_cands:
                    dc = d20.get(held_c6)
                    if dc is not None and ydl.is_20cm_sellable_0925(dc, dt):
                        if not yse._should_keep_strong_20cm("keep_zt", cur_hold, dc, dt):
                            n_ret, n_segs = yse._recompute_20cm_yield_0925(dc, cur_hold, dt, fee_rt, preempt_extra_bps, d2i_cal)
                            cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                            cur_hold["exit_date"], cur_hold["exit_hhmm"] = dt, 925
                            cur_hold = None
                            cur_ed, cur_eh = dt, 924

            elig = [r for r in cands_raw if (not cur_ed) or (dt > cur_ed) or (dt == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
            if elig:
                elig.sort(key=lambda r: rank_fn(r, dt, None))
                ch = elig[0]
                if bool(ch.get("is_untrig", False)):
                    cur_hold = None
                    cur_ed, cur_eh = str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
                else:
                    segs_raw = json.loads(ch["mtm_pairs_json"]) if isinstance(ch["mtm_pairs_json"], str) else ch["mtm_pairs_json"]
                    rec = dict(ch)
                    rec["mtm_segs"] = [(d2i_cal[str(ds)[:10]], float(m)) for ds, m in segs_raw if str(ds)[:10] in d2i_cal]
                    if str(rec["exit_date"])[:10] > cal[-1]:
                        rec["exit_date"] = cal[-1]
                        rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
                    taken.append(rec)
                    cur_hold = rec
                    cur_ed, cur_eh = str(rec["exit_date"])[:10], int(rec["exit_hhmm"])

        day_mult = np.ones(T, dtype=np.float64)
        for rec in taken:
            for i_t, m in rec["mtm_segs"]:
                if 0 <= i_t < T:
                    day_mult[i_t] *= float(m)
        dr = day_mult - 1.0
        tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
        if not tdf.empty:
            assert abs(np.prod(1.0 + dr) - np.prod(1.0 + tdf["net_ret"].to_numpy(float))) < 1e-5
        c300_map, _, _ = ydl.pdl.load_benchmarks(hi_dt)
        c300 = np.zeros(T)
        off_cal = ra_full["cal_5y"].index(lo_dt)
        n_pre = cal.index("2026-11-11") + 1 if "2026-11-11" in cal else len(cal)
        c300[:n_pre] = ra_full["c300_ret"][off_cal:off_cal + n_pre]
        for idx_t in range(n_pre, T):
            p_dt, c_dt = cal[idx_t - 1], cal[idx_t]
            if p_dt in c300_map and c_dt in c300_map and c300_map[p_dt] > 0:
                c300[idx_t] = c300_map[c_dt] / c300_map[p_dt] - 1.0
        return {"cal": np.array(cal, dtype="<U10"), "dr": dr, "c300": c300, "tdf": tdf}

    return _sim_one(df30, "030"), _sim_one(df80, "080")


def build_high_extra_records(dm: pd.DataFrame, prev_m: dict[str, str], d30: pd.DataFrame, d80: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ph = pd.read_csv(PH_CSV, dtype={"code": str})
    ph["code"] = ph["code"].str.zfill(6)
    ph = ph[ph["buy_date"] >= "2025-01-01"].copy()
    ph["sig_date"] = ph["buy_date"].map(prev_m)
    ph = ph.merge(dm[["date", "mkt_ice_3d_max"]], left_on="sig_date", right_on="date", how="left").drop(columns=["date"])
    exist = set(zip(d80["buy_date"].astype(str).str[:10], d80["sid"].astype(str), d80["code6"].astype(str).str.zfill(6)))
    ph = ph[~ph.apply(lambda r: (str(r["buy_date"])[:10], "s_high", r["code"]) in exist, axis=1)].copy()
    if ph.empty:
        return d30.iloc[0:0].copy(), d80.iloc[0:0].copy()

    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "adj_close"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(set(ph["code"])) & (sfc["date"] >= "2025-01-01")].sort_values(["code6", "date"])
    ac_map = {c: dict(zip(g["date"], g["adj_close"])) for c, g in sfc.groupby("code6")}
    all_dts = sorted(dm["date"].astype(str).tolist())

    out30, out80 = [], []
    for r in ph.itertuples(index=False):
        r30 = (1.0 + float(r.net_ret)) * (1.0 - 0.0030) / (1.0 - 0.0020) - 1.0
        r80 = (1.0 + float(r.net_ret)) * (1.0 - 0.0080) / (1.0 - 0.0020) - 1.0
        dts_h = [d for d in all_dts if r.buy_date <= d <= r.exit_date]
        cmap = ac_map.get(r.code, {})
        raw_p = [cmap.get(d, np.nan) for d in dts_h]
        for fee_r, lst in [(r30, out30), (r80, out80)]:
            pairs = [[dts_h[i], 1.0 if i == 0 else float(raw_p[i] / raw_p[i - 1])] for i in range(len(dts_h))]
            if not all(np.isfinite(m) and m > 0 for _, m in pairs):
                pairs = [[r.exit_date, 1.0 + fee_r]]
            else:
                cur_p = float(np.prod([m for _, m in pairs]))
                pairs[-1][1] = pairs[-1][1] * (1.0 + fee_r) / max(1e-9, cur_p)
            lst.append({
                "buy_date": r.buy_date, "buy_hhmm": int(r.buy_hhmm), "exit_date": r.exit_date, "exit_hhmm": int(r.exit_hhmm),
                "code6": r.code, "name": str(r.name), "strategy": "high", "sid": "s_high",
                "tier": "high_S(>=96)" if float(r.base_score) >= 96 else "high_A_ice",
                "score": float(r.base_score), "net_ret": float(fee_r), "is_untrig": False,
                "mtm_pairs_json": json.dumps(pairs), "prio": 2.0, "t0_date": r.sig_date,
                "legs_json": "[]", "tie_amt_bps": 0.0, "mkt_ice_3d_max": int(r.mkt_ice_3d_max),
            })
    return pd.DataFrame(out30), pd.DataFrame(out80)


def build_fg_ice_df(cand: pd.DataFrame, fg_dates: set[str], pool_m: pd.Series, sort_cols: list[str], asc: list[bool],
                    ice_col: str, ice_th: int, ex_mode: str, fee_mode: str) -> pd.DataFrame:
    sub = cand[(cand["buy_date"] >= "2025-01-01") & (~cand["buy_date"].isin(fg_dates)) & pool_m & (cand[ice_col] >= ice_th)].copy()
    if sub.empty:
        return pd.DataFrame()
    top1 = sub.sort_values(["buy_date"] + sort_cols + ["code6"], ascending=[True] + asc + [True]).drop_duplicates("buy_date")
    rows = []
    for r in top1.itertuples(index=False):
        nr = float(getattr(r, f"{ex_mode}_ret{fee_mode}"))
        mtm_s = str(getattr(r, f"{ex_mode}_mtm{fee_mode}"))
        rows.append({
            "buy_date": r.buy_date, "buy_hhmm": 925, "exit_date": getattr(r, f"{ex_mode}_ex_dt"),
            "exit_hhmm": int(getattr(r, f"{ex_mode}_ex_hh")), "code6": r.code6, "name": str(r.name),
            "strategy": "fangong_ice", "sid": "s_fangong_ice", "tier": "s_fangong_ice",
            "score": float(r.t1_max_streak_20d) * 100.0 + float(r.t1_amt_yi),
            "net_ret": nr, "is_untrig": False, "mtm_pairs_json": mtm_s, "prio": 12.0,
            "t0_date": r.t1_date, "legs_json": "[]", "tie_amt_bps": float(r.t1_amt_yi),
            "nxt_ok": bool(r.nxt_ok), "nxt_dt": str(r.nxt_dt), "nxt_pre80": float(r.nxt_pre80) if pd.notna(r.nxt_pre80) else np.nan,
            "nxt_pre30": float(r.nxt_pre30) if pd.notna(r.nxt_pre30) else np.nan,
        })
    return pd.DataFrame(rows)


def eval_sim_row(tag: str, a: dict, b: dict) -> tuple[dict, str]:
    s25 = s4.summarize_sim(b, b, "2025-01-02", "2025-12-31")
    s26 = s4.summarize_sim(b, b, "2026-01-01", "2026-12-03")
    q3 = s4.summarize_sim(b, b, "2026-07-01", "2026-09-30")
    q4 = s4.summarize_sim(b, b, "2026-10-01", "2026-12-03")
    sf = s4.summarize_sim(b, b, "2025-01-02", "2026-12-03")
    sf30 = s4.summarize_sim(a, a, "2025-01-02", "2026-12-03")
    row = {
        "scheme": tag, "n25": s25["n"], "x25_80": s25["x80"], "ex300_25": s25["ex300_x"], "mdd25": s25["mdd"], "wr25": s25["wr"],
        "n26": s26["n"], "x26_80": s26["x80"], "ex3_26": s26["ex3"], "ex300_26": s26["ex300_x"], "mdd26": s26["mdd"], "wr26": s26["wr"],
        "q3_80": q3["x80"], "q4_80": q4["x80"], "n_2y": sf["n"], "x2y_80": sf["x80"], "x2y_30": sf30["x30"],
        "ex3_2y": sf["ex3"], "ex300_2y": sf["ex300_x"], "mdd2y": sf["mdd"], "cal2y": sf["cal"], "wr2y": sf["wr"],
    }
    line = (f"  {tag:32s} | 25({s25['n']:2d}):{s25['x80']:6.2f}x(m{s25['mdd']:5.1f}%) | "
            f"26({s26['n']:2d}):{s26['x80']:6.2f}x(ex3={s26['ex3']:5.2f}x m{s26['mdd']:5.1f}% wr{s26['wr']:4.1f}%) | "
            f"Q3:{q3['x80']:5.2f}x Q4:{q4['x80']:5.2f}x | 2Y:{sf['x80']:8.1f}x(30b:{sf30['x30']:8.1f}x) ex300:{sf['ex300_x']:8.1f}x cal:{sf['cal']:5.1f}")
    return row, line


def main() -> None:
    t0 = time.time()
    assets = ydl.load_all_assets()
    dm = il.build_or_load_ice_table()
    cand = pd.read_parquet(OUT_DIR / "fangong_ice_candidates.parquet")
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    for d in (d30, d80):
        d["sig_date"] = d["buy_date"].astype(str).str[:10].map(prev_m)
        im = d[["sig_date"]].merge(dm[["date", "mkt_ice_3d_max", "ice_3d_tight", "ice_3d_loose"]], left_on="sig_date", right_on="date", how="left")
        d["mkt_ice_3d_max"] = im["mkt_ice_3d_max"].fillna(0).to_numpy(int)
        d["ice_3d_tight"] = im["ice_3d_tight"].fillna(0).to_numpy(int)
        d["ice_3d_loose"] = im["ice_3d_loose"].fillna(0).to_numpy(int)
    fg_dates = set(d80[d80["sid"] == "s_fangong"]["buy_date"].astype(str).str[:10])
    hx30, hx80 = build_high_extra_records(dm, prev_m, d30, d80)

    def run_cfg(tag, drop_m30=None, drop_m80=None, add30=None, add80=None, fg_prio=12.0, fg_preempt=True, boost_high_ice3=0.0):
        x30 = d30[~drop_m30].copy() if drop_m30 is not None else d30.copy()
        x80 = d80[~drop_m80].copy() if drop_m80 is not None else d80.copy()
        if boost_high_ice3 > 0:
            x30.loc[(x30["sid"] == "s_high") & (x30["mkt_ice_3d_max"] >= 3), "score"] += boost_high_ice3
            x80.loc[(x80["sid"] == "s_high") & (x80["mkt_ice_3d_max"] >= 3), "score"] += boost_high_ice3
        if add30 is not None and len(add30): x30 = pd.concat([x30, add30], ignore_index=True)
        if add80 is not None and len(add80): x80 = pd.concat([x80, add80], ignore_index=True)
        pm = {**s4.S42_PRIO, "s_fangong_ice": fg_prio}
        rk = s2b.make_custom_rank_key(pm, "s4_default", None)
        return run_s43_sim(assets, x30, x80, rk, lo_dt="2025-01-02", hi_dt="2026-12-03", fg_ice_preempt=fg_preempt)

    a0, b0 = run_cfg("BASE_S43_LIVE")
    r0, l0 = eval_sim_row("BASE_S43_LIVE", a0, b0)
    assert abs(r0["x25_80"] - 84.08) < 0.05 and abs(r0["x26_80"] - 161.91) < 0.05, f"BASE MISMATCH: {r0}"
    print(f"=== PART 4: S4.3 SINGLE-SLOT UPGRADE SHOWDOWN (2025-01-02..2026-12-03 | 80bps) [loaded {time.time()-t0:.1f}s] ===")
    print(l0)
    rows, sims = [r0], {"BASE_S43_LIVE": (a0, b0)}
    clean_p = cand["t1_amt_yi"].ge(8.0) & cand["open_ret"].between(-0.055, 0.045)
    mem4_p = clean_p & cand["t1_max_streak_20d"].ge(4)
    notox_p = clean_p & cand["t1_tox_90d"].eq(0)

    specs = [
        ("G1_Veto10cmRelay_Ice3", d30["sid"].isin(["s_1to2","s_2to3","s_3to4","s_4to5"]) & (d30["mkt_ice_3d_max"]>=3),
         d80["sid"].isin(["s_1to2","s_2to3","s_3to4","s_4to5"]) & (d80["mkt_ice_3d_max"]>=3), None, None, 12.0, True, 0.0),
        ("G1_Veto1to2_Ice3", (d30["sid"]=="s_1to2") & (d30["mkt_ice_3d_max"]>=3),
         (d80["sid"]=="s_1to2") & (d80["mkt_ice_3d_max"]>=3), None, None, 12.0, True, 0.0),
        ("G1_Veto1to2_Ice2", (d30["sid"]=="s_1to2") & (d30["mkt_ice_3d_max"]>=2),
         (d80["sid"]=="s_1to2") & (d80["mkt_ice_3d_max"]>=2), None, None, 12.0, True, 0.0),
        ("G1_VetoL4_Ice3", (d30["sid"]=="s_20cm_l4_v11") & (d30["mkt_ice_3d_max"]>=3),
         (d80["sid"]=="s_20cm_l4_v11") & (d80["mkt_ice_3d_max"]>=3), None, None, 12.0, True, 0.0),
        ("G2_HighRelax80_NoWaive_Ice3", None, None, hx30[(hx30["mkt_ice_3d_max"]>=3)&(hx30["score"]>=80)&(hx30["score"]<96)],
         hx80[(hx80["mkt_ice_3d_max"]>=3)&(hx80["score"]>=80)&(hx80["score"]<96)], 12.0, True, 0.0),
        ("G2_HighWaiveV231_Ice3", None, None, hx30[(hx30["mkt_ice_3d_max"]>=3)&(hx30["score"]>=88)],
         hx80[(hx80["mkt_ice_3d_max"]>=3)&(hx80["score"]>=88)], 12.0, True, 0.0),
        ("G2_HighAll80_Ice3", None, None, hx30[(hx30["mkt_ice_3d_max"]>=3)&(hx30["score"]>=80)],
         hx80[(hx80["mkt_ice_3d_max"]>=3)&(hx80["score"]>=80)], 12.0, True, 0.0),
        ("G2_HighAll60_Ice2", None, None, hx30[(hx30["mkt_ice_3d_max"]>=2)&(hx30["score"]>=60)],
         hx80[(hx80["mkt_ice_3d_max"]>=2)&(hx80["score"]>=60)], 12.0, True, 0.0),
    ]
    for nm, dm3, dm8, a3, a8, fp, fpre, bh in specs:
        a, b = run_cfg(nm, dm3, dm8, a3, a8, fp, fpre, bh)
        sims[nm] = (a, b); rr, ln = eval_sim_row(nm, a, b); rows.append(rr); print(ln)

    fg_specs = [
        ("G3_FG_StreakAmt_P12_Pre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", 12.0, True),
        ("G3_FG_StreakAmt_P14_Pre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", 14.0, True),
        ("G3_FG_StreakAmt_P12_NoPre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", 12.0, False),
        ("G3_FG_StreakAmt_P14_NoPre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", 14.0, False),
        ("G3_FG_Mem4_P12_Pre", mem4_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", 12.0, True),
        ("G3_FG_Mem4_P14_Pre", mem4_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", 14.0, True),
        ("G3_FG_RTurn_P12_Pre", clean_p, ["t1_real_turn_pct"], [False], "mkt_ice_3d_max", 3, "t1", 12.0, True),
        ("G3_FG_LowOp_P12_Pre", clean_p, ["open_ret"], [True], "mkt_ice_3d_max", 3, "t1", 12.0, True),
        ("G3_FG_NoTox_P12_Pre", notox_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", 12.0, True),
        ("G3_FG_Ice2_P12_Pre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 2, "t1", 12.0, True),
        ("G3_FG_Ice4_P12_Pre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 4, "t1", 12.0, True),
        ("G3_FG_Tight3_P12_Pre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "ice_3d_tight", 3, "t1", 12.0, True),
        ("G3_FG_Loose3_P12_Pre", clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "ice_3d_loose", 3, "t1", 12.0, True),
    ]
    for nm, pm, scols, sasc, icol, ith, exm, fp, fpre in fg_specs:
        f30 = build_fg_ice_df(cand, fg_dates, pm, scols, sasc, icol, ith, exm, "30")
        f80 = build_fg_ice_df(cand, fg_dates, pm, scols, sasc, icol, ith, exm, "80")
        a, b = run_cfg(nm, None, None, f30, f80, fp, fpre, 0.0)
        sims[nm] = (a, b); rr, ln = eval_sim_row(nm, a, b); rows.append(rr); print(ln)

    # Combos
    f30_b = build_fg_ice_df(cand, fg_dates, clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", "30")
    f80_b = build_fg_ice_df(cand, fg_dates, clean_p, ["t1_max_streak_20d","t1_amt_yi"], [False,False], "mkt_ice_3d_max", 3, "t1", "80")
    for cnm, dm3, dm8, h3, h8, f3, f8, fp in [
        ("G4_Combo_VetoL4_HighAll80_FG12", (d30["sid"]=="s_20cm_l4_v11")&(d30["mkt_ice_3d_max"]>=3), (d80["sid"]=="s_20cm_l4_v11")&(d80["mkt_ice_3d_max"]>=3),
         hx30[(hx30["mkt_ice_3d_max"]>=3)&(hx30["score"]>=80)], hx80[(hx80["mkt_ice_3d_max"]>=3)&(hx80["score"]>=80)], f30_b, f80_b, 12.0),
        ("G4_Combo_HighAll80_FG14", None, None, hx30[(hx30["mkt_ice_3d_max"]>=3)&(hx30["score"]>=80)], hx80[(hx80["mkt_ice_3d_max"]>=3)&(hx80["score"]>=80)], f30_b, f80_b, 14.0),
        ("G4_Combo_VetoL4_HighWaive_FG12", (d30["sid"]=="s_20cm_l4_v11")&(d30["mkt_ice_3d_max"]>=3), (d80["sid"]=="s_20cm_l4_v11")&(d80["mkt_ice_3d_max"]>=3),
         hx30[(hx30["mkt_ice_3d_max"]>=3)&(hx30["score"]>=88)], hx80[(hx80["mkt_ice_3d_max"]>=3)&(hx80["score"]>=88)], f30_b, f80_b, 12.0),
    ]:
        a3 = pd.concat([h3, f3], ignore_index=True); a8 = pd.concat([h8, f8], ignore_index=True)
        a, b = run_cfg(cnm, dm3, dm8, a3, a8, fp, True, 0.0)
        sims[cnm] = (a, b); rr, ln = eval_sim_row(cnm, a, b); rows.append(rr); print(ln)

    pd.DataFrame(rows).to_csv(OUT_DIR / "part4_s43_upgrade_results.csv", index=False)
    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in b0["tdf"].itertuples(index=False)}
    diffs = []
    for tag, (_, res_b) in sims.items():
        if tag == "BASE_S43_LIVE": continue
        ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in res_b["tdf"].itertuples(index=False)}
        dr, ad = sorted(set(bk) - set(ck)), sorted(set(ck) - set(bk))
        for k in dr: diffs.append({"scheme": tag, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": bk[k][0], "ret80%": bk[k][1]})
        for k in ad: diffs.append({"scheme": tag, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})
        if tag in ("G1_Veto10cmRelay_Ice3", "G1_VetoL4_Ice3", "G2_HighAll80_Ice3", "G2_HighWaiveV231_Ice3", "G3_FG_StreakAmt_P12_Pre", "G3_FG_StreakAmt_P14_Pre", "G3_FG_Mem4_P12_Pre", "G4_Combo_VetoL4_HighAll80_FG12"):
            print(f"\n--- [{tag} vs BASE] DROP={len(dr)} (avg={np.mean([bk[k][1] for k in dr]) if dr else 0:+.2f}%) | ADD={len(ad)} (avg={np.mean([ck[k][1] for k in ad]) if ad else 0:+.2f}%) ---")
            for k in dr: print(f"  DROP {k[0]} {k[1]:16s} {k[2]} {bk[k][0]} ({bk[k][1]:+.2f}%)")
            for k in ad: print(f"  ADD  {k[0]} {k[1]:16s} {k[2]} {ck[k][0]} ({ck[k][1]:+.2f}%)")
    pd.DataFrame(diffs).to_csv(OUT_DIR / "part4_s43_trade_diffs.csv", index=False)


if __name__ == "__main__":
    main()
