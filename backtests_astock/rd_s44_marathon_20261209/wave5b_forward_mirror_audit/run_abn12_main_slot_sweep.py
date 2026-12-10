#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_abn12_main_slot_sweep.py — Exact Wave5B priority-slot sweep & collision matrix for s_abn12."""
from __future__ import annotations
import json, os, pickle, sys, time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit")
OUT = CUR / "abn12_main_slot_sweep"
OUT.mkdir(parents=True, exist_ok=True)
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _fm_pit_audit as pa
import _fm_daybyday_engine as fe
import _w4a_builder as wb
import run_wave5b_audit as w5b
import step2b_9strat_swap_sim as s2b
import step4_layer3_merged_s42_and_stress as s4

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
PX_HD = pickle.load(open(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))["px_dict"]


def abn12_yield_0925(cur_hold: dict[str, Any], buy_d: str, fee_rt: float, preempt_bps: float, d2i_cal: dict[str, int]):
    """Check if s_abn12 can yield at 09:25 on buy_d (KeepZT: keep if yesterday ZT; else sell at open if non-DT)."""
    c6 = str(cur_hold["code6"]).zfill(6)
    dc = PX_HD.get(c6)
    if dc is None or buy_d not in dc["d2i"]:
        return False, 0.0, []
    k = dc["d2i"][buy_d]
    if k <= 0:
        return False, 0.0, []
    # Check yesterday (k-1) ZT: if ZT yesterday, KEEP_ZT!
    if bool(dc["is_zt"][k - 1]):
        return False, 0.0, []
    # Sellability at 09:25: not suspended, not limit-down open
    op_k = float(dc["open"][k])
    pc_k = float(dc["close"][k - 1])
    if op_k <= 0 or pc_k <= 0 or bool(dc["is_yizi_dt"][k]) or op_k <= float(dc["dt_px"][k]) + 1e-6:
        return False, 0.0, []
    # Recompute exact net_ret & mtm_segs from buy_date open to buy_d open
    bd = str(cur_hold["buy_date"])[:10]
    b0 = dc["d2i"].get(bd)
    if b0 is None or k <= b0:
        return False, 0.0, []
    ent_adj = float(dc["ao"][b0])
    ex_adj = float(dc["ao"][k])
    if ent_adj <= 0 or ex_adj <= 0:
        return False, 0.0, []
    tot_fee = fee_rt + preempt_bps / 10000.0
    net_ret = (ex_adj / ent_adj) * (1.0 - tot_fee) - 1.0
    segs = []
    half_buy = 1.0 - tot_fee * 0.5
    prev_val = ent_adj / half_buy
    for idx in range(b0, k):
        dt_i = dc["dates"][idx]
        cl_i = float(dc["ac"][idx])
        if dt_i in d2i_cal and prev_val > 0:
            segs.append((d2i_cal[dt_i], cl_i / prev_val))
        prev_val = cl_i
    if buy_d in d2i_cal and prev_val > 0:
        segs.append((d2i_cal[buy_d], (ex_adj * (1.0 - tot_fee * 0.5)) / prev_val))
    return True, float(net_ret), segs


def run_sim_with_abn_yield(
    assets: dict[str, Any], df_cand: pd.DataFrame, rank_fn: Callable, cal: list[str],
    prev_map: dict[str, str], hs300_map: dict[str, float], fee_mode: str,
    zdjk_fn=None, apply_u1_zdjk: bool = False, apply_u6_5ban_amt: bool = False,
    mkt_amt_map: dict[str, float] | None = None, ice_3d_map: dict[str, int] | None = None,
    enable_abn_yield: bool = False,
) -> dict[str, Any]:
    if not enable_abn_yield:
        return fe.run_daybyday_forward_mirror(
            assets, df_cand, rank_fn, cal, prev_map, hs300_map, fee_mode,
            zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_u1_zdjk, apply_u6_5ban_amt=apply_u6_5ban_amt,
            mkt_amt_map=mkt_amt_map, ice_3d_map=ice_3d_map,
        )
    # Exact clone of fe.run_daybyday_forward_mirror with 09:25 KeepZT yield added for s_abn12
    ra_full, P, d20 = assets["ra_full"], assets["P"], assets["d20"]
    lo_dt, hi_dt = cal[0], cal[-1]
    T, d2i_cal = len(cal), {d: i for i, d in enumerate(cal)}
    fee_rt = 0.0030 if fee_mode == "030" else 0.0080
    preempt_bps = 0.0 if fee_mode == "030" else 30.0
    t1_s_set = {"3to4_S(>=102)", "high_S(>=96)"}
    ranglu_sids = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"}

    sub = df_cand[(df_cand["buy_date"] >= lo_dt) & (df_cand["buy_date"] <= hi_dt)].copy()
    by_dt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sub.to_dict("records"):
        by_dt[str(r["buy_date"])[:10]].append(r)

    taken, waits, yield_evs = [], [], []
    cur_hold: dict[str, Any] | None = None
    cur_ed, cur_eh = "", 0

    for buy_d in cal:
        prev_td = prev_map.get(buy_d, "")
        cands_raw = []
        for r in by_dt.get(buy_d, []):
            bh = int(r["buy_hhmm"])
            sd_raw = r.get("sig_date")
            sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_td
            zd_sig = sd if bh < 1450 else (prev_td if prev_td else sd)
            if apply_u1_zdjk and zdjk_fn is not None and zdjk_fn(zd_sig, buy_d, str(r["code6"])):
                continue
            if apply_u6_5ban_amt and str(r["sid"]) == "s_5ban" and mkt_amt_map is not None:
                if mkt_amt_map.get(sd, 0.0) >= 2.2:
                    continue
            cands_raw.append(r)

        if cur_hold is not None and (cur_ed < buy_d or (cur_ed == buy_d and cur_eh <= 925)):
            cur_hold = None

        if cur_hold is not None and cur_hold["sid"] == "s_fangong" and buy_d > cur_hold["buy_date"]:
            held_codes = set(str(cur_hold["code6"]).split("|"))
            pre_pool = [
                c for c in cands_raw
                if c["sid"] not in ({"s_fangong"} | ranglu_sids)
                and str(c["code6"]) not in held_codes
                and ((not bool(c.get("is_untrig", False))) or (str(c.get("tier", "")) in t1_s_set))
            ]
            if pre_pool:
                pre_pool.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = pre_pool[0]
                bh_new = int(pc["buy_hhmm"])
                is_0925_k = (bh_new <= 925) or (str(pc.get("tier", "")) in t1_s_set)
                eh_ex = 925 if is_0925_k else bh_new
                if buy_d <= "2026-11-11":
                    ok_s, n_ret, n_segs = fe.yse.sim._recompute_jiushi_preempt(
                        ra_full["c_assets_aug"]["px"], cur_hold, buy_d, eh_ex,
                        fee_rt=fee_rt, preempt_extra_bps=preempt_bps, cal_target=cal, require_open_sellable=True,
                    )
                else:
                    ok_s, n_ret, n_segs = fe.yse._recompute_jiushi_tf_preempt(
                        cur_hold, buy_d, eh_ex, P["tf_data_full"], fee_rt, preempt_bps, d2i_cal,
                    )
                if ok_s:
                    cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                    cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, int(eh_ex)
                    cur_hold, cur_ed, cur_eh = None, buy_d, (924 if is_0925_k else bh_new - 1)

        if cur_hold is not None and cur_hold["sid"] in ranglu_sids and buy_d > cur_hold["buy_date"]:
            rk_cur = rank_fn(cur_hold, buy_d, None)
            held_c6 = str(cur_hold["code6"]).zfill(6)
            s4_cands = [
                c for c in cands_raw
                if c["sid"] not in ranglu_sids and str(c["code6"]).zfill(6) != held_c6
                and rank_fn(c, buy_d, None)[:3] < rk_cur[:3]
                and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set)
            ]
            if s4_cands:
                s4_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = s4_cands[0]
                dc = d20.get(held_c6)
                if dc is not None and fe.ydl.is_20cm_sellable_0925(dc, buy_d):
                    if not fe.yse._should_keep_strong_20cm("keep_zt", cur_hold, dc, buy_d):
                        n_ret, n_segs = fe.yse._recompute_20cm_yield_0925(dc, cur_hold, buy_d, fee_rt, preempt_bps, d2i_cal)
                        yield_evs.append({"dt": buy_d, "from": cur_hold["sid"], "to": pc["sid"]})
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, 925
                        cur_hold, cur_ed, cur_eh = None, buy_d, 924

        if cur_hold is not None and cur_hold["sid"] == "s_abn12" and buy_d > cur_hold["buy_date"]:
            rk_cur = rank_fn(cur_hold, buy_d, None)
            held_c6 = str(cur_hold["code6"]).zfill(6)
            hi_cands = [
                c for c in cands_raw
                if c["sid"] != "s_abn12" and str(c["code6"]).zfill(6) != held_c6
                and rank_fn(c, buy_d, None)[:3] < rk_cur[:3]
                and (int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set or (not bool(c.get("is_untrig", False))))
            ]
            if hi_cands:
                hi_cands.sort(key=lambda r: rank_fn(r, buy_d, None))
                pc = hi_cands[0]
                # Only yield if today's candidate is already known at 09:25 (09:25 buy, S-tier, OR 09:25 scored cond!)
                # Wait: to be 100% causal (zero lookahead!), we ONLY yield when pc is 09:25 buy OR S-tier!
                hi_0925 = [c for c in hi_cands if int(c["buy_hhmm"]) <= 925 or str(c.get("tier", "")) in t1_s_set]
                if hi_0925:
                    ok_y, n_ret, n_segs = abn12_yield_0925(cur_hold, buy_d, fee_rt, preempt_bps, d2i_cal)
                    if ok_y:
                        yield_evs.append({"dt": buy_d, "from": "s_abn12", "to": hi_0925[0]["sid"]})
                        cur_hold["net_ret"], cur_hold["mtm_segs"] = float(n_ret), n_segs
                        cur_hold["exit_date"], cur_hold["exit_hhmm"] = buy_d, 925
                        cur_hold, cur_ed, cur_eh = None, buy_d, 924

        elig = [r for r in cands_raw if (not cur_ed) or (buy_d > cur_ed) or (buy_d == cur_ed and int(r["buy_hhmm"]) > cur_eh)]
        if elig:
            elig.sort(key=lambda r: rank_fn(r, buy_d, None))
            ch = elig[0]
            if bool(ch.get("is_untrig", False)):
                waits.append({"buy_date": buy_d, "sid": ch["sid"], "code6": ch["code6"]})
                cur_hold, cur_ed, cur_eh = None, str(ch["exit_date"])[:10], int(ch["exit_hhmm"])
            else:
                segs_raw = json.loads(ch["mtm_pairs_json"]) if isinstance(ch["mtm_pairs_json"], str) else ch["mtm_pairs_json"]
                rec = dict(ch)
                rec["mtm_segs"] = [(d2i_cal[str(ds)[:10]], float(m)) for ds, m in segs_raw if str(ds)[:10] in d2i_cal]
                if str(rec["exit_date"])[:10] > cal[-1]:
                    rec["exit_date"] = cal[-1]
                    rec["net_ret"] = float(np.prod([m for _, m in rec["mtm_segs"]]) - 1.0) if rec["mtm_segs"] else 0.0
                taken.append(rec)
                cur_hold, cur_ed, cur_eh = rec, str(rec["exit_date"])[:10], int(rec["exit_hhmm"])

    day_mult = np.ones(T, dtype=np.float64)
    for rec in taken:
        for i_t, m in rec["mtm_segs"]:
            if 0 <= i_t < T:
                day_mult[i_t] *= float(m)
    dr = day_mult - 1.0
    c300 = np.zeros(T, dtype=np.float64)
    for i, d in enumerate(cal):
        pd_ = prev_map.get(d, "")
        if pd_ in hs300_map and d in hs300_map and hs300_map[pd_] > 0:
            c300[i] = hs300_map[d] / hs300_map[pd_] - 1.0
    tdf = pd.DataFrame([{k: v for k, v in r.items() if k not in ("mtm_segs", "legs_json", "mtm_pairs_json", "leg_details")} for r in taken])
    return {"cal": np.array(cal), "dr": dr, "c300": c300, "tdf": tdf, "yields": yield_evs, "waits": waits}


def calc_plr(tdf: pd.DataFrame) -> tuple[float, float, float, float]:
    if tdf.empty:
        return 0.0, 0.0, 0.0, 0.0
    r = tdf["net_ret"].to_numpy(float) * 100.0
    wr = float((r > 0).mean() * 100.0)
    avg = float(r.mean())
    w = r[r > 0]
    l = r[r <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-9 else 99.0
    big_l = float((r <= -7.0).mean() * 100.0)
    return round(wr, 1), round(avg, 2), round(plr, 2), round(big_l, 1)


def collision_matrix(df_main80: pd.DataFrame, df_abn80: pd.DataFrame, epoch_lbl: str, lo_dt: str, hi_dt: str, next_map: dict[str, str]) -> pd.DataFrame:
    m = df_main80[(df_main80["buy_date"] >= lo_dt) & (df_main80["buy_date"] <= hi_dt)].copy()
    a = df_abn80[(df_abn80["buy_date"] >= lo_dt) & (df_abn80["buy_date"] <= hi_dt)].copy()
    a = a.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).drop_duplicates(["buy_date"], keep="first")
    abn_by_dt = {str(r.buy_date)[:10]: r for r in a.itertuples(index=False)}
    t1_s = {"3to4_S(>=102)", "high_S(>=96)"}

    def _bucket(r) -> str:
        sid = str(r.sid)
        if sid in ("s_3to4", "s_high", "s_1to2"):
            is_0925 = int(r.buy_hhmm) <= 925 or str(getattr(r, "tier", "")) in t1_s
            return f"{sid}_{'0925S' if is_0925 else 'intra'}"
        return sid

    m["bkt"] = [_bucket(r) for r in m.itertuples(index=False)]
    rows = []
    # A. Same-day collisions (triggered vs untriggered)
    for bkt, g in m.groupby("bkt"):
        g_trig = g[~g["is_untrig"].fillna(False)].sort_values(["buy_date", "score"], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
        g_ut = g[g["is_untrig"].fillna(False)].drop_duplicates("buy_date", keep="first")
        col_dts = sorted(set(g_trig["buy_date"]) & set(abn_by_dt.keys()))
        ut_dts = sorted((set(g_ut["buy_date"]) - set(g_trig["buy_date"])) & set(abn_by_dt.keys()))
        if not col_dts and not ut_dts:
            continue
        r_m = g_trig[g_trig["buy_date"].isin(col_dts)].set_index("buy_date").loc[col_dts, "net_ret"].to_numpy(float) * 100.0 if col_dts else np.array([])
        r_a = np.array([abn_by_dt[d].net_ret * 100.0 for d in col_dts]) if col_dts else np.array([])
        r_a_all = np.array([abn_by_dt[d].net_ret * 100.0 for d in col_dts + ut_dts])
        r_m_all = np.concatenate([r_m, np.zeros(len(ut_dts))]) if len(ut_dts) else r_m
        def _st(arr):
            if len(arr) == 0:
                return 0.0, 0.0, 0.0, 0.0
            w, l = arr[arr > 0], arr[arr <= 0]
            plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and abs(l.mean()) > 1e-9 else (99.0 if len(w) else 0.0)
            return round(float((arr > 0).mean() * 100), 1), round(float(arr.mean()), 2), round(plr, 2), round(float((arr <= -7.0).mean() * 100), 1)
        a_wr, a_avg, a_plr, a_bl = _st(r_a)
        m_wr, m_avg, m_plr, m_bl = _st(r_m)
        rows.append({
            "epoch": epoch_lbl, "ctype": "SAME_DAY", "rival": bkt, "n_trig": len(col_dts), "n_untrig": len(ut_dts),
            "abn_wr": a_wr, "abn_avg": a_avg, "abn_plr": a_plr, "abn_bl7": a_bl,
            "riv_wr": m_wr, "riv_avg": m_avg, "riv_plr": m_plr, "riv_bl7": m_bl,
            "abn_avg_incl_ut": round(float(r_a_all.mean()), 2) if len(r_a_all) else 0.0,
            "riv_avg_incl_ut": round(float(r_m_all.mean()), 2) if len(r_m_all) else 0.0,
        })
    # B. T+1 overnight hold blocking (abn12 held past T+1 09:25 vs rival firing on T+1)
    abn_hold_t1 = {}
    for d, r in abn_by_dt.items():
        ed, eh = str(r.exit_date)[:10], int(r.exit_hhmm)
        t1 = next_map.get(d, "")
        if t1 and (ed > t1 or (ed == t1 and eh > 925)):
            abn_hold_t1[t1] = r
    for bkt, g in m[~m["is_untrig"].fillna(False)].groupby("bkt"):
        g1 = g.sort_values(["buy_date", "score"], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
        dts = sorted(set(g1["buy_date"]) & set(abn_hold_t1.keys()))
        if not dts:
            continue
        r_m = g1.set_index("buy_date").loc[dts, "net_ret"].to_numpy(float) * 100.0
        r_a = np.array([abn_hold_t1[d].net_ret * 100.0 for d in dts])
        n_zt = sum(1 for d in dts if bool(abn_hold_t1[d].d1_is_zt))
        rows.append({
            "epoch": epoch_lbl, "ctype": "T1_BLOCK", "rival": bkt, "n_trig": len(dts), "n_untrig": n_zt,
            "abn_wr": round(float((r_a > 0).mean() * 100), 1), "abn_avg": round(float(r_a.mean()), 2), "abn_plr": 0.0, "abn_bl7": round(float((r_a <= -7).mean() * 100), 1),
            "riv_wr": round(float((r_m > 0).mean() * 100), 1), "riv_avg": round(float(r_m.mean()), 2), "riv_plr": 0.0, "riv_bl7": round(float((r_m <= -7).mean() * 100), 1),
            "abn_avg_incl_ut": 0.0, "riv_avg_incl_ut": 0.0,
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    raw_pit = pa.recompute_causal_sfc_tables()
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    comp = wb.load_w4a_bundle()
    assets = comp["assets"]
    cal_all = raw_pit["cal_all"]
    prev_all = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}
    next_all = {cal_all[i - 1]: cal_all[i] for i in range(1, len(cal_all))}
    enr_dfs = pa.enrich_missing_pit_features(
        [comp["pack"]["d30_9"], comp["pack"]["d80_9"], pd.DataFrame(comp["o34_d"][0]), pd.DataFrame(comp["o34_d"][1]), pd.DataFrame(comp["o45_h"][0]), pd.DataFrame(comp["o45_h"][1])],
        prev_all, raw_pit["ice_3d_max"],
    )
    comp["pack"]["d30_9"], comp["pack"]["d80_9"] = enr_dfs[0], enr_dfs[1]
    comp["o34_d"] = (enr_dfs[2].to_dict("records"), enr_dfs[3].to_dict("records"))
    comp["o45_h"] = (enr_dfs[4].to_dict("records"), enr_dfs[5].to_dict("records"))
    cal_5y_all = sorted({str(d)[:10] for d in assets["ra_full"]["cal_5y"]} | set(assets["cal_full"]))
    abn_fix = pa.build_abn12_with_reset_fix(cal_5y_all)

    cfg_m2 = wb.cfg_full(s6_u5_abn12_p14=False, s7_u6_5ban_lt22t=False)
    cfg_m3 = wb.cfg_full(s6_u5_abn12_p14=False)
    cal_h = [d for d in cal_all if "2021-11-16" <= d <= "2024-12-31"]
    cal_l = [d for d in assets["cal_full"] if "2025-02-13" <= d <= "2026-12-03"]

    d30_h, pm_h, sp_h = w5b._build_2124_df(comp, cfg_m2, "030", "2021-11-16")
    d80_h, _, _ = w5b._build_2124_df(comp, cfg_m2, "080", "2021-11-16")
    d30_l, pm_l, sp_l = wb.build_step_dfs(comp, cfg_m3, "TrackB_Tier0_SZ", "030")
    d80_l, _, _ = wb.build_step_dfs(comp, cfg_m3, "TrackB_Tier0_SZ", "080")

    # 1. Collision matrices
    cdfs = []
    for lbl, ak in [("S4Pure", "s4_fixed"), ("S3Pure", "s3_fixed")]:
        cdfs.append(collision_matrix(d80_h, abn_fix[ak][1], f"Hist9S_{lbl}", "2021-11-16", "2024-12-31", next_all))
        cdfs.append(collision_matrix(d80_l, abn_fix[ak][1], f"Live2Y_{lbl}", "2025-02-13", "2026-12-03", next_all))
    col_df = pd.concat(cdfs, ignore_index=True)
    col_df.to_csv(OUT / "abn12_collision_matrix.csv", index=False)

    # 2. Priority slot definitions
    def _mk_prio(base_pm: dict[str, float], slot: str):
        pm = dict(base_pm)
        sp = dict(wb.P421)
        if slot == "BASE":
            return pm, sp
        if slot == "P0.5_PostT0_Pre34":
            pm["s_abn12"] = 0.5
        elif slot == "P3.0_PostHigh_Pre23":
            pm["s_abn12"] = 3.0
        elif slot == "P5.5_Tier2_925Tail":
            pm["s_abn12"] = 5.5
        elif slot == "P10.5_Post10cm_PreFG":
            pm["s_abn12"] = 10.5
        elif slot == "P12.5_PostFG_Pre20cm":
            pm["s_abn12"] = 12.5
        elif slot == "P13.2_L4_abn_L2_L1":
            pm["s_20cm_l4_v11"], pm["s_abn12"], pm["s_20cm_l2_inst"], pm["s_20cm_l1_lowopen"] = 13.1, 13.2, 13.3, 13.4
        elif slot == "P13.3_L4_L2_abn_L1":
            pm["s_20cm_l4_v11"], pm["s_20cm_l2_inst"], pm["s_abn12"], pm["s_20cm_l1_lowopen"] = 13.1, 13.2, 13.3, 13.4
        elif slot == "P14.0_Tail_Post20cm":
            pm["s_abn12"] = 14.0
        return pm, sp

    SLOTS = ["BASE", "P0.5_PostT0_Pre34", "P3.0_PostHigh_Pre23", "P5.5_Tier2_925Tail", "P10.5_Post10cm_PreFG", "P12.5_PostFG_Pre20cm", "P13.2_L4_abn_L2_L1", "P13.3_L4_L2_abn_L1", "P14.0_Tail_Post20cm"]
    sweep_rows = []
    # Run BASE once
    rk_hb = s2b.make_custom_rank_key(pm_h, "s4_default", sp_h)
    rk_lb = s2b.make_custom_rank_key(pm_l, "s4_default", sp_l)
    rh30_b = run_sim_with_abn_yield(assets, d30_h, rk_hb, cal_h, prev_all, raw_pit["hs300_map"], "030")
    rh80_b = run_sim_with_abn_yield(assets, d80_h, rk_hb, cal_h, prev_all, raw_pit["hs300_map"], "080")
    rl30_b = run_sim_with_abn_yield(assets, d30_l, rk_lb, cal_l, prev_all, raw_pit["hs300_map"], "030", zdjk_fn, True, True, raw_pit["mkt_amt_t"])
    rl80_b = run_sim_with_abn_yield(assets, d80_l, rk_lb, cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn, True, True, raw_pit["mkt_amt_t"])

    def _pack_row(var: str, yld: bool, slot: str, rh30, rh80, rl30, rl80, b_tdf_l):
        mh = fe.calc_full_d15_metrics(rh30["dr"], rh80["dr"], rh80["c300"], rh80["tdf"], rh80["cal"], "2021-11-16", "2024-12-31")
        m25 = fe.calc_full_d15_metrics(rl30["dr"], rl80["dr"], rl80["c300"], rl80["tdf"], rl80["cal"], "2025-02-13", "2025-12-31")
        m26 = fe.calc_full_d15_metrics(rl30["dr"], rl80["dr"], rl80["c300"], rl80["tdf"], rl80["cal"], "2026-01-01", "2026-12-03")
        m2y = fe.calc_full_d15_metrics(rl30["dr"], rl80["dr"], rl80["c300"], rl80["tdf"], rl80["cal"], "2025-02-13", "2026-12-03")
        abn_h = int((rh80["tdf"]["sid"] == "s_abn12").sum())
        abn_l = int((rl80["tdf"]["sid"] == "s_abn12").sum())
        bk = {(r.buy_date, r.sid, r.code6) for r in b_tdf_l.itertuples(index=False)}
        vk = {(r.buy_date, r.sid, r.code6) for r in rl80["tdf"].itertuples(index=False)}
        dr_n, ad_n = len(bk - vk), len(vk - bk)
        y_n = sum(1 for e in rl80.get("yields", []) if e.get("from") == "s_abn12")
        return {
            "variant": var, "abn_yield": yld, "slot": slot,
            "H_abn": abn_h, "H_80x": mh["nav_80x"], "H_mdd": mh["mdd%"], "H_wr": mh["wr%"], "H_plr": mh["plr"],
            "25_80x": m25["nav_80x"], "25_mdd": m25["mdd%"],
            "26_80x": m26["nav_80x"], "26_mdd": m26["mdd%"], "26_wr": m26["wr%"],
            "L_abn": abn_l, "L_y": y_n, "L_80x": m2y["nav_80x"], "L_30x": m2y["nav_30x"], "L_ex3": m2y["exTop3_x"],
            "L_mdd": m2y["mdd%"], "L_cal": m2y["calmar"], "L_wr": m2y["wr%"], "L_plr": m2y["plr"],
            "L_dr": dr_n, "L_ad": ad_n, "c300_2Y": m2y["c300_x"], "c300_H": mh["c300_x"],
        }

    sweep_rows.append(_pack_row("BASE", False, "BASE", rh30_b, rh80_b, rl30_b, rl80_b, rl80_b["tdf"]))
    diff_details = {}
    for var, ak in [("S4Pure", "s4_fixed"), ("S3Pure", "s3_fixed")]:
        a30, a80 = abn_fix[ak]
        d30_ha = pd.concat([d30_h, a30[a30["buy_date"] < "2025-01-01"]], ignore_index=True)
        d80_ha = pd.concat([d80_h, a80[a80["buy_date"] < "2025-01-01"]], ignore_index=True)
        d30_la = pd.concat([d30_l, a30[a30["buy_date"] >= "2025-01-01"]], ignore_index=True)
        d80_la = pd.concat([d80_l, a80[a80["buy_date"] >= "2025-01-01"]], ignore_index=True)
        for yld in (False, True):
            for slot in SLOTS[1:]:
                pm1, sp1 = _mk_prio(pm_h, slot)
                pm2, sp2 = _mk_prio(pm_l, slot)
                rk1 = s2b.make_custom_rank_key(pm1, "s4_default", sp1)
                rk2 = s2b.make_custom_rank_key(pm2, "s4_default", sp2)
                rh30 = run_sim_with_abn_yield(assets, d30_ha, rk1, cal_h, prev_all, raw_pit["hs300_map"], "030", enable_abn_yield=yld)
                rh80 = run_sim_with_abn_yield(assets, d80_ha, rk1, cal_h, prev_all, raw_pit["hs300_map"], "080", enable_abn_yield=yld)
                rl30 = run_sim_with_abn_yield(assets, d30_la, rk2, cal_l, prev_all, raw_pit["hs300_map"], "030", zdjk_fn, True, True, raw_pit["mkt_amt_t"], enable_abn_yield=yld)
                rl80 = run_sim_with_abn_yield(assets, d80_la, rk2, cal_l, prev_all, raw_pit["hs300_map"], "080", zdjk_fn, True, True, raw_pit["mkt_amt_t"], enable_abn_yield=yld)
                row = _pack_row(var, yld, slot, rh30, rh80, rl30, rl80, rl80_b["tdf"])
                sweep_rows.append(row)
                if slot in ("P10.5_Post10cm_PreFG", "P12.5_PostFG_Pre20cm", "P13.2_L4_abn_L2_L1", "P13.3_L4_L2_abn_L1", "P14.0_Tail_Post20cm"):
                    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2), r.exit_date) for r in rl80_b["tdf"].itertuples(index=False)}
                    vk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2), r.exit_date) for r in rl80["tdf"].itertuples(index=False)}
                    diff_details[f"{var}_Y{int(yld)}_{slot}"] = {
                        "drops": [(k, bk[k]) for k in sorted(set(bk) - set(vk))],
                        "adds": [(k, vk[k]) for k in sorted(set(vk) - set(bk))],
                        "yields": [e for e in rl80.get("yields", []) if e.get("from") == "s_abn12"],
                    }

    sw_df = pd.DataFrame(sweep_rows)
    sw_df.to_csv(OUT / "abn12_priority_sweep.csv", index=False)
    (OUT / "abn12_diff_details.json").write_text(json.dumps(diff_details, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE in {time.time() - t0:.1f}s")
    print("\n=== PRIORITY SWEEP SUMMARY ===")
    cols = ["variant", "abn_yield", "slot", "H_abn", "H_80x", "H_mdd", "25_80x", "26_80x", "L_abn", "L_y", "L_80x", "L_ex3", "L_mdd", "L_cal", "L_wr", "L_plr"]
    print(sw_df[cols].to_string(index=False))
    print("\n=== COLLISION MATRIX (Live2Y_S4Pure & Hist9S_S4Pure) ===")
    print(col_df[col_df["epoch"].isin(["Live2Y_S4Pure", "Hist9S_S4Pure"])].to_string(index=False))


if __name__ == "__main__":
    main()
