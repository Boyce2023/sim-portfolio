#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_5y_20cm_universe.py — Build unbiased 5Y 20cm pools (incl. score<70) & verify S6.1 parity."""
from __future__ import annotations

import datetime
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from _w8_common import CACHE_DIR, POOLS_PKL, SCRIPTS, SIM, ret80_to_120
import _w8_pit_stores as ps  # noqa: E402
import _w8_builders as wb  # noqa: E402
import _w8_atomize as wa  # noqa: E402

for _p in (SCRIPTS, SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204", SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204", SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import zsxq_pit_theme_overlay as zov  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402


def _precompute_20cm_trailing(stores: dict[str, Any]) -> dict[tuple[str, str], tuple[float, float, float]]:
    out: dict[tuple[str, str], tuple[float, float, float]] = {}
    for c6, g in stores["sf_20_by_c6"].items():
        dts = g["date"].to_numpy()
        cl = g["close"].to_numpy(float)
        amt = g["amt_yi"].to_numpy(float)
        s_cl = pd.Series(cl)
        r3 = (s_cl / s_cl.shift(3) - 1.0).fillna(0.0).to_numpy(float)
        a20 = pd.Series(amt).rolling(20, min_periods=1).mean().to_numpy(float)
        hi250 = s_cl.rolling(200, min_periods=1).max().to_numpy(float)
        lo250 = s_cl.rolling(200, min_periods=1).min().to_numpy(float)
        w250 = np.where(lo250 > 0, hi250 / lo250 - 1.0, 0.0)
        for i in range(len(dts)):
            if str(dts[i]) >= "2020-12-20":
                out[(str(dts[i]), c6)] = (float(r3[i]), float(a20[i]), float(w250[i]))
    return out


def _build_day_ctx(stores: dict[str, Any], kidx: dict[str, Any], tr20: dict, zdjk_fn: Any, sig_date: str, buy_date: str) -> dict[str, Any]:
    df_sig, df_buy = stores["sf_by_dt"][sig_date], stores["sf_by_dt"][buy_date]
    is_20 = df_sig["code6"].str.startswith(("300", "301", "688", "689"))
    ns = ~df_sig["is_st"].eq(True)
    prev_mkt20_zt = int((is_20 & ns & df_sig["is_zt"].eq(True)).sum())
    prev_mkt10_zt = int(((~is_20) & ns & df_sig["is_zt"].eq(True)).sum())
    prev_mkt_amt_yi = max(100.0, float(df_sig["amt_yi"].fillna(0.0).sum()))

    stk_plate, plate_stats, plate_180 = wb.get_kpl_for_day(kidx, sig_date)
    df_20 = df_sig[is_20 & ns].copy()
    df_20["c6"] = df_20["code6"]
    df_20["mcap_pct_20cm"] = df_20["real_free_mcap_yi"].rank(pct=True).fillna(0.5)
    df_20["kpl_plate"] = df_20["c6"].map(stk_plate).fillna("")
    cand_df = df_20[df_20["is_zt"].eq(True) | (df_20["kpl_plate"] != "")].copy().reset_index(drop=True)

    ret3_map, amt20_map, wave250_map = {}, {}, {}
    for c6 in cand_df["c6"].tolist():
        t_v = tr20.get((sig_date, c6))
        if t_v:
            ret3_map[c6], amt20_map[c6], wave250_map[c6] = t_v

    q_map: dict[str, dict[str, Any]] = {}
    for r in df_buy.itertuples(index=False):
        c6 = str(r.code6); pc = float(r.pre_close or 0.0); op = float(r.open or 0.0)
        is2 = c6.startswith(("300", "301", "688", "689"))
        zt = round(math.floor(pc * (1.20 if is2 else 1.10) * 100.0 + 0.5 + 1e-9) / 100.0, 2) if pc > 0 else 0.0
        opct = float(r.open_ret) if pd.notna(r.open_ret) else ((op / pc - 1.0) if pc > 0 else 0.0)
        q_map[c6] = {"pre": pc, "open": op, "opct": opct, "is_yizi": bool(zt > 0 and op >= zt - 0.005)}

    df_10 = df_sig[(~is_20) & ns].copy()
    df_10["c6"] = df_10["code6"]
    df_10["kpl_plate"] = df_10["c6"].map(stk_plate).fillna("")
    cb_10: dict[str, dict[str, Any]] = {}
    for pn, grp in df_10[df_10["kpl_plate"] != ""].groupby("kpl_plate", sort=False):
        zt_g = grp[grp["is_zt"].eq(True)]
        peers = grp["c6"].tolist()
        ld_c6 = str(zt_g.sort_values("streak", ascending=False)["c6"].iloc[0]) if not zt_g.empty else ""
        ld_q = q_map.get(ld_c6) or {}
        yz09 = sum(1 for p in peers if (q_map.get(p) or {}).get("is_yizi") or float((q_map.get(p) or {}).get("opct") or 0.0) >= 0.095)
        str09 = sum(1 for p in peers if (q_map.get(p) or {}).get("is_yizi") or float((q_map.get(p) or {}).get("opct") or 0.0) >= 0.02)
        cb_10[str(pn)] = {
            "t1_10cm_2plus_cnt": float((zt_g["streak"].fillna(0) >= 2).sum()),
            "t1_10cm_seal_mean": float(zt_g["seal_ratio"].fillna(0.0).mean()) if not zt_g.empty else 0.0,
            "d10_max_streak": float(zt_g["streak"].fillna(0).max()) if not zt_g.empty else 0.0,
            "t0_0925_10cm_yizi_cnt": float(yz09), "plate_0925_strong_cnt_ex": float(str09),
            "d10_open_ret": float(ld_q.get("opct") or 0.0), "d10_yizi_open": 1.0 if ld_q.get("is_yizi") else 0.0,
        }
    mkt20_yz0925 = sum(1 for c in df_20[df_20["is_zt"].eq(True)]["c6"].tolist() if (q_map.get(c) or {}).get("is_yizi") or float((q_map.get(c) or {}).get("opct") or 0.0) >= 0.195)
    return {
        "sig_date": sig_date, "buy_date": buy_date, "is_monday": datetime.date.fromisoformat(buy_date).weekday() == 0,
        "prev_mkt20_zt": prev_mkt20_zt, "prev_mkt10_zt": prev_mkt10_zt, "halt_ge16": prev_mkt20_zt >= 16,
        "mkt20_yz0925": mkt20_yz0925, "prev_mkt_amt_yi": prev_mkt_amt_yi, "idx_r3": stores["sz_r3_map"].get(sig_date, 0.0),
        "cand_df": cand_df, "q_map": q_map, "ret3_map": ret3_map, "amt20_map": amt20_map, "wave250_map": wave250_map,
        "plate_stats": plate_stats, "plate_180": plate_180, "cb_10_by_plate": cb_10,
        "sw2_max_map": wb.get_sw2_for_day(stores, df_sig, sig_date, set(cand_df["c6"].tolist())), "ice_3d": int(stores["ice_map"].get(sig_date, 0)),
        "c1k_lt": bool(stores["c1k_below"].get(sig_date, False)), "zdjk_fn": zdjk_fn,
    }


def _enrich_day_ctx(stores: dict[str, Any], ctx: dict[str, Any]) -> None:
    cand_df, sig_date, buy_date = ctx["cand_df"], ctx["sig_date"], ctx["buy_date"]
    target_set = set(cand_df["c6"].tolist())
    l4_set = {str(r.c6) for r in cand_df.itertuples(index=False) if bool(r.is_zt) and int(r.streak or 0) == 1 and not bool(r.is_yizi)}
    yr4 = f"{int(buy_date[:4]) - 4}{buy_date[4:]}"
    q_ge2, pm_ge1, stk_sol60 = {}, {}, {}
    cut60 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=95)).isoformat()
    has_z = buy_date >= "2025-02-13"
    for c6 in target_set:
        fh = stores["fh_by_c6"].get(c6)
        if fh is not None:
            sub = fh[(fh["avail"] < buy_date) & (fh["rpt"] >= yr4)]
            if not sub.empty:
                q_ge2[c6] = int((sub.drop_duplicates("rpt", keep="last")["fund_cnt"].fillna(0) >= 2).sum())
        t50 = stores["t50_by_c6"].get(c6)
        if t50 is not None:
            sub = t50[(t50["avail"] < buy_date) & (t50["rpt"] >= yr4)]
            if not sub.empty:
                pm_ge1[c6] = int((sub.drop_duplicates("rpt", keep="last")["n_top_pm_hold"].fillna(0) >= 1).sum())
        if has_z and c6 not in stores["collision_set"]:
            zr = stores["zs_by_c6"].get(c6)
            if zr is not None:
                dts_z, sols_z = zr
                i0, i1 = int(np.searchsorted(dts_z, cut60, side="left")), int(np.searchsorted(dts_z, sig_date, side="right"))
                if i1 > i0:
                    stk_sol60[c6] = float(np.sum(sols_z[i0:i1]))
    l4_b1, l4_fc = wb.get_b1_b2(stores, sig_date, l4_set)
    p_zt_cnt, p_amts = defaultdict(int), defaultdict(list)
    for r in cand_df.itertuples(index=False):
        if r.kpl_plate:
            if bool(r.is_zt):
                p_zt_cnt[str(r.kpl_plate)] += 1
            p_amts[str(r.kpl_plate)].append((float(r.amt_yi or 0.0), str(r.c6)))
    plate_rk = {(pn, c6_i): rk_i for pn, items in p_amts.items() for rk_i, (_, c6_i) in enumerate(sorted(items, key=lambda x: (-x[0], x[1])), 1)}
    l2_c6 = {str(r.c6) for r in cand_df.itertuples(index=False) if bool(r.is_zt) and float(r.lhb_inst_net_yi or 0.0) >= 0.80}
    ss = stores["seesaw_by_dt"].get(sig_date, {})
    quad1 = bool(ss.get("quad1", False))
    ss_sw2 = ss.get("sw2_map") or {}
    ss_lds = ss.get("sw2_leaders") or {}
    sec_lead_map = {c6: (int(ss_lds.get(ss_sw2.get(c6, ""), 0)) if ss.get("ok") else -1) for c6 in l2_c6}
    ctx.update({
        "q_ge2_map": q_ge2, "pm_ge1_map": pm_ge1, "stk_sol60": stk_sol60,
        "thm_map": stores["w1_kpl_by_dt"].get(sig_date, {}) if has_z else {},
        "l4_b1_map": l4_b1, "l4_full_fc_map": l4_fc,
        "plate_zt_cnt": p_zt_cnt, "plate_rk_map": plate_rk,
        "quad1": quad1, "sec_lead_map": sec_lead_map,
        "l2_att_map": wb.get_c2_att(stores, sig_date, l2_c6) if l2_c6 else {},
        "zsxq_overlay_map": zov.evaluate_zsxq_pit_overlay(sig_date, sorted(l2_c6)) if (has_z and l2_c6) else {},
    })


def main() -> None:
    t0 = time.time()
    stores = ps.load_all_stores("2026-12-14")
    kidx = wb.build_kpl_index(stores)
    tr20 = _precompute_20cm_trailing(stores)
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    all_dts = [d for d in stores["all_dts"] if d <= "2026-12-14"]
    idx_21 = next(i for i, d in enumerate(all_dts) if d >= "2021-01-04")
    rows_l4, rows_l2, rows_l1 = [], [], []
    for i in range(idx_21, len(all_dts)):
        bd, sd = all_dts[i], all_dts[i - 1]
        ctx = _build_day_ctx(stores, kidx, tr20, zdjk_fn, sd, bd)
        _enrich_day_ctx(stores, ctx)
        mkt_amt = float(ctx["prev_mkt_amt_yi"])
        for r in ctx["cand_df"].itertuples(index=False):
            c6, plate = str(r.c6), str(r.kpl_plate or "")
            qf = ctx["q_map"].get(c6)
            if not qf or qf["open"] <= 0 or qf["pre"] <= 0 or qf["is_yizi"]:
                continue
            op = float(qf["opct"])
            tie_bps = round(float(r.amt_yi or 0.0) / mkt_amt * 10000.0, 4)
            sp10, sp30 = stores["abn_map"].get((sd, c6), (100.0, 200.0))
            zd_hit = bool(r.zdjk_active) or bool(zdjk_fn(sd, bd, c6))
            base_ok = (not zd_hit) and (int(r.reg_letter_10d or 0) == 0) and (not bool(r.halt_10d)) and (sp10 > 0.0) and (sp30 > 18.0)
            sw2_mx = int(ctx["sw2_max_map"].get(c6, 0))
            ov_veto = bool(ctx["c1k_lt"] and (c6 in stores["overseas_set"]))
            common = {
                "buy_date": bd, "sig_date": sd, "code6": c6, "name": str(r.name or c6), "plate": plate,
                "open_ret": op, "tie_amt_bps": tie_bps, "sp10": sp10, "sp30": sp30,
                "sw2_max_stk": sw2_mx, "mkt_ice_3d_max": ctx["ice_3d"], "is_ov_veto": ov_veto,
                "gate_a1_a4": base_ok, "margin_elig": bool(r.margin_elig),
            }
            if bool(r.is_zt) and int(r.streak or 0) == 1 and (not bool(r.is_yizi)):
                if float(r.amt_yi or 0.0) >= 1.0 and int(r.listed_days or 0) > 10 and (not ctx["halt_ge16"]) and (-0.10 <= op <= -0.03):
                    at4 = wa.atomize_l4(r, op, ctx)
                    e02_v = float(stores["e02_pos_map"].get((sd, c6), 0.0))
                    amt_t = float(stores["mkt_amt_t"].get(sd, mkt_amt / 1e4))
                    w15 = 0.0 if amt_t < 1.3 else (0.5 if amt_t < 1.7 else (1.0 if amt_t < 2.0 else 1.5))
                    e02_s_pos = float(np.clip(e02_v / 0.18644429296255208, 0.0, 1.0)) if e02_v > 0 else 0.0
                    d_e02 = float(-8.0 * e02_s_pos * w15) if (e02_s_pos > 0 and w15 > 0) else 0.0
                    at4.update({"e02_val": e02_v, "w15_s5": w15, "delta_e02_s5": d_e02})
                    g_l4 = base_ok and (not bool(r.tox_90d)) and (not at4["b2_veto"]) and bool(r.margin_elig) and (sw2_mx < 4) and (ctx["ice_3d"] < 3) and (not ov_veto)
                    rows_l4.append({**common, **at4, "sid": "s_20cm_l4_v11", "gates_active": g_l4})
            inst = float(r.lhb_inst_net_yi or 0.0) if pd.notna(r.lhb_inst_net_yi) else 0.0
            if bool(r.is_zt) and inst >= 0.80 and int(r.listed_days or 0) > 20:
                at2 = wa.atomize_l2(r, op, ctx)
                g_l2 = base_ok and (at2["fund_same_chg"] < 8.0)
                rows_l2.append({**common, **at2, "sid": "s_20cm_l2_inst", "gates_active": g_l2})
            cb = ctx["cb_10_by_plate"].get(plate) or {}
            el_a = (int(r.streak or 0) == 1) and bool(r.is_zt) and (not bool(r.is_yizi))
            el_b = bool(plate and ctx["plate_180"].get(plate, 0) > 0) and (float(cb.get("d10_max_streak") or 0.0) >= 2.0) and (not bool(r.is_zt))
            if (el_a or el_b) and float(r.amt_yi or 0.0) >= 1.0 and int(r.listed_days or 0) > 10:
                at1 = wa.atomize_l1(r, op, ctx, el_a, el_b)
                g_l1 = base_ok and (not bool(r.tox_90d)) and (sw2_mx < 4) and ((not ov_veto) if bd >= "2025-01-01" else True)
                rows_l1.append({**common, **at1, "sid": "s_20cm_l1_lowopen", "gates_active": g_l1})
    print(f"[Built raw rows in {time.time()-t0:.1f}s] L4={len(rows_l4)} L2={len(rows_l2)} L1={len(rows_l1)}", flush=True)
    # Simulate exits for all rows
    all_codes = {r["code6"] for lst in (rows_l4, rows_l2, rows_l1) for r in lst}
    d20, mr, si = wb.build_d20_exit_assets(stores, all_codes, max_dt="2026-12-14")
    for lst, nm in [(rows_l4, "l4_5y_pool.parquet"), (rows_l2, "l2_5y_pool.parquet"), (rows_l1, "l1_5y_pool.parquet")]:
        df = pd.DataFrame(lst)
        nrs, eds, ehs, mtms = [], [], [], []
        for r in df.itertuples(index=False):
            c6, bd, sid, op_r = str(r.code6), str(r.buy_date), str(r.sid), float(r.open_ret)
            dc = d20.get(c6)
            if dc is None or bd not in dc["d2i"]:
                nrs.append(np.nan); eds.append(bd); ehs.append(1500); mtms.append("[]"); continue
            if sid == "s_20cm_l4_v11" or (sid == "s_20cm_l1_lowopen" and -0.10 <= op_r <= -0.03):
                ex = ydl.sim_v11_4branch_exact(dc, bd, mr, si, c6, fee=0.0080)
            else:
                ex = sel.sim_20cm_exit(dc, bd, mode="simple2", fee=0.0080, entry_type="open")
                if sid == "s_20cm_l2_inst":
                    b0, e_nat = dc["d2i"][bd], dc["d2i"][str(ex["exit_date"])[:10]]
                    if (not bool(dc["is_zt"][b0])) and b0 + 1 <= e_nat:
                        k1 = b0 + 1
                        pc1, o1, dt1 = float(dc["pre_close"][k1]), float(dc["open"][k1]), float(dc["dt_px"][k1])
                        if pc1 > 0 and (o1 / pc1 - 1.0) < -0.030 and o1 > dt1 + 0.005:
                            nr = (float(dc["ao"][k1]) / float(dc["ao"][b0])) * (1.0 - 0.0080) - 1.0
                            mtm = [[bd, float(dc["ac"][b0] / dc["ao"][b0])] if False else [dc["dates"][k1], 1.0]]
                            ex = {"exit_date": dc["dates"][k1], "exit_hhmm": 925, "net_ret": float(nr), "mtm": [[bd, float(dc["ac"][b0] / dc["ao"][b0])], [dc["dates"][k1], float((dc["ao"][k1] * 0.992) / dc["ac"][b0])]]}
            nrs.append(float(ex["net_ret"])); eds.append(str(ex["exit_date"])[:10]); ehs.append(int(ex["exit_hhmm"])); mtms.append(json.dumps(ex["mtm"]))
        df["net_ret"] = nrs; df["net_ret_120"] = ret80_to_120(np.asarray(nrs, float))
        df["exit_date"] = eds; df["exit_hhmm"] = ehs; df["mtm_pairs_json"] = mtms
        df = df[df["net_ret"].notna()].copy().reset_index(drop=True)
        df.to_parquet(CACHE_DIR / nm, index=False)
        print(f"Saved {nm}: {len(df)} rows (gates_active={int(df['gates_active'].sum())}, passed70={int((df['gates_active'] & (df['score'] >= 70.0)).sum())})")

if __name__ == "__main__":
    main()
