#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s7b_eval_3to4.py — 5Y + TF 3to4 1-for-1 KPL replacement (buy-side T06/T04/T19/T15 + exit xf21_135)."""
from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from _s7b_common import AUDIT_DIR, CUTOFF, KPL_NEW, KPL_OLD, SIM, sim_single_slot_s42
from _s7b_eval_1to2 import _build_mtm_030
from _s7b_kpl_trackers import build_tracker_1to2_3to4

S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
V25_AUD = AUDIT_DIR
SCRIPTS_DIR = SIM / "scripts"
for _p in (S42_LAD_DIR, DEEP_DIR, V25_AUD, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_pool_lib as spl  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import replay_helpers as rh  # noqa: E402


def _load_3to4_exit_daily(max_dt: str = "2026-12-03") -> pd.DataFrame:
    """Exact 2021+ daily bars matching step1_build_exit_pit_db (0/2299 xf21_135 parity)."""
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "turn", "oshare"]
    dt_cap = pd.Timestamp(max_dt)
    flt = (ds.field("date") >= pd.Timestamp("2021-01-01")) & (ds.field("date") <= dt_cap)
    d1 = ds.dataset(SIM / "data/cn_hk_price_db/a_daily.parquet", format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet", format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    df = pd.concat([d1, d2], ignore_index=True)
    df["c6"] = df["ticker"].astype(str).str[:6]
    df = df[df["ticker"].astype(str).str.endswith((".SH", ".SZ")) & df["c6"].str.startswith(("00", "60"))].copy()
    df["dt_str"] = df["date"].dt.strftime("%Y-%m-%d")
    df.sort_values(["c6", "dt_str"], inplace=True)
    df.drop_duplicates(["c6", "dt_str"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)
    ind_l2 = pd.read_csv(SIM / "data/csrc_industry_l2.csv")
    ind_l2["c6"] = ind_l2["code"].astype(str).str[-6:].str.zfill(6)
    nm = dict(zip(ind_l2["c6"], ind_l2["code_name"].fillna("")))
    df["is_st_name"] = df["c6"].map(nm).fillna("").str.upper().str.contains("ST")
    g = df.groupby("c6")
    df = df[g.cumcount() >= 10].copy().reset_index(drop=True)
    g = df.groupby("c6")
    df["adjf"] = np.where(df["close"] > 0, df["adj_close"] / df["close"], 1.0)
    df["pre_c"] = g["close"].shift(1) * g["adjf"].shift(1) / df["adjf"]
    df["pct"] = df["close"] / df["pre_c"] - 1.0
    df["h_pct"] = df["high"] / df["pre_c"] - 1.0
    df["mcap"] = df["close"] * df["oshare"] / 1e8
    df["zt_px"] = np.floor(df["pre_c"] * 1.10 * 100.0 + 0.5) / 100.0
    df["is_zt"] = (~df["is_st_name"]) & (df["close"] >= df["zt_px"] - 0.011) & (df["pct"] >= 0.095) & (df["pre_c"] > 0)
    df["touch_zt"] = (~df["is_st_name"]) & ((df["high"] >= df["zt_px"] - 0.011) | (df["h_pct"] >= 0.098)) & (df["pre_c"] > 0)
    df["is_yizi"] = df["is_zt"] & (df["open"] >= df["zt_px"] - 0.011) & (df["low"] >= df["zt_px"] - 0.011)
    s_zt = df["is_zt"].astype(int)
    s_sh = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False).astype(bool)
    df["streak"] = s_zt.groupby([df["c6"], (s_zt != s_sh).cumsum()]).cumsum() * s_zt
    df["is_2b_plus"] = df["streak"] >= 2
    return df


def _build_3to4_buyside_maps(
    df_d18: pd.DataFrame, st_o: dict[tuple[str, str], dict], st_n: dict[tuple[str, str], dict], max_dt: str = "2026-11-11"
) -> tuple[dict, dict, dict, dict]:
    """Build first-board (T04/T19) & zt-peer open avg (T15) lookup tables for Old vs New KPL."""
    g_d = df_d18.groupby("c6", sort=False)
    prev_st = g_d["streak"].shift(1).fillna(0).astype(int)
    sig_dt = g_d["dt_str"].shift(1)
    nxt_op = g_d["o_pct"].shift(-1)
    nxt_open = g_d["open"].shift(-1)
    nxt_zt = g_d["zt_px"].shift(-1)
    nxt_map = {
        (c6, dt): (float(op) if pd.notna(op) else 0.0, bool(pd.notna(nop) and pd.notna(nzt) and nop >= nzt - 0.005))
        for c6, dt, op, nop, nzt in zip(df_d18["c6"], df_d18["dt_str"], nxt_op, nxt_open, nxt_zt) if dt >= "2021-11-01"
    }
    fb = pd.read_parquet(SIM / "backtests_astock/sandbox_lab/grand_factor_matrix_20261112/cand_0to1_firstboard.parquet", columns=["code", "buy_date", "plate", "is_zt_today"])
    fb["c6"] = fb["code"].astype(str).str.zfill(6)
    fb["dt_str"] = fb["buy_date"].astype(str).str[:10]
    fb = fb[(fb["is_zt_today"] == True) & (fb["dt_str"] <= max_dt)].copy()
    fb["d4_op"] = [nxt_map.get((c, d), (0.0, False))[0] for c, d in zip(fb["c6"], fb["dt_str"])]
    fb["d4_yz"] = [nxt_map.get((c, d), (0.0, False))[1] for c, d in zip(fb["c6"], fb["dt_str"])]
    fb["pl_new"] = [
        (st_n.get((d, c), {}).get("plate", "其他") if (d >= CUTOFF and st_n.get((d, c), {}).get("plate", "其他") != st_o.get((d, c), {}).get("plate", "其他")) else pl)
        for d, c, pl in zip(fb["dt_str"], fb["c6"], fb["plate"])
    ]
    fb_o = {(sd, pl): (int((g["d4_op"] >= 0.03).sum()), int(g["d4_yz"].sum())) for (sd, pl), g in fb.groupby(["dt_str", "plate"])}
    fb_n = {(sd, pl): (int((g["d4_op"] >= 0.03).sum()), int(g["d4_yz"].sum())) for (sd, pl), g in fb.groupby(["dt_str", "pl_new"])}

    ztp = df_d18.loc[(df_d18["dt_str"] >= "2021-11-15") & (df_d18["dt_str"] <= max_dt) & (prev_st >= 1), ["c6", "dt_str", "o_pct"]].copy()
    ztp["sig_date"] = sig_dt.loc[ztp.index].values
    ztp["pl_o"] = [st_o.get((str(s)[:10], c), {}).get("plate", "其他") for s, c in zip(ztp["sig_date"], ztp["c6"])]
    ztp["pl_n"] = [st_n.get((str(s)[:10], c), {}).get("plate", "其他") for s, c in zip(ztp["sig_date"], ztp["c6"])]
    pop_o = {(r.dt_str, r.pl_o): round(float(r.o_pct), 4) for r in ztp[ztp["pl_o"] != "其他"].groupby(["dt_str", "pl_o"], as_index=False)["o_pct"].mean().itertuples(index=False)}
    pop_n = {(r.dt_str, r.pl_n): round(float(r.o_pct), 4) for r in ztp[ztp["pl_n"] != "其他"].groupby(["dt_str", "pl_n"], as_index=False)["o_pct"].mean().itertuples(index=False)}
    return fb_o, fb_n, pop_o, pop_n


def _eval_3to4_tf(
    tr_buy_o: dict[str, Any], tr_buy_n: dict[str, Any], df_d18: pd.DataFrame,
    p_trib: dict[str, Any], tf_030: dict, tf_080: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Re-score ALL 54 TF 3to4 candidates under Old vs Upgraded KPL (p_elo, T04, T19, T15)."""
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    st_o, st_n = tr_buy_o["stock_theme_5y"], tr_buy_n["stock_theme_5y"]
    ps_o, ps_n = tr_buy_o["plate_stocks_day"], tr_buy_n["plate_stocks_day"]
    fb_set = {(r.dt_str, r.c6) for r in df_d18[(df_d18["dt_str"] >= "2026-11-01") & df_d18["is_first_board"]][["dt_str", "c6"]].itertuples(index=False)}
    tf30_34 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("3to4", [])}

    rows_o, rows_n, max_sc = [], [], {"old_max": -999, "new_max": -999, "total_cands": 0}
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        obj = json.loads((tmp / f"day_{sdt}" / "3to4_premarket_cache.json").read_text(encoding="utf-8"))
        env, cands = obj["env"], obj.get("candidates", [])
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        ops = [float(q.get(str(c["code"]).zfill(6), {}).get("opct", -1.0)) for c in cands if not c.get("prev_is_yizi") and not bool(q.get(str(c["code"]).zfill(6), {}).get("is_yizi"))]
        top_op = max(ops, default=-9.0)
        for c in cands:
            max_sc["total_cands"] += 1
            c6 = str(c["code"]).zfill(6)
            rq = q.get(c6, {})
            opn = float(rq.get("open", 0.0) or 0.0)
            op = float(rq.get("opct", -1.0)) if opn > 0 else -1.0
            yz = bool(rq.get("is_yizi", False))
            for is_new, st_m, ps_m, dst, mk_k in [(False, st_o, ps_o, rows_o, "old_max"), (True, st_n, ps_n, rows_n, "new_max")]:
                ti = st_m.get((sdt, c6), {"plate": "其他", "p_elo": 100.0})
                c2 = {**c, **env, "open_pct": op, "buyable_open": bool(opn > 0 and not yz), "is_top1_3b_open": (not yz) and (op >= top_op - 1e-6)}
                if is_new or c.get("p_elo") is None:
                    pl = ti["plate"]
                    peers = [pc for pc in ps_m.get((sdt, pl), []) if pc != c6] if pl != "其他" else []
                    fb_c = [pc for pc in peers if (sdt, pc) in fb_set]
                else:
                    pl, peers, fb_c = str(c.get("plate", "")), list(c.get("plate_zt_codes", [])), list(c.get("plate_fb_codes", []))
                fb_ops = [float(q.get(fc, {}).get("opct", 0.0)) for fc in fb_c if fc in q]
                fb_yzs = [bool(q.get(fc, {}).get("is_yizi", False)) for fc in fb_c if fc in q]
                zt_ops = [float(q.get(zc, {}).get("opct", 0.0)) for zc in peers if zc in q]
                c2["plate_fb_ho_cnt"] = sum(1 for x, y in zip(fb_ops, fb_yzs) if (not y) and x >= 0.03)
                c2["plate_fb_yz_cnt"] = sum(1 for y in fb_yzs if y)
                c2["plate_peers_open_avg"] = float(sum(zt_ops) / len(zt_ops)) if zt_ops else 0.0
                c2["p_elo"] = float(ti["p_elo"]) if is_new else float(c.get("p_elo", 100.0))
                ev_raw = l34.score_single_3to4_v40_row(c2)
                if ev_raw["passed_skeleton"]:
                    max_sc[mk_k] = max(max_sc[mk_k], int(ev_raw["score"]))
                if ev_raw["passed_skeleton"] and int(ev_raw["score"]) >= 90:
                    dst.append({"dt": bdt, "c6": c6, "name": str(c.get("name", c6)), "plate": pl, "score": float(ev_raw["score"]), "open_pct": op, "buy_px": opn})
    return spl._format_tf_simple("3to4", tf_030, tf_080, 90.0) if (rows_o or rows_n) else pd.DataFrame(), spl._format_tf_simple("3to4", tf_030, tf_080, 90.0) if rows_n else pd.DataFrame(), max_sc


def _eval_3to4_exit_replace(
    r: dict[str, Any], ca: dict[str, Any], cal_set: set[str], cal_v22: list[str],
    d2i_v22: dict[str, int], adj_map: dict, tr_eo: dict[tuple[str, str], dict], tr_en: dict[tuple[str, str], dict],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Recompute xf21_135 (Elo>=135) across holding days; re-sim only if (risk7>=1) flip changes exit."""
    bd, c6 = str(r["buy_date"])[:10], str(r["code"]).zfill(6)
    dc = ca["daily_by_code"].get(c6)
    kmap = ca["states_3to4"].get((bd, c6))
    if not dc or not kmap or bd not in dc["d2i"]:
        return None, None
    b0 = dc["d2i"][bd]
    sig_dt = dc["dates"][b0 - 1]
    lo = float(tr_eo.get((sig_dt, c6), {}).get("p_elo", 100.0))
    ln = float(tr_en.get((sig_dt, c6), {}).get("p_elo", 100.0))
    new_kmap, flipped_days, any_ge1 = {}, [], False
    for hdt in sorted(kmap.keys()):
        ki = dc["d2i"].get(hdt)
        if ki is None:
            continue
        d_prev = dc["dates"][ki - 1]
        if (d_prev, c6) in tr_eo:
            lo = float(tr_eo[(d_prev, c6)]["p_elo"])
        if (d_prev, c6) in tr_en:
            ln = float(tr_en[(d_prev, c6)]["p_elo"])
        xo, xn = (lo >= 135.0), (ln >= 135.0)
        d_cur = dict(kmap[hdt])
        assert xo == bool(d_cur["xf21_135"]), f"3to4 xf21 parity fail {bd} {c6} {hdt}: {lo:.2f} vs {d_cur}"
        r7_new = int(d_cur["risk7"]) - int(xo) + int(xn)
        if xo != xn:
            flipped_days.append({"hold_dt": hdt, "elo_o": round(lo, 2), "elo_n": round(ln, 2), "r7_o": int(d_cur["risk7"]), "r7_n": r7_new})
        if (int(d_cur["risk7"]) >= 1) != (r7_new >= 1):
            any_ge1 = True
        d_cur["xf21_135"], d_cur["risk7"] = xn, r7_new
        new_kmap[hdt] = d_cur
    if not any_ge1:
        return None, ({"bd": bd, "c6": c6, "name": r["name"], "changed": False, "days": flipped_days} if flipped_days else None)
    r_in = {**r, "c6": c6, "score": float(r["orig_score"])}
    so30 = ise.sim_trade_causal(r_in, "3to4", ca, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
    ca_n = {**ca, "states_3to4": {**ca["states_3to4"], (bd, c6): new_kmap}}
    sn30 = ise.sim_trade_causal(r_in, "3to4", ca_n, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
    if (str(sn30["exit_date"])[:10], int(sn30["exit_hhmm"]), sn30["exit_reason"]) == (str(so30["exit_date"])[:10], int(so30["exit_hhmm"]), so30["exit_reason"]) and abs(float(sn30["net_ret"]) - float(so30["net_ret"])) < 1e-6:
        return None, {"bd": bd, "c6": c6, "name": r["name"], "changed": False, "days": flipped_days}
    sn80 = ise.sim_trade_causal(r_in, "3to4", ca_n, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
    bpx = float(r.get("buy_price", 0.0) or 0.0)
    if bpx <= 0:
        bpx = float(dc["close_raw"][b0])
    p30 = _build_mtm_030(c6, bd, str(sn30["exit_date"])[:10], bpx, float(sn30["net_ret"]), adj_map, cal_v22, d2i_v22)
    upd = {"exit_dt": str(sn30["exit_date"])[:10], "exit_hhmm": int(sn30["exit_hhmm"]), "net_ret_030": float(sn30["net_ret"]), "net_ret_080": float(sn80["net_ret"]), "mtm_pairs_030": p30, "exit_at_open": bool(sn30["exit_hhmm"] == 925)}
    diag = {"bd": bd, "c6": c6, "name": r["name"], "changed": True, "old_ed": str(so30["exit_date"])[:10], "old_hh": int(so30["exit_hhmm"]), "old_ret_pct": round(float(so30["net_ret"]) * 100, 2), "new_ed": upd["exit_dt"], "new_hh": upd["exit_hhmm"], "new_ret_pct": round(upd["net_ret_030"] * 100, 2), "days": flipped_days}
    return upd, diag


def run_3to4_replacement(
    s42: dict[str, Any], p_trib: dict[str, Any], ra_full: dict[str, Any],
    tf_030: dict, tf_080: dict, df_d18: pd.DataFrame,
    tr34_buy_o: dict[str, Any], tr34_buy_n: dict[str, Any],
) -> dict[str, Any]:
    """Full 5Y + TF 3to4 1-for-1 taxonomy replacement (buy-side + exit xf21_135)."""
    df_ex = _load_3to4_exit_daily("2026-12-03")
    tr_eo = build_tracker_1to2_3to4(KPL_OLD, df_ex, "2026-12-03", include_empty_holidays=True)["stock_theme_5y"]
    tr_en = build_tracker_1to2_3to4(KPL_NEW, df_ex, "2026-12-03", include_empty_holidays=True)["stock_theme_5y"]
    st_o, st_n = tr34_buy_o["stock_theme_5y"], tr34_buy_n["stock_theme_5y"]
    fb_o, fb_n, pop_o, pop_n = _build_3to4_buyside_maps(df_d18, st_o, st_n, "2026-11-11")

    ca = ra_full["c_assets_aug"]
    pe34 = ra_full["c_v22"]["pools_ext"]["3to4"].copy().reset_index(drop=True)
    vc34 = ra_full["c_v22"]["other5_variants"]["3to4"]["m4_4way_bl15"]
    pe34["bmask"] = np.asarray(vc34["mask"], dtype=bool) if vc34["mask"] is not None else True
    pe34["dt"], pe34["c6"] = pe34["buy_date"].astype(str).str[:10], pe34["code"].astype(str).str.zfill(6)
    pe34 = pe34[pe34["dt"] <= "2026-11-11"].reset_index(drop=True)
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    d2i_v22, cal_set = {d: i for i, d in enumerate(cal_v22)}, set(ca["cal_5y"])
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik])) for c6, dc in ca["daily_by_code"].items() for dk, ik in dc["d2i"].items()}

    s42_p34 = s42["pools"]["3to4"]["df_all"]
    s42_lu = {(str(r.dt), str(r.c6).zfill(6)): r for r in s42_p34.itertuples(index=False)}
    rows_o, rows_n, exit_diags, hyg_false_cross = [], [], [], []
    for rec in pe34.to_dict("records"):
        bd, c6, osc = rec["dt"], rec["c6"], float(rec["orig_score"])
        dc = ca["daily_by_code"].get(c6)
        if not dc or bd not in dc["d2i"]:
            continue
        sd = dc["dates"][dc["d2i"][bd] - 1]
        to, tn = st_o.get((sd, c6), {"plate": "其他", "p_elo": 100.0}), st_n.get((sd, c6), {"plate": "其他", "p_elo": 100.0})
        ho_o, yz_o = fb_o.get((sd, to["plate"]), (0, 0))
        ho_n, yz_n = fb_n.get((sd, tn["plate"]), (0, 0))
        po_o, po_n = pop_o.get((bd, to["plate"]), 0.0), pop_n.get((bd, tn["plate"]), 0.0)
        pts_o = (3.0 if to["p_elo"] >= 115 else 0.0) + (4.0 if (ho_o >= 2 and yz_o == 0) else 0.0) + (-7.0 if yz_o >= 1 else 0.0) + (-10.0 if po_o < -0.015 else 0.0)
        pts_n = (3.0 if tn["p_elo"] >= 115 else 0.0) + (4.0 if (ho_n >= 2 and yz_n == 0) else 0.0) + (-7.0 if yz_n >= 1 else 0.0) + (-10.0 if po_n < -0.015 else 0.0)
        nsc = osc - pts_o + pts_n
        assert bd >= CUTOFF or nsc == osc, f"3to4 pre-cutoff drift {bd} {c6}: {osc}->{nsc}"
        if not bool(rec["can_buy_hygiene"]):
            if bool(rec["bmask"]) and ((osc >= 90.0) != (nsc >= 90.0)):
                hyg_false_cross.append({"dt": bd, "c6": c6, "name": rec["name"], "old_sc": osc, "new_sc": nsc, "ret_030": round(float(rec["net_ret_030"]) * 100, 2)})
            continue
        if not bool(rec["bmask"]):
            continue
        sr = s42_lu[(bd, c6)]
        base_row = {"dt": bd, "exit_dt": sr.exit_dt, "buy_hhmm": int(sr.buy_hhmm), "exit_hhmm": int(sr.exit_hhmm), "c6": c6, "name": sr.name, "thr_eff": 90.0, "net_ret_030": float(sr.net_ret_030), "net_ret_080": float(sr.net_ret_080), "mtm_pairs_030": sr.mtm_pairs_030, "sort_key_extra": sr.sort_key_extra, "open_pct": float(sr.open_pct), "exit_at_open": bool(sr.exit_at_open), "b_open_h": False, "is_cb_loss": False, "is_untrig": False}
        if osc >= 90.0:
            rows_o.append({**base_row, "plate": to["plate"], "score": osc, "_sc_use": osc})
        if nsc >= 90.0:
            upd, diag = _eval_3to4_exit_replace(rec, ca, cal_set, cal_v22, d2i_v22, adj_map, tr_eo, tr_en)
            if diag is not None:
                exit_diags.append(diag)
            nr = {**base_row, **(upd or {}), "plate": tn["plate"], "score": nsc, "_sc_use": nsc}
            nr["sort_key_extra"] = (-int(nr["buy_hhmm"]), float(rec.get("prio_tie", 0.0) or 0.0))
            rows_n.append(nr)

    tfo, tfn, tf_meta = _eval_3to4_tf(tr34_buy_o, tr34_buy_n, df_d18, p_trib, tf_030, tf_080)
    all_o = pd.concat([pd.DataFrame(rows_o), tfo], ignore_index=True) if not tfo.empty else pd.DataFrame(rows_o)
    all_n = pd.concat([pd.DataFrame(rows_n), tfn], ignore_index=True) if not tfn.empty else pd.DataFrame(rows_n)
    cal, c300, c1k = s42["cal"], s42["c300"], s42["c1k"]
    return {"pass_old": all_o, "pass_new": all_n, "ev_old": sim_single_slot_s42(all_o, "3to4", cal, c300, c1k), "ev_new": sim_single_slot_s42(all_n, "3to4", cal, c300, c1k), "exit_diags": exit_diags, "hyg_false_cross": hyg_false_cross, "tf_meta": tf_meta}
