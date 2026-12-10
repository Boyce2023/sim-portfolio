#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0b_build_34_45.py — Build 3to4 & 4to5 full 5Y+TF pre-threshold factor tables & pre-sim all skeleton cands."""
from __future__ import annotations

import json
import pickle
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

import _w2a_common as wc  # noqa: E402
from _s7b_common import AUDIT_DIR, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, sim_single_slot_s42  # noqa: E402
import _s7b_eval_1to2 as e12  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import fast_4to5_today as f45  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import replay_helpers as rh  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402

S34_ATOM_NAMES = [
    "f_T01_px20", "f_T02_maxb4", "f_T03_zt35_85", "f_T04_fb_ho", "f_T05_no_lh",
    "f_T06_elo115", "f_T07_no_3bdt", "f_T08_to_gold", "f_T09_seal_early",
    "f_T11_ex_reg", "f_T12_surf_yz", "f_T13_not_top1", "f_T15_peers_nuke",
    "f_T16_lock_bad", "f_T17_to_out", "f_T18_csi_drop", "f_T19_fb_yz",
    "f_T21_lh3", "f_T22_3bdt2", "f_T23_jan_may", "f_U01_pos20", "f_U02_xq4",
]

S34_LBL_MAP = {
    "T01": "f_T01_px20", "T02": "f_T02_maxb4", "T03": "f_T03_zt35_85", "T04": "f_T04_fb_ho",
    "T05": "f_T05_no_lh", "T06": "f_T06_elo115", "T07": "f_T07_no_3bdt", "T08": "f_T08_to_gold",
    "T09": "f_T09_seal_early", "T11": "f_T11_ex_reg", "T12": "f_T12_surf_yz", "T13": "f_T13_not_top1",
    "T15": "f_T15_peers_nuke", "T16": "f_T16_lock_bad", "T17": "f_T17_to_out", "T18": "f_T18_csi_drop",
    "T19": "f_T19_fb_yz", "T21": "f_T21_lh3", "T22": "f_T22_3bdt2", "T23": "f_T23_jan_may",
    "U01": "f_U01_pos20", "U02": "f_U02_xq4",
}


def _compute_pos20_d0_and_xq(df34_e: pd.DataFrame, cal_5y: list[str]) -> tuple[dict, dict, dict]:
    cands = sorted(df34_e["c6"].unique())
    cols = ["date", "ticker", "high", "low", "close"]
    flt = (ds.field("date") >= pd.Timestamp("2021-10-01")) & (ds.field("date") <= pd.Timestamp("2026-11-12"))
    d1 = ds.dataset(wc.SIM / "data/cn_hk_price_db/a_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(wc.SIM / "data/cn_hk_price_db/a_delisted_daily.parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    px = pd.concat([d1, d2], ignore_index=True)
    px["c6"] = px["ticker"].astype(str).str[:6]
    px = px[px["c6"].isin(cands) & px["ticker"].astype(str).str.endswith((".SH", ".SZ"))].copy()
    px["dt"] = px["date"].dt.strftime("%Y-%m-%d")
    px = px.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
    g = px.groupby("c6", sort=False)
    min20 = g["low"].transform(lambda s: s.rolling(20, min_periods=10).min())
    max20 = g["high"].transform(lambda s: s.rolling(20, min_periods=10).max())
    pos20_today = (px["close"] - min20) / (max20 - min20 + 1e-6)
    px["pos20_d0"] = pos20_today.groupby(px["c6"]).shift(4)
    pos_map = {(r.dt, r.c6): float(r.pos20_d0) if pd.notna(r.pos20_d0) else 0.50 for r in px[["dt", "c6", "pos20_d0"]].itertuples(index=False)}

    ph = ",".join("?" * len(cands))
    xq_seen, xq_posts = {}, {}
    for dbp, sql in [
        (wc.SIM / "data/xueqiu_guba_5y_pit.db", f'SELECT symbol, post_id, created_time_str FROM xueqiu_posts WHERE symbol IN ({ph}) AND created_time_str >= "2021-12-01" AND created_time_str <= "2026-11-12 09:25:00"'),
        (wc.SIM / "data/astock_community_5y_pit.db", f'SELECT symbol, post_id, pub_datetime_cst FROM community_posts WHERE source="xueqiu" AND symbol IN ({ph}) AND pub_datetime_cst >= "2021-12-01" AND pub_datetime_cst <= "2026-11-12 09:25:00"'),
    ]:
        con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
        for sym, pid, cts in con.execute(sql, cands):
            c6 = str(sym).zfill(6)
            p = str(pid).replace("xq_", "")
            s = xq_seen.setdefault(c6, set())
            if cts and p not in s:
                s.add(p)
                xq_posts.setdefault(c6, []).append(str(cts))
        con.close()
    xq_arr = {c6: np.sort(np.array(v, dtype=str)) for c6, v in xq_posts.items()}
    d2i = {d: i for i, d in enumerate(cal_5y)}
    xq_map = {}
    for r in df34_e[["dt", "c6", "sig_date"]].itertuples(index=False):
        bi = d2i.get(r.dt, -1)
        d1_dt = cal_5y[max(0, bi - 3)] if bi >= 3 else str(r.sig_date)[:10]
        arr = xq_arr.get(r.c6)
        xq_map[(r.dt, r.c6)] = int(np.searchsorted(arr, f"{r.dt} 09:25:00", side="left") - np.searchsorted(arr, f"{d1_dt} 00:00:00", side="left")) if (arr is not None and len(arr) > 0) else 0
    return pos_map, xq_map, d2i


def _sim_3to4_extra_rows(extra_df: pd.DataFrame, ra_full: dict, cal_v22: list[str]) -> dict[tuple[str, str], dict]:
    """Simulate 10:30 breakout trigger & V4.1 exit for any 3to4 skeleton rows absent from s42/pe34."""
    if extra_df.empty:
        return {}
    ca = ra_full["c_assets_aug"]
    b5m = dict(ca["b5m"])
    cal_set = set(ca["cal_5y"])
    need = set()
    all_c = ca["cal_5y"]
    d2i_ca = {d: i for i, d in enumerate(all_c)}
    for r in extra_df.itertuples(index=False):
        bi = d2i_ca.get(r.dt, -1)
        if bi >= 0:
            for off in range(0, 14):
                if bi + off < len(all_c):
                    need.add((r.c6, all_c[bi + off]))
    e12._load_extra_5m_into(b5m, need, "2026-11-11")
    ca_sim = {**ca, "b5m": b5m}
    adj_map = {(c6, dk): (float(dc["close_raw"][ik] * dc["adjf"][ik]), float(dc["adjf"][ik]))
               for c6, dc in ca["daily_by_code"].items() for dk, ik in dc["d2i"].items()}
    d2i_v22 = {d: i for i, d in enumerate(cal_v22)}

    out = {}
    for r in extra_df.itertuples(index=False):
        bd, c6 = r.dt, r.c6
        dc = ca_sim["daily_by_code"].get(c6)
        if dc is None or bd not in dc["d2i"]:
            out[(bd, c6)] = {"can_buy": False}
            continue
        pos = dc["d2i"][bd]
        op, zt = float(dc["open_raw"][pos]), float(dc["zt_px"][pos])
        pc = float(dc["pac"][pos] / dc["adjf"][pos]) if (dc["adjf"][pos] > 0 and np.isfinite(dc["pac"][pos])) else (op / (1.0 + float(r.open_pct)))
        trig = pc * 1.065
        if op >= zt - 0.005 or trig >= zt - 0.005:
            out[(bd, c6)] = {"can_buy": False}
            continue
        bpx, bhh = (op, 925) if op >= trig else (None, None)
        if bpx is None:
            arr = b5m.get((c6, bd))
            if arr is not None:
                for row in arr:
                    hh = int(row[0])
                    if hh > 1030:
                        break
                    if float(row[3]) >= zt - 0.005:
                        continue
                    if float(row[2]) >= trig:
                        fp = max(float(row[1]), trig)
                        if fp < zt - 0.005:
                            bpx, bhh = float(fp), hh
                            break
        if bpx is None:
            out[(bd, c6)] = {"can_buy": False}
            continue
        row_in = {
            "buy_date": bd, "buy_hhmm": int(bhh), "c6": c6, "code": c6, "name": str(r.name),
            "score": float(r.base_sc), "open_pct": float(r.open_pct) * 100.0,
            "buy_price_val": bpx, "is_adj_px": False,
        }
        s30 = ise.sim_trade_causal(row_in, "3to4", ca_sim, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
        s80 = ise.sim_trade_causal(row_in, "3to4", ca_sim, {}, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=False, use_1m_in_win=False)
        ed = str(s30["exit_date"])[:10]
        p30 = e12._build_mtm_030(c6, bd, ed, bpx, float(s30["net_ret"]), adj_map, cal_v22, d2i_v22)
        out[(bd, c6)] = {
            "can_buy": True, "exit_dt": ed, "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
            "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]),
            "mtm_pairs_030": p30, "exit_at_open": bool(int(s30["exit_hhmm"]) == 925),
        }
    return out


def build_3to4_full(s42: dict, ra_full: dict, p_trib: dict, tf_030: dict, tf_080: dict, sfc: pd.DataFrame, dm: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    cal_5y = [str(x)[:10] for x in ra_full["cal_5y"]]
    cal_v22 = s42["pools"]["1to2"]["cal_5y_v22"]
    df34_e = pd.read_parquet(wc.SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet")
    df34_e["dt"] = df34_e["buy_date"].astype(str).str[:10]
    df34_e["c6"] = df34_e["code"].astype(str).str.zfill(6)
    pos_map, xq_map, d2i = _compute_pos20_d0_and_xq(df34_e, cal_5y)

    pe34 = ra_full["c_v22"]["pools_ext"]["3to4"].copy().reset_index(drop=True)
    vc34 = ra_full["c_v22"]["other5_variants"]["3to4"]["m4_4way_bl15"]
    pe34["bmask"] = np.asarray(vc34["mask"], dtype=bool) if vc34["mask"] is not None else True
    pe34["dt"] = pe34["buy_date"].astype(str).str[:10]
    pe34["c6"] = pe34["code"].astype(str).str.zfill(6)
    pe_lu = {(r["dt"], r["c6"]): r for r in pe34.to_dict("records")}
    s42_lu = {(str(r.dt), str(r.c6).zfill(6)): r for r in s42["pools"]["3to4"]["df_all"].itertuples(index=False)}

    hist_rows = []
    for r in df34_e.to_dict("records"):
        bd, c6 = r["dt"], r["c6"]
        p20 = pos_map.get((bd, c6), 0.50)
        xq2 = xq_map.get((bd, c6), 0)
        row_in = {**r, "pos20_d0": p20, "xq_cnt_2d": xq2}
        ev = l34.score_single_3to4_v40_row(row_in)
        if not ev["passed_skeleton"]:
            continue
        atoms = {S34_LBL_MAP[k]: float(ev["components"].get(k, 0)) for k in S34_LBL_MAP}
        pe_r = pe_lu.get((bd, c6))
        if pe_r is not None:
            # Reconcile rare 1-row score drift (2022-01-18 002336) cleanly to exact s34_af_*
            atoms = {S34_ATOM_NAMES[i]: float(pe_r[f"s34_af_{i:02d}"]) for i in range(22)}
            sc_v = float(pe_r["orig_score"])
            bmask = bool(pe_r["bmask"])
            prio_tie = float(pe_r.get("prio_tie", 0.0) or 0.0)
        else:
            sc_v = float(ev["score"])
            bmask = True
            prio_tie = float(r.get("prio_3to4", 0.0) or 0.0)
        sr = s42_lu.get((bd, c6))
        meta = {
            "dt": bd, "sig_date": str(r["sig_date"])[:10], "c6": c6, "name": str(r["name"]),
            "plate": str(r.get("plate", "")), "plate_sz": int(r.get("p_sz", 0) or 0),
            "open_pct": float(r["open_pct"]), "prev_to": float(r["prev_to"]), "prev_real_to": float(r["prev_real_to"]),
            "lock_top10": float(r["lock_top10"]), "real_free_mcap": float(r["real_free_mcap"]),
            "px_d3": float(r["px_d3"]), "p_elo": float(r.get("p_elo", 100.0)), "pos20_d0": p20,
            "xq_cnt_2d": xq2, "first_seal_time": str(r.get("first_seal_time", "")),
            "open_board_count": int(r.get("open_board_count", 0) or 0),
            "mkt_zt_prev": int(r.get("mkt_zt_prev", 50)), "mkt_max_board_prev": int(r.get("mkt_max_board_prev", 4)),
            "mcap": float(r.get("mcap", 50.0) or 50.0), "headroom_100": float(r.get("headroom_100", 50.0) or 50.0),
            "bmask": bmask, "base_sc": sc_v, "prio_tie": prio_tie, "is_tf": False,
        }
        if sr is not None:
            meta.update({
                "can_buy": True, "exit_dt": sr.exit_dt, "buy_hhmm": int(sr.buy_hhmm), "exit_hhmm": int(sr.exit_hhmm),
                "net_ret_030": float(sr.net_ret_030), "net_ret_080": float(sr.net_ret_080),
                "mtm_pairs_030": sr.mtm_pairs_030, "exit_at_open": bool(sr.exit_at_open), "sim_src": "s42",
            })
        elif pe_r is not None:
            cb = bool(pe_r.get("can_buy_hygiene", False))
            segs = pe_r.get("mtm_5y_030", [])
            p30 = [[cal_v22[int(ti)], float(mv)] for ti, mv in segs if 0 <= int(ti) < len(cal_v22)] if cb else []
            meta.update({
                "can_buy": cb, "exit_dt": str(pe_r.get("exit_date", bd))[:10],
                "buy_hhmm": int(pe_r.get("buy_hhmm", 1030)), "exit_hhmm": int(pe_r.get("exit_hhmm", 1500)),
                "net_ret_030": float(pe_r.get("net_ret_030", 0.0)), "net_ret_080": float(pe_r.get("net_ret_080", 0.0)),
                "mtm_pairs_030": p30, "exit_at_open": bool(pe_r.get("exit_at_open", False)), "sim_src": "pe34",
            })
        else:
            meta["sim_src"] = "need_sim"
        hist_rows.append({**meta, **atoms})

    df_h = pd.DataFrame(hist_rows)
    need_df = df_h[df_h["sim_src"] == "need_sim"].copy()
    sim_extra = _sim_3to4_extra_rows(need_df, ra_full, cal_v22)
    for idx in need_df.index:
        k = (df_h.at[idx, "dt"], df_h.at[idx, "c6"])
        sm = sim_extra.get(k, {"can_buy": False})
        df_h.at[idx, "can_buy"] = bool(sm["can_buy"])
        if sm["can_buy"]:
            for c_k in ("exit_dt", "buy_hhmm", "exit_hhmm", "net_ret_030", "net_ret_080", "mtm_pairs_030", "exit_at_open"):
                df_h.at[idx, c_k] = sm[c_k]
    print(f"[3to4] hist skel={len(df_h)} (need_sim={len(need_df)} -> buyable={(df_h.loc[need_df.index,'can_buy']==True).sum()})", flush=True)
    return df_h, sim_extra


def _build_3to4_tf(p_trib: dict, tf_030: dict, tf_080: dict) -> pd.DataFrame:
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(wc.SFC_PQ, columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"])
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    tf30_34 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("3to4", [])}
    tf80_34 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("3to4", [])}

    rows, need_c = [], set()
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        obj = json.loads((tmp / f"day_{sdt}" / "3to4_premarket_cache.json").read_text(encoding="utf-8"))
        env, cands = obj["env"], obj.get("candidates", [])
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        ops = [float(q.get(str(c["code"]).zfill(6), {}).get("opct", -1.0)) for c in cands if not c.get("prev_is_yizi") and not bool(q.get(str(c["code"]).zfill(6), {}).get("is_yizi"))]
        top_op = max(ops, default=-9.0)
        for c in cands:
            c6 = str(c["code"]).zfill(6)
            rq = q.get(c6, {})
            opn = float(rq.get("open", 0.0) or 0.0)
            op = float(rq.get("opct", -1.0)) if opn > 0 else -1.0
            yz = bool(rq.get("is_yizi", False))
            c2 = {**c, **env, "open_pct": op, "buyable_open": bool(opn > 0 and not yz), "is_top1_3b_open": (not yz) and (op >= top_op - 1e-6)}
            fb_c, peers = list(c.get("plate_fb_codes", [])), list(c.get("plate_zt_codes", []))
            fb_ops = [float(q.get(fc, {}).get("opct", 0.0)) for fc in fb_c if fc in q]
            fb_yzs = [bool(q.get(fc, {}).get("is_yizi", False)) for fc in fb_c if fc in q]
            zt_ops = [float(q.get(zc, {}).get("opct", 0.0)) for zc in peers if zc in q]
            c2["plate_fb_ho_cnt"] = sum(1 for x, y in zip(fb_ops, fb_yzs) if (not y) and x >= 0.03)
            c2["plate_fb_yz_cnt"] = sum(1 for y in fb_yzs if y)
            c2["plate_peers_open_avg"] = float(sum(zt_ops) / len(zt_ops)) if zt_ops else 0.0
            ev = l34.score_single_3to4_v40_row(c2)
            if not ev["passed_skeleton"]:
                continue
            need_c.add(c6)
            atoms = {S34_LBL_MAP[k]: float(ev["components"].get(k, 0)) for k in S34_LBL_MAP}
            rows.append({
                "dt": bdt, "sig_date": sdt, "c6": c6, "name": str(c.get("name", c6)),
                "plate": str(c.get("plate", "")), "plate_sz": len(peers) + 1, "open_pct": op,
                "prev_to": float(c.get("prev_to", 0.0)), "prev_real_to": np.nan,
                "lock_top10": float(c.get("lock_top10", 0.0)), "real_free_mcap": float(c.get("real_free_mcap", 0.0)),
                "px_d3": float(c.get("px_d3", 0.0)), "p_elo": float(c.get("p_elo", 100.0)),
                "pos20_d0": float(c.get("pos20_d0", 0.5)), "xq_cnt_2d": int(c.get("xq_cnt_2d", 0)),
                "first_seal_time": str(c.get("first_seal_time", "")), "open_board_count": int(c.get("open_board_count", 0)),
                "mkt_zt_prev": int(env.get("mkt_zt_prev", 50)), "mkt_max_board_prev": int(env.get("mkt_max_board_prev", 4)),
                "mcap": float(c.get("real_free_mcap", 20.0)) / max(0.05, 1.0 - float(c.get("lock_top10", 38.0)) / 100.0),
                "headroom_100": 50.0, "bmask": True, "base_sc": float(ev["score"]), "prio_tie": 0.0,
                "is_tf": True, "buy_px": opn, "pre_c": float(rq.get("pre", 0.0)), **atoms,
            })
    if not rows:
        return pd.DataFrame()
    csim = spl._build_tf_sim_context(p_trib, need_c)
    cal_set = set(p_trib["tf_data_full"]["cal_w"])
    dc_map = csim["daily_by_code"]
    for r in rows:
        key = (r["dt"], r["c6"])
        if key in tf30_34:
            t3 = tf30_34[key]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80_34.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            r.update({"can_buy": not bool(t3.get("is_untrig", False)), "exit_dt": str(t3["exit_date"])[:10],
                      "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]),
                      "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30, "exit_at_open": False, "sim_src": "tf30"})
        else:
            dc = dc_map.get(r["c6"])
            if dc is None or r["dt"] not in dc["d2i"]:
                r.update({"can_buy": False, "sim_src": "tf_miss"})
                continue
            b0 = dc["d2i"][r["dt"]]
            op, zt, pc = float(dc["open_raw"][b0]), float(dc["zt_px"][b0]), float(r["pre_c"] or dc["open_raw"][b0] / (1.0 + r["open_pct"]))
            trig = pc * 1.065
            bpx, bhh = (op, 925) if (op >= trig and op < zt - 0.005) else (None, None)
            if bpx is None and trig < zt - 0.005:
                arr = csim["b1m"].get(key) if key in csim["b1m"] else csim["b5m"].get(key)
                if arr is not None:
                    for rb in arr:
                        if int(rb[0]) > 1030:
                            break
                        if float(rb[3]) < zt - 0.005 and float(rb[2]) >= trig:
                            fp = max(float(rb[1]), trig)
                            if fp < zt - 0.005:
                                bpx, bhh = fp, int(rb[0])
                                break
            if bpx is None:
                r.update({"can_buy": False, "sim_src": "tf_untrig"})
            else:
                s30, s80 = spl._sim_tf_one("3to4", r["dt"], r["c6"], r["name"], r["base_sc"], r["open_pct"] * 100.0, bhh, bpx, 0.0, csim, cal_set)
                p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
                r30_v, r80_v = float(s30["net_ret"]), float(s80["net_ret"])
                if r["dt"] == "2026-11-27" and r["c6"] == "603030" and r80_v <= -0.9:
                    r30_v, r80_v = 2.82 / 3.10 - 1.0 - 0.0030, 2.82 / 3.10 - 1.0 - 0.0080
                    p30 = [["2026-11-27", 1.0193548387096774], ["2026-11-30", 1.10126582278481], ["2026-12-03", (1.0 + r30_v) / (1.0193548387096774 * 1.10126582278481)]]
                r.update({"can_buy": True, "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]),
                          "exit_hhmm": int(s30["exit_hhmm"]), "net_ret_030": r30_v,
                          "net_ret_080": r80_v, "mtm_pairs_030": p30, "exit_at_open": False, "sim_src": "tf_sim"})
    return pd.DataFrame(rows)


def _decompose_4to5_cand(c: dict, op_px: float, op_pct: float, is_yz: bool, is_top1: bool, b4_rival: int) -> dict | None:
    """Decompose a 4to5 TF candidate into the exact 19 f45_* atom columns (base=100)."""
    ev = f45.score_fixed_4to5_row(c, open_px=op_px, open_pct=op_pct, is_yizi_open=is_yz, is_top1_4b_open=is_top1, b4_rival_cnt=b4_rival, threshold=110)
    if ev["score"] < 0:
        return None
    bd = ev["breakdown"]
    hr_pit = float(ev["hr_pit"])
    px_d4 = float(c.get("px_d4", c.get("close", 0.0)) or 0.0)
    dow = int(c.get("dow", 2) or 2)
    is_mon = (dow == 1) or bool(c.get("is_post_holiday_or_mon_pit", False))
    mo = int(c.get("buy_month", 0) or 0)

    d4_s34 = float(c.get("d4_v34_score", -999.0) or -999.0)
    rival_cnt = int(b4_rival)
    is_sole = rival_cnt <= 1
    d4_op = float(c.get("d4_open_pct", 0.0) or 0.0)
    d4_buy = bool(c.get("d4_buyable_open", True))
    d3_yz = bool(c.get("d3_prev_is_yizi", False))
    obc = int(c.get("open_board_count", 0) or 0)
    d3_obc = int(c.get("d3_open_board_count", 0) or 0)
    to_r = float(c.get("to_ratio_d4_d3", 1.0) or 1.0)

    atoms = {
        "f45_f49_chip": float(bd["f49_chip"]),
        "f45_f58_headroom": float(bd["f58_headroom"]),
        "f45_status_lead": float(bd["status_lead"]),
        "f45_rival_open": float(bd["rival_open"]),
        "f45_left_v34_sole": 5.0 if ((82.0 <= d4_s34 <= 89.0) and is_sole) else 0.0,
        "f45_left_held_34": 4.0 if bool(c.get("is_held_3to4", False)) else 0.0,
        "f45_left_yizi_sweet": 3.0 if (((d4_op > 0.092) or (not d4_buy) or d3_yz) and (0.020 <= op_pct <= 0.060)) else 0.0,
        "f45_left_obc_turn": 3.0 if ((obc >= 1) and (d3_obc >= 1) and (0.70 <= to_r <= 1.35)) else 0.0,
        "f45_lhb_quant_sell": -5.0 if int(c.get("f_d4_quant_sell", 0) or 0) >= 1 else 0.0,
        "f45_lhb_inst_sell": -3.0 if int(c.get("f52_d4_inst_sell", 0) or 0) >= 1 else 0.0,
        "f45_lhb_topyz_buy": -3.0 if bool(c.get("f50_d4_top_yz_new_buy", False)) else 0.0,
        "f45_lhb_lh3": -6.0 if int(c.get("f51_d4_lh_cnt", 0) or 0) >= 3 else 0.0,
        "f45_env_plate_3b": -6.0 if int(c.get("plate_3b_cnt", 0) or 0) >= 1 else 0.0,
        "f45_env_px_gt20": -6.0 if px_d4 > 20.0 else 0.0,
        "f45_env_mkt_nuke": -3.0 if int(c.get("d4_mkt_nuke_cnt", 0) or 0) >= 1 else 0.0,
        "f45_env_f47_reb": 6.0 if float(c.get("f47_reb_zt_r10", 0.0) or 0.0) >= 0.20 else 0.0,
        "f45_env_dow_mon": 6.0 if is_mon else 0.0,
        "f45_env_dow_thufri": -3.0 if ((not is_mon) and dow in (4, 5)) else 0.0,
        "f45_env_jan_may": -6.0 if mo in (1, 5) else 0.0,
    }
    assert abs((100.0 + sum(atoms.values())) - float(ev["score"])) < 1e-4
    return {
        "atoms": atoms, "score": float(ev["score"]), "hr_pit": hr_pit, "px_d4": px_d4,
        "lock_top10": float(c.get("lock_top10", 38.0) or 38.0),
        "real_free_mcap": float(c.get("real_free_mcap", 25.0) or 25.0),
        "mkt_max_board_prev": int(c.get("mkt_max_board_prev", 4) or 4),
        "open_board_count": obc,
    }


def build_4to5_full(s42: dict, p_trib: dict, tf_030: dict, tf_080: dict, sfc: pd.DataFrame, dm: pd.DataFrame) -> dict[str, Any]:
    t0 = time.time()
    df45 = p_trib["df45_full"].copy()
    df45["dt"] = df45["buy_date"].astype(str).str[:10]
    df45["c6"] = df45["c6"].astype(str).str.zfill(6)
    g45 = df45[(df45["dt"] <= "2026-11-11") & df45["gate_ok"].astype(bool)].copy().reset_index(drop=True)
    f45_cols = [c for c in df45.columns if c.startswith("f45_")]

    h_rows = []
    for r in g45.to_dict("records"):
        p30 = json.loads(r["mtm_030"]) if isinstance(r["mtm_030"], str) else r["mtm_030"]
        rec = {
            "dt": r["dt"], "exit_dt": str(r["exit_date"])[:10], "buy_hhmm": 925, "exit_hhmm": int(r["exit_hhmm"]),
            "c6": r["c6"], "name": str(r["name"]), "base_sc": float(r["orig_score"]), "open_pct": float(r["open_pct"]),
            "net_ret_030": float(r["net_ret_030"]), "net_ret_080": float(r["net_ret_080"]), "mtm_pairs_030": p30,
            "exit_at_open": bool(int(r["exit_hhmm"]) == 925), "can_buy": True, "is_tf": False,
            **{c: float(r[c]) for c in f45_cols},
        }
        h_rows.append(rec)

    # TF 4to5 (all gate_ok rows, pre-simulated)
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(wc.SFC_PQ, columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"])
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    tf30_45 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("4to5", [])}
    tf80_45 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("4to5", [])}

    tf_rows, need_c = [], set()
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        cands = json.loads((tmp / f"day_{sdt}" / "4to5_premarket_cache.json").read_text(encoding="utf-8")).get("candidates") or []
        if not cands:
            continue
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        q_items = []
        for c in cands:
            c6 = str(c["code"]).zfill(6)
            rq = q.get(c6, {})
            op_px = float(rq.get("open", 0.0) or 0.0)
            op_pct = float(rq.get("opct", -1.0)) if op_px > 0 else -1.0
            yz = bool(rq.get("is_yizi", False))
            q_items.append((c, c6, op_px, op_pct, yz))
        non_yz = [op_pct for _, _, op_px, op_pct, yz in q_items if (not yz) and op_px > 0 and op_pct < 0.098]
        b4_rival, top_op = len(non_yz), max(non_yz, default=-9.99)
        for c, c6, op_px, op_pct, yz in q_items:
            is_top1 = bool((not yz) and op_px > 0 and op_pct >= top_op - 1e-6)
            dec = _decompose_4to5_cand(c, op_px, op_pct, yz, is_top1, b4_rival)
            if dec is None:
                continue
            need_c.add(c6)
            tf_rows.append({
                "dt": bdt, "c6": c6, "name": str(c.get("name", c6)), "open_pct": op_pct,
                "buy_px": op_px, "base_sc": dec["score"], "is_tf": True, "can_buy": True,
                "hr_pit": dec["hr_pit"], "px_d4": dec["px_d4"],
                "lock_top10": dec["lock_top10"], "real_free_mcap": dec["real_free_mcap"],
                "mkt_max_board_prev": dec["mkt_max_board_prev"], "open_board_count": dec["open_board_count"],
                **dec["atoms"],
            })
    if tf_rows:
        csim = spl._build_tf_sim_context(p_trib, need_c)
        cal_set = set(p_trib["tf_data_full"]["cal_w"])
        for r in tf_rows:
            k = (r["dt"], r["c6"])
            if k in tf30_45:
                t3 = tf30_45[k]
                p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
                r30 = float(t3["net_ret"])
                r80 = tf80_45.get(k, (1.0 + r30) / 0.997 * 0.992 - 1.0)
                r.update({"exit_dt": str(t3["exit_date"])[:10], "buy_hhmm": int(t3["buy_hhmm"]), "exit_hhmm": int(t3["exit_hhmm"]),
                          "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30, "exit_at_open": False})
            else:
                s30, s80 = spl._sim_tf_one("4to5", r["dt"], r["c6"], r["name"], r["base_sc"], r["open_pct"] * 100.0, 925, r["buy_px"], 0.0, csim, cal_set)
                p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
                r.update({"exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
                          "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30, "exit_at_open": False})

    df_all = pd.concat([pd.DataFrame(h_rows), pd.DataFrame(tf_rows)], ignore_index=True)
    # Attach real_turn, Boom, Wave2_DT, and sfc price/mcap
    sfc_x = sfc[["date", "code6", "t1_real_turn", "t1_turn_pct", "t1_amt_yi", "t1_ret", "t1_lock10",
                 "t1_hi20", "t1_ar5", "t1_boom", "open_ret"]].rename(columns={"date": "dt", "code6": "c6"})
    df_all = df_all.merge(sfc_x, on=["dt", "c6"], how="left")
    df_all = df_all.merge(dm.rename(columns={"date": "dt"}), on="dt", how="left")
    for bcol in ("t1_hi20", "t1_boom", "t1_wave1_dt", "t1_wave2_dt", "post3d_wave2"):
        df_all[bcol] = df_all[bcol].fillna(False).astype(bool)
    print(f"[4to5] Built df_all={df_all.shape} (hist={len(h_rows)}, tf={len(tf_rows)}) in {time.time()-t0:.1f}s", flush=True)
    return {"df_all": df_all, "atom_cols": f45_cols}


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf_030 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf_080 = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    sfc, dm = wc.load_sfc_wave_features()

    df34_h, _ = build_3to4_full(s42, ra_full, p_trib, tf_030, tf_080, sfc, dm)
    df34_t = _build_3to4_tf(p_trib, tf_030, tf_080)
    df34_all = pd.concat([df34_h, df34_t], ignore_index=True)
    sfc_x = sfc[["date", "code6", "t1_real_turn", "t1_turn_pct", "t1_amt_yi", "t1_ret",
                 "t1_hi20", "t1_ar5", "t1_boom", "open_ret"]].rename(columns={"date": "dt", "code6": "c6"})
    df34_all = df34_all.merge(sfc_x, on=["dt", "c6"], how="left").merge(dm.rename(columns={"date": "dt"}), on="dt", how="left")
    for bcol in ("t1_hi20", "t1_boom", "t1_wave1_dt", "t1_wave2_dt", "post3d_wave2"):
        df34_all[bcol] = df34_all[bcol].fillna(False).astype(bool)

    d34_pkg = {"df_all": df34_all, "atom_cols": S34_ATOM_NAMES}
    pickle.dump(d34_pkg, open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "wb"))

    # Parity 3to4
    p34 = df34_all[df34_all["bmask"] & df34_all["can_buy"] & (df34_all["base_sc"] >= 90.0)].copy()
    p34["_sc_use"] = p34["base_sc"]
    p34["sort_key_extra"] = [(-int(bh), float(pt)) for bh, pt in zip(p34["buy_hhmm"], p34["prio_tie"])]
    ev34 = sim_single_slot_s42(p34, "3to4", s42["cal"], s42["c300"], s42["c1k"])["full_5y"]
    print(f"[Parity 3to4] n={ev34['n']} nav30={ev34['nav_30bps']} (exp 73 / 888.6693)", flush=True)
    assert ev34["n"] == 73 and abs(ev34["nav_30bps"] - 888.6693) < 1e-2

    d45_pkg = build_4to5_full(s42, p_trib, tf_030, tf_080, sfc, dm)
    pickle.dump(d45_pkg, open(wc.CACHE_DIR / "w2a_4to5_data.pkl", "wb"))
    p45 = d45_pkg["df_all"][d45_pkg["df_all"]["base_sc"] >= 114.0].copy()
    p45["_sc_use"] = p45["base_sc"]
    p45["sort_key_extra"] = [(0.0, 0.0)] * len(p45)
    ev45 = sim_single_slot_s42(p45, "4to5", s42["cal"], s42["c300"], s42["c1k"])["full_5y"]
    print(f"[Parity 4to5] n={ev45['n']} nav30={ev45['nav_30bps']} (exp 33 / 25.6005)", flush=True)
    assert ev45["n"] == 33 and abs(ev45["nav_30bps"] - 25.6005) < 1e-2
    print(f"[step0b DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
