#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s7b_eval_2to3.py — Full pre-filter 5Y + TF 2to3 1-for-1 KPL replacement (Old vs Upgraded KPL)."""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _s7b_common import AUDIT_DIR, CUTOFF, SIM, sim_single_slot_s42

UPG_DIR = SIM / "backtests_astock/clean_3strategies_mutual_upgrade_20261117"
CLEAN_V10_DIR = SIM / "backtests_astock/clean_2to3_v10_20261117"
DEEP_DIR = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203"
V25_AUD = AUDIT_DIR
SCRIPTS_DIR = SIM / "scripts"
S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
V25_RED_DIR = SIM / "backtests_astock/rd_v25_redlight_rebuild_20261203"
W2_DIR = SIM / "backtests_astock/rd_s4_zsxq_merged_wave2_20261204"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (UPG_DIR, DEEP_DIR, SCRIPTS_DIR, S42_LAD_DIR, V25_RED_DIR, W2_DIR, TEN_DIR, AUDIT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _s42_pool_lib as spl  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402
import part2_true_future_pnl as p2pnl  # noqa: E402
import replay_helpers as rh  # noqa: E402
import upgrade_2to3_pit as u23  # noqa: E402

HARD_TECH_23_RE = u23.HARD_TECH_RE
CSRC_PURE_OUTSIDER = u23.CSRC_PURE_OUTSIDER


def _time_to_sec(tstr: str) -> float | None:
    if not tstr or len(str(tstr)) < 5 or str(tstr).startswith("99"):
        return None
    parts = str(tstr).strip().split(":")
    try:
        hh, mm = int(parts[0]), int(parts[1])
        ss = int(parts[2]) if len(parts) > 2 else 0
        if hh < 9 or (hh == 9 and mm < 30):
            return 0.0
        return float((hh - 9) * 3600 + (mm - 30) * 60 + ss) if hh < 12 else float(7200 + (hh - 13) * 3600 + mm * 60 + ss)
    except Exception:
        return None


def _compute_2to3_nonplate_and_plate(df: pd.DataFrame, tr23: dict[str, Any]) -> pd.DataFrame:
    """Compute exact non-plate score + KPL-dependent plate score & plate_sz under a given tr23."""
    b01_m, t1_m = tr23["rec_hhi"], tr23["rec_top1_sh"]
    pe_m, se_m = tr23["rec_p_elo"], tr23["rec_s_elo"]
    dy_m, ow_m = tr23["rec_dying"], tr23["rec_own"]
    pl_m, sz_m, rk_m, p3_m, ma_m = (
        tr23["rec_stk_plate"], tr23["rec_plate_sz"], tr23["rec_plate_rk_noev"],
        tr23["rec_plate_3b_sd"], tr23["rec_stk_ma"],
    )

    n = len(df)
    plate_out, psz_out, ppts_out, nppts_out = [], np.zeros(n, dtype=int), np.zeros(n, dtype=float), np.zeros(n, dtype=float)
    for idx, r in enumerate(df.itertuples(index=False)):
        sd, d1, c6 = str(r.sig_date)[:10], str(r.d1_date)[:10], str(r.code).zfill(6)
        pl = str(pl_m.get((sd, c6), "其他"))
        psz = int(sz_m.get((sd, c6), 0))
        rk_nv = int(rk_m.get((sd, c6), 99))
        b01 = int(b01_m.get(sd, 0))
        t1_sh = float(t1_m.get(sd, 0.0))
        p_elo = float(pe_m.get((sd, c6), (0, 100.0))[1])
        s_elo = float(se_m.get((sd, c6), 100.0))
        p3b = int(p3_m.get((sd, c6), 0))
        is_ma = bool(ma_m.get((sd, c6), False))
        nh = bool(getattr(r, "notice_hard", False))
        cs3 = str(getattr(r, "csrc_sec", "") or "UNK")[:3]
        u1 = bool(HARD_TECH_23_RE.search(pl) and (cs3 in CSRC_PURE_OUTSIDER) and not (nh or is_ma))
        u2 = bool(ow_m.get((sd, c6), False))
        u3 = bool(dy_m.get((d1, c6), False))

        p1_1 = 6.0 if b01 == 1 else (-10.0 if t1_sh >= 0.30 else 0.0)
        hot = ((rk_nv <= 2) and (psz >= 7)) or (psz >= 12)
        warm = (3 <= rk_nv <= 7) or (2 <= psz <= 6)
        p2_1 = -10.0 if hot else (5.0 if warm else 0.0)
        p2_2 = 8.0 if ((p_elo < 95.0) or (s_elo <= 95.0)) else 0.0
        p2_4 = -8.0 if p3b >= 1 else 0.0
        p_pts = p1_1 + p2_1 + p2_2 + p2_4 + (4.0 if u1 else 0.0) + (4.0 if u2 else 0.0) + (-8.0 if u3 else 0.0)

        p12, p23, maxb = float(r.mkt_p12_prev), float(r.mkt_p23_prev), int(r.mkt_maxb_prev)
        xq = int(r.xq_cnt_tot)
        ir20 = int(r.ir_has_20d)
        d2_lp = float(r.d2_low_pct)
        oc = int(r.d2_open_cnt_tape) if pd.notna(r.d2_open_cnt_tape) else -1
        sec = float(r.d2_seal_sec_causal) if pd.notna(r.d2_seal_sec_causal) else np.nan
        sar = float(r.d2_seal_amt_ratio) if pd.notna(r.d2_seal_amt_ratio) else np.nan
        d2_wk = (oc >= 1) and (((0.0 if np.isnan(sec) else sec) >= 1800.0) or ((1.0 if np.isnan(sar) else sar) < 0.05))
        d2_fz = (oc == 0) and ((99999.0 if np.isnan(sec) else sec) <= 300.0)
        pos20 = float(r.pos_20d_d0) if pd.notna(r.pos_20d_d0) else 0.5
        rt = float(r.d2_real_turn) if pd.notna(r.d2_real_turn) else np.nan
        lk = float(r.lock_top10) if pd.notna(r.lock_top10) else 0.0
        p4_4 = -8.0 if (30.0 if np.isnan(rt) else rt) < 15.0 else (8.0 if (lk >= 50.0 and 25.0 <= (0.0 if np.isnan(rt) else rt) <= 65.0) else (5.0 if (lk >= 50.0 and 15.0 <= (0.0 if np.isnan(rt) else rt) < 25.0) else 0.0))
        np_pts = (
            60.0 + (8.0 if (p12 < 0.18 and p23 < 0.28) else (5.0 if p23 < 0.28 else 0.0))
            + (6.0 if maxb <= 3 else 0.0) + (0.0 if xq == 0 else (-18.0 if xq >= 4 else -10.0)) + (-10.0 if ir20 == 1 else 0.0)
            + (6.0 if d2_lp <= -0.02 else 0.0)
            + (-16.0 if (0.0 if np.isnan(sar) else sar) >= 0.25 else (-8.0 if d2_fz else (6.0 if d2_wk else 0.0)))
            + (6.0 if pos20 <= 0.40 else 0.0) + p4_4
            + (-6.0 if (not np.isnan(sec) and sec >= 12600.0) else 0.0)
            + (-6.0 if bool(r.d1_is_yizi_causal) else 0.0) + (5.0 if float(r.open_pct) < 0.0 else 0.0)
        )
        plate_out.append(pl); psz_out[idx] = psz; ppts_out[idx] = p_pts; nppts_out[idx] = np_pts
    return pd.DataFrame({"plate": plate_out, "plate_sz": psz_out, "plate_pts": ppts_out, "non_plate_pts": nppts_out}, index=df.index)


def _compute_d23_ml_for_extra(sub: pd.DataFrame) -> np.ndarray:
    """Compute exact m2_pair_cold45_d15 delta on non-pools_ext rows using causal_20261111.pkl."""
    if sub.empty:
        return np.zeros(0, dtype=float)
    import pickle
    c_pkl = pickle.loads((AUDIT_DIR / "_tmp_caches/causal_20261111.pkl").read_bytes())
    card = c_pkl["models"]["2to3"]
    w1 = SIM / "backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base"
    mk = pd.read_parquet(w1 / "market_daily_all_new_factors_pit.parquet")
    mk["td"] = mk["trade_date"].astype(str).str[:10]
    mk_map = mk.set_index("td").to_dict("index")
    import pyarrow.dataset as ds
    sd_pairs = sorted({(str(r.sig_date)[:10], str(r.code).zfill(6)) for r in sub.itertuples(index=False)})
    sc_ds = ds.dataset(w1 / "stock_day_core_features_pit.parquet")
    sc_df = sc_ds.to_table(filter=ds.field("c6").isin(sorted({c for _, c in sd_pairs}))).to_pandas()
    sc_df["dt"] = sc_df["dt"].astype(str).str[:10]
    sc_df["c6"] = sc_df["c6"].astype(str).str.zfill(6)
    sc_map = {(r["dt"], r["c6"]): r for r in sc_df.to_dict("records")}

    cands = sorted({c for _, c in sd_pairs})
    ph = ",".join("?" * len(cands))
    xq_posts: dict[str, set[str]] = defaultdict(set)
    xq_ts: dict[str, list[str]] = defaultdict(list)
    con_xq = sqlite3.connect(f"file:{SIM / 'data/xueqiu_guba_5y_pit.db'}?mode=ro", uri=True)
    for sym, pid, cts in con_xq.execute(f"SELECT symbol, post_id, created_time_str FROM xueqiu_posts WHERE symbol IN ({ph})", cands):
        c6, p = str(sym).zfill(6), str(pid).replace("xq_", "")
        if cts and p not in xq_posts[c6]:
            xq_posts[c6].add(p); xq_ts[c6].append(str(cts))
    con_xq.close()
    con_cm = sqlite3.connect(f"file:{SIM / 'data/astock_community_5y_pit.db'}?mode=ro", uri=True)
    for sym, pid, cts in con_cm.execute(f"SELECT symbol, post_id, pub_datetime_cst FROM community_posts WHERE source='xueqiu' AND symbol IN ({ph})", cands):
        c6, p = str(sym).zfill(6), str(pid).replace("xq_", "")
        if cts and p not in xq_posts[c6]:
            xq_posts[c6].add(p); xq_ts[c6].append(str(cts))
    con_cm.close()

    f_rows = []
    for r in sub.itertuples(index=False):
        if int(r.mkt_zt_prev) >= 45:
            f_rows.append(None)
            continue
        sd, bd, c6 = str(r.sig_date)[:10], str(r.buy_date)[:10], str(r.code).zfill(6)
        cut = f"{bd} 09:25:00"
        d1y = f"{pd.Timestamp(bd) - pd.Timedelta(days=365):%Y-%m-%d} 00:00:00"
        d3d = f"{pd.Timestamp(bd) - pd.Timedelta(days=3):%Y-%m-%d} 00:00:00"
        ts_l = xq_ts.get(c6, [])
        n1y = sum(1 for t in ts_l if d1y <= t < cut)
        n3d = sum(1 for t in ts_l if d3d <= t < cut)
        row_f = dict(mk_map.get(sd, {}))
        sr = sc_map.get((sd, c6), {})
        row_f["sd_mcap_yi_t1"] = float(sr.get("mcap_yi_t1", np.nan))
        row_f["oh_xq_posts_1y_pct"] = float(sr.get("xq_posts_1y_pct", np.nan))
        row_f["w24_xq_1y_pre"] = float(n1y)
        row_f["w24_xq_3d_pre"] = float(n3d)
        f_rows.append(row_f)

    out = np.zeros(len(sub), dtype=float)
    idx_c = [i for i, x in enumerate(f_rows) if x is not None]
    if idx_c:
        dyn_rows = sh21.attach_dyn_pairs_by_name([f_rows[i] for i in idx_c], card)
        scs = sh21.score_card_by_name(dyn_rows, card)
        for j, i in enumerate(idx_c):
            out[i] = float(scs[j])
    return out


def load_2to3_prefilter_hist(df_d: pd.DataFrame, max_dt: str = "2026-11-11") -> pd.DataFrame:
    """Load FULL 2to3 pre-filter 5Y pool (KEEPING plate_sz >= 15 and orig_score < 65)."""
    raw_all = pd.read_parquet(CLEAN_V10_DIR / "data_pit/clean_2to3_5y.parquet")
    wa = pd.read_parquet(CLEAN_V10_DIR / "data_pit/factors_a.parquet")
    wb = pd.read_parquet(CLEAN_V10_DIR / "data_pit/factors_b.parquet")
    wc = pd.read_parquet(CLEAN_V10_DIR / "data_pit/factors_c.parquet")

    base = raw_all[raw_all["buyable_open"] & (~raw_all["prev_is_yizi"]) & (~raw_all["has_tox_90d"])].copy()
    wc_cols = [c for c in wc.columns if c not in ("code", "buy_date") and c not in base.columns]
    df = base.merge(wa, on=["code", "buy_date"], how="inner").merge(wb, on=["code", "buy_date"], how="inner").merge(wc[["code", "buy_date"] + wc_cols], on=["code", "buy_date"], how="inner")
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df["d1_date"] = df["d1_date"].astype(str).str[:10]
    df["code"] = df["code"].astype(str).str.zfill(6)
    df = df[
        (df["buy_date"] >= "2021-11-16") & (df["buy_date"] <= max_dt)
        & (~df["has_reg_10d"].astype(bool)) & df["open_pct"].between(-0.065, 0.025)
    ].copy().reset_index(drop=True)

    tape_sec = {}
    con = sqlite3.connect(f"file:{SIM / 'data/zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    for td, sc, fst in con.execute("SELECT trade_date, sec_code, first_seal_time FROM zt_micro_tape WHERE trade_date <= ?", (max_dt,)):
        sv = _time_to_sec(str(fst or ""))
        if sv is not None:
            tape_sec[(str(td)[:10], str(sc)[:6].zfill(6))] = sv
    con.close()
    yizi_map = {(r.dt_str, r.c6): bool(r.is_yizi) for r in df_d[df_d["dt_str"] >= "2021-10-01"][["dt_str", "c6", "is_yizi"]].itertuples(index=False)}
    df["d2_seal_sec_causal"] = [tape_sec.get((sd, c6), np.nan) for sd, c6 in zip(df["sig_date"], df["code"])]
    df["d1_is_yizi_causal"] = [yizi_map.get((d1, c6), False) for d1, c6 in zip(df["d1_date"], df["code"])]
    return df


def _sim_new_hist_2to3_rows(new_rows: pd.DataFrame, ra_full: dict[str, Any], cal_v22: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    """Simulate any newly-passing 2to3 historical rows absent from pools_ext using exact V25 causal engine."""
    if new_rows.empty:
        return {}
    from _s7b_eval_1to2 import _load_extra_5m_into, _build_mtm_030
    ca = ra_full["c_assets_aug"]
    b5m = dict(ca["b5m"])
    cal_set = set(ca["cal_5y"])
    need = set()
    all_c = ca["cal_5y"]
    d2i_ca = {d: i for i, d in enumerate(all_c)}
    for r in new_rows.itertuples(index=False):
        bi = d2i_ca.get(r.buy_date, -1)
        if bi >= 0:
            for off in range(0, 12):
                if bi + off < len(all_c):
                    need.add((r.code, all_c[bi + off]))
    _load_extra_5m_into(b5m, need, "2026-11-11")
    ca_sim = {**ca, "b5m": b5m}
    rcfg, s_t1 = p2pnl.V25_EXIT_CFGS["2to3"]
    adj_map = {}
    for c6 in new_rows["code"].unique():
        dc = ca["daily_by_code"].get(c6)
        if dc is not None:
            for dt_k, idx_k in dc["d2i"].items():
                cl_v, adj_v = float(dc["close_raw"][idx_k]), float(dc["adjf"][idx_k])
                adj_map[(c6, dt_k)] = (cl_v * adj_v, adj_v)

    d2i_v22 = {d: i for i, d in enumerate(cal_v22)}
    out = {}
    for r in new_rows.itertuples(index=False):
        op_px = round(float(r.prev_close) * (1.0 + float(r.open_pct)), 2)
        row_in = {
            "buy_date": r.buy_date, "buy_hhmm": 925, "c6": r.code, "code": r.code, "name": r.name,
            "score": float(r.sim_sc), "open_pct": float(r.open_pct) * 100.0, "buy_price_val": op_px,
            "is_adj_px": False, "xq_cnt_tot": int(r.xq_cnt_tot),
        }
        s30 = ise.sim_trade_causal(row_in, "2to3", ca_sim, rcfg, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=s_t1, use_1m_in_win=False)
        s80 = ise.sim_trade_causal(row_in, "2to3", ca_sim, rcfg, fee_rt=0.0080, cal_set=cal_set, strict_base_t1=s_t1, use_1m_in_win=False)
        p30 = _build_mtm_030(r.code, r.buy_date, str(s30["exit_date"])[:10], op_px, float(s30["net_ret"]), adj_map, cal_v22, d2i_v22)
        out[(r.buy_date, r.code)] = {
            "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
            "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30,
        }
    return out


def _retag_2to3_rc(rc: dict[str, Any], tr23: dict[str, Any], tr23_old: dict[str, Any] | None = None) -> tuple[dict[str, Any], int]:
    """Replace KPL-dependent fields in a TF 2to3 candidate; return (new_rc, plate_pts)."""
    sd, d1, c6 = str(rc["sig_date"])[:10], str(rc["d1_date"])[:10], str(rc["code"]).zfill(6)
    pl = str(tr23["rec_stk_plate"].get((sd, c6), "其他"))
    psz = int(tr23["rec_plate_sz"].get((sd, c6), 0))
    rk_nv = int(tr23["rec_plate_rk_noev"].get((sd, c6), 99))
    b01 = int(tr23["rec_hhi"].get(sd, rc.get("b01_hhi_low_q25", 0)))
    t1_sh = float(tr23["rec_top1_sh"].get(sd, rc.get("raw_top1_share", 0.0)))
    p_elo = float(tr23["rec_p_elo"].get((sd, c6), (0, 100.0))[1])
    s_elo = float(tr23["rec_s_elo"].get((sd, c6), 100.0))
    p3b = int(tr23["rec_plate_3b_sd"].get((sd, c6), 0))
    is_ma = bool(tr23["rec_stk_ma"].get((sd, c6), False))
    nh = bool(rc.get("notice_hard", False))
    cs3 = str(rc.get("csrc_ind", "") or "UNK")[:3]
    u1 = bool(HARD_TECH_23_RE.search(pl) and (cs3 in CSRC_PURE_OUTSIDER) and not (nh or is_ma))
    u2 = bool(tr23["rec_own"].get((sd, c6), False))
    u3 = bool(tr23["rec_dying"].get((d1, c6), False))

    c2 = dict(rc)
    c2.update({
        "plate": pl, "plate_sz": psz, "plate_rk_noev": rk_nv, "b01_hhi_low_q25": b01,
        "raw_top1_share": t1_sh, "a22_elo_ice_lt95": int(p_elo < 95.0), "d2_s_elo": s_elo,
        "plate_3b_cnt_sd": p3b, "d2_is_ma": is_ma, "is_pure_outsider_causal": u1,
        "d2_own_new_term": u2, "d1_is_dying_pulse": u3,
    })
    return c2, 0


def _eval_2to3_tf(tr23_old: dict[str, Any], tr23_new: dict[str, Any], p_trib: dict[str, Any], tf_030: dict, tf_080: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    sig = json.loads((AUDIT_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    tmp = AUDIT_DIR / "_tmp_caches"
    pq = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi", "turn_pct"],
    )
    pq = pq[pq["date"].isin([d["buy_date"] for d in sig])]
    sh21.CAUSAL_CACHE_PKL = str(tmp / "causal_20261111.pkl")
    causal = sh21.build_or_load_causal_cache(force_refresh=False, cutoff_dt="2026-11-11")
    c23_card = causal["models"]["2to3"]
    tf30_23 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf_030.get("2to3", [])}
    tf80_23 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf_080.get("2to3", [])}

    rows_old, rows_new, need_sim = [], [], set()
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        dd = tmp / f"day_{sdt}"
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c23 = json.loads((dd / "2to3_premarket_cache.json").read_text(encoding="utf-8"))
        t1 = json.loads((dd / "t1_cache.json").read_text(encoding="utf-8"))
        mkt_f, stocks_f = t1["mkt"], t1["stocks"]
        yest_zt = int(round(float(mkt_f.get("mkt10_zt_est_t1", 50))))
        c_list = c23.get("candidates", [])
        f23_rows = sh21.attach_dyn_pairs_by_name([sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(rc["code"], {}), None, None) for rc in c_list], c23_card)
        d23 = sh21.score_card_by_name(f23_rows, c23_card) if (yest_zt < 45 and c_list) else np.zeros(len(c_list), dtype=int)
        for idx, rc in enumerate(c_list):
            c6 = str(rc["code"]).zfill(6)
            rq = q.get(c6, {})
            opn = float(rq.get("open", 0.0) or 0.0)
            op = float(rq.get("opct", 0.0)) if opn > 0 else 0.0
            pre_c = float(rc.get("prev_close", 0.0)) or float(rq.get("pre", 0.0))
            zt = float(np.floor(pre_c * 1.10 * 100.0 + 0.5) / 100.0) if pre_c > 0 else 999.0
            buyable = bool(opn > 0 and not bool(rq.get("is_yizi", False) or opn >= zt - 0.005))
            rc_o, _ = _retag_2to3_rc(rc, tr23_old)
            rc_n, _ = _retag_2to3_rc(rc, tr23_new)
            ev_raw = f23.evaluate_2to3_candidate(rc, op, buyable)
            ev_o = f23.evaluate_2to3_candidate(rc_o, op, buyable)
            ev_n = f23.evaluate_2to3_candidate(rc_n, op, buyable)
            # Delta-based exact match to original TF cache + 1-for-1 KPL replacement
            sc_o = float(ev_raw["score"]) + float(d23[idx])
            sc_n = sc_o - float(ev_o["score"]) + float(ev_n["score"])
            nm = str(rc.get("name") or rq.get("name", c6))
            if bool(ev_raw["passed_gates"]) and sc_o >= 90.0:
                if (bdt, c6) not in tf30_23:
                    need_sim.add(c6)
                rows_old.append({"dt": bdt, "c6": c6, "name": nm, "plate": rc["plate"], "score": sc_o, "open_pct": op, "plate_sz": float(rc["plate_sz"]), "buy_px": opn})
            if bool(ev_n["passed_gates"]) and sc_n >= 90.0:
                if (bdt, c6) not in tf30_23:
                    need_sim.add(c6)
                rows_new.append({"dt": bdt, "c6": c6, "name": nm, "plate": rc_n["plate"], "score": sc_n, "open_pct": op, "plate_sz": float(rc_n["plate_sz"]), "buy_px": opn})
    return _fill_tf_23(rows_old, need_sim, p_trib, tf30_23, tf80_23), _fill_tf_23(rows_new, need_sim, p_trib, tf30_23, tf80_23)


def _fill_tf_23(rows: list[dict[str, Any]], need_sim: set[str], p_trib: dict[str, Any], tf30_23: dict, tf80_23: dict) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    cache_sim = spl._build_tf_sim_context(p_trib, need_sim)
    cal_set = set(p_trib["tf_data_full"]["cal_w"])
    out = []
    for r in rows:
        key = (r["dt"], r["c6"])
        if key in tf30_23:
            t3 = tf30_23[key]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80_23.get(key, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            ed, bh, eh = str(t3["exit_date"])[:10], int(t3["buy_hhmm"]), int(t3["exit_hhmm"])
        else:
            s30, s80 = spl._sim_tf_one("2to3", r["dt"], r["c6"], r["name"], r["score"], r["open_pct"] * 100.0, 925, r["buy_px"], 0.0, cache_sim, cal_set)
            p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
            r30, r80, ed, bh, eh = float(s30["net_ret"]), float(s80["net_ret"]), str(s30["exit_date"])[:10], int(s30["buy_hhmm"]), int(s30["exit_hhmm"])
        out.append({
            "dt": r["dt"], "exit_dt": ed, "buy_hhmm": bh, "exit_hhmm": eh, "c6": r["c6"], "name": r["name"],
            "plate": r["plate"], "score": r["score"], "_sc_use": r["score"], "thr_eff": 90.0,
            "net_ret_030": r30, "net_ret_080": r80, "mtm_pairs_030": p30,
            "sort_key_extra": (-r["open_pct"], -r["plate_sz"]), "open_pct": r["open_pct"],
            "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
        })
    return pd.DataFrame(out)


def run_2to3_replacement(
    s42: dict[str, Any], p_trib: dict[str, Any], ra_full: dict[str, Any],
    tf_030: dict, tf_080: dict, df_d: pd.DataFrame,
    tr23_old: dict[str, Any], tr23_new: dict[str, Any],
) -> dict[str, Any]:
    """Full 5Y + TF 2to3 1-for-1 taxonomy replacement across entire pre-filter universe."""
    pref = load_2to3_prefilter_hist(df_d, "2026-11-11")
    res_o = _compute_2to3_nonplate_and_plate(pref, tr23_old)
    res_n = _compute_2to3_nonplate_and_plate(pref, tr23_new)

    p23_raw = ra_full["c_v22"]["pools_ext"]["2to3"].copy().reset_index(drop=True)
    vc23 = ra_full["c_v22"]["other5_variants"]["2to3"]["m2_pair_cold45_d15"]
    p23_raw["base_sc"] = np.asarray(vc23["score"], dtype=float)
    p23_raw["base_mask"] = np.asarray(vc23["mask"], dtype=bool) if vc23["mask"] is not None else True
    p23_raw["dt"] = p23_raw["buy_date"].astype(str).str[:10]
    p23_raw["c6"] = p23_raw["code"].astype(str).str.zfill(6)
    p23_raw = p23_raw[p23_raw["dt"] <= "2026-11-11"].reset_index(drop=True)

    s42_p23 = s42["pools"]["2to3"]["df_all"]
    s42_hist = s42_p23[s42_p23["dt"] <= "2026-11-11"].copy().reset_index(drop=True)
    hist_lu = {(str(r.dt), str(r.c6).zfill(6)): r for r in s42_hist.itertuples(index=False)}
    orig_lu = {(str(r.dt), str(r.c6).zfill(6)): (float(r.orig_score), float(r.base_sc) - float(r.orig_score), bool(r.base_mask), float(r.plate_sz)) for r in p23_raw.itertuples(index=False)}

    pref["orig_old_sc"] = (res_o["non_plate_pts"] + res_o["plate_pts"]).to_numpy(float)
    pref["plate_o"], pref["psz_o"], pref["ppts_o"] = res_o["plate"].values, res_o["plate_sz"].values, res_o["plate_pts"].values
    pref["plate_n"], pref["psz_n"], pref["ppts_n"] = res_n["plate"].values, res_n["plate_sz"].values, res_n["plate_pts"].values
    # Preserve factors_c NON_THEME plate_sz veto (>=15) when KPL tracker skipped NON_THEME plate
    pref["psz_o"] = np.where(pref["plate_o"] == "其他", pref["plate_sz"].to_numpy(int), pref["psz_o"])
    pref["psz_n"] = np.where(pref["plate_n"] == "其他", pref["plate_sz"].to_numpy(int), pref["psz_n"])

    in_orig = np.array([(r.buy_date, r.code) in orig_lu for r in pref.itertuples(index=False)], dtype=bool)
    pref["ml_d"] = [orig_lu.get((r.buy_date, r.code), (0.0, 0.0, True, 0.0))[1] for r in pref.itertuples(index=False)]
    pref["bmask"] = [orig_lu.get((r.buy_date, r.code), (0.0, 0.0, True, 0.0))[2] for r in pref.itertuples(index=False)]
    pref["old_base"] = [orig_lu[(r.buy_date, r.code)][0] if (r.buy_date, r.code) in orig_lu else r.orig_old_sc for r in pref.itertuples(index=False)]
    pref["new_base"] = pref["old_base"] - pref["ppts_o"] + pref["ppts_n"]
    assert np.all((pref["new_base"] == pref["old_base"])[pref["buy_date"] < CUTOFF]), "2to3 pre-cutoff score drift!"

    extra_cold = (~in_orig) & (pref["mkt_zt_prev"] < 45) & ((pref["new_base"] >= 75.0) | (pref["old_base"] >= 75.0))
    if extra_cold.any():
        pref.loc[extra_cold, "ml_d"] = _compute_d23_ml_for_extra(pref[extra_cold])

    pref["old_sc"] = pref["old_base"] + pref["ml_d"]
    pref["new_sc"] = pref["new_base"] + pref["ml_d"]
    pref["pass_o"] = pref["bmask"] & (pref["psz_o"] < 15) & (pref["old_sc"] >= 90.0)
    pref["pass_n"] = pref["bmask"] & (pref["psz_n"] < 15) & (pref["new_sc"] >= 90.0)
    assert np.array_equal(pref["pass_o"][pref["buy_date"] < CUTOFF], pref["pass_n"][pref["buy_date"] < CUTOFF]), "2to3 pre-cutoff pass drift!"
    near_miss_extra = pref[(~in_orig) & (pref["psz_n"] < 15) & (pref["new_base"] >= 78.0)].copy()

    need_sim_df = pref[(pref["pass_o"] | pref["pass_n"]) & (~pref.apply(lambda r: (r["buy_date"], r["code"]) in hist_lu, axis=1))].copy()
    need_sim_df["sim_sc"] = need_sim_df["new_sc"]
    new_sim_map = _sim_new_hist_2to3_rows(need_sim_df, ra_full, s42["pools"]["1to2"]["cal_5y_v22"])

    def _to_s42_rows(mask_col: str, sc_col: str, pl_col: str, psz_col: str) -> pd.DataFrame:
        out = []
        for r in pref[pref[mask_col]].itertuples(index=False):
            k = (r.buy_date, r.code)
            if k in hist_lu:
                hr = hist_lu[k]
                out.append({
                    "dt": k[0], "exit_dt": hr.exit_dt, "buy_hhmm": int(hr.buy_hhmm), "exit_hhmm": int(hr.exit_hhmm),
                    "c6": k[1], "name": hr.name, "plate": getattr(r, pl_col), "score": float(getattr(r, sc_col)),
                    "_sc_use": float(getattr(r, sc_col)), "thr_eff": 90.0, "net_ret_030": float(hr.net_ret_030),
                    "net_ret_080": float(hr.net_ret_080), "mtm_pairs_030": hr.mtm_pairs_030,
                    "sort_key_extra": (-float(r.open_pct), -float(getattr(r, psz_col))), "open_pct": float(r.open_pct),
                    "exit_at_open": bool(hr.exit_at_open), "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
                })
            elif k in new_sim_map:
                sm = new_sim_map[k]
                out.append({
                    "dt": k[0], "exit_dt": sm["exit_dt"], "buy_hhmm": sm["buy_hhmm"], "exit_hhmm": sm["exit_hhmm"],
                    "c6": k[1], "name": str(r.name), "plate": getattr(r, pl_col), "score": float(getattr(r, sc_col)),
                    "_sc_use": float(getattr(r, sc_col)), "thr_eff": 90.0, "net_ret_030": sm["net_ret_030"],
                    "net_ret_080": sm["net_ret_080"], "mtm_pairs_030": sm["mtm_pairs_030"],
                    "sort_key_extra": (-float(r.open_pct), -float(getattr(r, psz_col))), "open_pct": float(r.open_pct),
                    "exit_at_open": False, "b_open_h": False, "is_cb_loss": False, "is_untrig": False,
                })
        return pd.DataFrame(out)

    h_o, h_n = _to_s42_rows("pass_o", "old_sc", "plate_o", "psz_o"), _to_s42_rows("pass_n", "new_sc", "plate_n", "psz_n")
    t_o, t_n = _eval_2to3_tf(tr23_old, tr23_new, p_trib, tf_030, tf_080)
    all_o, all_n = pd.concat([h_o, t_o], ignore_index=True), pd.concat([h_n, t_n], ignore_index=True)
    cal, c300, c1k = s42["cal"], s42["c300"], s42["c1k"]
    return {
        "pass_old": all_o, "pass_new": all_n,
        "ev_old": sim_single_slot_s42(all_o, "2to3", cal, c300, c1k),
        "ev_new": sim_single_slot_s42(all_n, "2to3", cal, c300, c1k),
        "near_miss_extra_cnt": int(len(near_miss_extra)),
        "near_miss_extra": near_miss_extra[["buy_date", "code", "name", "old_base", "new_base", "ml_d", "new_sc", "psz_o", "psz_n", "mkt_zt_prev"]].to_dict("records"),
        "pref_total": int(len(pref)),
    }
