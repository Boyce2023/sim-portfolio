#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_2to3_pool.py — Build full pre-filter 2to3 pool (-8.5%..+7.5%, all plate_sz/sv_org_60d/scores)."""
from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

import _t1_common as tc  # noqa: E402
from _s7b_common import AUDIT_DIR, KPL_OLD, SIM  # noqa: E402
from _s7b_kpl_trackers import build_tracker_2to3  # noqa: E402
import _s7b_eval_2to3 as e23  # noqa: E402
import _s8a_fast_eval as s8  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import fast_2to3_today as f23  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import replay_helpers as rh  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402


def _attach_abn_and_w1(df: pd.DataFrame, sd_col: str, c6_col: str, zdjk_fn: Any, ice_3d_map: dict[str, int]) -> pd.DataFrame:
    pairs = sorted({(str(s)[:10], str(c).zfill(6)) for s, c in zip(df[sd_col], df[c6_col]) if str(s)[:4].isdigit()})
    abn_df = wlib.compute_pit_abn_for_pairs(pairs)
    abn_map = {(str(r.sig_date)[:10], str(r.code6).zfill(6)): r for r in abn_df.itertuples(index=False)}
    sp10, sp30, rl10, rr10, zd_a, ice_a, w1_a = [], [], [], [], [], [], []
    dt_col = "dt" if "dt" in df.columns else "buy_date"
    for dt_v, sd_v, c6_v in zip(df[dt_col], df[sd_col], df[c6_col]):
        bd, sd, c6 = str(dt_v)[:10], str(sd_v)[:10], str(c6_v).zfill(6)
        ar = abn_map.get((sd, c6))
        s10 = float(ar.space_10d100_t1) if (ar is not None and pd.notna(ar.space_10d100_t1)) else 100.0
        s30 = float(ar.space_30d200_t1) if (ar is not None and pd.notna(ar.space_30d200_t1)) else 200.0
        rl = int(ar.reg_letter_10d) if (ar is not None and pd.notna(ar.reg_letter_10d)) else 0
        rr = int(ar.reg_risk_10d) if (ar is not None and pd.notna(ar.reg_risk_10d)) else 0
        zd = bool(zdjk_fn(sd, bd, c6)) if zdjk_fn is not None else False
        w1 = zd or (rl > 0) or (s10 <= 0.0) or (s30 <= 15.0)
        sp10.append(s10); sp30.append(s30); rl10.append(rl); rr10.append(rr)
        zd_a.append(zd); ice_a.append(int(ice_3d_map.get(sd, 0))); w1_a.append(w1)
    out = df.copy()
    out["space_10d100_t1"], out["space_30d200_t1"] = sp10, sp30
    out["reg_letter_10d"], out["reg_risk_10d"] = rl10, rr10
    out["zdjk_active"], out["mkt_ice_3d_max"], out["w1_veto"] = zd_a, ice_a, w1_a
    return out


def build_expanded_2to3_pool(
    s42: dict, ra_full: dict, p_trib: dict, df_d18: pd.DataFrame, d23_orig: dict,
    zdjk_fn: Any, ice_3d_map: dict[str, int],
) -> dict[str, Any]:
    """Build untruncated 2to3 pool (-8.5%..+7.5% open_pct) with exact S4.4 KPL_OLD scores & 5m exits."""
    v10 = SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit"
    raw_all = pd.read_parquet(v10 / "clean_2to3_5y.parquet")
    wa = pd.read_parquet(v10 / "factors_a.parquet")
    wb = pd.read_parquet(v10 / "factors_b.parquet")
    wc = pd.read_parquet(v10 / "factors_c.parquet")
    base = raw_all[raw_all["buyable_open"] & (~raw_all["prev_is_yizi"]) & (~raw_all["has_tox_90d"])].copy()
    wc_cols = [c for c in wc.columns if c not in ("code", "buy_date") and c not in base.columns]
    df = base.merge(wa, on=["code", "buy_date"], how="inner").merge(wb, on=["code", "buy_date"], how="inner").merge(
        wc[["code", "buy_date"] + wc_cols], on=["code", "buy_date"], how="inner"
    )
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["sig_date"] = df["sig_date"].astype(str).str[:10]
    df["d1_date"] = df["d1_date"].astype(str).str[:10]
    df["code"] = df["code"].astype(str).str.zfill(6)
    df = df[
        (df["buy_date"] >= "2021-11-16") & (df["buy_date"] <= "2026-11-11")
        & (~df["has_reg_10d"].astype(bool)) & df["open_pct"].between(-0.085, 0.075)
    ].copy().reset_index(drop=True)

    tape_sec = {}
    con = sqlite3.connect(f"file:{SIM / 'data/zt_micro_tape_5y_pit.db'}?mode=ro", uri=True)
    for td, sc, fst in con.execute("SELECT trade_date, sec_code, first_seal_time FROM zt_micro_tape WHERE trade_date <= '2026-11-11'"):
        sv = e23._time_to_sec(str(fst or ""))
        if sv is not None:
            tape_sec[(str(td)[:10], str(sc)[:6].zfill(6))] = sv
    con.close()
    yizi_map = {(r.dt_str, r.c6): bool(r.is_yizi) for r in df_d18[df_d18["dt_str"] >= "2021-10-01"][["dt_str", "c6", "is_yizi"]].itertuples(index=False)}
    df["d2_seal_sec_causal"] = [tape_sec.get((sd, c6), np.nan) for sd, c6 in zip(df["sig_date"], df["code"])]
    df["d1_is_yizi_causal"] = [yizi_map.get((d1, c6), False) for d1, c6 in zip(df["d1_date"], df["code"])]

    tr23_old = build_tracker_2to3(KPL_OLD, df_d18, "2026-12-03")
    res_o = e23._compute_2to3_nonplate_and_plate(df, tr23_old)
    df["plate"] = res_o["plate"].values
    df["plate_sz"] = np.where(df["plate"] == "其他", df["plate_sz"].to_numpy(int), res_o["plate_sz"].to_numpy(int))
    df["calc_sc_no_ml"] = (res_o["non_plate_pts"] + res_o["plate_pts"]).to_numpy(float)

    p23_raw = ra_full["c_v22"]["pools_ext"]["2to3"].copy().reset_index(drop=True)
    vc23 = ra_full["c_v22"]["other5_variants"]["2to3"]["m2_pair_cold45_d15"]
    p23_raw["base_sc"] = np.asarray(vc23["score"], dtype=float)
    p23_raw["dt"] = p23_raw["buy_date"].astype(str).str[:10]
    p23_raw["c6"] = p23_raw["code"].astype(str).str.zfill(6)
    orig_lu = {(r.dt, r.c6): (float(r.orig_score), float(r.base_sc) - float(r.orig_score)) for r in p23_raw[p23_raw["dt"] <= "2026-11-11"].itertuples(index=False)}
    h_orig_lu = {(str(r.dt), str(r.c6)): float(r.base_sc) for r in d23_orig["df_h"].itertuples(index=False)}

    in_orig = np.array([(r.buy_date, r.code) in orig_lu for r in df.itertuples(index=False)], dtype=bool)
    df["ml_d"] = [orig_lu.get((r.buy_date, r.code), (0.0, 0.0))[1] for r in df.itertuples(index=False)]
    df["orig_base"] = [orig_lu[(r.buy_date, r.code)][0] if (r.buy_date, r.code) in orig_lu else r.calc_sc_no_ml for r in df.itertuples(index=False)]
    extra_cold = (~in_orig) & (df["mkt_zt_prev"] < 45) & (df["orig_base"] >= 70.0)
    if extra_cold.any():
        df.loc[extra_cold, "ml_d"] = e23._compute_d23_ml_for_extra(df[extra_cold])
    df["base_sc"] = df["orig_base"] + df["ml_d"]
    for idx, r in enumerate(df.itertuples(index=False)):
        k = (r.buy_date, r.code)
        if k in h_orig_lu:
            df.at[idx, "base_sc"] = h_orig_lu[k]

    df["dt"] = df["buy_date"]
    df["c6"] = df["code"]
    sv_map = tc.load_sv_org60_batch(list(zip(df["sig_date"], df["c6"])))
    df["sv_org_60d"] = [sv_map.get((sd, c6), 0) for sd, c6 in zip(df["sig_date"], df["c6"])]
    df = _attach_abn_and_w1(df, "sig_date", "c6", zdjk_fn, ice_3d_map)

    # Simulate all plausible rows (base_sc >= 78, including plate_sz >= 35 for unbounded scan) using hist_lu / d23_orig cache / V25 engine
    hist_lu = d23_orig["hist_lu"]
    sim_hc = dict(d23_orig["hist_sim_cache"])
    m_sim = (df["base_sc"] >= 78.0) & (~df["w1_veto"])
    need_df = df.loc[m_sim & (~df.apply(lambda r: (r["dt"], r["c6"]) in hist_lu or (r["dt"], r["c6"]) in sim_hc, axis=1))].copy()
    if not need_df.empty:
        need_df["sim_sc"] = need_df["base_sc"]
        ctx_tmp = {"ra_full": ra_full, "df_d18": df_d18, "s42": s42}
        s8._fill_missing_daily_by_code(ctx_tmp, set(need_df["c6"]))
        sim_hc.update(e23._sim_new_hist_2to3_rows(need_df, ra_full, s42["pools"]["1to2"]["cal_5y_v22"]))
    print(f"[2to3_exp] hist={len(df)}, extra_sim={len(need_df)}, sim_hc={len(sim_hc)}", flush=True)

    # Attach ret_030/ret_080/mtm/hhmm onto df
    ex_dt_a, bhh_a, ehh_a, r30_a, r80_a, mtm_a = [], [], [], [], [], []
    for r in df.itertuples(index=False):
        k = (r.dt, r.c6)
        if k in hist_lu:
            hr = hist_lu[k]
            g = (lambda x: hr[x]) if isinstance(hr, dict) else (lambda x: getattr(hr, x))
            ex_dt_a.append(g("exit_dt")); bhh_a.append(int(g("buy_hhmm"))); ehh_a.append(int(g("exit_hhmm")))
            r30_a.append(float(g("net_ret_030"))); r80_a.append(float(g("net_ret_080"))); mtm_a.append(g("mtm_pairs_030"))
        elif k in sim_hc:
            sm = sim_hc[k]
            ex_dt_a.append(sm["exit_dt"]); bhh_a.append(int(sm["buy_hhmm"])); ehh_a.append(int(sm["exit_hhmm"]))
            r30_a.append(float(sm["net_ret_030"])); r80_a.append(float(sm["net_ret_080"])); mtm_a.append(sm["mtm_pairs_030"])
        else:
            ex_dt_a.append(""); bhh_a.append(925); ehh_a.append(1500)
            r30_a.append(np.nan); r80_a.append(np.nan); mtm_a.append([])
    df["exit_dt"], df["buy_hhmm"], df["exit_hhmm"] = ex_dt_a, bhh_a, ehh_a
    df["net_ret_030"], df["net_ret_080"], df["mtm_pairs_030"] = r30_a, r80_a, mtm_a
    df["bmask"] = True
    return {"df_h": df, "df_tf": _build_expanded_2to3_tf(p_trib, d23_orig, zdjk_fn, ice_3d_map)}


def _build_expanded_2to3_tf(
    p_trib: dict, d23_orig: dict, zdjk_fn: Any, ice_3d_map: dict[str, int],
) -> pd.DataFrame:
    """Build untruncated TF 2to3 pool (-8.5%..+7.5% open_pct) with exact scores, factors & 5m exits."""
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
    tf30_23, tf80_23 = d23_orig["tf30_23"], d23_orig["tf80_23"]
    tf_sc_cache = dict(d23_orig["tf_sim_cache"])

    rows = []
    for d in sig:
        bdt, sdt = d["buy_date"], d["sig_date"]
        dd = tmp / f"day_{sdt}"
        q = rh.build_q_map_for_date(pq[pq["date"] == bdt], bdt)
        c23 = json.loads((dd / "2to3_premarket_cache.json").read_text(encoding="utf-8"))
        t1 = json.loads((dd / "t1_cache.json").read_text(encoding="utf-8"))
        mkt_f, stocks_f = t1["mkt"], t1["stocks"]
        yest_zt = int(round(float(mkt_f.get("mkt10_zt_est_t1", 50))))
        c_list = c23.get("candidates", [])
        f23_rows = sh21.attach_dyn_pairs_by_name(
            [sh21.enrich_live_and_ix_features(mkt_f, stocks_f.get(rc["code"], {}), None, None) for rc in c_list], c23_card
        )
        d23_ml = sh21.score_card_by_name(f23_rows, c23_card) if (yest_zt < 45 and c_list) else np.zeros(len(c_list), dtype=int)
        for idx, rc in enumerate(c_list):
            c6 = str(rc["code"]).zfill(6)
            rq = q.get(c6, {})
            opn = float(rq.get("open", 0.0) or 0.0)
            op = float(rq.get("opct", 0.0)) if opn > 0 else 0.0
            pre_c = float(rc.get("prev_close", 0.0)) or float(rq.get("pre", 0.0))
            zt = float(np.floor(pre_c * 1.10 * 100.0 + 0.5) / 100.0) if pre_c > 0 else 999.0
            buyable = bool(opn > 0 and not bool(rq.get("is_yizi", False) or opn >= zt - 0.005))
            ev_raw = f23.evaluate_2to3_candidate(rc, op, buyable)
            # Check non-open, non-psz, non-sv gates
            hd_tag = str(rc.get("ths_tag") or rc.get("high_days") or "2天2板").strip()
            core_gate = (
                (hd_tag in ("2天2板", "2连板"))
                and (not bool(rc.get("prev_is_yizi", False)))
                and buyable
                and (not bool(rc.get("has_tox_90d", False)))
                and (not bool(rc.get("has_reg_10d", False)))
            )
            rows.append({
                "dt": bdt, "sig_date": sdt, "d1_date": str(rc.get("d1_date", "")),
                "c6": c6, "name": str(rc.get("name") or rq.get("name", c6)),
                "plate": str(rc.get("plate", "")), "plate_sz": int(rc.get("plate_sz", 0) or 0),
                "open_pct": op, "buy_px": opn, "buyable": buyable, "core_gate": core_gate,
                "base_sc": float(ev_raw["score"]) + float(d23_ml[idx]), "ml_d": float(d23_ml[idx]),
                "d2_low_pct": float(rc.get("d2_low_pct", 0.0) or 0.0),
                "d2_real_turn": float(rc.get("d2_real_turn")) if rc.get("d2_real_turn") is not None else np.nan,
                "lock_top10": float(rc.get("lock_top10") or 0.0),
                "d2_seal_amt_ratio": float(rc.get("d2_seal_amt_ratio")) if rc.get("d2_seal_amt_ratio") is not None else np.nan,
                "d2_seal_sec_causal": float(rc.get("d2_seal_sec")) if rc.get("d2_seal_sec") is not None else np.nan,
                "d2_open_cnt_tape": int(rc.get("d2_open_cnt_tape")) if rc.get("d2_open_cnt_tape") is not None else -1,
                "pos_20d_d0": float(rc.get("pos_20d_d0")) if rc.get("pos_20d_d0") is not None else 0.5,
                "xq_cnt_tot": int(rc.get("xq_cnt_tot", 0) or 0),
                "prev_turn": float(rc.get("d2_turn", rc.get("prev_to", 0.0)) or 0.0),
            })
    df_tf = pd.DataFrame(rows)
    sv_map = tc.load_sv_org60_batch(list(zip(df_tf["sig_date"], df_tf["c6"])))
    df_tf["sv_org_60d"] = [sv_map.get((sd, c6), 0) for sd, c6 in zip(df_tf["sig_date"], df_tf["c6"])]
    df_tf = _attach_abn_and_w1(df_tf, "sig_date", "c6", zdjk_fn, ice_3d_map)

    need_mask = df_tf["core_gate"] & df_tf["open_pct"].between(-0.085, 0.075) & (df_tf["base_sc"] >= 78.0) & (~df_tf["w1_veto"])
    need_c = {r.c6 for r in df_tf[need_mask].itertuples(index=False) if (r.dt, r.c6) not in tf30_23 and (r.dt, r.c6) not in tf_sc_cache}
    if need_c:
        csim = spl._build_tf_sim_context(p_trib, need_c)
        cal_set = set(p_trib["tf_data_full"]["cal_w"])
        for r in df_tf[need_mask].itertuples(index=False):
            k = (r.dt, r.c6)
            if k not in tf30_23 and k not in tf_sc_cache:
                s30, s80 = spl._sim_tf_one("2to3", r.dt, r.c6, r.name, float(r.base_sc), float(r.open_pct) * 100.0, 925, float(r.buy_px), 0.0, csim, cal_set)
                p30 = json.loads(s30["mtm_pairs_json"]) if isinstance(s30["mtm_pairs_json"], str) else s30["mtm_pairs_json"]
                tf_sc_cache[k] = {
                    "exit_dt": str(s30["exit_date"])[:10], "buy_hhmm": int(s30["buy_hhmm"]), "exit_hhmm": int(s30["exit_hhmm"]),
                    "net_ret_030": float(s30["net_ret"]), "net_ret_080": float(s80["net_ret"]), "mtm_pairs_030": p30,
                }
    ex_dt_a, bhh_a, ehh_a, r30_a, r80_a, mtm_a = [], [], [], [], [], []
    for r in df_tf.itertuples(index=False):
        k = (r.dt, r.c6)
        if k in tf30_23:
            t3 = tf30_23[k]
            p30 = json.loads(t3["mtm_pairs_json"]) if isinstance(t3["mtm_pairs_json"], str) else t3["mtm_pairs_json"]
            r30 = float(t3["net_ret"])
            r80 = tf80_23.get(k, (1.0 + r30) / 0.997 * 0.992 - 1.0)
            ex_dt_a.append(str(t3["exit_date"])[:10]); bhh_a.append(int(t3["buy_hhmm"])); ehh_a.append(int(t3["exit_hhmm"]))
            r30_a.append(r30); r80_a.append(r80); mtm_a.append(p30)
        elif k in tf_sc_cache:
            sm = tf_sc_cache[k]
            ex_dt_a.append(sm["exit_dt"]); bhh_a.append(int(sm["buy_hhmm"])); ehh_a.append(int(sm["exit_hhmm"]))
            r30_a.append(float(sm["net_ret_030"])); r80_a.append(float(sm["net_ret_080"])); mtm_a.append(sm["mtm_pairs_030"])
        else:
            ex_dt_a.append(""); bhh_a.append(925); ehh_a.append(1500)
            r30_a.append(np.nan); r80_a.append(np.nan); mtm_a.append([])
    df_tf["exit_dt"], df_tf["buy_hhmm"], df_tf["exit_hhmm"] = ex_dt_a, bhh_a, ehh_a
    df_tf["net_ret_030"], df_tf["net_ret_080"], df_tf["mtm_pairs_030"] = r30_a, r80_a, mtm_a
    return df_tf
