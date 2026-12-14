#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""backtest_buy_relay.py — Direction 2 Buy-Side Cross-Ladder Lookahead (<= T0 09:25) Gate 2/3/4 Audit."""
from __future__ import annotations

import datetime
import json
import pickle
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W1C = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
S7B = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
for _p in (CUR, W2A, W1C, S7B):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a_common as wc  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import step1_lo_factor_ablation as s1  # noqa: E402
import astock_attention_pit_helper as ah  # noqa: E402
from _s7b_common import AUDIT_DIR, KPL_OLD, REBUILD_PKL, S42_BUNDLE_PKL, TRIB_PKL, load_daily_ashare  # noqa: E402
from _s7b_kpl_trackers import build_tracker_1to2_3to4, build_tracker_2to3  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402


def _eval_and_dissect(
    strat: str, tag: str, ev: dict, base_ev: dict,
    all_sub: pd.DataFrame | None = None, base_sub: pd.DataFrame | None = None,
) -> dict[str, Any]:
    row = s1._flatten_ev(strat, tag, ev, base_ev["_picked"])
    bk = set(zip(base_ev["_picked"]["dt"], base_ev["_picked"]["c6"]))
    vk = set(zip(ev["_picked"]["dt"], ev["_picked"]["c6"]))
    pk_b = base_ev["_picked"].set_index(["dt", "c6"]) if not base_ev["_picked"].empty else pd.DataFrame()
    pk_v = ev["_picked"].set_index(["dt", "c6"]) if not ev["_picked"].empty else pd.DataFrame()
    drops = [float(pk_b.loc[k, "net_ret_080"]) for k in (bk - vk)]
    adds = [float(pk_v.loc[k, "net_ret_080"]) for k in (vk - bk)]
    adds_26 = [float(pk_v.loc[k, "net_ret_080"]) for k in (vk - bk) if k[0] >= "2026-01-01"]
    drops_26 = [float(pk_b.loc[k, "net_ret_080"]) for k in (bk - vk) if k[0] >= "2026-01-01"]
    row["drop_avg80"] = round(float(np.mean(drops) * 100.0), 2) if drops else np.nan
    row["drop_wr80"] = round(float(np.mean(np.array(drops) > 0) * 100.0), 1) if drops else np.nan
    row["add_avg80"] = round(float(np.mean(adds) * 100.0), 2) if adds else np.nan
    row["add_wr80"] = round(float(np.mean(np.array(adds) > 0) * 100.0), 1) if adds else np.nan
    row["add_26_n"] = len(adds_26)
    row["add_26_avg80"] = round(float(np.mean(adds_26) * 100.0), 2) if adds_26 else np.nan
    row["drop_26_n"] = len(drops_26)
    row["drop_26_avg80"] = round(float(np.mean(drops_26) * 100.0), 2) if drops_26 else np.nan
    return row


def _attach_1to2_lookahead_feats(d12: dict, df_d18: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach strictly <= T0 09:25 next-ladder features to 1to2 df_h & df_tf."""
    import _relay_scoring as rs
    hf, tf = d12["df_h"].copy(), d12["df_tf"].copy()
    tr23 = build_tracker_2to3(KPL_OLD, df_d18, "2026-12-03")
    p3b_m, hhi_m, yz_m = tr23["rec_plate_3b_sd"], tr23["rec_hhi"], set(zip(df_d18.loc[df_d18["is_yizi"], "dt_str"], df_d18.loc[df_d18["is_yizi"], "c6"]))
    df_tox = pd.read_parquet(SIM / "data/pit_reg_tox_notices_5y_complete.parquet")
    df_tox = df_tox[df_tox["title"].astype(str).str.contains(r"(?:减持计划|股东减持|立案调查|收到立案|退市风险|违法违规|终止上市|风险提示|问询函|监管函|关注函|警示函|停牌核查)", regex=True)].copy()
    df_tox["c6"] = df_tox["sec_code"].astype(str).str.zfill(6)
    tox_lu = defaultdict(list)
    for c6_t, pdt_t in zip(df_tox["c6"], df_tox["pub_datetime_cst"].astype(str)):
        tox_lu[c6_t].append(pdt_t)

    # Pre-query ir_20d & sv_org_60d only for passed/near-pass candidates (score>=270) for speed, and default 0 elsewhere
    cand_pairs = []
    for dfx, dtc, sdc, scc in [(hf, "d2_dt", "dt_str", "score_active"), (tf, "dt", "sig_date", "sc_kpl")]:
        sub_p = dfx[dfx[scc] >= 250.0]
        for r in sub_p[[dtc, sdc, "c6"]].itertuples(index=False):
            cand_pairs.append((str(r[0])[:10], str(r[1])[:10], str(r[2]).zfill(6)))
    xir = rs.query_xq_ir_reg_batch(cand_pairs, "2026-12-03")
    sv_by_sd: dict[str, dict[str, int]] = {}
    for bd, sd, c6 in cand_pairs:
        if bd >= "2025-01-01":
            sv_by_sd.setdefault(sd, set()).add(c6)
    sv_lu: dict[tuple[str, str], int] = {}
    for sd, cset in sv_by_sd.items():
        mp = ah.load_2to3_survey_org60(sd, sorted(cset))
        for c6_k, v in mp.items():
            sv_lu[(sd, c6_k)] = int(v)

    for dfx, dtc, sdc, xqc in [(hf, "d2_dt", "dt_str", "xq_pre_d2"), (tf, "dt", "sig_date", "xq_pre")]:
        dts = dfx[dtc].astype(str).str[:10].tolist()
        sds = dfx[sdc].astype(str).str[:10].tolist()
        c6s = dfx["c6"].astype(str).str.zfill(6).tolist()
        dfx["la_p3b_ge1"] = [float(p3b_m.get((sd, c6), 0) >= 1) for sd, c6 in zip(sds, c6s)]
        dfx["la_ir_20d"] = [float(xir["ir"].get((bd, c6), 0)) for bd, c6 in zip(dts, c6s)]
        dfx["la_sv_ge20"] = [float(sv_lu.get((sd, c6), 0) >= 20) for sd, c6 in zip(sds, c6s)]
        dfx["la_xq_ge4"] = (dfx[xqc].fillna(0).to_numpy(float) >= 4.0).astype(float)
        dfx["la_psz_ge15"] = (dfx["p_sz"].fillna(0).to_numpy(float) >= 15.0).astype(float)
        dfx["la_d1_yizi"] = [float((sd, c6) in yz_m) for sd, c6 in zip(sds, c6s)]
        dfx["la_hhi_1"] = [float(hhi_m.get(sd, 0) == 1) for sd in sds]
        tox_f = []
        for bd, c6 in zip(dts, c6s):
            lo = f"{(datetime.date.fromisoformat(bd) - datetime.timedelta(days=90)).isoformat()} 00:00:00"
            tox_f.append(float(any(lo <= p < f"{bd} 09:25:00" for p in tox_lu.get(c6, []))))
        dfx["la_tox_90d"] = tox_f
    return hf, tf


def _attach_2to3_lookahead_feats(d23: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach strictly <= T0 09:25 next-ladder (3to4) features to 2to3 df_h & df_tf."""
    df_h, df_tf = d23["df_h"].copy(), d23["df_tf"].copy()
    cand34 = pd.read_parquet(SIM / "backtests_astock2/data_5y/cand_3to4_enriched54.parquet")
    # Also load clean_2to3_5y + factors_c + cand34 prev_day? Actually cand_3to4_enriched54 has T0=buy_date of 3to4.
    # For 2to3 T0 09:25, we can pull T-1 (2nd board) features from factors_c & stock_flow_chip_pit & lhb_buy & abn!
    fc = pd.read_parquet(SIM / "backtests_astock/clean_2to3_v10_20261117/data_pit/factors_c.parquet",
                         columns=["buy_date", "code", "d2_open_cnt_tape", "pos_20d_d0", "prev_close", "d2_seal_sec", "plate_2b_yizi_cnt"])
    fc["dt"] = fc["buy_date"].astype(str).str[:10]
    fc["c6"] = fc["code"].astype(str).str.zfill(6)
    fc_lu = {(r["dt"], r["c6"]): r for r in fc.to_dict("records")}

    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                          columns=["date", "code6", "close", "is_yizi", "reopen_cnt", "lhb_lasa_buy_pct", "lhb_quant_net_yi", "lhb_inst_net_1d_yi"],
                          filters=[("code6", "in", sorted(set(df_h["c6"]) | set(df_tf["c6"])))])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r["date"], r["c6"]): r for r in sfc.to_dict("records")}

    abn_pairs = sorted({(str(r.sig_date)[:10], str(r.c6).zfill(6)) for r in pd.concat([df_h[["sig_date", "c6"]], df_tf[["sig_date", "c6"]]]).itertuples(index=False) if str(r.sig_date)[:4].isdigit()})
    abn_df = wlib.compute_pit_abn_for_pairs(abn_pairs)
    abn_lu = {(str(r["sig_date"])[:10], str(r["code6"]).zfill(6)): r for r in abn_df.to_dict("records")}

    for dfx in (df_h, df_tf):
        sp30_near, sp10_near, obc0, pos20_hi, px_le20, lasa0 = [], [], [], [], [], []
        for r in dfx.itertuples(index=False):
            dt, sd, c6 = str(r.dt)[:10], str(r.sig_date)[:10], str(r.c6).zfill(6)
            abn = abn_lu.get((sd, c6), {})
            sp30_near.append(float(float(abn.get("space_30d200_t1", 200.0)) <= 30.0))
            sp10_near.append(float(float(abn.get("space_10d100_t1", 100.0)) <= 12.0))
            fcr = fc_lu.get((dt, c6), {})
            sr = sfc_lu.get((sd, c6), {})
            oc = fcr.get("d2_open_cnt_tape")
            if oc is None or pd.isna(oc):
                oc = sr.get("reopen_cnt", -1)
            obc0.append(float(int(oc) == 0) if oc is not None and pd.notna(oc) else 0.0)
            p20 = fcr.get("pos_20d_d0")
            if p20 is None or pd.isna(p20):
                p20 = 0.50 if float(r.f_P4_3) == 0.0 else 0.30
            pos20_hi.append(float(float(p20) > 0.50))
            px = fcr.get("prev_close") or sr.get("close") or 25.0
            px_le20.append(float(float(px) <= 20.0))
            lasa0.append(float(float(sr.get("lhb_lasa_buy_pct") or 0.0) == 0.0))
        dfx["la23_sp30_le30"] = sp30_near
        dfx["la23_sp10_le12"] = sp10_near
        dfx["la23_d2_obc0"] = obc0
        dfx["la23_pos20_gt50"] = pos20_hi
        dfx["la23_px_le20"] = px_le20
        dfx["la23_lasa0"] = lasa0
    return df_h, df_tf


def _attach_3to4_lookahead_feats(d34: dict) -> pd.DataFrame:
    """Attach strictly <= T0 09:25 next-ladder (4to5) features to 3to4 df_all."""
    df = d34["df_all"].copy()
    abn_pairs = sorted({(str(r.sig_date)[:10], str(r.c6).zfill(6)) for r in df[["sig_date", "c6"]].itertuples(index=False) if str(r.sig_date)[:4].isdigit()})
    abn_df = wlib.compute_pit_abn_for_pairs(abn_pairs)
    abn_lu = {(str(r["sig_date"])[:10], str(r["code6"]).zfill(6)): r for r in abn_df.to_dict("records")}
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet",
                          columns=["date", "code6", "lhb_quant_net_yi", "lhb_inst_net_1d_yi", "reopen_cnt"],
                          filters=[("code6", "in", sorted(set(df["c6"].astype(str).str.zfill(6))))])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["c6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_lu = {(r["date"], r["c6"]): r for r in sfc.to_dict("records")}

    hr_tight, q_sell, inst_sell = [], [], []
    for r in df.itertuples(index=False):
        sd, c6 = str(r.sig_date)[:10], str(r.c6).zfill(6)
        abn = abn_lu.get((sd, c6), {})
        sp30 = float(abn.get("space_30d200_t1", 200.0))
        sp10 = float(abn.get("space_10d100_t1", 100.0))
        hr_tight.append(float(min(sp30, sp10) <= 24.0))
        sr = sfc_lu.get((sd, c6), {})
        q_sell.append(float(float(sr.get("lhb_quant_net_yi") or 0.0) < 0.0))
        inst_sell.append(float(float(sr.get("lhb_inst_net_1d_yi") or 0.0) < -0.10))
    df["la34_hr_near24"] = hr_tight
    df["la34_quant_sell"] = q_sell
    df["la34_inst_sell"] = inst_sell
    return df


def _gate4_ortho(df: pd.DataFrame, feat_col: str, atom_cols: list[str]) -> tuple[str, float, float]:
    v = df[feat_col].fillna(0.0).to_numpy(float)
    best_c, best_r, best_j = "", 0.0, 0.0
    v_b = (v != 0)
    for ac in atom_cols:
        a = df[ac].fillna(0.0).to_numpy(float)
        if np.std(a) < 1e-9 or np.std(v) < 1e-9:
            continue
        r = float(np.corrcoef(v, a)[0, 1])
        a_b = (a != 0)
        un = int((v_b | a_b).sum())
        j = float((v_b & a_b).sum() / un) if un > 0 else 0.0
        if abs(r) > abs(best_r):
            best_c, best_r, best_j = ac, r, j
    return best_c, round(best_r, 4), round(best_j, 4)


def main() -> None:
    t0 = time.time()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2017-08-01", "2026-12-03")
    d12 = pickle.load(open(wc.CACHE_DIR / "w2a_1to2_data.pkl", "rb"))
    d23 = pickle.load(open(wc.CACHE_DIR / "w2a_2to3_data.pkl", "rb"))
    d34 = pickle.load(open(wc.CACHE_DIR / "w2a_3to4_data.pkl", "rb"))

    hf12, tf12 = _attach_1to2_lookahead_feats(d12, df_d18)
    d12_w = {**d12, "df_h": hf12, "df_tf": tf12}
    sc_h12, sp_h12 = hf12["score_active"].to_numpy(float), hf12["sp_v"].to_numpy(float)
    vt3_h12 = hf12["f_v18_t3"].to_numpy(float)
    sc_t12, sp_t12 = tf12["sc_kpl"].to_numpy(float), tf12["sp_kpl"].to_numpy(float)
    vt3_t12 = tf12["f_v18_t3"].to_numpy(float)
    ev12_b = s1.eval_1to2_variant(d12_w, s42, p_trib, tf30_12, tf80_12, sc_h12, sp_h12, sc_h12 - vt3_h12, sc_t12, sp_t12, sc_t12 - vt3_t12)

    rows, ortho_rows = [_eval_and_dissect("1to2", "00_BASE", ev12_b, ev12_b)], []
    f12_list = ["la_p3b_ge1", "la_ir_20d", "la_sv_ge20", "la_xq_ge4", "la_psz_ge15", "la_d1_yizi", "la_hhi_1", "la_tox_90d"]
    for fcol in f12_list:
        bc, br, bj = _gate4_ortho(hf12[hf12["score_active"] >= 260.0], fcol, d12["atom_cols"])
        ortho_rows.append({"strat": "1to2", "factor": fcol, "max_atom": bc, "pearson_r": br, "jaccard": bj})
        vh, vt = hf12[fcol].to_numpy(float), tf12[fcol].to_numpy(float)
        for w in (40.0, 25.0, 15.0, 10.0, -10.0, -15.0, -25.0, -40.0, -9999.0):
            lbl = f"{fcol}_VETO" if w < -1000 else f"{fcol}_{w:+.0f}"
            sh = sc_h12 + vh * w
            st = sc_t12 + vt * w
            ev = s1.eval_1to2_variant(d12_w, s42, p_trib, tf30_12, tf80_12, sh, sp_h12, sh - vt3_h12, st, sp_t12, st - vt3_t12)
            rows.append(_eval_and_dissect("1to2", lbl, ev, ev12_b))

    df23_h, df23_t = _attach_2to3_lookahead_feats(d23)
    d23_w = {**d23, "df_h": df23_h, "df_tf": df23_t}
    sc_h23, sc_t23 = df23_h["base_sc"].to_numpy(float), df23_t["base_sc"].to_numpy(float)
    ev23_b = s1.eval_2to3_variant(d23_w, s42, ra_full, p_trib, df_d18, sc_h23, sc_t23, 15)
    rows.append(_eval_and_dissect("2to3", "00_BASE", ev23_b, ev23_b))
    for fcol in ["la23_sp30_le30", "la23_sp10_le12", "la23_d2_obc0", "la23_pos20_gt50", "la23_px_le20", "la23_lasa0"]:
        bc, br, bj = _gate4_ortho(df23_h, fcol, d23["atom_cols"])
        ortho_rows.append({"strat": "2to3", "factor": fcol, "max_atom": bc, "pearson_r": br, "jaccard": bj})
        vh, vt = df23_h[fcol].to_numpy(float), df23_t[fcol].to_numpy(float)
        for w in (15.0, 10.0, 5.0, -5.0, -10.0, -15.0, -9999.0):
            lbl = f"{fcol}_VETO" if w < -1000 else f"{fcol}_{w:+.0f}"
            ev = s1.eval_2to3_variant(d23_w, s42, ra_full, p_trib, df_d18, sc_h23 + vh * w, sc_t23 + vt * w, 15)
            rows.append(_eval_and_dissect("2to3", lbl, ev, ev23_b))

    df34 = _attach_3to4_lookahead_feats(d34)
    d34_w = {**d34, "df_all": df34}
    sc34 = df34["base_sc"].to_numpy(float)
    ev34_b = s1.eval_3to4_variant(d34_w, s42, sc34, 90.0, True)
    rows.append(_eval_and_dissect("3to4", "00_BASE", ev34_b, ev34_b))
    for fcol in ["la34_hr_near24", "la34_quant_sell", "la34_inst_sell"]:
        bc, br, bj = _gate4_ortho(df34, fcol, d34["atom_cols"])
        ortho_rows.append({"strat": "3to4", "factor": fcol, "max_atom": bc, "pearson_r": br, "jaccard": bj})
        v = df34[fcol].to_numpy(float)
        for w in (15.0, 10.0, 5.0, -5.0, -10.0, -15.0, -9999.0):
            lbl = f"{fcol}_VETO" if w < -1000 else f"{fcol}_{w:+.0f}"
            ev = s1.eval_3to4_variant(d34_w, s42, sc34 + v * w, 90.0, True)
            rows.append(_eval_and_dissect("3to4", lbl, ev, ev34_b))

    res_df = pd.DataFrame(rows)
    ortho_df = pd.DataFrame(ortho_rows)
    res_df.to_csv(CUR / "buy_relay_gate234.csv", index=False)
    ortho_df.to_csv(CUR / "buy_relay_gate4_ortho.csv", index=False)
    print(f"[DONE] buy_relay_gate234 ({len(res_df)} rows) in {time.time()-t0:.1f}s")
    for st in ("1to2", "2to3", "3to4"):
        sub = res_df[(res_df["strategy"] == st) & ((res_df["variant"] == "00_BASE") | (res_df["drop_n"] + res_df["add_n"] > 0))]
        print(f"\n=== BUY RELAY {st} (changed variants) ===")
        print(sub[["variant", "drop_n", "add_n", "drop_avg80", "add_avg80", "add_26_n", "add_26_avg80", "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80"]].to_string(index=False))


if __name__ == "__main__":
    main()
