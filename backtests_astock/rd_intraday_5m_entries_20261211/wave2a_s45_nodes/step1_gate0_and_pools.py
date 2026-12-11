#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_gate0_and_pools.py — Build isolated S4.5 non-0925 pools & run Gate 0 5m coverage audit."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
SIM = CUR.parent.parent.parent
W2A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
U31_DIR = SIM / "backtests_astock/rd_20cm_unified_3in1_amp_20261204"
S42_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
TF_DIR = SIM / "backtests_astock/rd_v25_overfitting_audit_20261203"
for _p in (W2A_DIR, JW_DIR, SIM / "scripts", U31_DIR, S42_DIR, SIM / "backtests_astock/rd_20cm_unified_pwl_20261204", SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204", SIM / "backtests_astock/rd_20cm_buwen_logic_backtest_20261204"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a5m_common as wc  # noqa: E402
import live_3to4_v40_engine as l34  # noqa: E402
import step0b_build_34_45 as s0b  # noqa: E402
import _w2a5m_abn as abn  # noqa: E402
import _u31_data_lib as u31d  # noqa: E402


def _attach_sfc_and_a4(df: pd.DataFrame, sfc_idx: dict[str, Any], abn_map: dict[tuple[str, str], tuple[float, float, int, int]]) -> pd.DataFrame:
    if df.empty:
        return df
    rm, cal_all = sfc_idx["row_map"], sfc_idx["cal_all"]
    d2i_cal = {d: i for i, d in enumerate(cal_all)}
    pcs, ops, sts, zds, rgs, txs, sp10s, sp30s, a4_ok = [], [], [], [], [], [], [], [], []
    for r in df.itertuples(index=False):
        c6, bd = str(r.code6).zfill(6), str(r.buy_date)[:10]
        rec = rm.get((c6, bd))
        if rec is None:
            pcs.append(np.nan); ops.append(np.nan); sts.append(True); zds.append(True); rgs.append(1); txs.append(True)
        else:
            pcs.append(rec[0]); ops.append(rec[1]); sts.append(rec[3]); zds.append(rec[4]); rgs.append(rec[5]); txs.append(rec[6])
        sd = str(getattr(r, "sig_date", ""))[:10]
        if not sd or not sd[:4].isdigit():
            bi = d2i_cal.get(bd, -1)
            sd = cal_all[bi - 1] if bi > 0 else ""
        ab = abn_map.get((sd, c6), (100.0, 200.0, 0, 0))
        sp10, sp30 = float(ab[0]), float(ab[1])
        sp10s.append(sp10); sp30s.append(sp30)
        zd_tot = bool(sts[-1] or zds[-1] or (rgs[-1] > 0) or (int(ab[2]) > 0))
        a4_ok.append((not zd_tot) and (sp10 > 0.0) and (sp30 > 18.0))
    out = df.copy()
    out["pre_close"] = pcs; out["open_px"] = ops; out["sfc_st"] = sts
    out["sfc_zdjk"] = zds; out["sfc_reg10"] = rgs; out["sfc_tox90"] = txs
    out["sp10"] = sp10s; out["sp30"] = sp30s; out["pit_a1_a4_ok"] = a4_ok
    return out[~out["sfc_st"] & np.isfinite(out["pre_close"]) & (out["pre_close"] > 0)].copy().reset_index(drop=True)


def _split_cov_row(leg_name: str, desc: str, df: pd.DataFrame, bars_main: dict, bars_all: dict) -> dict[str, Any]:
    keys = [(str(r.code6).zfill(6), str(r.buy_date)[:10]) for r in df.itertuples(index=False)]
    dts = df["buy_date"].astype(str).str[:10].tolist() if not df.empty else []
    hm = [k in bars_main for k in keys]
    ha = [k in bars_all for k in keys]
    row: dict[str, Any] = {"leg": leg_name, "desc": desc, "n_tot": len(df), "main_5m_hit": sum(hm), "main_5m%": round(sum(hm) / max(1, len(df)) * 100.0, 1), "all_5m_hit": sum(ha), "all_5m%": round(sum(ha) / max(1, len(df)) * 100.0, 1)}
    for lbl, lo, hi in wc.SPLITS_A:
        idx = [i for i, d in enumerate(dts) if lo <= d <= hi]
        nt = len(idx)
        mh = sum(hm[i] for i in idx)
        ah = sum(ha[i] for i in idx)
        row[f"{lbl}_n"] = nt
        row[f"{lbl}_main%"] = round(mh / max(1, nt) * 100.0, 1) if nt else np.nan
        row[f"{lbl}_all%"] = round(ah / max(1, nt) * 100.0, 1) if nt else np.nan
    m_cov, val_cov = row["main_5m%"], row.get("24_25_VAL_main%", np.nan)
    oos_cov = row.get("26_OOS_main%", np.nan)
    all_cov = row["all_5m%"]
    if row["n_tot"] == 0 or (m_cov == 0.0 and all_cov < 5.0):
        gate = "GATE0_FAIL"
    elif (pd.notna(val_cov) and val_cov < 20.0) or (pd.notna(oos_cov) and oos_cov < 20.0) or m_cov < 80.0:
        gate = "GATE0_PASS_WITH_SUB2" if all_cov >= 95.0 else "GATE0_PARTIAL_FAIL"
    else:
        gate = "GATE0_PASS"
    row["gate0_status"] = gate
    return row


def _build_3to4_pools(cj: dict[str, Any], cal_all: list[str], sfc_idx: dict[str, Any]) -> dict[str, pd.DataFrame]:
    p34 = cj["p34"]
    df34_l = p34["df34_low"].copy()
    df34_l["sc45"] = (df34_l["base_sc"] - df34_l["f_T17_to_out"] - df34_l["f_U01_pos20"] + np.where(df34_l["pos20_d0"] <= 0.50, 5.0, 0.0)).astype(float)
    df34_l["code6"] = df34_l["c6"].astype(str).str.zfill(6)
    df34_l["buy_date"] = df34_l["dt"].astype(str).str[:10]
    df34_l["is_20cm"] = False

    # Add open_pct < -5% skeleton-passed rows from cand_3to4_enriched54 with exact pos20_d0 & xq_cnt_2d
    e54 = pd.read_parquet(wc.E54_PQ)
    e54["dt"] = e54["buy_date"].astype(str).str[:10]
    e54["c6"] = e54["code"].astype(str).str.zfill(6)
    lt5 = e54[e54["open_pct"] < -0.05].copy()
    pos_map, xq_map, _ = s0b._compute_pos20_d0_and_xq(lt5, cal_all) if not lt5.empty else ({}, {}, {})
    lt5_recs = []
    for r in lt5.to_dict("records"):
        bd, c6 = r["dt"], r["c6"]
        p20, xq2 = pos_map.get((bd, c6), 0.50), xq_map.get((bd, c6), 0)
        ev = l34.score_single_3to4_v40_row({**r, "pos20_d0": p20, "xq_cnt_2d": xq2, "open_pct": 0.05})
        if not ev["passed_skeleton"]:
            continue
        sc45 = float(ev["score"] - ev["components"].get("T17", 0.0) - ev["components"].get("U01", 0.0) + (5.0 if p20 <= 0.50 else 0.0))
        if sc45 < 84.0:
            continue
        lt5_recs.append({"buy_date": bd, "sig_date": str(r["sig_date"])[:10], "code6": c6, "name": str(r["name"]), "open_pct": float(r["open_pct"]), "sc45": sc45, "score": sc45, "is_20cm": False, "src": "e54_lt_neg5"})

    # Add TF (2026-11-12..2026-12-03) low-open < 3% rows from _tmp_caches
    tf_recs = []
    tmp_dir = TF_DIR / "_tmp_caches"
    tf_sigs = json.loads((TF_DIR / "true_future_signals.json").read_text(encoding="utf-8"))
    rm = sfc_idx["row_map"]
    for d in tf_sigs:
        p = tmp_dir / f"day_{d['sig_date']}" / "3to4_premarket_cache.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        env, cands = obj.get("env", {}), obj.get("candidates", [])
        for c in cands:
            c6, bd = str(c["code"]).zfill(6), d["buy_date"]
            rc = rm.get((c6, bd))
            if rc is None or rc[0] <= 0:
                continue
            opct = rc[1] / rc[0] - 1.0
            if opct >= 0.03:
                continue
            ev = l34.score_single_3to4_v40_row({**c, **env, "open_pct": 0.05, "buyable_open": True, "is_top1_3b_open": True, "plate_fb_ho_cnt": 0, "plate_fb_yz_cnt": 0, "plate_peers_open_avg": 0.0})
            if not ev["passed_skeleton"]:
                continue
            p20 = float(c.get("pos20_d0", 0.50))
            sc45 = float(ev["score"] - ev["components"].get("T17", 0.0) - ev["components"].get("U01", 0.0) + (5.0 if p20 <= 0.50 else 0.0))
            if sc45 >= 84.0:
                tf_recs.append({"buy_date": bd, "sig_date": d["sig_date"], "code6": c6, "name": str(c.get("name", c6)), "open_pct": opct, "sc45": sc45, "score": sc45, "is_20cm": False, "src": "tf_low"})

    base_lo = df34_l[["buy_date", "sig_date", "code6", "name", "open_pct", "sc45", "is_20cm"]].copy()
    base_lo["score"] = base_lo["sc45"]
    base_lo["src"] = "df34_low"
    all_lo = pd.concat([base_lo, pd.DataFrame(lt5_recs), pd.DataFrame(tf_recs)], ignore_index=True).drop_duplicates(["buy_date", "code6"], keep="first").reset_index(drop=True)

    # Missed 10:30 trigger narrow candidates ([3.0%, 9.2%], sc45 >= 90, ~can_buy)
    tc65 = p34["trig_cache"][0.065].copy()
    tc65["sc45"] = (tc65["base_sc"] - tc65["f_T17_to_out"] - tc65["f_U01_pos20"] + np.where(tc65["pos20_d0"] <= 0.50, 5.0, 0.0)).astype(float)
    ms = tc65[(~tc65["can_buy"].astype(bool)) & (tc65["sc45"] >= 90.0)].copy()
    ms_df = pd.DataFrame({"buy_date": ms["dt"].astype(str).str[:10], "sig_date": ms["sig_date"].astype(str).str[:10], "code6": ms["c6"].astype(str).str.zfill(6), "name": ms["name"].astype(str), "open_pct": ms["open_pct"].astype(float), "sc45": ms["sc45"].astype(float), "score": ms["sc45"].astype(float), "is_20cm": False, "src": "narrow_miss1030"}).reset_index(drop=True)

    return {
        "L1_s3to4_low_sc90": all_lo[all_lo["sc45"] >= 90.0].copy().reset_index(drop=True),
        "L1b_s3to4_low_sc84_89": all_lo[(all_lo["sc45"] >= 84.0) & (all_lo["sc45"] < 90.0)].copy().reset_index(drop=True),
        "L1c_s3to4_miss1030": ms_df,
    }


def _build_other_10cm_pools(cj: dict[str, Any]) -> dict[str, pd.DataFrame]:
    pools: dict[str, pd.DataFrame] = {}
    # s_high non-0925
    hv = cj["sh_hv"].copy()
    veto = (
        hv["s_reg"].fillna(False) | hv["tox"].fillna(False)
        | (hv["ex_reg5"].fillna(0) >= 2) | (hv["lh1"].fillna(0) >= 3)
        | hv["us_drop_veto"].fillna(False) | hv["early_launch_veto"].fillna(False)
        | (hv["d1_to"] > 35.0) | hv["zdjk_active"].fillna(False) | (hv["reg_letter_10d"].fillna(0) > 0)
    )
    hvc = hv[hv["sim_ok"].fillna(False) & (~veto)].copy()
    sh_neg = hvc[(hvc["op2"] >= -0.065) & (hvc["op2"] < 0.0) & (hvc["base_v51"] >= 80.0)].copy()
    pools["L2a_shigh_op2neg_sc80"] = pd.DataFrame({"buy_date": sh_neg["buy_date"].astype(str).str[:10], "sig_date": sh_neg["d1"].astype(str).str[:10], "code6": sh_neg["code"].astype(str).str.zfill(6), "name": sh_neg["name"].astype(str), "open_pct": sh_neg["op2"].astype(float), "score": sh_neg["base_v51"].astype(float), "is_20cm": False, "orig_untrig": sh_neg["is_untrig"].fillna(False).astype(bool)}).reset_index(drop=True)
    sh_neg_ut = sh_neg[sh_neg["is_untrig"].fillna(False)].copy()
    pools["L2b_shigh_op2neg_untrig"] = pools["L2a_shigh_op2neg_sc80"][pools["L2a_shigh_op2neg_sc80"]["orig_untrig"]].copy().reset_index(drop=True)
    sh_out = hvc[((hvc["op2"] < -0.065) | (hvc["op2"] > 0.045)) & (hvc["base_v51"] >= 80.0)].copy()
    pools["L2c_shigh_outband"] = pd.DataFrame({"buy_date": sh_out["buy_date"].astype(str).str[:10], "sig_date": sh_out["d1"].astype(str).str[:10], "code6": sh_out["code"].astype(str).str.zfill(6), "name": sh_out["name"].astype(str), "open_pct": sh_out["op2"].astype(float), "score": sh_out["base_v51"].astype(float), "is_20cm": False}).reset_index(drop=True)

    # s_4to5 outside [2%, 7.5%]
    p45 = cj["p45"].copy()
    sc45_0 = (p45["base_sc"] - (p45["f45_lhb_lh3"] + p45["f45_left_obc_turn"] + 0.5 * p45["f45_lhb_quant_sell"])).to_numpy(float)
    m45 = (~p45["in_base_pool"].fillna(False)) & p45["core_gate"].fillna(True) & (sc45_0 >= 114.0)
    s45 = p45.loc[m45].copy()
    pools["L3_s4to5_out_sc114"] = pd.DataFrame({"buy_date": s45["dt"].astype(str).str[:10], "sig_date": "", "code6": s45["c6"].astype(str).str.zfill(6), "name": s45["name"].astype(str), "open_pct": s45["open_pct"].astype(float), "score": sc45_0[m45], "is_20cm": False}).reset_index(drop=True)

    # s_2to3 outside [-6.5%, +2.5%]
    p23h = cj["p23"]["df_h"].copy()
    m23h = p23h["pass_l123"].fillna(False) & p23h["bmask"].fillna(True) & (~p23h["prev_is_yizi"].fillna(False)) & (~p23h["has_tox_90d"].fillna(False)) & (~p23h["has_reg_10d"].fillna(False)) & ((p23h["open_pct"] < -0.065) | (p23h["open_pct"] > 0.025)) & (p23h["base_sc"] >= 80.0)
    s23h = pd.DataFrame({"buy_date": p23h.loc[m23h, "buy_date"].astype(str).str[:10], "sig_date": p23h.loc[m23h, "sig_date"].astype(str).str[:10], "code6": p23h.loc[m23h, "code"].astype(str).str[:6].str.zfill(6), "name": p23h.loc[m23h, "name"].astype(str), "open_pct": p23h.loc[m23h, "open_pct"].astype(float), "score": p23h.loc[m23h, "base_sc"].astype(float), "is_20cm": False})
    p23t = cj["p23"]["df_tf"].copy()
    m23t = p23t["core_gate"].fillna(True) & ((p23t["open_pct"] < -0.065) | (p23t["open_pct"] > 0.025)) & (p23t["base_sc"] >= 80.0)
    s23t = pd.DataFrame({"buy_date": p23t.loc[m23t, "dt"].astype(str).str[:10], "sig_date": p23t.loc[m23t, "sig_date"].astype(str).str[:10], "code6": p23t.loc[m23t, "c6"].astype(str).str.zfill(6), "name": p23t.loc[m23t, "name"].astype(str), "open_pct": p23t.loc[m23t, "open_pct"].astype(float), "score": p23t.loc[m23t, "base_sc"].astype(float), "is_20cm": False})
    pools["L4_s2to3_out_sc80"] = pd.concat([s23h, s23t], ignore_index=True).drop_duplicates(["buy_date", "code6"]).reset_index(drop=True)

    # s_1to2 purifier_ok & prior >= 45 & open_ret < 2.2%
    d12h, d12t = cj["d12"]["df_h"], cj["d12"]["df_tf"]
    pur_h = d12h["common_ok"] & d12h["pass_l1"] & d12h["pass_l2"] & d12h["pass_l3"] & d12h["pass_nd"] & d12h["pass_ac"] & (d12h["d1_seal_tightness"] >= 37.0)
    m12h = pur_h & (d12h["sp_v"] >= 45.0) & (d12h["d2_o_pct"] < 0.022)
    m12t = d12t["purifier_ok"].fillna(False) & (d12t["sp_kpl"] >= 45.0) & (d12t["open_pct"] < 0.022)
    s12h = pd.DataFrame({"buy_date": d12h.loc[m12h, "d2_dt"].astype(str).str[:10], "sig_date": d12h.loc[m12h, "dt_str"].astype(str).str[:10], "code6": d12h.loc[m12h, "c6"].astype(str).str.zfill(6), "name": d12h.loc[m12h, "name"].astype(str), "open_pct": d12h.loc[m12h, "d2_o_pct"].astype(float), "score": d12h.loc[m12h, "score_active"].astype(float), "is_20cm": False})
    s12t = pd.DataFrame({"buy_date": d12t.loc[m12t, "dt"].astype(str).str[:10], "sig_date": d12t.loc[m12t, "sig_date"].astype(str).str[:10], "code6": d12t.loc[m12t, "c6"].astype(str).str.zfill(6), "name": d12t.loc[m12t, "name"].astype(str), "open_pct": d12t.loc[m12t, "open_pct"].astype(float), "score": d12t.loc[m12t, "sc_kpl"].astype(float), "is_20cm": False})
    s12_all = pd.concat([s12h, s12t], ignore_index=True).drop_duplicates(["buy_date", "code6"]).reset_index(drop=True)
    pools["L5a_s1to2_lowopen_all"] = s12_all
    pools["L5b_s1to2_lowopen_sc270"] = s12_all[s12_all["score"] >= 270.0].copy().reset_index(drop=True)
    return pools


def _build_20cm_pools() -> dict[str, pd.DataFrame]:
    p20 = pd.read_parquet(wc.P20_ENRICHED_PQ)
    _, _, sz_map = u31d.load_benchmarks("2026-12-10")
    v11 = u31d.compute_v11_factors_and_score(p20, sz_map)
    m4 = (
        p20["prev_is_zt"].fillna(False) & (~p20["prev_is_yizi"].fillna(False))
        & (p20["prev_streak"] == 1) & (~p20["is_st"].fillna(False)) & (~p20["prev_is_st"].fillna(False))
        & (~p20["is_yizi_open"].fillna(False)) & (p20["prev_listed_days"].fillna(0) >= 60)
        & (~p20["prev_zdjk_active"].fillna(False)) & (p20["prev_reg_letter_10d"].fillna(0) == 0)
        & (~p20["prev_tox_90d"].fillna(False)) & (p20["open_ret"] > -0.03) & (v11["v11_score"] >= 70.0)
    )
    l4_df = pd.DataFrame({"buy_date": p20.loc[m4, "dt"].astype(str).str[:10], "sig_date": p20.loc[m4, "prev_dt"].astype(str).str[:10], "code6": p20.loc[m4, "c6"].astype(str).str.zfill(6), "name": p20.loc[m4, "name"].astype(str), "open_pct": p20.loc[m4, "open_ret"].astype(float), "score": v11.loc[m4, "v11_score"].astype(float), "is_20cm": True}).drop_duplicates(["buy_date", "code6"]).reset_index(drop=True)

    p7c = pickle.load(open(wc.P7C_CACHE_PKL, "rb"))
    l1 = p7c["l1"]
    m1_base = (l1["old_elig_a"].fillna(False) | l1["old_elig_b"].fillna(False)) & (l1["open_ret"] > -0.03) & (~l1["is_yizi_open"].fillna(False)) & (~l1["reg_pre"].fillna(False)) & (~l1["tox_pre"].fillna(False))
    l1_all = pd.DataFrame({"buy_date": l1.loc[m1_base, "dt"].astype(str).str[:10], "sig_date": l1.loc[m1_base, "prev_dt"].astype(str).str[:10], "code6": l1.loc[m1_base, "c6"].astype(str).str.zfill(6), "name": l1.loc[m1_base, "name"].astype(str), "open_pct": l1.loc[m1_base, "open_ret"].astype(float), "score": l1.loc[m1_base, "old_score_uni"].astype(float), "is_20cm": True})
    l1_sc70 = l1_all[l1_all["score"] >= 70.0].drop_duplicates(["buy_date", "code6"]).reset_index(drop=True)
    l1_sc60 = l1_all[l1_all["score"] >= 60.0].drop_duplicates(["buy_date", "code6"]).reset_index(drop=True)
    return {"L6_20cm_L4_hiopen_sc70": l4_df, "L7a_20cm_L1_hiopen_sc70": l1_sc70, "L7b_20cm_L1_hiopen_sc60": l1_sc60}


def main() -> None:
    print("[Step 1] Loading SFC + Benchmark + Cache Joint...", flush=True)
    raw = wc.load_sfc_and_bench()
    sfc_idx = wc.build_sfc_index(raw)
    cj = pickle.load(open(wc.CACHE_JOINT_PKL, "rb"))

    pools: dict[str, pd.DataFrame] = {}
    pools.update(_build_3to4_pools(cj, sfc_idx["cal_all"], sfc_idx))
    pools.update(_build_other_10cm_pools(cj))
    pools.update(_build_20cm_pools())

    # Batch PIT A1..A4 lookup on all pooled (sig_date, code6)
    d2i_cal = {d: i for i, d in enumerate(sfc_idx["cal_all"])}
    pairs = []
    for df in pools.values():
        for r in df.itertuples(index=False):
            sd = str(r.sig_date)[:10]
            if not sd or not sd[:4].isdigit():
                bi = d2i_cal.get(str(r.buy_date)[:10], -1)
                sd = sfc_idx["cal_all"][bi - 1] if bi > 0 else ""
            if sd:
                pairs.append((sd, str(r.code6).zfill(6)))
    abn_map, _ = abn.compute_abn_map(pairs, cj["zd_df"])
    for k in list(pools.keys()):
        pools[k] = _attach_sfc_and_a4(pools[k], sfc_idx, abn_map)

    need_c6 = {str(r.code6).zfill(6) for df in pools.values() for r in df.itertuples(index=False)}
    store = wc.load_5m_store(sfc_idx["open_map"], need_c6=need_c6)
    bars_main = store["main"]
    bars_all = {**bars_main, **store["sub2"], **store["p20"]}
    print("  5m audit:", store["audit"], flush=True)

    descs = {
        "L1_s3to4_low_sc90": "s_3to4 sc45>=90 & open_ret<3.0% ([-10%,+3%)+TF)",
        "L1b_s3to4_low_sc84_89": "s_3to4 sc45 in [84,90) & open_ret<3.0%",
        "L1c_s3to4_miss1030": "s_3to4 sc45>=90 & open [3%,9.2%] missed 10:30 +6.5%",
        "L2a_shigh_op2neg_sc80": "s_high base>=80 & op2 in [-6.5%,0%) (MAIN=51%,+sub2=100%)",
        "L2b_shigh_op2neg_untrig": "s_high op2 in [-6.5%,0%) & orig 1.015 untrig",
        "L2c_shigh_outband": "s_high base>=80 & op2<-6.5% or >4.5%",
        "L3_s4to5_out_sc114": "s_4to5 sc45>=114 & open outside [2%,7.5%]",
        "L4_s2to3_out_sc80": "s_2to3 sc>=80 & open outside [-6.5%,2.5%]",
        "L5a_s1to2_lowopen_all": "s_1to2 purifier_ok & sp>=45 & open<2.2%",
        "L5b_s1to2_lowopen_sc270": "s_1to2 purifier_ok & sp>=45 & sc>=270 & open<2.2%",
        "L6_20cm_L4_hiopen_sc70": "20cm L4 v11_sc>=70 & open>-3%",
        "L7a_20cm_L1_hiopen_sc70": "20cm L1 old_sc>=70 & open>-3%",
        "L7b_20cm_L1_hiopen_sc60": "20cm L1 old_sc>=60 & open>-3%",
    }
    cov_rows = [_split_cov_row(k, descs.get(k, k), pools[k], bars_main, bars_all) for k in pools]
    cov_df = pd.DataFrame(cov_rows)
    cov_df.to_csv(wc.OUT_DIR / "gate0_coverage_audit.csv", index=False)
    print("\n=== GATE 0 5m COVERAGE MATRIX ===")
    print(cov_df[["leg", "n_tot", "main_5m_hit", "main_5m%", "all_5m%", "21_23_IS_n", "21_23_IS_main%", "24_25_VAL_n", "24_25_VAL_main%", "26_OOS_n", "26_OOS_main%", "gate0_status"]].to_string(index=False))
    pickle.dump({"pools": pools, "store_audit": store["audit"], "cov_df": cov_df}, open(wc.OUT_DIR / "pools_cache.pkl", "wb"))


if __name__ == "__main__":
    main()
