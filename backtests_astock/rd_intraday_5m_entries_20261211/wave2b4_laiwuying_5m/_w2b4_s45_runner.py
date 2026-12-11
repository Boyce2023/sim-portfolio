#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2b4_s45_runner.py — Line 2 (Factor Filter/Weight) & Line 3 (n1_open<-1% Exit Replace) runners."""
from __future__ import annotations

import sys
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import _w2b4_data as wd  # noqa: E402
import _w2b4_gate5 as wg  # noqa: E402
import _w2b4_s45_factors as wsf  # noqa: E402

if str(wd.JW_DIR) not in sys.path:
    sys.path.insert(0, str(wd.JW_DIR))
import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def _eval_s45_variant(
    tag: str, base: dict[str, Any], b2_base: pd.DataFrame, b3_base: pd.DataFrame,
    base_r2: dict[str, Any], base_r3: dict[str, Any],
    v2: pd.DataFrame, v3: pd.DataFrame,
    rk2: Callable, rk3: Callable,
) -> dict[str, Any]:
    rp = base["raw_pit"]
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])
    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")
    lk2 = jwe._strip_luck_joint(base["assets"], b2_base, base_r2["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3_base, base_r3["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    m2_120, _ = wg._calc_120bps_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = wg._calc_120bps_nav(r3, "2025-02-13", "2026-12-03")
    o26_120, _ = wg._calc_120bps_nav(r3, "2026-01-01", "2026-12-03")
    return {
        "tag": tag,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_mdd%": m2["mdd%"],
        "m2_stCasc": lk2["stripCasc_80x"], "m2_stTop1": lk2["stripTop1_80x"], "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"],
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_mdd%": m3["mdd%"],
        "m3_stCasc": lk3["stripCasc_80x"], "m3_stTop1": lk3["stripTop1_80x"], "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"],
        "o26_n": m26["n"], "o26_wr%": m26["wr%"], "o26_80x": m26["nav_80x"], "o26_120x": o26_120, "o26_mdd%": m26["mdd%"],
    }


def _bucket_stats(df: pd.DataFrame, group_name: str, mask_dict: dict[str, pd.Series]) -> list[dict[str, Any]]:
    rows = []
    for b_lbl, mk in mask_dict.items():
        sub = df[mk]
        n = len(sub)
        r = sub["net_ret"].to_numpy(float) if n else np.zeros(0)
        rows.append({
            "group": group_name, "bucket": b_lbl, "n": int(n),
            "wr%": round(float((r > 0).mean() * 100.0), 1) if n else np.nan,
            "avg80%": round(float(r.mean() * 100.0), 2) if n else np.nan,
            "med80%": round(float(np.median(r) * 100.0), 2) if n else np.nan,
            "bl7%": round(float((r < -0.07).mean() * 100.0), 1) if n else np.nan,
        })
    return rows


def run_line2_and_line3(
    base: dict[str, Any], b2_nar: pd.DataFrame, b3_nar: pd.DataFrame,
    base_r2: dict[str, Any], base_r3: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    bh_bl = pd.concat([base["b_h80"], base["b_l80"]], ignore_index=True)
    all_codes = set(
        pd.concat([b2_nar["code6"], b3_nar["code6"], bh_bl["code6"]]).astype(str).str.zfill(6)
    )
    all_codes = {c for c in all_codes if len(c) == 6 and c.isdigit()}
    feat_df, stk = wsf.load_s45_pit_features(all_codes)

    b2_f = wsf.attach_pit_to_s45(b2_nar, feat_df, stk)
    b3_f = wsf.attach_pit_to_s45(b3_nar, feat_df, stk)
    bh_bl_f = wsf.attach_pit_to_s45(bh_bl, feat_df, stk)

    # 1. Trade-level single-factor bucket diagnostics on 1,015 bh+bl and 1,051 List1_5
    bucket_rows = []
    for ds_name, df_all in [("S45_1015_bhbl", bh_bl_f), ("S45_1051_List1_5", pd.concat([b2_f, b3_f], ignore_index=True))]:
        t = df_all[(~df_all["is_untrig"].fillna(False)) & (df_all["sid"] != "s_fangong")].copy()
        r20 = t["t1_ret20_pct_rk"]
        ar1 = t["t1_amt_ratio_20d"]
        ar2 = t["t2_amt_ratio_20d"]
        yz = t["t1_lhb_youzi_net_yi"]
        ls = t["t1_lhb_lasa_buy_pct"]
        lb = t["t1_lhb_listed"].fillna(False)
        for sub_nm, sub_m in [
            ("ALL", pd.Series(True, index=t.index)),
            ("s_1to2", t["sid"] == "s_1to2"),
            ("s_2to3", t["sid"] == "s_2to3"),
            ("s_3to4", t["sid"] == "s_3to4"),
            ("20cm_All", t["sid"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_duli_20cm"])),
        ]:
            ts = t[sub_m]
            r20s, ar1s, ar2s, yzs, lss, lbs = r20[sub_m], ar1[sub_m], ar2[sub_m], yz[sub_m], ls[sub_m], lb[sub_m]
            bucket_rows.extend(_bucket_stats(ts, f"{ds_name}|{sub_nm}|F1_ret20rk", {
                "<0.80": r20s < 0.80, "0.80-0.90": r20s.between(0.80, 0.90, inclusive="left"),
                "0.90-0.95": r20s.between(0.90, 0.95, inclusive="left"), "0.95-0.98": r20s.between(0.95, 0.98, inclusive="left"),
                "0.98-0.995": r20s.between(0.98, 0.995, inclusive="left"), ">=0.995": r20s >= 0.995,
            }))
            bucket_rows.extend(_bucket_stats(ts, f"{ds_name}|{sub_nm}|F2_vol", {
                "Shrink(ar1<1.2)": ar1s < 1.2, "Mod(1.2-1.5)": ar1s.between(1.2, 1.5, inclusive="left"),
                "FirstSurge(>=1.5,t2<1.2)": (ar1s >= 1.5) & (ar2s < 1.2),
                "ContVol_Mod(1.5-3,t2>=1.2)": ar1s.between(1.5, 3.0, inclusive="left") & (ar2s >= 1.2),
                "ContVol_Hi(>=3,t2>=1.2)": (ar1s >= 3.0) & (ar2s >= 1.2),
            }))
            bucket_rows.extend(_bucket_stats(ts, f"{ds_name}|{sub_nm}|F3_youzi", {
                "NotListed": ~lbs, "Listed_YZ<=0": lbs & (yzs.fillna(0.0) <= 0.0),
                "Listed_YZ>0": lbs & (yzs.fillna(-999.0) > 0.0),
                "YZ>=0.3yi": lbs & (yzs.fillna(-999.0) >= 0.3),
                "Lasa>=30%": lbs & (lss.fillna(-1.0) >= 30.0),
            }))

    # 2. Portfolio-level S4.5 filtering & weighting (List1_5)
    rk2_base = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3_base = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")

    def _keep(df: pd.DataFrame, drop_cond: pd.Series) -> pd.DataFrame:
        # Keep s_fangong and untriggered slots untouched; only filter single-stock triggered candidates where condition known
        m_drop = (~df["is_untrig"].fillna(False)) & (df["sid"] != "s_fangong") & drop_cond.fillna(False)
        return df.loc[~m_drop].copy().reset_index(drop=True)

    is20 = lambda d: d["sid"].isin(["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_duli_20cm"])
    filter_specs = [
        ("00_S45_BASE", lambda d: pd.Series(False, index=d.index)),
        ("F1a_Drop_Ret20_lt85", lambda d: d["t1_ret20_pct_rk"] < 0.85),
        ("F1b_Drop_Ret20_lt90", lambda d: d["t1_ret20_pct_rk"] < 0.90),
        ("F1c_Drop_Ret20_ge995", lambda d: d["t1_ret20_pct_rk"] >= 0.995),
        ("F1d_1to2_Ret20_ge90", lambda d: (d["sid"] == "s_1to2") & (d["t1_ret20_pct_rk"] < 0.90)),
        ("F1e_20cm_Ret20_ge95", lambda d: is20(d) & (d["t1_ret20_pct_rk"] < 0.95)),
        ("F2a_Req_ContVol_All", lambda d: ~d["t1_cont_vol"].fillna(False)),
        ("F2b_Drop_AR_ge4", lambda d: d["t1_amt_ratio_20d"] >= 4.0),
        ("F2c_Drop_AR_lt12", lambda d: d["t1_amt_ratio_20d"] < 1.2),
        ("F2d_20cm_ContVol", lambda d: is20(d) & (~d["t1_cont_vol"].fillna(False))),
        ("F3a_Drop_YouziNeg", lambda d: d["t1_lhb_listed"].fillna(False) & (d["t1_lhb_youzi_net_yi"] < 0.0)),
        ("F3b_Only_YouziPos", lambda d: ~(d["t1_lhb_youzi_net_yi"].fillna(-999.0) > 0.0)),
        ("F3c_Drop_Lasa30", lambda d: d["t1_lhb_listed"].fillna(False) & (d["t1_lhb_lasa_buy_pct"] >= 30.0)),
    ]

    l2_rows = []
    for tag, fn in filter_specs:
        v2, v3 = _keep(b2_f, fn(b2_f)), _keep(b3_f, fn(b3_f))
        l2_rows.append(_eval_s45_variant(tag, base, b2_nar, b3_nar, base_r2, base_r3, v2, v3, rk2_base, rk3_base))

    def _make_intra_rk(base_rk: Callable, mode: str) -> Callable:
        def _rk(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
            k = base_rk(r, dt, m)  # (is_w, grp, phase, base_mid, -sc, bh, tie_last)
            if mode == "ret20_hi":
                v = -float(r["t1_ret20_pct_rk"]) if pd.notna(r.get("t1_ret20_pct_rk")) else 0.0
            elif mode == "ret20_lo":
                v = float(r["t1_ret20_pct_rk"]) if pd.notna(r.get("t1_ret20_pct_rk")) else 1.0
            elif mode == "contvol":
                cv = 0 if bool(r.get("t1_cont_vol", False)) else 1
                ar = -float(r["t1_amt_ratio_20d"]) if pd.notna(r.get("t1_amt_ratio_20d")) else 0.0
                return k[:4] + (cv, ar) + k[4:]
            elif mode == "youzi_pos":
                yz_v = float(r["t1_lhb_youzi_net_yi"]) if pd.notna(r.get("t1_lhb_youzi_net_yi")) else 0.0
                yp = 0 if yz_v > 0 else 1
                return k[:4] + (yp, -yz_v) + k[4:]
            else:
                v = 0.0
            return k[:4] + (v,) + k[4:]
        return _rk

    for tag, md in [
        ("W1a_IntraRank_Ret20Hi", "ret20_hi"), ("W1b_IntraRank_Ret20Lo", "ret20_lo"),
        ("W2a_IntraRank_ContVol", "contvol"), ("W3a_IntraRank_YouziPos", "youzi_pos"),
    ]:
        l2_rows.append(_eval_s45_variant(
            tag, base, b2_nar, b3_nar, base_r2, base_r3, b2_f, b3_f,
            _make_intra_rk(rk2_base, md), _make_intra_rk(rk3_base, md),
        ))

    # 3. Line 3: Exit rule replacement (n1_open < -1% fast cut on non-ZT S4.5 trades)
    l3_trade_rows = []
    for ds_name, df_all in [("S45_1015_bhbl", bh_bl_f), ("S45_1051_List1_5", pd.concat([b2_f, b3_f], ignore_index=True))]:
        t = df_all[(~df_all["is_untrig"].fillna(False)) & (df_all["sid"] != "s_fangong") & df_all["cut_ret80"].notna()].copy()
        nz = t[~t["is_zt"].fillna(True)]
        cut_cand = nz[nz["n1_open_ret"] < -0.01].copy()
        cut_cand["already_0925"] = (cut_cand["exit_hhmm"].astype(int) <= 925) & (cut_cand["cut_ed"].astype(str) == cut_cand["exit_date"].astype(str).str[:10])
        cut_cand["delta_pp"] = (cut_cand["cut_ret80"] - cut_cand["net_ret"]) * 100.0
        for lbl, grp in [("ALL_NonZT_N1LtM1", cut_cand), ("Only_Non0925_Legs", cut_cand[~cut_cand["already_0925"]])] + [(str(s), g) for s, g in cut_cand.groupby("sid")]:
            n = len(grp)
            if n == 0:
                continue
            d = grp["delta_pp"].to_numpy(float)
            sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
            tstat = float(np.mean(d) / (sd / np.sqrt(n))) if (n > 1 and sd > 1e-12) else 0.0
            l3_trade_rows.append({
                "dataset": ds_name, "leg": lbl, "n_cut": int(n),
                "already_0925": int(grp["already_0925"].sum()),
                "orig_avg80%": round(float(grp["net_ret"].mean() * 100.0), 2),
                "cut_avg80%": round(float(grp["cut_ret80"].mean() * 100.0), 2),
                "delta_pp": round(float(np.mean(d)), 3),
                "win_switch%": round(float((d > 0).mean() * 100.0), 1),
                "paired_t": round(tstat, 2),
                "dt_carry_cnt": int(grp["cut_dt_carry"].sum()),
            })

    def _apply_cut(df: pd.DataFrame, sid_set: set[str] | None, thr: float) -> pd.DataFrame:
        out = df.copy()
        m_c = (
            (~out["is_untrig"].fillna(False))
            & (out["sid"] != "s_fangong")
            & (~out["is_zt"].fillna(True))
            & (out["n1_open_ret"] < thr)
            & out["cut_ret80"].notna()
            & (~((out["exit_hhmm"].astype(int) <= 925) & (out["cut_ed"].astype(str) == out["exit_date"].astype(str).str[:10])))
        )
        if sid_set is not None:
            m_c &= out["sid"].isin(sid_set)
        idxs = out.index[m_c]
        out.loc[idxs, "net_ret"] = out.loc[idxs, "cut_ret80"].astype(float)
        out.loc[idxs, "exit_date"] = out.loc[idxs, "cut_ed"].astype(str)
        out.loc[idxs, "exit_hhmm"] = out.loc[idxs, "cut_eh"].astype(int)
        out.loc[idxs, "mtm_pairs_json"] = out.loc[idxs, "cut_mtm"].astype(str)
        return out

    s20_all = {"s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_duli_20cm"}
    l3_port_rows = [l2_rows[0]]
    for tag, sids, thr in [
        ("X_Cut_All_Non0925_m1", None, -0.01),
        ("X_Cut_20cm_All_m1", s20_all, -0.01),
        ("X_Cut_20cm_L4_m1", {"s_20cm_l4_v11"}, -0.01),
        ("X_Cut_20cm_L2_m1", {"s_20cm_l2_inst"}, -0.01),
        ("X_Cut_2to3_m1", {"s_2to3"}, -0.01),
        ("X_Cut_SHigh_m1", {"s_high"}, -0.01),
        ("X_Cut_20cm_All_m2", s20_all, -0.02),
        ("X_Cut_20cm_All_m3", s20_all, -0.03),
    ]:
        v2, v3 = _apply_cut(b2_f, sids, thr), _apply_cut(b3_f, sids, thr)
        l3_port_rows.append(_eval_s45_variant(tag, base, b2_nar, b3_nar, base_r2, base_r3, v2, v3, rk2_base, rk3_base))

    return {
        "buckets": pd.DataFrame(bucket_rows),
        "line2_port": pd.DataFrame(l2_rows),
        "line3_trades": pd.DataFrame(l3_trade_rows),
        "line3_port": pd.DataFrame(l3_port_rows),
    }
