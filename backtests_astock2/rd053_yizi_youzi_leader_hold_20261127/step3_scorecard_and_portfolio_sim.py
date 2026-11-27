"""RD053 Step 3: Bidirectional Yizi-Leader Scorecard, Outlier Robustness, V20/V21/V22 Portfolio Sim & 2024-12-31 Truncation Proof."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_memory_pool(pa.system_memory_pool())

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/rd053_yizi_youzi_leader_hold_20261127")
sys.path.insert(0, str(OUT_DIR))
import _rd053_sim_lib as lib  # noqa: E402
import _audit_utils as au  # noqa: E402
import _p5_engine as p5  # noqa: E402
import _rd049_common as r49  # noqa: E402
import _v22_engine as v22  # noqa: E402

MB_CONSEC = {"1to2", "2to3", "3to4", "4to5", "high"}


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _robust_stats(d_arr: np.ndarray) -> dict:
    """Compute Buwen-mandated outlier robustness stats: better%, median, ex-worst-1/2/3 mean, trim-2 mean."""
    n = len(d_arr)
    if n == 0:
        return {"better_pct": np.nan, "delta_mean_pp": np.nan, "delta_median_pp": np.nan,
                "delta_ex_w1_pp": np.nan, "delta_ex_w2_pp": np.nan, "delta_ex_w3_pp": np.nan, "delta_trim2_pp": np.nan}
    s = np.sort(d_arr)
    return {
        "better_pct": float(np.mean(s > 1e-8) * 100.0),
        "delta_mean_pp": float(np.mean(s)),
        "delta_median_pp": float(np.median(s)),
        "delta_ex_w1_pp": float(np.mean(s[1:])) if n > 1 else np.nan,
        "delta_ex_w2_pp": float(np.mean(s[2:])) if n > 2 else np.nan,
        "delta_ex_w3_pp": float(np.mean(s[3:])) if n > 3 else np.nan,
        "delta_trim2_pp": float(np.mean(s[2:-2])) if n >= 5 else np.nan,
    }


def run_outlier_robustness_all_rules(hd: pd.DataFrame, crk: pd.DataFrame, trigs: dict) -> pd.DataFrame:
    """Audit EVERY Dir1 + Dir2 (09:25 & strictly-early 5m) rule with median, better%, ex-worst-1/2/3 & trim-2."""
    rows = []
    tr_ex = hd[["key", "exit_hhmm"]].drop_duplicates("key")
    c = crk.merge(tr_ex, on="key", how="left")
    c["is_early"] = (c["hold_d"] < c["exit_date"]) | ((c["hold_d"] == c["exit_date"]) & (c["t_sell"] < c["exit_hhmm"]))

    def _emit_series(rule_nm: str, df_ev: pd.DataFrame, orig_col: str, new_col: str):
        for pname, pm in [("OFFICIAL_1195", df_ev["is_pass_official"] == 1), ("BUYABLE_ALL", df_ev["key"].notna())]:
            sp = df_ev[pm]
            sgs = [("ALL7", sp["strategy"].notna()), ("EX_PRY", sp["strategy"] != "pry"), ("MB_CONSEC", sp["strategy"].isin(MB_CONSEC))]
            for st in ["1to2", "2to3", "3to4", "4to5", "high", "pry", "20cm"]:
                sgs.append((st, sp["strategy"] == st))
            for snm, sm in sgs:
                gs = sp[sm]
                if len(gs) == 0:
                    continue
                for wnm, wm in [("FULL", gs["buy_date"].notna()), ("IS_le24", gs["buy_date"] <= "2024-12-31"), ("OOS_2526", gs["buy_date"] >= "2025-01-01"), ("Y2026", gs["buy_date"] >= "2026-01-01")]:
                    sub = gs[wm]
                    if len(sub) == 0:
                        continue
                    d = ((sub[new_col] - sub[orig_col]) * 100.0).to_numpy(float)
                    st_d = _robust_stats(d)
                    rows.append({
                        "rule": rule_nm, "pool": pname, "strategy": snm, "window": wnm,
                        "n_mod": len(sub), "n_days": int(sub["buy_date"].nunique()),
                        "orig_mean_pct": float(sub[orig_col].mean() * 100.0),
                        "new_mean_pct": float(sub[new_col].mean() * 100.0),
                        **st_d,
                        "worst1_pp": float(np.min(d)), "best1_pp": float(np.max(d)),
                    })

    # Dir 1 rules
    tp1 = hd[(hd["hold_offset"] == 1) & (hd["exit_date"] == hd["hold_d"]) & (hd["exit_hhmm"] <= 1035)]
    _emit_series("D1_CYZ_A_Delay0925_to_T1Cls", tp1[tp1["cyz_state_0925"] == "A_YIZI_OPEN"], "net_ret_030", "my_ret_cls_030")
    _emit_series("D1_CYZ_A34_Delay0925_to_T1Cls", trigs["d1"], "orig_net_ret_030", "new_net_ret_030")
    _emit_series("D1_CYZ_A5p_Delay0925_to_T1Cls", tp1[(tp1["cyz_state_0925"] == "A_YIZI_OPEN") & (tp1["cyz_streak_d1"] >= 5)], "net_ret_030", "my_ret_cls_030")
    _emit_series("D1_MYZ_A34_Delay0925_to_T1Cls", tp1[(tp1["myz_state_0925"] == "A_YIZI_OPEN") & (tp1["myz_streak_d1"].between(2, 4))], "net_ret_030", "my_ret_cls_030")

    # T+1 15:00 -> T+2 09:25 overnight extension (merge T+2 open ret)
    tp2 = hd[hd["hold_offset"] == 2][["key", "my_ret_open_030"]].rename(columns={"my_ret_open_030": "t2_open_ret_030"})
    t1_cls = hd[(hd["hold_offset"] == 1) & (hd["exit_date"] == hd["hold_d"]) & (hd["exit_hhmm"] >= 1455) & (~hd["my_is_zt"])].merge(tp2, on="key", how="inner")
    _emit_series("D1_CYZ_A_ExtT1Cls_to_T2Open", t1_cls[t1_cls["cyz_state_0925"] == "A_YIZI_OPEN"], "net_ret_030", "t2_open_ret_030")
    _emit_series("D1_MYZ_A_ExtT1Cls_to_T2Open", t1_cls[t1_cls["myz_state_0925"] == "A_YIZI_OPEN"], "net_ret_030", "t2_open_ret_030")

    # Dir 2A 09:25 auction escape rules (only trades exiting strictly after T+1 09:25 and sellable at 09:25)
    t1_esc = hd[(hd["hold_offset"] == 1) & (~hd["my_is_dt_opn"]) & ((hd["exit_date"] > hd["hold_d"]) | (hd["exit_hhmm"] > 925))]
    _emit_series("2A_T1_CYZ_C_LowNuke_ALL", t1_esc[t1_esc["cyz_state_0925"] == "C_LOW_NUKE_OPEN"], "net_ret_030", "my_ret_open_030")
    _emit_series("2A_T1_CYZ_C_LowNuke_NoKW", t1_esc[(t1_esc["cyz_state_0925"] == "C_LOW_NUKE_OPEN") & (~t1_esc["my_is_zt"]) & (t1_esc["my_open_pct"] < 3.0)], "net_ret_030", "my_ret_open_030")
    _emit_series("2A_T1_MYZ_C_LowNuke_ALL", t1_esc[t1_esc["myz_state_0925"] == "C_LOW_NUKE_OPEN"], "net_ret_030", "my_ret_open_030")
    _emit_series("2A_T1_MYZ_C_LowNuke_NoKW", t1_esc[(t1_esc["myz_state_0925"] == "C_LOW_NUKE_OPEN") & (~t1_esc["my_is_zt"]) & (t1_esc["my_open_pct"] < 3.0)], "net_ret_030", "my_ret_open_030")
    _emit_series("2A_T1_StateE_MYZ_DeadT0_NoKW", t1_esc[t1_esc["t0_myz_prev_dead_t0"] & (~t1_esc["my_is_zt"]) & (t1_esc["my_open_pct"] < 3.0)], "net_ret_030", "my_ret_open_030")
    _emit_series("2A_T1_CYZ_C_3to4_WeakOpen", trigs["nuke"], "orig_net_ret_030", "new_net_ret_030")

    # Dir 2B strictly-early 5m crack rules
    for lyr in ["cyz", "myz"]:
        for cm in ["Crack_FirstOpen", "Crack_Drop3pct", "Crack_Red"]:
            sub5 = c[(c["leader_layer"] == lyr) & (c["crack_mode"] == cm) & (c["is_early"]) & (c["sellable_5m"]) & (~c["my_zt_at_crack"])].sort_values(["hold_d", "t_sell"]).drop_duplicates("key", keep="first")
            _emit_series(f"2B_5m_{lyr.upper()}_{cm}_Early", sub5, "orig_net_ret_030", "ret_5m_030")

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "rd053_outlier_robustness_all_rules.csv", index=False)
    return df_out


def prepare_candidate_triggers(hd: pd.DataFrame, crk: pd.DataFrame, cal_5y: list[str], idx_5y: dict[str, int], px_lut: dict) -> dict:
    """Build exact per-trade trigger candidates for D1_CYZ_A34, D2_34_LowNuke, D2_5m_Red, D2_5m_Drop3."""
    hd_px_map = {(r.c6, r.hold_d): float(r.my_close) * float(r.my_adj) for r in hd[["c6", "hold_d", "my_close", "my_adj"]].dropna().itertuples(index=False)}
    by_key_days = {k: g.sort_values("hold_offset") for k, g in hd.groupby("key", sort=False)}

    tp1 = hd[(hd["hold_offset"] == 1) & (hd["exit_date"] == hd["hold_d"]) & (hd["exit_hhmm"] <= 1035)]
    d1_rows = []
    for r in tp1.itertuples(index=False):
        if r.cyz_state_0925 == "A_YIZI_OPEN" and int(r.cyz_streak_d1 or 0) in (2, 3, 4):
            new_ed, new_eh, new_ret030, dt_def = r.hold_d, 1500, float(r.my_ret_cls_030), False
            if bool(r.my_is_dt_cls):
                found = False
                gdays = by_key_days.get(r.key)
                if gdays is not None:
                    for g in gdays[gdays["hold_offset"] >= 2].itertuples(index=False):
                        if not bool(g.my_is_dt_cls) and float(g.my_close) > 0:
                            new_ed, new_eh, new_ret030, dt_def, found = g.hold_d, 1500, float(g.my_ret_cls_030), True, True
                            break
                if not found:
                    bi = idx_5y.get(r.hold_d)
                    if bi is not None:
                        for off in range(1, 10):
                            if bi + off >= len(cal_5y):
                                break
                            cand_d = cal_5y[bi + off]
                            rec = px_lut.get((r.c6, cand_d))
                            if rec is not None and not rec[3] and rec[1] > 0:
                                new_ed, new_eh = cand_d, 1500
                                new_ret030 = (rec[1] * rec[2] / float(r.buy_px_adj)) * 0.997 - 1.0
                                dt_def = True
                                break
            d1_rows.append({
                "key": r.key, "strategy": r.strategy, "is_pass_official": int(r.is_pass_official),
                "buy_date": r.buy_date, "exit_date_orig": r.exit_date, "exit_hhmm_orig": int(r.exit_hhmm),
                "decision_date": r.hold_d, "new_exit_date": new_ed, "new_exit_hhmm": new_eh,
                "orig_net_ret_030": float(r.net_ret_030), "new_net_ret_030": new_ret030,
                "buy_px_adj": float(r.buy_px_adj), "c6": r.c6, "dt_deferred": dt_def,
                "delta_030": new_ret030 - float(r.net_ret_030), "tag": f"D1_CYZ_A34_stk{int(r.cyz_streak_d1 or 0)}",
            })

    nuke_mask = (
        (hd["strategy"] == "3to4") & (hd["hold_offset"] == 1)
        & (hd["cyz_state_0925"] == "C_LOW_NUKE_OPEN") & (hd["my_open_pct"] < 0.0) & (~hd["my_is_dt_opn"])
        & ((hd["exit_date"] > hd["hold_d"]) | (hd["exit_hhmm"] > 925))
    )
    df_nuke = pd.DataFrame([{
        "key": r.key, "strategy": r.strategy, "is_pass_official": int(r.is_pass_official),
        "buy_date": r.buy_date, "exit_date_orig": r.exit_date, "exit_hhmm_orig": int(r.exit_hhmm),
        "decision_date": r.hold_d, "new_exit_date": r.hold_d, "new_exit_hhmm": 925,
        "orig_net_ret_030": float(r.net_ret_030), "new_net_ret_030": float(r.my_ret_open_030),
        "buy_px_adj": float(r.buy_px_adj), "c6": r.c6, "dt_deferred": False,
        "delta_030": float(r.my_ret_open_030) - float(r.net_ret_030), "tag": "D2_34_LowNuke",
    } for r in hd[nuke_mask].itertuples(index=False)])

    crk_m = crk.merge(hd[["key", "exit_hhmm", "buy_px_adj"]].drop_duplicates("key"), on="key", how="left")
    crk_m["is_early"] = (crk_m["hold_d"] < crk_m["exit_date"]) | ((crk_m["hold_d"] == crk_m["exit_date"]) & (crk_m["t_sell"] < crk_m["exit_hhmm"]))

    def _build_5m_df(mode: str, tag: str) -> pd.DataFrame:
        sub = crk_m[
            (crk_m["leader_layer"] == "cyz") & (crk_m["crack_mode"] == mode)
            & (crk_m["strategy"].isin(MB_CONSEC)) & (crk_m["is_early"])
            & (crk_m["sellable_5m"]) & (~crk_m["my_zt_at_crack"])
        ].sort_values(["hold_d", "t_sell"]).drop_duplicates("key", keep="first")
        return pd.DataFrame([{
            "key": r.key, "strategy": r.strategy, "is_pass_official": int(r.is_pass_official),
            "buy_date": r.buy_date, "exit_date_orig": r.exit_date, "exit_hhmm_orig": int(r.exit_hhmm),
            "decision_date": r.hold_d, "new_exit_date": r.hold_d, "new_exit_hhmm": int(r.t_sell),
            "orig_net_ret_030": float(r.orig_net_ret_030), "new_net_ret_030": float(r.ret_5m_030),
            "buy_px_adj": float(r.buy_px_adj), "c6": r.c6, "dt_deferred": False,
            "delta_030": float(r.ret_5m_030) - float(r.orig_net_ret_030), "tag": tag,
        } for r in sub.itertuples(index=False)])

    return {"d1": pd.DataFrame(d1_rows), "nuke": df_nuke, "red5m": _build_5m_df("Crack_Red", "D2_5m_CYZ_Red"), "drop3_5m": _build_5m_df("Crack_Drop3pct", "D2_5m_CYZ_Drop3"), "hd_px_map": hd_px_map}


def build_arm_overrides(arm_name: str, trigs: dict, cal_5y: list[str], idx_5y: dict[str, int], idx_wf: dict[str, int], px_lut: dict, cutoff_date: str | None = None) -> dict[str, dict]:
    df_d1, df_nuke, df_red, df_d3 = trigs["d1"], trigs["nuke"], trigs["red5m"], trigs["drop3_5m"]
    hd_px_map = trigs["hd_px_map"]

    def _fcut(df): return df if (df.empty or cutoff_date is None) else df[df["buy_date"] <= cutoff_date]
    d1, nk, r5, d3 = _fcut(df_d1), _fcut(df_nuke), _fcut(df_red), _fcut(df_d3)

    def _wf_allow(hist_df: pd.DataFrame, dec_date: str, min_n: int = 8) -> bool:
        if hist_df.empty:
            return False
        past = hist_df[(hist_df["is_pass_official"] == 1) & (hist_df["exit_date_orig"] < dec_date) & (hist_df["new_exit_date"] < dec_date)]
        if len(past) < min_n:
            return False
        d_50 = (1.0 + past["new_net_ret_030"]) * 0.995 - 1.0 - past["orig_net_ret_030"]
        return float(d_50.mean()) > 0.0

    selected: dict[str, dict] = {}
    use_d1 = arm_name in ("ARM1_PureHoldExtend", "ARM4_Bidir_Tight", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal")
    use_red = arm_name in ("ARM2_PureEscape_Tight", "ARM4_Bidir_Tight")
    use_d3 = arm_name in ("ARM3_PureEscape_Broad", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal")
    use_nk = arm_name in ("ARM3_PureEscape_Broad", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal")
    is_wf = arm_name == "ARM6_WF_Expanding_Causal"

    if use_nk and not nk.empty:
        for r in nk.itertuples(index=False):
            if not is_wf or _wf_allow(nk, r.decision_date, min_n=3):
                selected[r.key] = r._asdict()
    if use_d1 and not d1.empty:
        for r in d1.itertuples(index=False):
            if r.key not in selected and (not is_wf or _wf_allow(d1, r.decision_date, min_n=8)):
                selected[r.key] = r._asdict()
    src5 = r5 if use_red else (d3 if use_d3 else pd.DataFrame())
    if not src5.empty:
        for r in src5.itertuples(index=False):
            if is_wf and not _wf_allow(src5, r.decision_date, min_n=8):
                continue
            prev = selected.get(r.key)
            if prev is not None:
                if prev["tag"] == "D2_34_LowNuke":
                    continue
                if not ((r.new_exit_date < prev["new_exit_date"]) or (r.new_exit_date == prev["new_exit_date"] and r.new_exit_hhmm < prev["new_exit_hhmm"])):
                    continue
            selected[r.key] = r._asdict()

    out = {}
    for k, rec in selected.items():
        m5y_030, mwf_030, pjson_030 = lib.build_mtm_tuples_exact(rec["c6"], rec["buy_date"], rec["new_exit_date"], rec["buy_px_adj"], rec["new_net_ret_030"], cal_5y, idx_5y, idx_wf, px_lut, hd_px_map)
        ret050 = (1.0 + rec["new_net_ret_030"]) * (0.995 / 0.997) - 1.0
        m5y_050, mwf_050, _ = lib.build_mtm_tuples_exact(rec["c6"], rec["buy_date"], rec["new_exit_date"], rec["buy_px_adj"], ret050, cal_5y, idx_5y, idx_wf, px_lut, hd_px_map)
        rec.update({"new_net_ret_050": float(ret050), "mtm_5y_030": m5y_030, "mtm_wf_030": mwf_030, "mtm_5y_050": m5y_050, "mtm_wf_050": mwf_050, "mtm_pairs_json_030": json.dumps(pjson_030)})
        out[k] = rec
    return out


def patch_pools_and_raw45(cache_src: dict, raw_45_src: pd.DataFrame | None, overrides: dict[str, dict], slip_bps: float = 0.0):
    cache_new = dict(cache_src)
    pools_new = {}
    sf = 1.0 - slip_bps / 10000.0
    for s, df in cache_src["pools_ext"].items():
        df2 = df.copy()
        keys = df2["strategy"].astype(str) + "|" + df2["buy_date"].astype(str).str[:10] + "|" + df2["code"].astype(str).str.zfill(6)
        hit_idx = [i for i, k in enumerate(keys) if k in overrides]
        if hit_idx:
            for col in ["mtm_5y_030", "mtm_wf_030", "mtm_5y_050", "mtm_wf_050"]:
                if col in df2.columns:
                    df2[col] = df2[col].astype(object)
            ed_i, eh_i = df2.columns.get_loc("exit_date"), df2.columns.get_loc("exit_hhmm")
            r30_i, r50_i = df2.columns.get_loc("net_ret_030"), df2.columns.get_loc("net_ret_050")
            m530_i, mw30_i = df2.columns.get_loc("mtm_5y_030"), df2.columns.get_loc("mtm_wf_030")
            m550_i, mw50_i = df2.columns.get_loc("mtm_5y_050"), df2.columns.get_loc("mtm_wf_050")
            for idx_row in hit_idx:
                ov = overrides[keys.iloc[idx_row]]
                df2.iat[idx_row, ed_i] = ov["new_exit_date"]
                df2.iat[idx_row, eh_i] = ov["new_exit_hhmm"]
                df2.iat[idx_row, r30_i] = (1.0 + ov["new_net_ret_030"]) * sf - 1.0
                df2.iat[idx_row, r50_i] = (1.0 + ov["new_net_ret_050"]) * sf - 1.0
                for col_i, seg_k in [(m530_i, "mtm_5y_030"), (mw30_i, "mtm_wf_030"), (m550_i, "mtm_5y_050"), (mw50_i, "mtm_wf_050")]:
                    segs = ov[seg_k]
                    if segs and slip_bps > 0:
                        s_l = list(segs)
                        s_l[-1] = (s_l[-1][0], float(s_l[-1][1]) * sf)
                        segs = tuple(s_l)
                    df2.iat[idx_row, col_i] = segs
        pools_new[s] = df2
    cache_new["pools_ext"] = pools_new

    raw45_new = None
    if raw_45_src is not None:
        r45 = raw_45_src.copy()
        keys45 = "4to5|" + r45["buy_date"].astype(str).str[:10] + "|" + r45["code"].astype(str).str.zfill(6)
        for idx_row, k in enumerate(keys45):
            if k in overrides:
                ov = overrides[k]
                r45.loc[r45.index[idx_row], "exit_date"] = ov["new_exit_date"]
                r45.loc[r45.index[idx_row], "exit_hhmm"] = ov["new_exit_hhmm"]
                r45.loc[r45.index[idx_row], "net_ret_030"] = (1.0 + ov["new_net_ret_030"]) * sf - 1.0
                r45.loc[r45.index[idx_row], "net_ret_050"] = (1.0 + ov["new_net_ret_050"]) * sf - 1.0
                p_list = json.loads(ov["mtm_pairs_json_030"])
                if p_list and slip_bps > 0:
                    p_list[-1][1] = float(p_list[-1][1]) * sf
                r45.loc[r45.index[idx_row], "mtm_pairs_json"] = json.dumps(p_list)
        raw45_new = r45
    return cache_new, raw45_new


def run_scorecard_standalone(hd: pd.DataFrame, ov_map_light: dict[str, dict]) -> pd.DataFrame:
    rows = []
    base_tr = hd.drop_duplicates("key")[["key", "strategy", "is_pass_official", "buy_date", "net_ret_030"]].copy()
    for arm, sel in ov_map_light.items():
        if arm == "BASE":
            continue
        df = base_tr.copy()
        df["new_ret_030"] = [sel[k]["new_net_ret_030"] if k in sel else r for k, r in zip(df["key"], df["net_ret_030"])]
        df["is_mod"] = df["key"].isin(sel)
        for pname, pm in [("OFFICIAL_1195", df["is_pass_official"] == 1), ("BUYABLE_ALL", df["key"].notna())]:
            sub_p = df[pm]
            sg_list = [("ALL7", sub_p["strategy"].notna()), ("EX_PRY", sub_p["strategy"] != "pry")]
            for st in ["1to2", "2to3", "3to4", "4to5", "high", "pry", "20cm"]:
                sg_list.append((st, sub_p["strategy"] == st))
            for snm, sm in sg_list:
                gs = sub_p[sm]
                for wnm, wm in [("FULL", gs["buy_date"].notna()), ("IS_le24", gs["buy_date"] <= "2024-12-31"), ("OOS_2526", gs["buy_date"] >= "2025-01-01"), ("Y2026", gs["buy_date"] >= "2026-01-01")]:
                    gw = gs[wm]
                    mod = gw[gw["is_mod"]]
                    if len(mod) == 0:
                        continue
                    for slip in [0, 50, 100]:
                        sf = 1.0 - slip / 10000.0
                        nr_mod = (1.0 + mod["new_ret_030"]) * sf - 1.0
                        d_mod = ((nr_mod - mod["net_ret_030"]) * 100.0).to_numpy(float)
                        st_d = _robust_stats(d_mod)
                        rows.append({
                            "arm": arm, "pool": pname, "strategy": snm, "window": wnm, "slip_bps": slip,
                            "n_pool": len(gw), "n_mod": len(mod), "n_days_mod": int(mod["buy_date"].nunique()),
                            "orig_mod_pct": float(mod["net_ret_030"].mean() * 100.0),
                            "new_mod_pct": float(nr_mod.mean() * 100.0),
                            **st_d,
                            "pool_delta_pp": float(d_mod.sum() / len(gw)),
                        })
    df_sc = pd.DataFrame(rows)
    df_sc.to_csv(OUT_DIR / "rd053_scorecard_standalone.csv", index=False)
    return df_sc


def _row_from_eval(sys_name: str, table: str, arm: str, slip_bps: int, n_mod: int, mtm_diff: float, w_dict: dict, t_stat: float, p_val: float, lk_extra: dict | None = None, scis: dict | None = None) -> list[dict]:
    out = []
    for wnm in ["FULL_5Y", "IS_2123", "OOS_2426", "WF_2326", "Y2025_2026", "Y2026"]:
        d = w_dict.get(wnm, {})
        if not d:
            continue
        row = {
            "system": sys_name, "table": table, "arm": arm, "slip_bps": slip_bps, "window": wnm,
            "n_trades": int(d.get("n", 0)), "n_mod": n_mod, "mtm_diff_5y": float(mtm_diff),
            "nav": float(d.get("nav", 1.0)), "cagr_pct": float(d.get("cagr_pct", 0.0)),
            "daily_mdd_pct": float(d.get("daily_mdd_pct", 0.0)), "sharpe": float(d.get("daily_sharpe", 0.0)),
            "calmar": float(d.get("daily_calmar", 0.0)), "wr_pct": float(d.get("wr_pct", 0.0)),
            "ex_top5_nav": float(d.get("ex_top5_nav", 1.0)), "excess_csi300_pp": float(d.get("excess_csi300_pp", 0.0)),
            "t_stat_vs_base": round(t_stat, 3) if wnm == "WF_2326" else np.nan,
            "perm_p_vs_base": round(p_val, 4) if wnm == "WF_2326" else np.nan,
        }
        if lk_extra and wnm == "FULL_5Y":
            for k in ["mod_better_pct", "mod_median_delta_pp", "trade_mean_delta_pp_mod", "mod_ex_w1_pp", "mod_ex_w2_pp", "mod_ex_w3_pp", "mod_trim2_pp", "nav_ratio_all", "nav_ratio_ex_w1", "nav_ratio_ex_w2", "nav_ratio_ex_w3", "worst3_drags"]:
                row[k] = lk_extra.get(k)
        if scis and wnm in scis:
            for k, v in scis[wnm].items():
                if not isinstance(v, (dict, list)):
                    row[f"scis_{k}"] = v
        out.append(row)
    return out


def main() -> None:
    t0 = time.time()
    print(f"[Step3] Phase 1: Loading Step1/2 parquets & streaming price DB | RSS={rss_mb():.1f} MB")
    hd = pd.read_parquet(OUT_DIR / "rd053_holding_days_pit.parquet")
    crk = pd.read_parquet(OUT_DIR / "rd053_intraday_5m_crack_events.parquet")
    hd["key"] = hd["strategy"].astype(str) + "|" + hd["buy_date"].astype(str) + "|" + hd["c6"].astype(str).str.zfill(6)
    crk["key"] = crk["strategy"].astype(str) + "|" + crk["buy_date"].astype(str) + "|" + crk["c6"].astype(str).str.zfill(6)

    # Only load daily prices for candidate trigger tickers (~150 tickers) to keep RSS << 1.5 GB!
    cand_c6 = (
        set(hd.loc[(hd["hold_offset"] == 1) & (hd["exit_hhmm"] <= 1035) & (hd["cyz_state_0925"] == "A_YIZI_OPEN"), "c6"].astype(str).str.zfill(6))
        | set(hd.loc[(hd["strategy"] == "3to4") & (hd["cyz_state_0925"] == "C_LOW_NUKE_OPEN"), "c6"].astype(str).str.zfill(6))
        | set(crk.loc[(crk["leader_layer"] == "cyz") & (crk["strategy"].isin(MB_CONSEC)), "c6"].astype(str).str.zfill(6))
    )
    px_lut, cal_5y_tmp = lib.load_daily_close_adj_for_tickers(cand_c6)
    idx_5y_tmp = {d: i for i, d in enumerate(cal_5y_tmp)}
    trigs = prepare_candidate_triggers(hd, crk, cal_5y_tmp, idx_5y_tmp, px_lut)
    print(f"[Step3] Triggers: D1={len(trigs['d1'])}, Nuke34={len(trigs['nuke'])}, 5mRed={len(trigs['red5m'])}, 5mDrop3={len(trigs['drop3_5m'])} | RSS={rss_mb():.1f} MB")

    df_rob = run_outlier_robustness_all_rules(hd, crk, trigs)
    print(f"[Step3] Outlier-robustness rows={len(df_rob)}")

    # Materialize light overrides & full MTM tuples BEFORE dropping hd/crk/px_lut
    cal_wf_tmp = [d for d in cal_5y_tmp if d >= "2023-01-03"]
    idx_wf_tmp = {d: i for i, d in enumerate(cal_wf_tmp)}
    arms = ["BASE", "ARM1_PureHoldExtend", "ARM2_PureEscape_Tight", "ARM3_PureEscape_Broad", "ARM4_Bidir_Tight", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal"]
    ov_map = {a: ({} if a == "BASE" else build_arm_overrides(a, trigs, cal_5y_tmp, idx_5y_tmp, idx_wf_tmp, px_lut)) for a in arms}
    run_scorecard_standalone(hd, ov_map)

    # Also build 2024-12-31 truncated overrides BEFORE dropping px_lut
    hd_trunc = pd.read_parquet(OUT_DIR / "_trunc_holding_days_20241231.parquet")
    hd_trunc["key"] = hd_trunc["strategy"].astype(str) + "|" + hd_trunc["buy_date"].astype(str) + "|" + hd_trunc["c6"].astype(str).str.zfill(6)
    crk_trunc = crk[(crk["buy_date"] <= "2024-12-31") & (crk["hold_d"] <= "2024-12-31")].copy()
    trigs_trunc = prepare_candidate_triggers(hd_trunc, crk_trunc, cal_5y_tmp, idx_5y_tmp, px_lut)
    ovs_trunc_wf = build_arm_overrides("ARM6_WF_Expanding_Causal", trigs_trunc, cal_5y_tmp, idx_5y_tmp, idx_wf_tmp, px_lut, cutoff_date="2024-12-31")

    # Save trade diffs CSV
    pd.DataFrame([{k2: rec[k2] for k2 in ["key", "strategy", "is_pass_official", "buy_date", "c6", "tag", "exit_date_orig", "exit_hhmm_orig", "new_exit_date", "new_exit_hhmm", "dt_deferred", "orig_net_ret_030", "new_net_ret_030", "delta_030"]} for rec in ov_map["ARM5_Bidir_Broad"].values()]).to_csv(OUT_DIR / "rd053_trade_diffs.csv", index=False)

    # Free heavy DataFrames BEFORE loading V20/V21/V22 cache
    del hd, crk, hd_trunc, crk_trunc, px_lut, trigs, trigs_trunc
    gc.collect()
    pa.default_memory_pool().release_unused()

    print(f"[Step3] Phase 2: Loading V20/V21/V22 p5 raw assets | RSS={rss_mb():.1f} MB")
    raw = p5.load_p5_raw_assets()
    cache_base, c_p2, raw_4to5 = raw["cache_base"], raw["c_p2"], raw["raw_4to5"]
    cal_5y, cal_wf, bench_5y = c_p2["cal_5y"], c_p2["cal_wf"], c_p2["bench_5y"]
    assert cal_5y == cal_5y_tmp and cal_wf == cal_wf_tmp, "Calendar mismatch!"
    idx_5y = {d: i for i, d in enumerate(cal_5y)}

    sim_v20_base = v22.eng.run_bundle_sim(cache_base, r49.CFG_V20, fee_mode="030")
    sim_v21_base = v22.eng.run_bundle_sim(cache_base, r49.CFG_V21, fee_mode="030")
    mp22_base = p5.build_p5_master_pool(c_p2, raw_4to5, fee_mode="030", use_pass_top1=False)
    sim_v22_base = p5.run_priority_sim(mp22_base, au.base_engine_rank_fn(), cal_5y, allow_untrig=True)
    sim_v22_2s_base = lib.run_dual_slot_sim(mp22_base, au.base_engine_rank_fn(), cal_5y, allow_untrig=True)

    port_rows = []
    systems = [
        ("V20", cache_base, None, r49.CFG_V20, sim_v20_base),
        ("V21", cache_base, None, r49.CFG_V21, sim_v21_base),
        ("V22_7Strat", c_p2, raw_4to5, None, sim_v22_base),
    ]

    for sys_name, cache_src, r45_src, cfg_bundle, sim_base in systems:
        w_base_b1 = p5.eval_fast_windows(sim_base, c_p2)
        port_rows.extend(_row_from_eval(sys_name, "B1_Dynamic_1Slot", "BASE", 0, 0, float(sim_base["mtm_diff_5y"]), w_base_b1, 0.0, 1.0))
        port_rows.extend(_row_from_eval(sys_name, "A_Locked_Buy_1Slot", "BASE", 0, 0, float(sim_base["mtm_diff_5y"]), w_base_b1, 0.0, 1.0))
        if sys_name == "V22_7Strat":
            w_base_b2 = p5.eval_fast_windows(sim_v22_2s_base, c_p2)
            port_rows.extend(_row_from_eval(sys_name, "B2_Dynamic_2Slot", "BASE", 0, 0, 0.0, w_base_b2, 0.0, 1.0))

        for arm in arms[1:]:
            ovs = ov_map[arm]
            slip_levels = [0, 50, 100] if arm in ("ARM4_Bidir_Tight", "ARM5_Bidir_Broad", "ARM6_WF_Expanding_Causal") else [0, 50]
            for slip in slip_levels:
                lk = lib.compute_locked_buy_metrics(sim_base["trades_df"], ovs, cal_5y, cal_wf, bench_5y, slip_bps=slip)
                t_a, p_a = lib.paired_perm_p(lk["dr_wf"], sim_base["dr_wf"], n_perm=1000)
                port_rows.extend(_row_from_eval(sys_name, "A_Locked_Buy_1Slot", arm, slip, lk["n_modified"], lk["mtm_diff_5y"], lk["wins"], t_a, p_a, lk_extra=lk))

                c_mod, r45_mod = patch_pools_and_raw45(cache_src, r45_src, ovs, slip_bps=slip)
                if sys_name in ("V20", "V21"):
                    sim_dyn = v22.eng.run_bundle_sim(c_mod, cfg_bundle, fee_mode="030")
                else:
                    mp_mod = p5.build_p5_master_pool(c_mod, r45_mod, fee_mode="030", use_pass_top1=False)
                    sim_dyn = p5.run_priority_sim(mp_mod, au.base_engine_rank_fn(), cal_5y, allow_untrig=True)
                    if slip in (0, 50):
                        sim_2s = lib.run_dual_slot_sim(mp_mod, au.base_engine_rank_fn(), cal_5y, allow_untrig=True)
                        w_2s = p5.eval_fast_windows(sim_2s, c_p2)
                        t_2s, p_2s = lib.paired_perm_p(sim_2s["dr_wf"], sim_v22_2s_base["dr_wf"], n_perm=1000)
                        n_m2 = sum(1 for r in sim_2s["trades_df"].itertuples(index=False) if f"{r.strategy}|{r.buy_date}|{str(r.code).zfill(6)}" in ovs)
                        port_rows.extend(_row_from_eval(sys_name, "B2_Dynamic_2Slot", arm, slip, n_m2, 0.0, w_2s, t_2s, p_2s))

                n_mod_dyn = sum(1 for r in sim_dyn["trades_df"].itertuples(index=False) if f"{r.strategy}|{r.buy_date}|{str(r.code).zfill(6)}" in ovs)
                w_dyn = p5.eval_fast_windows(sim_dyn, c_p2)
                t_b1, p_b1 = lib.paired_perm_p(sim_dyn["dr_wf"], sim_base["dr_wf"], n_perm=1000)
                scis_dict = {
                    wn: p5.calc_window_dual_scissors(sim_dyn["trades_df"], sim_base["trades_df"], w_dyn, w_base_b1, wn, sdt, edt)
                    for wn, sdt, edt in [("FULL_5Y", "2021-11-16", "2026-11-16"), ("WF_2326", "2023-01-03", "2026-11-16"), ("Y2025_2026", "2025-01-01", "2026-11-16")]
                }
                port_rows.extend(_row_from_eval(sys_name, "B1_Dynamic_1Slot", arm, slip, n_mod_dyn, float(sim_dyn["mtm_diff_5y"]), w_dyn, t_b1, p_b1, scis=scis_dict))

    pd.DataFrame(port_rows).to_csv(OUT_DIR / "rd053_portfolio_results.csv", index=False)

    # Phase 3: 2024-12-31 Physical Truncation Proof
    ovs_full_wf = ov_map["ARM6_WF_Expanding_Causal"]
    pre_full = {k: v for k, v in ovs_full_wf.items() if v["buy_date"] <= "2024-12-25" and v["new_exit_date"] <= "2024-12-31"}
    pre_trunc = {k: v for k, v in ovs_trunc_wf.items() if v["buy_date"] <= "2024-12-25" and v["new_exit_date"] <= "2024-12-31"}
    key_match = (set(pre_full.keys()) == set(pre_trunc.keys()))
    max_ret_diff = max([abs(pre_full[k]["new_net_ret_030"] - pre_trunc[k]["new_net_ret_030"]) for k in pre_full] or [0.0])

    c_f, r45_f = patch_pools_and_raw45(c_p2, raw_4to5, ovs_full_wf, 0.0)
    sim_f = p5.run_priority_sim(p5.build_p5_master_pool(c_f, r45_f, fee_mode="030", use_pass_top1=False), au.base_engine_rank_fn(), cal_5y, allow_untrig=True)
    c_t, r45_t = patch_pools_and_raw45(c_p2, raw_4to5, ovs_trunc_wf, 0.0)
    mp_t = p5.build_p5_master_pool(c_t, r45_t, fee_mode="030", use_pass_top1=False)
    mp_t = mp_t[mp_t["buy_date"] <= "2024-12-31"].copy()
    sim_t = p5.run_priority_sim(mp_t, au.base_engine_rank_fn(), cal_5y, allow_untrig=True)
    end_idx = idx_5y["2024-12-25"]
    max_dr_diff = float(np.max(np.abs(sim_f["dr_5y"][: end_idx + 1] - sim_t["dr_5y"][: end_idx + 1])))

    v22_tkeys = set(sim_v22_base["trades_df"]["strategy"].astype(str) + "|" + sim_v22_base["trades_df"]["buy_date"].astype(str) + "|" + sim_v22_base["trades_df"]["code"].astype(str).str.zfill(6))
    cols_keep = ["key", "strategy", "buy_date", "c6", "tag", "exit_date_orig", "exit_hhmm_orig", "new_exit_date", "new_exit_hhmm", "orig_net_ret_030", "new_net_ret_030", "delta_030"]
    v22_diffs = [{k2: r[k2] for k2 in cols_keep} for k, r in ov_map["ARM5_Bidir_Broad"].items() if k in v22_tkeys]
    off_diffs = [{k2: r[k2] for k2 in cols_keep} for r in ov_map["ARM5_Bidir_Broad"].values()]

    audit_payload = {
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": round(rss_mb(), 1),
        "truncation_proof_20241231": {
            "pre_cutoff_override_keys_match": key_match,
            "n_pre_cutoff_overrides": len(pre_full),
            "max_abs_diff_override_ret": float(max_ret_diff),
            "max_abs_diff_v22_dr_pre20241225": max_dr_diff,
            "zero_leakage_pass": bool(key_match and max_ret_diff == 0.0 and max_dr_diff == 0.0),
        },
        "v22_live_slot1_modified_trades": sorted(v22_diffs, key=lambda x: x["buy_date"]),
        "official_top_saved_cases": sorted(off_diffs, key=lambda x: -x["delta_030"])[:5],
        "official_top_hurt_cases": sorted(off_diffs, key=lambda x: x["delta_030"])[:5],
    }
    with open(OUT_DIR / "rd053_portfolio_audit.json", "w") as f:
        json.dump(audit_payload, f, indent=2, ensure_ascii=False)

    print(f"[DONE Step3 in {time.time() - t0:.1f}s | RSS={rss_mb():.1f} MB | trunc_pass={audit_payload['truncation_proof_20241231']['zero_leakage_pass']}]")


if __name__ == "__main__":
    main()
