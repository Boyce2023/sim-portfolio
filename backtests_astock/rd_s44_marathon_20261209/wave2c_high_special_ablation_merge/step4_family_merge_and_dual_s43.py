#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_family_merge_and_dual_s43.py — Family merge (s_high+s_abn12+s_5ban+duli_4b+fangong) & dual-baseline S4.3."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2c_lib as w2c  # noqa: E402
import _wave1c_lib as w1c  # noqa: E402
import s5_s43_integration as s5i  # noqa: E402
import step1_h7_s43_abn_filters as h7  # noqa: E402
import step1_shigh_ablation as s1  # noqa: E402
import step2b_9strat_swap_sim as s2b  # noqa: E402


def build_shigh_cb_matched(hv_sim: pd.DataFrame, orig_sh_df: pd.DataFrame, **kw: Any) -> pd.DataFrame:
    """Build s_high records applying standalone CB=True & single-slot conflict matching S4.3 pipeline."""
    sel = s1.make_shigh_records(hv_sim, **kw).sort_values(["buy_date", "score", "code6"], ascending=[True, False, True]).reset_index(drop=True)
    # Apply standalone CB=True + standalone single-slot exactly like off/sh41
    kept_idx, cur_ed, cur_eh, consec_l, skip_n = [], "", 0, 0, False
    for idx, r in sel.iterrows():
        bd, bh = str(r["buy_date"]), int(r["buy_hhmm"])
        if cur_ed and ((bd < cur_ed) or (bd == cur_ed and bh <= cur_eh)):
            continue
        if bool(r["is_untrig"]):
            kept_idx.append(idx)
            cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
            continue
        nr = float(r["net_ret_080"])
        if skip_n:
            cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
            if nr > 0:
                skip_n, consec_l = False, 0
            continue
        kept_idx.append(idx)
        cur_ed, cur_eh = str(r["exit_date"]), int(r["exit_hhmm"])
        if nr < -0.02:
            consec_l += 1
            if consec_l >= 2:
                skip_n = True
        elif nr > 0:
            consec_l = 0
    return sel.loc[kept_idx].copy().reset_index(drop=True)


def convert_shigh_to_ztride93(sel: pd.DataFrame, px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray], cal_5y: list[str]) -> pd.DataFrame:
    """Test unifying s_high exit to strict ZTRide93 (no D2 ZT catch-up after D1 non-ZT), preserving exact 09:25/1.015 entry price."""
    cal_set = set(cal_5y)
    sh_map, sz_map = px_b["sh_map"], px_b["sz_map"]
    out = sel.copy()
    for idx, r in out.iterrows():
        if bool(r["is_untrig"]):
            continue
        c6, bd = str(r["code6"]), str(r["buy_date"])
        dc = px_b["px_dict"].get(c6)
        if dc is None or bd not in dc["d2i"]:
            continue
        d2p = dc["d2i"][bd]
        ex30 = w2c.hdc.sim_causal_exit(dc, d2p, "zt_ride_93", fee_rt=0.0030, sh_map=sh_map, sz_map=sz_map, cal_set=cal_set)
        ex80 = w2c.hdc.sim_causal_exit(dc, d2p, "zt_ride_93", fee_rt=0.0080, sh_map=sh_map, sz_map=sz_map, cal_set=cal_set)
        if not ex80["ok"]:
            continue
        b_op = float(dc["open"][d2p])
        ratio = 1.0
        if int(r["buy_hhmm"]) > 925 and b_op > 0:
            ipx = round(b_op * 1.015, 2)
            arr_b = lu_5m.get((c6, bd))
            if arr_b is not None:
                for row in arr_b:
                    if int(row[0]) > 1130:
                        break
                    if row[2] >= ipx:
                        ratio = b_op / float(max(row[1], ipx))
                        break
        for tag, ex in [("030", ex30), ("080", ex80)]:
            mtm = [[ds, float(m)] for ds, m in ex["mtm"]]
            if mtm:
                mtm[0][1] *= ratio
            out.at[idx, f"net_ret_{tag}"] = (1.0 + float(ex["net_ret"])) * ratio - 1.0
            out.at[idx, f"mtm_{tag}"] = mtm
        out.at[idx, "exit_date"] = str(ex80["exit_date"])[:10]
        out.at[idx, "exit_hhmm"] = int(ex80["exit_hhmm"])
    return out


def build_abn12_records_both_fees(vdf: pd.DataFrame, px_b: dict[str, Any], cal_full: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a30 = s5i.build_abn_s4_records(vdf, px_b, cal_full, "zt_ride_93", 0.0030)
    a80 = s5i.build_abn_s4_records(vdf, px_b, cal_full, "zt_ride_93", 0.0080)
    abn_5y = a80.copy()
    abn_5y["net_ret_080"] = a80["net_ret"]
    abn_5y["net_ret_030"] = a30["net_ret"]
    abn_5y["mtm_080"] = [json.loads(x) for x in a80["mtm_pairs_json"]]
    abn_5y["mtm_030"] = [json.loads(x) for x in a30["mtm_pairs_json"]]
    return a30, a80, abn_5y


def build_duli4b_s43_records(d4: pd.DataFrame, cal_full: list[str], exit_mode: str = "zt_ride", fee_rt: float = 0.0080, oct15_only: bool = False) -> pd.DataFrame:
    """Convert duli_4b D4B_Green_RT40_NoLet_ZDJK_A34 signals into S4.3-compatible 14:55 tail records."""
    m = (
        (d4["op_ret"] < 5.0) & (d4["hi_ret"] < 9.5) & (d4["cl_ret"] < 0.0) & (d4["real_turn"] >= 40.0)
        & (d4["zdjk_active"].fillna(False) == False) & (d4["reg_letter_10d"].fillna(0) == 0)
        & (d4["space_10d100_t1"].fillna(100.0) > 0.0) & (d4["space_30d200_t1"].fillna(200.0) > 15.0)
    )
    if oct15_only:
        m &= (d4["date"] >= "2026-10-15")
    sub = d4[m & (d4["date"] >= cal_full[0]) & (d4["date"] <= cal_full[-1])].copy()
    cal_idx = {d: i for i, d in enumerate(cal_full)}
    recs = []
    for r in sub.itertuples(index=False):
        bd = str(r.date)[:10]
        if bd not in cal_idx:
            continue
        bi = cal_idx[bd]
        if bi + 1 >= len(cal_full):
            continue
        # Daily segments: buy at 14:55 EOD (day 0 mult = 1.0), ride fwd1..k
        segs = [[bd, 1.0]]
        prev_ac = float(r.adj_close)
        max_k = 1 if exit_mode == "t1_close" else 4
        ex_dt = cal_full[min(bi + 1, len(cal_full) - 1)]
        for k in range(1, max_k + 1):
            if bi + k >= len(cal_full):
                break
            ac_k = getattr(r, f"fwd{k}_adj_c")
            zt_k = getattr(r, f"fwd{k}_zt")
            dt_k = getattr(r, f"fwd{k}_dt")
            if pd.isna(ac_k) or float(ac_k) <= 0:
                break
            ac_f = float(ac_k)
            ex_dt = cal_full[bi + k]
            if k == max_k or ((not bool(zt_k)) and (not bool(dt_k))):
                segs.append([ex_dt, float((ac_f * (1.0 - fee_rt)) / prev_ac)])
                nr = (ac_f / float(r.adj_close)) * (1.0 - fee_rt) - 1.0
                break
            else:
                segs.append([ex_dt, float(ac_f / prev_ac)])
                prev_ac = ac_f
        else:
            nr = float(np.prod([x[1] for x in segs]) - 1.0)
        recs.append({
            "buy_date": bd, "buy_hhmm": 1455, "exit_date": ex_dt, "exit_hhmm": 1500,
            "code6": str(r.code6).zfill(6), "name": str(r.name), "strategy": "duli_4b",
            "tier": "s_duli_4b", "score": float(r.real_turn), "net_ret": float(nr),
            "is_untrig": False, "mtm_pairs_json": json.dumps(segs), "prio": 14.0,
            "t0_date": bd, "legs_json": None, "tie_amt_bps": float(r.real_turn),
            "exit_reason": exit_mode, "dt_deferred": False, "open_pct": float(r.op_ret),
            "is_open_mtm": False, "leg_details": None, "sid": "s_duli_4b", "leg": "s_duli_4b",
            "v11_branch": exit_mode, "is_b2_multiday": False, "d1_is_zt": False,
            "space_10d100_t1": float(r.space_10d100_t1) if pd.notna(r.space_10d100_t1) else 100.0,
            "space_30d200_t1": float(r.space_30d200_t1) if pd.notna(r.space_30d200_t1) else 200.0,
            "reg_risk_10d": int(r.reg_risk_10d) if pd.notna(r.reg_risk_10d) else 0,
            "reg_letter_10d": 0, "halt_10d": 0, "zdjk_active": False, "zdjk_json_same_dt": False,
            "sig_date": bd, "mkt_ice_3d_max": 0,
        })
    return pd.DataFrame(recs)


def run_part_a_5y_merge(hv_sim: pd.DataFrame, df_abn: pd.DataFrame, px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray], cal_full: list[str], hs_map: dict[str, float]) -> None:
    cal_5y = sorted([d for d in hs_map.keys() if "2022-01-04" <= d <= "2026-12-03"])
    m_s4 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s3 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)

    _, _, s4_5y_full = build_abn12_records_both_fees(df_abn[m_s4], px_b, cal_5y)
    _, _, s3_5y_full = build_abn12_records_both_fees(df_abn[m_s3], px_b, cal_5y)
    sh_base = build_shigh_cb_matched(hv_sim, pd.DataFrame())
    sh_zt = convert_shigh_to_ztride93(sh_base, px_b, lu_5m, cal_5y)
    sh_opt = build_shigh_cb_matched(hv_sim, pd.DataFrame(), use_us_veto=False, reg_risk_bonus=6, drop_factors=["f_kpl_theme"])

    sh_keys = set(zip(sh_base["buy_date"], sh_base["code6"]))
    s4_keys = set(zip(s4_5y_full["buy_date"], s4_5y_full["code6"]))
    s3_keys = set(zip(s3_5y_full["buy_date"], s3_5y_full["code6"]))
    print(f"[5Y Overlap] s_high({len(sh_keys)}) & S4_Pure({len(s4_keys)}): {sorted(sh_keys & s4_keys)}; & S3_Pure({len(s3_keys)}): {sorted(sh_keys & s3_keys)}")
    print(f"[5Y Same-Day Collision] s_high & S4_Pure: {sorted(set(sh_base['buy_date']) & set(s4_5y_full['buy_date']))}")

    rows = []
    sh_prio = lambda r: (0 if r["sid"] == "s_high" else 1, -float(r["score"]), int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0)), str(r["code6"]))

    configs = [
        ("01_sHigh_Only_Native_CB", sh_base, True),
        ("02_sHigh_Only_ZTRide93_CB", sh_zt, True),
        ("03_sHigh_Opt_DropUs_Reg6_NoTheme_CB", sh_opt, True),
        ("04_sAbn12_S4Pure_Only", s4_5y_full, False),
        ("05_sAbn12_S3Pure_Only", s3_5y_full, False),
        ("06_Merged_sHighNative_p_S4Pure", pd.concat([sh_base, s4_5y_full], ignore_index=True), False),
        ("07_Merged_sHighZTR93_p_S4Pure", pd.concat([sh_zt, s4_5y_full], ignore_index=True), False),
        ("08_Merged_sHighOpt_p_S4Pure", pd.concat([sh_opt, s4_5y_full], ignore_index=True), False),
        ("09_Merged_sHighNative_p_S3Pure", pd.concat([sh_base, s3_5y_full], ignore_index=True), False),
    ]
    for nm, cdf, cb_f in configs:
        r30, r80 = w2c.run_single_slot_5y(cdf, cal_5y, hs_map, prio_fn=sh_prio, use_cb=cb_f)
        rows.extend(w2c.eval_5y_periods(r30, r80, nm))
    pd.DataFrame(rows).to_csv(w2c.OUT_DIR / "step4_family_merge_5y.csv", index=False)


def run_part_b_dual_s43(bundle: dict[str, Any], hv_sim: pd.DataFrame, df_abn: pd.DataFrame, d4: pd.DataFrame, df5: pd.DataFrame, px_b: dict[str, Any], lu_5m: dict[tuple[str, str], np.ndarray]) -> None:
    cal_full = bundle["cal_full"]
    m_s4 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & df_abn["t1_days_since_last_zt"].between(1, 2) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    m_s3 = (df_abn["t1_min_abn_space"] > 0) & (df_abn["t1_reg_letter_10d"] == 0) & (df_abn["t1_real_turn_pct"] > 35.0) & df_abn["open_ret"].between(-0.03, 0.03)
    s4_no0625 = m_s4 & ~((df_abn["buy_d"] == "2026-06-25") & (df_abn["code6"] == "600397"))
    s3_no0625 = m_s3 & ~((df_abn["buy_d"] == "2026-06-25") & (df_abn["code6"] == "600397"))

    abn_s4_30, abn_s4_80, _ = build_abn12_records_both_fees(df_abn[m_s4], px_b, cal_full)
    abn_s4_n_30, abn_s4_n_80, _ = build_abn12_records_both_fees(df_abn[s4_no0625], px_b, cal_full)
    abn_s3_30, abn_s3_80, _ = build_abn12_records_both_fees(df_abn[m_s3], px_b, cal_full)
    abn_s3_n_30, abn_s3_n_80, _ = build_abn12_records_both_fees(df_abn[s3_no0625], px_b, cal_full)

    d4_30 = build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0030, False)
    d4_80 = build_duli4b_s43_records(d4, cal_full, "zt_ride", 0.0080, False)
    d4_t1_30 = build_duli4b_s43_records(d4, cal_full, "t1_close", 0.0030, False)
    d4_t1_80 = build_duli4b_s43_records(d4, cal_full, "t1_close", 0.0080, False)

    # Prebuild s_high CB-matched variants
    sh_cb_base = build_shigh_cb_matched(hv_sim, pd.DataFrame())
    sh_cb_nous = build_shigh_cb_matched(hv_sim, pd.DataFrame(), use_us_veto=False)
    sh_cb_reg6 = build_shigh_cb_matched(hv_sim, pd.DataFrame(), reg_risk_bonus=6)
    sh_cb_nkm = build_shigh_cb_matched(hv_sim, pd.DataFrame(), drop_factors=["f_kpl_theme"])
    sh_cb_opt = build_shigh_cb_matched(hv_sim, pd.DataFrame(), use_us_veto=False, reg_risk_bonus=6, drop_factors=["f_kpl_theme"])
    sh_cb_turn = build_shigh_cb_matched(hv_sim, pd.DataFrame(), turn_mode="none")
    sh_cb_ztr = convert_shigh_to_ztride93(sh_cb_base, px_b, lu_5m, sorted(px_b["sh_map"].keys()))

    mkt_t_map = dict(zip(df5["buy_date"].astype(str) + "|" + df5["code6"].astype(str), df5["mkt_t"]))
    yizi_map = dict(zip(df5["buy_date"].astype(str) + "|" + df5["code6"].astype(str), df5["yizi_max_run_5b"]))

    rows, diff_rows = [], []
    for scope in ("live_9", "live_t0", "w1_9", "w1_t0"):
        b30, b80, base_prio = bundle[scope]
        rk_b = s2b.make_custom_rank_key(base_prio, "s4_default", None)
        r0_30, r0_80 = s2b.run_9strat_slot_sim(bundle["assets"], b30, b80, rk_b, "2025-01-02", "2026-12-03")
        rows.append(w2c.eval_s43_curve(r0_30, r0_80, scope, "00_BASE"))
        base_keys = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r0_80["tdf"].itertuples(index=False)}

        b30_noh, b80_noh = b30[b30["sid"] != "s_high"].copy(), b80[b80["sid"] != "s_high"].copy()

        def _eval(tag: str, d30: pd.DataFrame, d80: pd.DataFrame, pmap: dict[str, float]) -> None:
            rk = s2b.make_custom_rank_key(pmap, "s4_default", None)
            r30, r80 = s2b.run_9strat_slot_sim(bundle["assets"], d30, d80, rk, "2025-01-02", "2026-12-03")
            ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in r80["tdf"].itertuples(index=False)}
            dr, ad = sorted(set(base_keys) - set(ck)), sorted(set(ck) - set(base_keys))
            rows.append(w2c.eval_s43_curve(r30, r80, scope, tag, {"drop_n": len(dr), "add_n": len(ad)}))
            for k in dr:
                diff_rows.append({"scope": scope, "scheme": tag, "act": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": base_keys[k][0], "ret80%": base_keys[k][1]})
            for k in ad:
                diff_rows.append({"scope": scope, "scheme": tag, "act": "ADD", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": ck[k][0], "ret80%": ck[k][1]})

        # 1. s_high CB-matched tests
        for tag, sh_df in [
            ("01_sHigh_CB_PITBase", sh_cb_base),
            ("02_sHigh_CB_DropUsVeto", sh_cb_nous),
            ("03_sHigh_CB_RegRisk6", sh_cb_reg6),
            ("04_sHigh_CB_DropKplTheme", sh_cb_nkm),
            ("05_sHigh_CB_OptCombo", sh_cb_opt),
            ("06_sHigh_CB_TurnNone", sh_cb_turn),
            ("07_sHigh_CB_ZTRide93", sh_cb_ztr),
        ]:
            _eval(tag, pd.concat([b30_noh, s1.to_s43_records(sh_df, "030")], ignore_index=True),
                  pd.concat([b80_noh, s1.to_s43_records(sh_df, "080")], ignore_index=True), base_prio)

        # 2. s_abn12 + s_high Family Merge (P14, P5.5, P2.0, with & without 06-25 chain luck)
        for tag, a30, a80, pv in [
            ("10_Abn12_S4Pure_P14", abn_s4_30, abn_s4_80, 14.0),
            ("11_Abn12_S4Pure_P55", abn_s4_30, abn_s4_80, 5.5),
            ("12_Abn12_S4Pure_P55_No0625", abn_s4_n_30, abn_s4_n_80, 5.5),
            ("13_Abn12_S4Pure_P20_HighMerge", abn_s4_30, abn_s4_80, 2.0),
            ("14_Abn12_S4Pure_P20_No0625", abn_s4_n_30, abn_s4_n_80, 2.0),
            ("15_Abn12_S3Pure_P14", abn_s3_30, abn_s3_80, 14.0),
            ("16_Abn12_S3Pure_P20_No0625", abn_s3_n_30, abn_s3_n_80, 2.0),
        ]:
            _eval(tag, pd.concat([b30, a30], ignore_index=True), pd.concat([b80, a80], ignore_index=True), {**base_prio, "s_abn12": pv})

        # 3. Unified sHigh(Opt or ZTRide93) + sAbn12 P14
        _eval("17_sHighOpt_p_S4Pure_P14",
              pd.concat([b30_noh, s1.to_s43_records(sh_cb_opt, "030"), abn_s4_30], ignore_index=True),
              pd.concat([b80_noh, s1.to_s43_records(sh_cb_opt, "080"), abn_s4_80], ignore_index=True),
              {**base_prio, "s_abn12": 14.0})
        _eval("18_sHighZTR93_p_S4Pure_P14",
              pd.concat([b30_noh, s1.to_s43_records(sh_cb_ztr, "030"), abn_s4_30], ignore_index=True),
              pd.concat([b80_noh, s1.to_s43_records(sh_cb_ztr, "080"), abn_s4_80], ignore_index=True),
              {**base_prio, "s_abn12": 14.0})

        # 4. s_duli_4b at P14 & P0.3
        for tag, d3, d8, pv in [
            ("20_Duli4B_ZTR_P14", d4_30, d4_80, 14.0),
            ("21_Duli4B_T1_P14", d4_t1_30, d4_t1_80, 14.0),
        ]:
            _eval(tag, pd.concat([b30, d3], ignore_index=True), pd.concat([b80, d8], ignore_index=True), {**base_prio, "s_duli_4b": pv})
        if scope.endswith("t0"):
            # Test s_5ban Yizi<=2 & mkt_t<2.2T on Tier0
            k30 = (b30["buy_date"].astype(str) + "|" + b30["code6"].astype(str)).map(yizi_map).fillna(0)
            k80 = (b80["buy_date"].astype(str) + "|" + b80["code6"].astype(str)).map(yizi_map).fillna(0)
            m30_yz = ~((b30["sid"] == "s_5ban") & (k30 >= 3))
            m80_yz = ~((b80["sid"] == "s_5ban") & (k80 >= 3))
            _eval("22_s5ban_YiziLE2", b30[m30_yz].copy(), b80[m80_yz].copy(), base_prio)

    pd.DataFrame(rows).to_csv(w2c.OUT_DIR / "step4_s43_dual_results.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(w2c.OUT_DIR / "step4_s43_trade_diffs.csv", index=False)


def main() -> None:
    t0 = time.time()
    bundle = w2c.load_s43_base_bundle()
    px_b = pickle.load(open(w2c.HD_DIR / "_cache/hd_px_dict.pkl", "rb"))
    lu_5m = w2c.load_5m_lookup()
    hs_map, _, _ = w2c.hdc.load_hs300_nav()
    hv_sim = pd.read_pickle(w2c.CACHE_DIR / "shigh_119_sim.pkl")
    df_abn = pd.read_parquet(w2c.HD_DIR / "_cache/p1_abn12_trades_full.parquet")
    d4 = pd.read_parquet(w2c.CACHE_DIR / "duli4b_with_abn.parquet")
    df5 = pd.read_parquet(w2c.CACHE_DIR / "s5ban_5y_enriched.parquet")

    run_part_a_5y_merge(hv_sim, df_abn, px_b, lu_5m, bundle["cal_full"], hs_map)
    print(f"[Part A 5Y Merge saved] {time.time()-t0:.1f}s")
    run_part_b_dual_s43(bundle, hv_sim, df_abn, d4, df5, px_b, lu_5m)
    print(f"[step4 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
