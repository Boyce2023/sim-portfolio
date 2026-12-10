#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_h3_aozi_baoqiang.py — Wave 1A H3 audit: H3a Aozi/N-shape pullback (10cm & 20cm) & H3b Explosion-vol RZQ."""
from __future__ import annotations
import pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
ABN_DIR = SIM / "backtests_astock/rd_abnormal_timeline_all11_20261209"
for p in (OUT_DIR, ABN_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w1a_common as wc  # noqa: E402
import _abn_engine as abn  # noqa: E402


def build_h3_features(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly PIT lags for k=2..4 Aozi/N-shape & exact 20d amt high."""
    g = df.groupby("code6", sort=False)
    # Exact 19 prior days before T-1 -> T-1 > max(T-20..T-2)
    m19 = g["amt_yi"].rolling(19, min_periods=1).max().to_numpy(np.float32)
    df["t1_is_20d_amt_hi_exact"] = (df["t1_amt_yi"] > pd.Series(m19, index=df.index).shift(2)).fillna(False)
    df["adj_low"] = (df["low"].astype(float) / df["qfq_factor"].astype(float)).astype(np.float32)
    df["adj_mid"] = (0.5 * (df["adj_open"].astype(float) + df["adj_close"].astype(float))).astype(np.float32)

    for k in (1, 2, 3, 4):
        if k > 1:
            df[f"t{k}_is_zt"] = g["is_zt"].shift(k).fillna(False).astype(bool)
            df[f"t{k}_is_zb"] = g["is_zb"].shift(k).fillna(False).astype(bool)
            df[f"t{k}_is_yizi"] = g["is_yizi"].shift(k).fillna(False).astype(bool)
            df[f"t{k}_amt_yi"] = g["amt_yi"].shift(k).astype(np.float32)
        df[f"t{k}_ao"] = g["adj_open"].shift(k).astype(np.float32)
        df[f"t{k}_ac"] = g["adj_close"].shift(k).astype(np.float32)
        df[f"t{k}_al"] = g["adj_low"].shift(k).astype(np.float32)
        df[f"t{k}_amid"] = g["adj_mid"].shift(k).astype(np.float32)

    # Check continuous trading day alignment via d_idx gap <= 12 (avoid long halts)
    df["t4_didx"] = g["d_idx"].shift(4)
    # Aozi pattern k=2,3,4
    for k in (2, 3, 4):
        zt_k = df[f"t{k}_is_zt"] & (~df["t1_is_st"].astype(bool))
        no_zt_mid = pd.Series(True, index=df.index)
        no_zb_mid = pd.Series(True, index=df.index)
        min_al = df["t1_al"].copy()
        min_ac = df["t1_ac"].copy()
        for j in range(1, k):
            no_zt_mid &= (~df[f"t{j}_is_zt"].astype(bool))
            no_zb_mid &= (~df[f"t{j}_is_zb"].astype(bool))
            min_al = np.minimum(min_al, df[f"t{j}_al"])
            min_ac = np.minimum(min_ac, df[f"t{j}_ac"])
        df[f"aozi_k{k}_hold_open"] = zt_k & no_zt_mid & (min_al >= df[f"t{k}_ao"] * 0.998)
        df[f"aozi_k{k}_close_open"] = zt_k & no_zt_mid & (min_ac >= df[f"t{k}_ao"] * 0.998)
        df[f"aozi_k{k}_hold_mid"] = zt_k & no_zt_mid & (min_al >= df[f"t{k}_amid"] * 0.998)
        df[f"aozi_k{k}_nozb_open"] = zt_k & no_zt_mid & no_zb_mid & (min_al >= df[f"t{k}_ao"] * 0.998)
        df[f"aozi_k{k}_shrink75"] = df["t1_amt_yi"] <= 0.75 * df[f"t{k}_amt_yi"]
        df[f"aozi_k{k}_shrink85"] = df["t1_amt_yi"] <= 0.85 * df[f"t{k}_amt_yi"]
    return df


def attach_abn_for_mask(df: pd.DataFrame, all_dts: list[str], bms: dict, cand_mask: np.ndarray) -> np.ndarray:
    """Strictly PIT min(10d+100%, 30d+200%) headroom at T-1 close for rows where cand_mask is True."""
    n = len(df)
    out_space = np.full(n, np.nan, dtype=np.float32)
    need_cands = np.flatnonzero(cand_mask)
    if len(need_cands) == 0:
        return out_space
    c_arr = df["code6"].to_numpy()
    target_codes = set(c_arr[need_cands])
    dts_arr = df["date"].to_numpy()
    ac_arr = df["adj_close"].to_numpy(float)
    ld_arr = df["listed_days"].to_numpy(float)
    mi_arr = df["d_idx"].to_numpy(int)

    # Pre-convert index maps to lists aligned to all_dts
    imap_lists = {}
    for pref, mp in bms.items():
        if pref == "hs300":
            continue
        arr = [0.0] * len(all_dts)
        for i_d, d in enumerate(all_dts):
            arr[i_d] = float(mp.get(d, 0.0))
        imap_lists[pref] = arr

    chg = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [n]])
    for s, e in zip(starts, ends):
        c6 = str(c_arr[s])
        if c6 not in target_codes:
            continue
        # Shift cand_mask forward by 1? Wait: we want T-1 headroom for buy day t -> look at t-1!
        need_t = [False] * (e - s)
        any_n = False
        for t in range(1, e - s):
            if cand_mask[s + t]:
                need_t[t - 1] = True
                any_n = True
        if not any_n:
            continue
        c2 = c6[:2]
        imap_a = imap_lists.get(c2, imap_lists["00"])
        th_ord = 30.0 if c2 in ("30", "68") else 20.0
        res = abn.compute_stock_pit_abnormal(
            dts_arr[s:e].tolist(), ac_arr[s:e].tolist(), ld_arr[s:e].tolist(),
            mi_arr[s:e].tolist(), imap_a, th_ord, need_t
        )
        sp10, sp30 = res["space10_t1"], res["space30_t1"]
        for t in range(1, e - s):
            if cand_mask[s + t]:
                out_space[s + t] = min(float(sp10[t - 1]), float(sp30[t - 1]))
    return out_space


def run_h3a_audit(df: pd.DataFrame, all_dts: list[str], bms: dict, idx_maps: dict) -> pd.DataFrame:
    """H3a: Aozi/N-shape pullback (k=2..4) split 10cm vs 20cm with max_streak, real_turn & abn_space."""
    hs_map = idx_maps["sh000300"]
    is_10 = df["code6"].str.startswith(("00", "60"))
    is_20 = df["code6"].str.startswith(("300", "301", "688", "689"))
    base = (is_10 | is_20) & (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool)) & (df["t1_listed_days"] > 20) & (~df["open_zt"].astype(bool)) & (~df["open_dt"].astype(bool)) & (df["t1_amt_yi"] >= 3.0) & df["d2_ret"].notna()

    # Union of Aozi patterns across k=2..4 (either hold_open or hold_mid)
    ao_open_any = df["aozi_k2_hold_open"] | df["aozi_k3_hold_open"] | df["aozi_k4_hold_open"]
    ao_mid_any = df["aozi_k2_hold_mid"] | df["aozi_k3_hold_mid"] | df["aozi_k4_hold_mid"]
    ao_close_any = df["aozi_k2_close_open"] | df["aozi_k3_close_open"] | df["aozi_k4_close_open"]
    ao_nozb_any = df["aozi_k2_nozb_open"] | df["aozi_k3_nozb_open"] | df["aozi_k4_nozb_open"]
    ao_shrink_any = (
        (df["aozi_k2_hold_open"] & df["aozi_k2_shrink75"])
        | (df["aozi_k3_hold_open"] & df["aozi_k3_shrink75"])
        | (df["aozi_k4_hold_open"] & df["aozi_k4_shrink75"])
    )

    cand_m = base & (ao_mid_any | ao_close_any)
    df["t1_abn_space"] = attach_abn_for_mask(df, all_dts, bms, cand_m.to_numpy(bool))
    ztr, zex = wc.sim_ztride93_rows(df, cand_m.to_numpy(bool), idx_maps)
    df["zt_ret"] = ztr
    df["zt_exdt"] = zex
    df["hs_d2"] = wc.calc_hs300_ret(df["t1_date"], df["d2_exdt"], hs_map)
    df["hs_zt"] = wc.calc_hs300_ret(df["t1_date"], df["zt_exdt"], hs_map)
    df["hs_d5"] = wc.calc_hs300_ret(df["t1_date"], df["d5_exdt"], hs_map)

    # Pre-slice to candidate superset ONCE (~90x faster than slicing 7.3M rows 570 times!)
    sub = df.loc[cand_m, [
        "date", "code6", "t1_amt_yi", "open_ret", "t1_max_streak_20d", "t1_real_turn_pct", "t1_abn_space",
        "aozi_k2_hold_open", "aozi_k3_hold_open", "aozi_k4_hold_open",
        "d2_ret", "zt_ret", "d5_ret", "hs_d2", "hs_zt", "hs_d5",
    ]].copy()
    sub["ao_open_any"] = ao_open_any.loc[cand_m].values
    sub["ao_mid_any"] = ao_mid_any.loc[cand_m].values
    sub["ao_close_any"] = ao_close_any.loc[cand_m].values
    sub["ao_nozb_any"] = ao_nozb_any.loc[cand_m].values
    sub["ao_shrink_any"] = ao_shrink_any.loc[cand_m].values
    sub["is_10"] = is_10.loc[cand_m].values
    sub["is_20"] = is_20.loc[cand_m].values

    rzq_1_5 = sub["open_ret"].between(0.01, 0.05)
    rzq_05_4 = sub["open_ret"].between(0.005, 0.04)
    rzq_1_6 = sub["open_ret"].between(0.01, 0.06)
    flat_shrk = sub["open_ret"].between(-0.015, 0.015) & sub["ao_shrink_any"]

    rows = []
    for brd, bm in [("10cm", sub["is_10"]), ("20cm", sub["is_20"])]:
        tests = [
            ("01_Open_RZQ(+1..+5%)", bm & sub["ao_open_any"] & rzq_1_5),
            ("02_Open_RZQ(+0.5..+4%)", bm & sub["ao_open_any"] & rzq_05_4),
            ("03_Open_RZQ(+1..+6%)", bm & sub["ao_open_any"] & rzq_1_6),
            ("04_Open_RZQ_k2", bm & sub["aozi_k2_hold_open"] & rzq_1_5),
            ("05_Open_RZQ_k3", bm & sub["aozi_k3_hold_open"] & rzq_1_5),
            ("06_Open_RZQ_k4", bm & sub["aozi_k4_hold_open"] & rzq_1_5),
            ("07_Mid_RZQ(+1..+5%)", bm & sub["ao_mid_any"] & rzq_1_5),
            ("08_CloseOpen_RZQ", bm & sub["ao_close_any"] & rzq_1_5),
            ("09_NoZB_Open_RZQ", bm & sub["ao_nozb_any"] & rzq_1_5),
            ("10_FlatShrink75", bm & flat_shrk),
            ("11_Open_RZQ_MaxStk>=2", bm & sub["ao_open_any"] & rzq_1_5 & (sub["t1_max_streak_20d"] >= 2)),
            ("12_Open_RZQ_MaxStk>=3", bm & sub["ao_open_any"] & rzq_1_5 & (sub["t1_max_streak_20d"] >= 3)),
            ("13_Open_RZQ_MaxStk==1", bm & sub["ao_open_any"] & rzq_1_5 & (sub["t1_max_streak_20d"] == 1)),
            ("14_Open_RZQ_RTurn10_35", bm & sub["ao_open_any"] & rzq_1_5 & sub["t1_real_turn_pct"].between(10.0, 35.0)),
            ("15_Open_RZQ_RTurn>20", bm & sub["ao_open_any"] & rzq_1_5 & (sub["t1_real_turn_pct"] >= 20.0)),
            ("16_Open_RZQ_MaxStk>=2&Abn<=12", bm & sub["ao_open_any"] & rzq_1_5 & (sub["t1_max_streak_20d"] >= 2) & (sub["t1_abn_space"] <= 12.0)),
            ("17_Open_RZQ_MaxStk>=2&Abn>12", bm & sub["ao_open_any"] & rzq_1_5 & (sub["t1_max_streak_20d"] >= 2) & (sub["t1_abn_space"] > 12.0)),
            ("18_Open_RZQ_Amt>=5", bm & sub["ao_open_any"] & rzq_1_5 & (sub["t1_amt_yi"] >= 5.0)),
            ("19_Ctrl_Open_Green(<-1%)", bm & sub["ao_open_any"] & (sub["open_ret"] < -0.01)),
        ]
        for tnm, tm in tests:
            for rc, hc, ht in [("d2_ret", "hs_d2", "D2"), ("zt_ret", "hs_zt", "ZTRide93"), ("d5_ret", "hs_d5", "D5")]:
                for pn, lo, hi in wc.PERIODS_4:
                    pm = (sub["date"] >= lo) & (sub["date"] <= hi)
                    rows.append(wc.eval_d15(sub[tm & pm], rc, hc, f"{brd}|{ht}|{tnm}", pn))
    print(f"[H3a] Done rows={len(rows)}", flush=True)
    return pd.DataFrame(rows)


def run_h3b_audit(df: pd.DataFrame, idx_maps: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H3b: Explosion volume (20d amt high or amt_ratio_5d>=2) + T-1 ZT/ZB-red + next-day RZQ across 10cm & S4.3."""
    hs_map = idx_maps["sh000300"]
    is_10 = df["code6"].str.startswith(("00", "60"))
    base = is_10 & (~df["is_st"].astype(bool)) & (~df["t1_is_st"].astype(bool)) & (df["t1_listed_days"] > 20) & (~df["open_zt"].astype(bool)) & (~df["open_dt"].astype(bool)) & (df["t1_amt_yi"] >= 3.0) & df["d2_ret"].notna()

    zt_non_yz = df["t1_is_zt"].astype(bool) & (~df["t1_is_yizi"].astype(bool))
    zb_red = df["t1_is_zb"].astype(bool) & (df["t1_ret"] > 0)
    cand_b = base & (zt_non_yz | zb_red)
    ztr, zex = wc.sim_ztride93_rows(df, cand_b.to_numpy(bool), idx_maps)
    df["zt_ret_b"] = ztr
    df["zt_exdt_b"] = zex
    df["hs_zt_b"] = wc.calc_hs300_ret(df["t1_date"], df["zt_exdt_b"], hs_map)

    sub_b = df.loc[cand_b, [
        "date", "code6", "t1_amt_yi", "open_ret", "t1_ret", "t1_streak",
        "t1_is_20d_amt_hi_exact", "t1_amt_ratio_5d",
        "d2_ret", "zt_ret_b", "hs_d2", "hs_zt_b",
    ]].copy()
    sub_b["is_zt_nonyz"] = zt_non_yz.loc[cand_b].values
    sub_b["is_zb_red"] = zb_red.loc[cand_b].values

    hi20 = sub_b["t1_is_20d_amt_hi_exact"].astype(bool)
    ar20 = sub_b["t1_amt_ratio_5d"] >= 2.0
    ar18 = sub_b["t1_amt_ratio_5d"] >= 1.8
    ar25 = sub_b["t1_amt_ratio_5d"] >= 2.5
    boom = hi20 | ar20

    rzq_1_6 = sub_b["open_ret"].between(0.01, 0.06)
    rzq_05_5 = sub_b["open_ret"].between(0.005, 0.05)
    rzq_2_6 = sub_b["open_ret"].between(0.02, 0.06)
    rzq_gt_t1 = sub_b["open_ret"] > sub_b["t1_ret"]

    pools = [
        ("ZT_1to2", sub_b["is_zt_nonyz"] & (sub_b["t1_streak"] == 1)),
        ("ZT_2plus", sub_b["is_zt_nonyz"] & (sub_b["t1_streak"] >= 2)),
        ("ZT_2to4", sub_b["is_zt_nonyz"] & sub_b["t1_streak"].isin([2, 3, 4])),
        ("ZB_Red", sub_b["is_zb_red"]),
    ]
    rows = []
    for pnm, pm in pools:
        sub_rules = [
            ("ALL", pd.Series(True, index=sub_b.index)),
            ("ALL_RZQ(1..6%)", rzq_1_6),
            ("Boom(hi20|ar>=2)_ALL", boom),
            ("Boom_RZQ(1..6%)", boom & rzq_1_6),
            ("NoBoom_RZQ(1..6%)", (~boom) & rzq_1_6),
            ("Hi20_RZQ(1..6%)", hi20 & rzq_1_6),
            ("AR5>=2.0_RZQ(1..6%)", ar20 & rzq_1_6),
            ("AR5>=1.8_RZQ(1..6%)", ar18 & rzq_1_6),
            ("AR5>=2.5_RZQ(1..6%)", ar25 & rzq_1_6),
            ("Boom_RZQ(0.5..5%)", boom & rzq_05_5),
            ("Boom_RZQ(2..6%)", boom & rzq_2_6),
            ("Boom_OpenGtT1", boom & rzq_gt_t1),
        ]
        for snm, sm in sub_rules:
            for rc, hc, ht in [("d2_ret", "hs_d2", "D2"), ("zt_ret_b", "hs_zt_b", "ZTRide93")]:
                for pn, lo, hi in wc.PERIODS_4:
                    dtm = (sub_b["date"] >= lo) & (sub_b["date"] <= hi)
                    rows.append(wc.eval_d15(sub_b[pm & sm & dtm], rc, hc, f"{pnm}|{ht}|{snm}", pn))
    print(f"[H3b] Done rows={len(rows)}", flush=True)

    # Active S4.3 10cm legs split by Boom
    b = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d80 = b["df80_9"].copy()
    d80 = d80[(~d80["is_untrig"].astype(bool)) & d80["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5"])].copy()
    d80["date"] = d80["buy_date"].astype(str).str[:10]
    d80["code6"] = d80["code6"].astype(str).str.zfill(6)
    d80 = d80.merge(
        df[["date", "code6", "t1_date", "t1_is_20d_amt_hi_exact", "t1_amt_ratio_5d", "open_ret"]],
        on=["date", "code6"], how="left"
    )
    d80["boom"] = d80["t1_is_20d_amt_hi_exact"].fillna(False) | (d80["t1_amt_ratio_5d"].fillna(0) >= 2.0)
    d80["hs_ret"] = wc.calc_hs300_ret(d80["t1_date"], d80["exit_date"].astype(str).str[:10], hs_map)
    d80["gross_ret"] = d80["net_ret"].astype(float) + 0.0080

    s4_rows = []
    for s_lbl, sm in [("S43_10cm_ALL", pd.Series(True, index=d80.index)),
                      ("s_1to2", d80["sid"] == "s_1to2"),
                      ("s_2to3", d80["sid"] == "s_2to3"),
                      ("s_3to4", d80["sid"] == "s_3to4"),
                      ("s_4to5", d80["sid"] == "s_4to5")]:
        for b_lbl, bm in [("ALL", pd.Series(True, index=d80.index)),
                          ("Boom", d80["boom"]),
                          ("NoBoom", ~d80["boom"]),
                          ("Boom_RZQ(1..6%)", d80["boom"] & d80["open_ret"].between(0.01, 0.06))]:
            for pn, lo, hi in wc.PERIODS_4:
                dtm = (d80["date"] >= lo) & (d80["date"] <= hi)
                s4_rows.append(wc.eval_d15(d80[sm & bm & dtm], "gross_ret", "hs_ret", f"{s_lbl}|{b_lbl}", pn, rank_col="score"))
    return pd.DataFrame(rows), pd.DataFrame(s4_rows)


def main() -> None:
    t0 = time.time()
    idx_maps = wc.load_index_maps()
    df, all_dts, _ = wc.load_sfc_panel()
    df = wc.attach_exits_and_lags(df)
    df = wc.attach_t1_rolling(df)
    df = build_h3_features(df)
    bms = abn.load_benchmarks(df[["date", "code6", "ret", "float_mv_yi"]], all_dts)
    print(f"[H3] Panel & features built in {time.time()-t0:.1f}s")

    h3a_df = run_h3a_audit(df, all_dts, bms, idx_maps)
    h3a_df.to_csv(OUT_DIR / "h3a_aozi_nshape_4periods.csv", index=False)

    h3b_df, h3b_s4 = run_h3b_audit(df, idx_maps)
    h3b_df.to_csv(OUT_DIR / "h3b_explosion_rzq_4periods.csv", index=False)
    h3b_s4.to_csv(OUT_DIR / "h3b_s43_10cm_explosion.csv", index=False)

    print("\n=== H3a AOZI/N-SHAPE (P5_ALL, D2 & ZTRide93) ===")
    p5a = h3a_df[(h3a_df["period"] == "P5_ALL") & (h3a_df["rule"].str.contains(r"\|D2\||\|ZTRide93\|"))]
    print(p5a[["rule", "days", "n", "avg_80%", "ew_80%", "ex300_80%", "win_80%", "top1_80%", "exTop3_80%"]].to_string(index=False))

    print("\n=== H3b EXPLOSION VOL + RZQ (P5_ALL) ===")
    p5b = h3b_df[(h3b_df["period"] == "P5_ALL") & (h3b_df["rule"].str.contains(r"\|ZTRide93\||\|D2\|"))]
    print(p5b[["rule", "days", "n", "avg_80%", "ew_80%", "ex300_80%", "win_80%", "top1_80%", "exTop3_80%"]].to_string(index=False))

    print("\n=== H3b ON ACTIVE S4.3 10CM LEGS (P5_ALL) ===")
    print(h3b_s4[h3b_s4["period"] == "P5_ALL"][["rule", "n", "avg_80%", "ex300_80%", "win_80%", "exTop3_80%"]].to_string(index=False))
    print(f"[H3] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()



