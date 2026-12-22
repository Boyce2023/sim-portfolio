#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_t1_tagger.py — Strict-PIT Main-Wave tagger (MW1..MW4 + rd082 + stock_wave_elo)."""
from __future__ import annotations

import bisect
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NM_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_nearmiss_astock2_multiwindow_20261222")
if str(NM_DIR) not in sys.path:
    sys.path.insert(0, str(NM_DIR))
from _nm_kpl_map import lookup_pit_plate, map_kpl_plate_to_l1s  # noqa: E402
from _t1_wave_builder import build_code_maps  # noqa: E402


def tag_all_mainwaves(
    df: pd.DataFrame,
    daily_sig: dict[str, dict[str, Any]],
    l3_info: dict[str, dict[str, Any]],
    c1_df: pd.DataFrame,
    l3_mom: dict,
    l1_mom: dict,
    mwr_dts: list[str],
    mwr_by_dt: dict[str, dict[str, str]],
    elo_lut: dict[tuple[str, str], dict[str, Any]],
    zt_exact: dict,
    zt_by_code: dict,
    plate_col: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tag every row in df with strict-PIT MW1..MW4 flags across L3_TechA, L3_All, Broad_L1_KPL, and Broad_Only.

    Also returns daily trigger frequency audit df across the 476 c1 trading days.
    """
    c2l3, c2l1, c_tech, ta_l3 = build_code_maps(l3_info)
    c1_tds = list(c1_df["trade_date"])
    c1_bds = list(c1_df["buy_date"])
    c1_recs = c1_df.to_dict("records")
    c1_td_pos = {d: i for i, d in enumerate(c1_tds)}
    c1_bd_pos = {d: i for i, d in enumerate(c1_bds)}

    # Precompute daily_sig top2 / top3 sets per trade_date (matches c1 472/472)
    ds_top3_l3: dict[str, set[str]] = {}
    ds_top2_l3: dict[str, set[str]] = {}
    ds_top3_l1: dict[str, set[str]] = {}
    ds_top2_l1: dict[str, set[str]] = {}
    for d, rec in daily_sig.items():
        ai = list(rec.get("ai_list") or [])
        ds_top2_l3[d] = set(ai[:2])
        ds_top3_l3[d] = set(ai[:3])
        ds_top2_l1[d] = {l3_info[x]["l1"] for x in ai[:2] if x in l3_info}
        ds_top3_l1[d] = {l3_info[x]["l1"] for x in ai[:3] if x in l3_info}

    # Build daily frequency log (auditability)
    freq_rows = []
    for i, r in enumerate(c1_recs):
        freq_rows.append({
            "trade_date": r["trade_date"], "buy_date": r["buy_date"],
            "l3_id_1": r["l3_id_1"], "l1_name_1": r["l1_name_1"],
            "strk_l3": int(r["strk_l3_top1"]), "strk_l1": int(r["strk_l1_top1"]),
            "c1_buy": bool(r["c1_buy"]) if pd.notna(r["c1_buy"]) else False,
            "base_buy": bool(r["base_buy"]) if pd.notna(r["base_buy"]) else False,
            "rd082_strong": bool(r["rd082_strong"]),
            "pre_alert": bool(r["pre_alert"]), "bw_hit": bool(r["bw_hit"]),
        })
    freq_df = pd.DataFrame(freq_rows)

    def _hit_l3_l1(l3_set: set[str], l1_set: set[str], my_l3: set[str], my_l1_all: set[str]) -> tuple[bool, bool, bool]:
        m_l3 = bool(my_l3 & l3_set)
        m_ta = bool((my_l3 & l3_set) & ta_l3)
        m_b1 = bool(my_l1_all & l1_set)
        return m_ta, m_l3, m_b1

    out_rows = []
    for row in df.itertuples(index=False):
        bd = str(row.buy_date)[:10]
        sd = str(row.sig_date)[:10]
        c6 = str(row.code6).zfill(6)

        pl = lookup_pit_plate(c6, sd, zt_exact, zt_by_code)
        if not pl and plate_col and hasattr(row, plate_col):
            pl = str(getattr(row, plate_col) or "").strip()

        my_l3 = c2l3.get(c6, set())
        my_l1_core = c2l1.get(c6, set())
        my_l1_kpl = map_kpl_plate_to_l1s(pl)
        my_l1_all = my_l1_core | my_l1_kpl
        in_l3 = bool(my_l3)
        is_ta = bool(c_tech.get(c6, False))

        # Index of sig_date (<= T-1 close) in c1_tds
        i_sd = c1_td_pos.get(sd, bisect.bisect_right(c1_tds, sd) - 1)
        # Index of buy_date T0 in c1_bds (contains 09:25 auction of T0!)
        i_bd = c1_bd_pos.get(bd, -1)

        def _c1_win(indices: list[int], flag_col: str) -> tuple[set[str], set[str]]:
            s3, s1 = set(), set()
            for j in indices:
                if 0 <= j < len(c1_recs):
                    rj = c1_recs[j]
                    v = rj.get(flag_col)
                    if pd.notna(v) and bool(v):
                        s3.add(rj["l3_id_1"])
                        s1.add(rj["l1_name_1"])
            return s3, s1

        # MW1: STRICT T-1 (c1.buy_date <= T-1, zero T0 09:25 dependency!)
        idx_t1_0_2 = [j for j in (i_sd - 2, i_sd - 1) if j >= 0]  # buy_date = T-2, T-1
        idx_t1_0_5 = [j for j in range(i_sd - 5, i_sd) if j >= 0]  # buy_date = T-5..T-1
        idx_t1_0_10 = [j for j in range(i_sd - 10, i_sd) if j >= 0]
        # MW1: PIT 09:25 (c1.buy_date == T0 or [T0-2..T0], [T0-5..T0], [T0-10..T0])
        i0 = i_bd if i_bd >= 0 else i_sd
        idx_0925_0 = [i_bd] if i_bd >= 0 else []
        idx_0925_0_2 = [j for j in range(i0 - 2, i0 + 1) if j >= 0 and (i_bd >= 0 or j <= i_sd - 1)]
        idx_0925_0_5 = [j for j in range(i0 - 5, i0 + 1) if j >= 0 and (i_bd >= 0 or j <= i_sd - 1)]
        idx_0925_0_10 = [j for j in range(i0 - 10, i0 + 1) if j >= 0 and (i_bd >= 0 or j <= i_sd - 1)]
        # Also T-1 trade_date pre_alert / bw_hit (strictly <= T-1 close!)
        idx_sd_0 = [i_sd] if i_sd >= 0 else []
        idx_sd_5 = [j for j in range(i_sd - 4, i_sd + 1) if j >= 0]

        flags: dict[str, Any] = {
            "pit_plate": pl, "in_l3_pool": in_l3, "is_tech_a": is_ta, "has_l1_map": bool(my_l1_all),
        }

        def _add_pair(name: str, s3: set[str], s1: set[str]) -> None:
            ta_l3_hit = bool((my_l3 & s3) & ta_l3)
            all_l3_hit = bool(my_l3 & s3)
            b1_hit = bool(my_l1_all & s1)
            flags[f"{name}_ta"] = ta_l3_hit
            flags[f"{name}_l3"] = all_l3_hit
            flags[f"{name}_b1"] = b1_hit

        # MW1a: c1_buy STRICT T-1
        for k, ix in [("mw1_c1_t1_2d", idx_t1_0_2), ("mw1_c1_t1_5d", idx_t1_0_5), ("mw1_c1_t1_10d", idx_t1_0_10)]:
            _add_pair(k, *_c1_win(ix, "c1_buy"))
        # MW1b: c1_buy PIT 09:25
        for k, ix in [("mw1_c1_0925_d0", idx_0925_0), ("mw1_c1_0925_2d", idx_0925_0_2), ("mw1_c1_0925_5d", idx_0925_0_5), ("mw1_c1_0925_10d", idx_0925_0_10)]:
            _add_pair(k, *_c1_win(ix, "c1_buy"))
        # MW1c: base_buy
        _add_pair("mw1_base_t1_5d", *_c1_win(idx_t1_0_5, "base_buy"))
        _add_pair("mw1_base_0925_d0", *_c1_win(idx_0925_0, "base_buy"))
        _add_pair("mw1_base_0925_5d", *_c1_win(idx_0925_0_5, "base_buy"))
        # MW1d: pre_alert & bw_hit (strict <= T-1 close!)
        _add_pair("mw1_prealert_t1", *_c1_win(idx_sd_0, "pre_alert"))
        _add_pair("mw1_bwhit_t1", *_c1_win(idx_sd_0, "bw_hit"))
        # MW1e: RD082 8/8-quarter strong 09:25 auction structure gate!
        _add_pair("mw1_rd082_0925_d0", *_c1_win(idx_0925_0, "rd082_strong"))
        _add_pair("mw1_rd082_0925_5d", *_c1_win(idx_0925_0_5, "rd082_strong"))
        _add_pair("mw1_rd082_t1_5d", *_c1_win(idx_t1_0_5, "rd082_strong"))
        _add_pair("mw1_rd082both_0925_d0", *_c1_win(idx_0925_0, "rd082_both"))
        _add_pair("mw1_rd082both_0925_5d", *_c1_win(idx_0925_0_5, "rd082_both"))

        # MW2: Consecutive #1 Streak & Past-5d Top1/Top3 Frequency (strict <= T-1 close!)
        cur_s3_len = cur_s1_len = 0
        s3_ge2, s3_ge3, s3_ge4 = set(), set(), set()
        s1_ge2, s1_ge3, s1_ge4 = set(), set(), set()
        if i_sd >= 0:
            rc = c1_recs[i_sd]
            if rc["strk_l3_top1"] >= 2:
                s3_ge2.add(rc["l3_id_1"])
            if rc["strk_l3_top1"] >= 3:
                s3_ge3.add(rc["l3_id_1"])
            if rc["strk_l3_top1"] >= 4:
                s3_ge4.add(rc["l3_id_1"])
            if rc["strk_l1_top1"] >= 2:
                s1_ge2.add(rc["l1_name_1"])
            if rc["strk_l1_top1"] >= 3:
                s1_ge3.add(rc["l1_name_1"])
            if rc["strk_l1_top1"] >= 4:
                s1_ge4.add(rc["l1_name_1"])
        # Streak ending at T-2 or T-1 (matches 12/22 after 12/15-12/18 Robotics 4d streak!)
        s3_r2_ge2 = set(s3_ge2); s3_r2_ge3 = set(s3_ge3); s3_r2_ge4 = set(s3_ge4)
        s1_r2_ge2 = set(s1_ge2); s1_r2_ge3 = set(s1_ge3); s1_r2_ge4 = set(s1_ge4)
        if i_sd >= 1:
            rp = c1_recs[i_sd - 1]
            if rp["strk_l3_top1"] >= 2: s3_r2_ge2.add(rp["l3_id_1"])
            if rp["strk_l3_top1"] >= 3: s3_r2_ge3.add(rp["l3_id_1"])
            if rp["strk_l3_top1"] >= 4: s3_r2_ge4.add(rp["l3_id_1"])
            if rp["strk_l1_top1"] >= 2: s1_r2_ge2.add(rp["l1_name_1"])
            if rp["strk_l1_top1"] >= 3: s1_r2_ge3.add(rp["l1_name_1"])
            if rp["strk_l1_top1"] >= 4: s1_r2_ge4.add(rp["l1_name_1"])

        _add_pair("mw2_strk2_cur", s3_ge2, s1_ge2)
        _add_pair("mw2_strk3_cur", s3_ge3, s1_ge3)
        _add_pair("mw2_strk4_cur", s3_ge4, s1_ge4)
        _add_pair("mw2_strk2_r2d", s3_r2_ge2, s1_r2_ge2)
        _add_pair("mw2_strk3_r2d", s3_r2_ge3, s1_r2_ge3)
        _add_pair("mw2_strk4_r2d", s3_r2_ge4, s1_r2_ge4)

        # Past-5d frequencies (Top1 & Top3) and Top1_Today / Past5d_Top1 anchors
        cnt5_l3_t1: dict[str, int] = {}; cnt5_l1_t1: dict[str, int] = {}
        cnt5_l3_t3: dict[str, int] = {}; cnt5_l1_t3: dict[str, int] = {}
        p5_l3_t2: set[str] = set(); p5_l1_t2: set[str] = set()
        for j in idx_sd_5:
            dj = c1_tds[j]
            r3 = c1_recs[j]["l3_id_1"]; r1 = c1_recs[j]["l1_name_1"]
            cnt5_l3_t1[r3] = cnt5_l3_t1.get(r3, 0) + 1
            cnt5_l1_t1[r1] = cnt5_l1_t1.get(r1, 0) + 1
            for x in ds_top3_l3.get(dj, ()): cnt5_l3_t3[x] = cnt5_l3_t3.get(x, 0) + 1
            for x in ds_top3_l1.get(dj, ()): cnt5_l1_t3[x] = cnt5_l1_t3.get(x, 0) + 1
            p5_l3_t2 |= ds_top2_l3.get(dj, set())
            p5_l1_t2 |= ds_top2_l1.get(dj, set())

        t1_l3_cur = {c1_recs[i_sd]["l3_id_1"]} if i_sd >= 0 else set()
        t1_l1_cur = {c1_recs[i_sd]["l1_name_1"]} if i_sd >= 0 else set()
        _add_pair("ref_today_t1", t1_l3_cur, t1_l1_cur)
        _add_pair("ref_today_t2", ds_top2_l3.get(sd, set()), ds_top2_l1.get(sd, set()))
        _add_pair("ref_today_t3", ds_top3_l3.get(sd, set()), ds_top3_l1.get(sd, set()))
        _add_pair("ref_p5d_t1", set(cnt5_l3_t1.keys()), set(cnt5_l1_t1.keys()))
        _add_pair("mw2_cnt5_t1_ge2", {k for k, v in cnt5_l3_t1.items() if v >= 2}, {k for k, v in cnt5_l1_t1.items() if v >= 2})
        _add_pair("mw2_cnt5_t1_ge3", {k for k, v in cnt5_l3_t1.items() if v >= 3}, {k for k, v in cnt5_l1_t1.items() if v >= 3})
        _add_pair("mw2_cnt5_t3_ge3", {k for k, v in cnt5_l3_t3.items() if v >= 3}, {k for k, v in cnt5_l1_t3.items() if v >= 3})
        # Check RD075 contrast: exactly D1/D2 vs D3+
        _add_pair("ref_strk_eq2", {c1_recs[i_sd]["l3_id_1"]} if i_sd >= 0 and c1_recs[i_sd]["strk_l3_top1"] == 2 else set(),
                  {c1_recs[i_sd]["l1_name_1"]} if i_sd >= 0 and c1_recs[i_sd]["strk_l1_top1"] == 2 else set())

        # MW3: Track Equal-Weight Momentum & Active MA10 Wave (strictly <= sig_date)
        m3_day = l3_mom.get(sd, {})
        m1_day = l1_mom.get(sd, {})
        mom_l3_top10_ma = {tid for tid, v in m3_day.items() if (v["rk5"] >= 0.90) and v["abv5"] and v["m5_gt_m10"]}
        mom_l1_top10_ma = {tid for tid, v in m1_day.items() if (v["rk5"] >= 0.90) and v["abv5"] and v["m5_gt_m10"]}
        aw_l3_ma10 = {tid for tid, v in m3_day.items() if v["active_ma10"]}
        aw_l1_ma10 = {tid for tid, v in m1_day.items() if v["active_ma10"]}
        t2_l3_cur = ds_top2_l3.get(sd, set()); t2_l1_cur = ds_top2_l1.get(sd, set())
        t3_l3_cur = ds_top3_l3.get(sd, set()); t3_l1_cur = ds_top3_l1.get(sd, set())
        # Pure momentum control (NO astock2)
        _add_pair("mw3_pure_mom10_ma", mom_l3_top10_ma, mom_l1_top10_ma)
        _add_pair("mw3_pure_ma10wave", aw_l3_ma10, aw_l1_ma10)
        # Momentum + astock2 Top2 / Past5d Top2
        _add_pair("mw3_t2_mom10_ma", t2_l3_cur & mom_l3_top10_ma, t2_l1_cur & mom_l1_top10_ma)
        _add_pair("mw3_p5t2_mom10_ma", p5_l3_t2 & mom_l3_top10_ma, p5_l1_t2 & mom_l1_top10_ma)
        _add_pair("mw3_p5t2_ma10wave", p5_l3_t2 & aw_l3_ma10, p5_l1_t2 & aw_l1_ma10)
        _add_pair("mw3_p5t1_ma10wave", set(cnt5_l3_t1.keys()) & aw_l3_ma10, set(cnt5_l1_t1.keys()) & aw_l1_ma10)
        _add_pair("mw3_c1_5d_ma10wave", _c1_win(idx_t1_0_5, "c1_buy")[0] & aw_l3_ma10, _c1_win(idx_t1_0_5, "c1_buy")[1] & aw_l1_ma10)

        # MW4: Monthly mainline_wave_regime_pit L1 regime (strictly as_of_date <= sig_date)
        mwr_idx = bisect.bisect_right(mwr_dts, sd) - 1
        mwr_map = mwr_by_dt.get(mwr_dts[mwr_idx], {}) if mwr_idx >= 0 else {}
        l1_zhusheng = {l1 for l1, tg in mwr_map.items() if tg == "主升领涨"}
        l1_up = {l1 for l1, tg in mwr_map.items() if tg in ("主升领涨", "强势轮动")}
        l1_fade = {l1 for l1, tg in mwr_map.items() if tg == "退潮走弱"}
        flags["mw4_zhusheng_l1"] = bool(my_l1_all & l1_zhusheng)
        flags["mw4_zhusheng_ta"] = bool(in_l3 and is_ta and (my_l1_core & l1_zhusheng))
        flags["mw4_zhusheng_l3"] = bool(in_l3 and (my_l1_core & l1_zhusheng))
        flags["mw4_up_l1"] = bool(my_l1_all & l1_up)
        flags["mw4_fade_l1"] = bool(my_l1_all & l1_fade)
        flags["mw4_zs_and_p5t2_ta"] = bool((my_l3 & p5_l3_t2 & ta_l3) and (my_l1_core & l1_zhusheng))
        flags["mw4_zs_and_p5t2_b1"] = bool((my_l1_all & p5_l1_t2) & l1_zhusheng)
        flags["mw4_zs_and_t3_b1"] = bool((my_l1_all & t3_l1_cur) & l1_zhusheng)

        # BONUS: stock_wave_elo_pit_5y (strictly as_of_date <= sig_date)
        el = elo_lut.get((sd, c6))
        if el:
            flags["elo_found"] = True
            flags["elo_core_tier"] = str(el["core_tier"])
            flags["elo_t1t2"] = str(el["core_tier"]) in ("T1_双硬核核心", "T2_中军与新切活票")
            flags["elo_t1"] = str(el["core_tier"]) == "T1_双硬核核心"
            flags["elo_rk_l2_le10"] = int(el["rank_in_l2"]) <= 10
            flags["elo_rk_l2_le20"] = int(el["rank_in_l2"]) <= 20
            flags["elo_score_ge50"] = float(el["total_score"]) >= 50.0
            flags["elo_we_rk_le10"] = int(el["wave_elo_rank_in_l2"]) <= 10
            flags["elo_proven"] = str(el["fatigue_stage"]) in ("PROVEN_2_3", "VETERAN_4PLUS")
            flags["elo_total_score"] = float(el["total_score"])
        else:
            flags["elo_found"] = False
            flags["elo_core_tier"] = "NONE"
            flags["elo_t1t2"] = False
            flags["elo_t1"] = False
            flags["elo_rk_l2_le10"] = False
            flags["elo_rk_l2_le20"] = False
            flags["elo_score_ge50"] = False
            flags["elo_we_rk_le10"] = False
            flags["elo_proven"] = False
            flags["elo_total_score"] = np.nan

        out_rows.append(flags)

    tdf = pd.DataFrame(out_rows, index=df.index)
    res = pd.concat([df.reset_index(drop=True), tdf.reset_index(drop=True)], axis=1)
    return res, freq_df
