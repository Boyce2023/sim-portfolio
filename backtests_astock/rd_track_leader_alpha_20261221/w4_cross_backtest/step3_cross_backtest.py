#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_cross_backtest.py — Full 2x2 Event x Youzi cross-matrix backtest & D15 audit."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w4_cross_backtest"
PANEL_PQ = OUT_DIR / "panel_track_stocks_2y.parquet"
EVENTS_PQ = OUT_DIR / "pit_events_221.parquet"
FEISHU_JSON = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/research_feishu_buwen_selected_roster.json"
C_COLS = [f"c{h:02d}" for h in range(1, 16)]
CSI_COLS = [f"csi_c{h:02d}" for h in range(1, 16)]


def add_strategy_flags(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # Fundamental events (strictly PIT <= sig_date, 60d default + 30d/90d/avail)
    d["ev_e1_raw"] = d["e1_60"] > 0
    d["ev_e1_deep"] = (d["e1_60"] > 0) & ((d["ret_60d"] <= -10.0) | (d["dd_60d_hl"] <= -20.0) | (d["dist_ma60"] <= 0.0))
    d["ev_e1_gov"] = d["e1_gov60"] > 0
    d["ev_e2"] = d["e2_60"] > 0
    d["ev_e3_all"] = d["e3_60"] > 0
    d["ev_e3_turn"] = d["e3_turn60"] > 0
    d["ev_e3_100"] = (d["e3_y100_60"] > 0) | (d["e3_turn60"] > 0)
    d["ev_e4"] = d["e4_60"] > 0
    d["ev_tam_np"] = d["ev_e2"] | d["ev_e3_all"] | d["ev_e4"]  # TAM + NetProfit + M&A
    d["ev_any60"] = d["ev_e1_raw"] | d["ev_e2"] | d["ev_e3_all"] | d["ev_e4"]
    d["ev_any30"] = (d["e1_30"] + d["e2_30"] + d["e3_30"] + d["e4_30"]) > 0
    d["ev_any90"] = (d["e1_90"] + d["e2_90"] + d["e3_90"] + d["e4_90"]) > 0
    d["ev_avail60"] = (d["e1_av60"] + d["e2_av60"] + d["e3_av60"] + d["e4_av60"]) > 0

    # E5 Youzi / Tape Identity (strictly PIT <= sig_date)
    d["non_micro_mid"] = (d["float_mv_yi"] >= 15.0) & (d["amt_20d_mean"] >= 0.5) & (d["float_mv_yi"] <= 500.0)
    d["yz_zt60"] = (d["zt_cnt_60d"] >= 1) & d["non_micro_mid"]
    d["yz_zt60_2"] = (d["zt_cnt_60d"] >= 2) & d["non_micro_mid"]
    d["yz_active"] = (
        d["non_micro_mid"]
        & ((d["zt_cnt_60d"] >= 1) | d["zt_5d"] | (d["wave_lead_cnt"] >= 1) | ((d["vr20"] >= 1.8) & (d["ret_t0"] >= 3.0)))
    )
    d["yz_lead"] = d["non_micro_mid"] & (d["zt_cnt_60d"] >= 1) & (
        (d["rk1_in_track"] <= 3) | (d["rk5_in_track"] <= 3) | d["zt_5d"] | ((d["vr20"] >= 1.5) & (d["ret_t0"] >= 2.0))
    )
    # Composite youzi score for top-1/top-2 ranking inside track
    d["yz_score"] = (
        np.minimum(d["zt_cnt_60d"], 6.0) * 1.5
        + np.minimum(d["max_streak_60d"], 5.0) * 1.2
        + d["zt_5d"].astype(float) * 2.0
        + (d["rk5_in_track"] <= 3).astype(float) * 1.5
        + np.clip(d["vr20"].fillna(1.0), 0.0, 5.0) * 0.5
        + (d["wave_elo_score"].fillna(1000.0) - 1000.0) / 100.0
    )
    d["ev_score"] = (
        d["ev_e3_100"].astype(float) * 2.5
        + d["ev_e2"].astype(float) * 2.0
        + d["ev_e4"].astype(float) * 2.0
        + d["ev_e1_deep"].astype(float) * 1.5
        + d["ev_e3_all"].astype(float) * 1.0
    )
    # Research 4 anti-intuitive rules + research 5y PIT flags + A1 tape identity (#183)
    d["res_ev_any60"] = (d["res_e1_60d"] + d["res_e2_60d"] + d["res_e3_60d"] + d["res_e4_60d"] + d["res_e5_60d"] + d["res_e6_60d"] + d["res_e7_60d"] + d["res_e8_60d"]) > 0
    d["res_clean_base"] = (~d["bad_earn_90d"]) & (~d["is_microcap_pit"].fillna(False)) & (~d["is_megacap_pit"].fillna(False))
    d["res_deduct_pos"] = (d["deduct_np_yoy"] >= 20.0) & (~d["bad_earn_90d"])
    d["res_blindspot_break"] = d["zero_broker_180d"] & (d["ev_any60"] | (d["res_e8_60d"] > 0) | (d["res_e4_60d"] > 0) | (d["res_e7_60d"] > 0))
    d["res_chip_clear"] = d["chip_clear_60d"] & (~d["bad_earn_90d"])
    d["a1_yz_strict"] = (~d["is_microcap_pit"].fillna(False)) & (~d["is_megacap_pit"].fillna(False)) & ((d["zt_cnt_60d"] >= 1) | (d["zt_cnt_120d"].fillna(0) >= 2) | (d["wave_elo_pct_in_l2"].fillna(0) >= 0.70))
    # W2 C03_ELO_RET_VR5 rank score inside each (trade_date, tid)
    g_rk_elo = d.groupby(["trade_date", "tid"])["wave_elo_score"].rank(pct=True).fillna(0.5)
    g_rk_ret = d.groupby(["trade_date", "tid"])["ret_t0"].rank(pct=True).fillna(0.5)
    g_rk_vr5 = d.groupby(["trade_date", "tid"])["vr_5d"].rank(pct=True).fillna(0.5)
    d["c03_score"] = 0.35 * g_rk_elo + 0.35 * g_rk_ret + 0.30 * g_rk_vr5
    return d


def eval_daily_baskets(sub: pd.DataFrame, mask: pd.Series, fallback_all: bool = False, top_k: int | None = None, rank_col: str = "yz_score") -> pd.DataFrame:
    """Compute exact per-(trade_date, tid) basket daily 15d curve + live exit + CSI300."""
    buy_sub = sub[sub["buyable"]].copy()
    hit_df = buy_sub[mask.loc[buy_sub.index]].copy()
    if top_k is not None and not hit_df.empty:
        hit_df = hit_df.sort_values(["trade_date", "tid", rank_col], ascending=[True, True, False]).groupby(["trade_date", "tid"], as_index=False).head(top_k)

    # Group track EW baseline per (trade_date, tid)
    base_grp = buy_sub.groupby(["trade_date", "tid"], sort=True)
    hit_groups = {k: g for k, g in hit_df.groupby(["trade_date", "tid"], sort=False)} if not hit_df.empty else {}

    recs: list[dict[str, Any]] = []
    for (dt, tid), bg in base_grp:
        hg = hit_groups.get((dt, tid))
        is_hit = (hg is not None) and (len(hg) > 0)
        use = hg if is_hit else (bg if fallback_all else None)
        if use is None or len(use) == 0:
            continue
        r0 = bg.iloc[0]
        avail = int(r0["avail_days"])
        H = min(15, avail)
        c_mat = use[C_COLS[:H]].to_numpy(dtype=np.float64)
        # Basket equal-weight curve from T+1 open
        curve = np.nanmean(c_mat, axis=0)
        b_mat = bg[C_COLS[:H]].to_numpy(dtype=np.float64)
        base_curve = np.nanmean(b_mat, axis=0)
        csi_curve = r0[CSI_COLS[:H]].to_numpy(dtype=np.float64)

        max15 = float(np.nanmax(curve)) if H >= 15 else np.nan
        pday = float(np.nanargmax(curve) + 1) if H >= 15 else np.nan
        base_max15 = float(np.nanmax(base_curve)) if H >= 15 else np.nan

        # Live exit on basket NAV
        nav = 1.0 + curve / 100.0
        exit_h = H - 1
        if H >= 6:
            for h in range(5, H):
                if (nav[h] < nav[h - 4:h + 1].mean()) and (nav[h - 1] < nav[h - 5:h].mean()):
                    exit_h = h
                    break
        live_r = float(curve[exit_h])
        csi_live_r = float(csi_curve[exit_h]) if np.isfinite(csi_curve[exit_h]) else np.nan

        b_nav = 1.0 + base_curve / 100.0
        b_exit_h = H - 1
        if H >= 6:
            for h in range(5, H):
                if (b_nav[h] < b_nav[h - 4:h + 1].mean()) and (b_nav[h - 1] < b_nav[h - 5:h].mean()):
                    b_exit_h = h
                    break
        base_live_r = float(base_curve[b_exit_h])

        recs.append({
            "trade_date": dt, "buy_date": r0["buy_date"], "ym": r0["ym"],
            "has_zsxq": bool(r0["has_zsxq"]), "c1_buy": bool(r0["c1_buy"]),
            "avail_days": avail, "track_rank": int(r0["track_rank"]),
            "tid": tid, "group": r0["group"], "l3": r0["l3"],
            "is_hit": is_hit, "n_picked": int(len(use)), "n_track": int(len(bg)),
            "d5": float(curve[4]) if H >= 5 else np.nan,
            "d10": float(curve[9]) if H >= 10 else np.nan,
            "d15": float(curve[14]) if H >= 15 else np.nan,
            "max15": max15, "peak_day15": pday,
            "live_ret": live_r, "live_days": float(exit_h + 1),
            "base_d5": float(base_curve[4]) if H >= 5 else np.nan,
            "base_d10": float(base_curve[9]) if H >= 10 else np.nan,
            "base_d15": float(base_curve[14]) if H >= 15 else np.nan,
            "base_max15": base_max15,
            "base_live": base_live_r,
            "csi_d5": float(csi_curve[4]) if H >= 5 else np.nan,
            "csi_d10": float(csi_curve[9]) if H >= 10 else np.nan,
            "csi_d15": float(csi_curve[14]) if H >= 15 else np.nan,
            "csi_live": csi_live_r,
        })
    return pd.DataFrame(recs)


def summarize_baskets(bdf: pd.DataFrame, total_sig_days: int, cost_bps: float = 120.0) -> dict[str, Any]:
    if bdf.empty:
        return {"n_days": 0, "hit_rate_pct": 0.0}
    cost = cost_bps / 100.0  # 120 bps = 1.20%
    # Equal-weight per day if multiple tracks (e.g. top-3)
    day_df = bdf.groupby("trade_date", as_index=False).mean(numeric_only=True)
    n = len(day_df)
    m15 = day_df["max15"].dropna()
    bm15 = day_df["base_max15"].dropna()
    d5, bd5 = day_df["d5"].dropna() - cost, day_df["base_d5"].dropna() - cost
    d10, bd10 = day_df["d10"].dropna() - cost, day_df["base_d10"].dropna() - cost
    d15, bd15 = day_df["d15"].dropna() - cost, day_df["base_d15"].dropna() - cost
    lv, blv = day_df["live_ret"].dropna() - cost, day_df["base_live"].dropna() - cost
    csi10 = day_df["csi_d10"].dropna()
    csilv = day_df["csi_live"].dropna()

    def _wr_po(s: pd.Series) -> tuple[float, float]:
        if s.empty: return 0.0, 0.0
        wr = float((s > 0).mean() * 100.0)
        w = s[s > 0].mean()
        l = s[s <= 0].mean()
        po = float(w / abs(l)) if (pd.notna(w) and pd.notna(l) and l < 0) else np.nan
        return round(wr, 1), round(po, 2) if np.isfinite(po) else 99.0

    wr10, po10 = _wr_po(d10)
    wrlv, polv = _wr_po(lv)
    # 3-tier distribution of max15 (gross, aligned with rd076)
    t_lt5 = float((m15 < 5.0).mean() * 100.0) if len(m15) else 0.0
    t_5_10 = float(((m15 >= 5.0) & (m15 < 10.0)).mean() * 100.0) if len(m15) else 0.0
    t_ge10 = float((m15 >= 10.0).mean() * 100.0) if len(m15) else 0.0

    # 24-month monthly consistency (beat track EW on D10 and max15)
    day_df["ym_s"] = day_df["trade_date"].str[:7]
    m_grp = day_df.groupby("ym_s")[["max15", "base_max15", "d10", "base_d10", "live_ret", "base_live"]].mean()
    m_beat_m15 = int((m_grp["max15"] > m_grp["base_max15"]).sum())
    m_beat_d10 = int((m_grp["d10"] > m_grp["base_d10"]).sum())
    m_beat_lv = int((m_grp["live_ret"] > m_grp["base_live"]).sum())

    return {
        "n_days": n,
        "hit_rate_pct": round(n / max(total_sig_days, 1) * 100.0, 1),
        "avg_picked": round(float(day_df["n_picked"].mean()), 2),
        "max15_0bps": round(float(m15.mean()), 2) if len(m15) else np.nan,
        "max15_med": round(float(m15.median()), 2) if len(m15) else np.nan,
        "max15_120bps": round(float((m15 - cost).mean()), 2) if len(m15) else np.nan,
        "max15_ex_trk_pp": round(float((m15 - bm15).mean()), 2) if len(m15) else np.nan,
        "peak_day": round(float(day_df["peak_day15"].mean()), 1),
        "tier_lt5": round(t_lt5, 1), "tier_5_10": round(t_5_10, 1), "tier_ge10": round(t_ge10, 1),
        "d5_0bps": round(float((d5 + cost).mean()), 2), "d5_net": round(float(d5.mean()), 2),
        "d5_ex_trk": round(float((d5 - bd5).mean()), 2),
        "d10_0bps": round(float((d10 + cost).mean()), 2), "d10_net": round(float(d10.mean()), 2),
        "d10_ex_trk": round(float((d10 - bd10).mean()), 2),
        "d10_ex_csi": round(float((d10 - csi10.reindex(d10.index)).mean()), 2),
        "d15_net": round(float(d15.mean()), 2), "d15_ex_trk": round(float((d15 - bd15).mean()), 2),
        "live_0bps": round(float((lv + cost).mean()), 2), "live_net": round(float(lv.mean()), 2),
        "live_ex_trk": round(float((lv - blv).mean()), 2),
        "live_ex_csi": round(float((lv - csilv.reindex(lv.index)).mean()), 2),
        "live_days": round(float(day_df["live_days"].mean()), 1),
        "wr_d10": wr10, "po_d10": po10, "wr_live": wrlv, "po_live": polv,
        "m_total": int(len(m_grp)), "m_beat_m15": m_beat_m15, "m_beat_d10": m_beat_d10, "m_beat_lv": m_beat_lv,
    }


def simulate_slot_rotation(bdf: pd.DataFrame, cal: list[str], n_slots: int = 1, cost_bps: float = 120.0, use_col: str = "live_ret") -> dict[str, Any]:
    """D15 non-overlapping 1-slot or 2-slot sequential rotation simulation."""
    if bdf.empty:
        return {"n_trades": 0, "nav": 1.0, "csi_nav": 1.0, "ex_csi_pp": 0.0, "mdd_pct": 0.0}
    day_df = bdf.groupby("trade_date", as_index=False).mean(numeric_only=True).sort_values("trade_date")
    d2i = {d: i for i, d in enumerate(cal)}
    cost = cost_bps / 10000.0
    free_idx = [0] * n_slots
    slot_nav = [1.0] * n_slots
    csi_nav = [1.0] * n_slots
    eq_hist = [1.0]
    n_tr = 0
    wins = 0
    for r in day_df.itertuples(index=False):
        if r.trade_date not in d2i:
            continue
        buy_i = d2i[r.trade_date] + 1
        hold_d = int(round(r.live_days)) if use_col == "live_ret" else 10
        ret_v = float(getattr(r, use_col)) / 100.0
        csi_v = float(r.csi_live if use_col == "live_ret" else r.csi_d10) / 100.0
        if not (np.isfinite(ret_v) and np.isfinite(csi_v)):
            continue
        # Find earliest free slot
        avail_slots = [s for s in range(n_slots) if free_idx[s] <= buy_i]
        if not avail_slots:
            continue
        s = avail_slots[0]
        net_r = (1.0 + ret_v) * (1.0 - cost) - 1.0
        slot_nav[s] *= (1.0 + net_r)
        csi_nav[s] *= (1.0 + csi_v)
        free_idx[s] = buy_i + hold_d
        n_tr += 1
        if net_r > 0:
            wins += 1
        eq_hist.append(float(np.mean(slot_nav)))
    eq = np.array(eq_hist)
    mdd = float((eq / np.maximum.accumulate(eq) - 1.0).min() * 100.0)
    tot_nav = float(np.mean(slot_nav))
    tot_csi = float(np.mean(csi_nav))
    return {
        "n_trades": n_tr,
        "wr_pct": round(wins / max(n_tr, 1) * 100.0, 1),
        "nav": round(tot_nav, 3),
        "ret_pct": round((tot_nav - 1.0) * 100.0, 1),
        "csi_nav": round(tot_csi, 3),
        "csi_ret_pct": round((tot_csi - 1.0) * 100.0, 1),
        "ex_csi_pp": round((tot_nav - tot_csi) * 100.0, 1),
        "mdd_pct": round(mdd, 1),
    }


def run_feishu_crosscheck(df: pd.DataFrame) -> pd.DataFrame:
    """Compare E1..E5 hit rates between Buwen's 71 Feishu underlined stocks vs non-selected L3 peers."""
    fr = json.loads(FEISHU_JSON.read_text(encoding="utf-8"))
    buwen_codes: set[str] = set(fr.get("unique_underlined_codes", []))
    # Also add today's robotics top-5 + 600315 mentioned by Buwen
    buwen_codes |= {"603119", "603926", "300508", "300461", "603051", "600315"}
    seg_pool_codes: set[str] = set()
    for dval in fr.get("docs", {}).values():
        for sg in dval.get("reviewed_segments", []):
            seg_pool_codes.update(str(c).zfill(6) for c in sg.get("l3_pool_codes", []))

    sub = df[df["code6"].isin(seg_pool_codes)].copy()
    sub["is_buwen"] = sub["code6"].isin(buwen_codes)
    ev_df = pd.read_parquet(EVENTS_PQ)
    ev_sub = ev_df[ev_df["code6"].isin(seg_pool_codes)]
    ev_pivot = ev_sub.groupby(["code6", "event_type"]).size().unstack(fill_value=0)
    for col in ("E1", "E2", "E3", "E4"):
        if col not in ev_pivot.columns:
            ev_pivot[col] = 0

    rows = []
    for flag, lbl in ((True, "Buwen_Selected_71+"), (False, "Peer_Not_Selected")):
        cs = sorted(c for c in seg_pool_codes if (c in buwen_codes) == flag)
        ep = ev_pivot.reindex(cs).fillna(0)
        ps = sub[sub["is_buwen"] == flag]
        rows.append({
            "group": lbl, "n_stocks": len(cs),
            "pct_any_E1_E4_2y": round(float((ep[["E1","E2","E3","E4"]].sum(axis=1) > 0).mean() * 100.0), 1),
            "pct_E1_2y": round(float((ep["E1"] > 0).mean() * 100.0), 1),
            "pct_E2_2y": round(float((ep["E2"] > 0).mean() * 100.0), 1),
            "pct_E3_2y": round(float((ep["E3"] > 0).mean() * 100.0), 1),
            "pct_E4_2y": round(float((ep["E4"] > 0).mean() * 100.0), 1),
            "panel_obs": len(ps),
            "panel_yz_rate_pct": round(float(ps["yz_zt60"].mean() * 100.0), 1) if len(ps) else 0.0,
            "panel_ev_rate_pct": round(float(ps["ev_any60"].mean() * 100.0), 1) if len(ps) else 0.0,
            "panel_res_rate_pct": round(float((ps["ev_any60"] & ps["yz_zt60"]).mean() * 100.0), 1) if len(ps) else 0.0,
            "panel_max15": round(float(ps["max15"].mean()), 2) if len(ps) else np.nan,
            "panel_d10": round(float(ps["ret_d10"].mean()), 2) if len(ps) else np.nan,
        })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(PANEL_PQ)
    df = add_strategy_flags(df)
    cal = sorted(df["trade_date"].unique().tolist())

    # Define 2x2 strategy masks + sub-variants
    strats: list[tuple[str, pd.Series, bool, int | None, str]] = [
        ("01_Track_EW_Base", pd.Series(True, index=df.index), True, None, "yz_score"),
        ("02_EventOnly_AnyE1_E4", df["ev_any60"], False, None, "ev_score"),
        ("02a_EventOnly_E1_GovTurn", df["ev_e1_raw"], False, None, "ev_score"),
        ("02b_EventOnly_E1_Deep", df["ev_e1_deep"], False, None, "ev_score"),
        ("02c_EventOnly_E2_TAM", df["ev_e2"], False, None, "ev_score"),
        ("02d_EventOnly_E3_NetProfit", df["ev_e3_all"], False, None, "ev_score"),
        ("02e_EventOnly_E3_TurnOr100", df["ev_e3_100"], False, None, "ev_score"),
        ("02f_EventOnly_E4_MA", df["ev_e4"], False, None, "ev_score"),
        ("02g_EventOnly_TAM_NP_MA", df["ev_tam_np"], False, None, "ev_score"),
        ("03_YouziOnly_ZT60_Mid", df["yz_zt60"], False, None, "yz_score"),
        ("03a_YouziOnly_Active", df["yz_active"], False, None, "yz_score"),
        ("03b_YouziOnly_LeadTop3", df["yz_lead"], False, None, "yz_score"),
        ("03c_YouziOnly_ZT60_Top1", df["yz_zt60"], False, 1, "yz_score"),
        ("04_Resonance_AnyE_x_ZT60", df["ev_any60"] & df["yz_zt60"], False, None, "yz_score"),
        ("04a_Resonance_TamNpMa_x_ZT60", df["ev_tam_np"] & df["yz_zt60"], False, None, "yz_score"),
        ("04b_Resonance_TamNpMa_x_Lead", df["ev_tam_np"] & df["yz_lead"], False, None, "yz_score"),
        ("04c_Resonance_E1Deep_x_ZT60", df["ev_e1_deep"] & df["yz_zt60"], False, None, "yz_score"),
        ("04d_Resonance_E2_x_ZT60", df["ev_e2"] & df["yz_zt60"], False, None, "yz_score"),
        ("04e_Resonance_E3_x_ZT60", df["ev_e3_all"] & df["yz_zt60"], False, None, "yz_score"),
        ("04f_Resonance_E4_x_ZT60", df["ev_e4"] & df["yz_zt60"], False, None, "yz_score"),
        ("04g_Resonance_AnyE_x_ZT60_Top1", df["ev_any60"] & df["yz_zt60"], False, 1, "yz_score"),
        ("04h_Resonance_AnyE_x_ZT60_FallbackEW", df["ev_any60"] & df["yz_zt60"], True, None, "yz_score"),
        ("04i_Resonance_TamNpMa_x_ZT60_FallbackEW", df["ev_tam_np"] & df["yz_zt60"], True, None, "yz_score"),
        # Research 4 anti-intuitive rules x A1 youzi tape (#183)
        ("05a_Research_Flags60_Only", df["res_ev_any60"], False, None, "ev_score"),
        ("05b_Research_CleanBase_x_A1YZ", df["res_clean_base"] & df["a1_yz_strict"], False, None, "yz_score"),
        ("05c_Research_Deduct20_x_YZ", df["res_deduct_pos"] & df["yz_zt60"], False, None, "yz_score"),
        ("05d_Research_Blindspot_x_YZ", df["res_blindspot_break"] & df["yz_zt60"], False, None, "yz_score"),
        ("05e_Research_ChipClear_x_YZ", df["res_chip_clear"] & df["yz_zt60"], False, None, "yz_score"),
        ("05f_Research_All4_x_A1YZ", (df["ev_any60"] | df["res_deduct_pos"] | df["res_chip_clear"]) & df["res_clean_base"] & df["a1_yz_strict"], False, None, "yz_score"),
        ("06a_W2_C03_Top1", pd.Series(True, index=df.index), False, 1, "c03_score"),
        ("06b_Research_CleanBase_x_C03Top1", df["res_clean_base"], False, 1, "c03_score"),
        ("06c_Research_All4_x_C03Top1", (df["ev_any60"] | df["res_deduct_pos"] | df["res_chip_clear"]) & df["res_clean_base"], False, 1, "c03_score"),
        # Perturbation & strict PIT sensitivity
        ("P1_Res_30d_x_ZT60", df["ev_any30"] & df["yz_zt60"], False, None, "yz_score"),
        ("P2_Res_90d_x_ZT60", df["ev_any90"] & df["yz_zt60"], False, None, "yz_score"),
        ("P3_Res_Avail60_x_ZT60", df["ev_avail60"] & df["yz_zt60"], False, None, "yz_score"),
        ("P4_Res_AnyE_x_ZT60_ge2", df["ev_any60"] & df["yz_zt60_2"], False, None, "yz_score"),
        ("P5_Res_AnyE_x_ZT60_NoCapFilter", df["ev_any60"] & (df["zt_cnt_60d"] >= 1), False, None, "yz_score"),
    ]

    # Universes to evaluate
    universes = {
        "zsxq_full15_top1": (df["has_zsxq"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1),
        "zsxq_c1_top1": (df["has_zsxq"]) & (df["c1_buy"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1),
        "zsxq_full15_top3": (df["has_zsxq"]) & (df["avail_days"] >= 15),
        "all_full15_top1": (df["avail_days"] >= 15) & (df["track_rank"] == 1),
        "y2025_zsxq_top1": (df["has_zsxq"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1) & (df["trade_date"].str.startswith("2025")),
        "y2026_zsxq_top1": (df["has_zsxq"]) & (df["avail_days"] >= 15) & (df["track_rank"] == 1) & (df["trade_date"].str.startswith("2026")),
    }

    main_rows = []
    slot_rows = []
    for u_name, u_mask in universes.items():
        u_df = df[u_mask]
        tot_d = int(u_df["trade_date"].nunique())
        for s_name, s_mask, fb, topk, rcol in strats:
            if u_name not in ("zsxq_full15_top1", "zsxq_c1_top1") and s_name.startswith("P"):
                continue
            bdf = eval_daily_baskets(u_df, s_mask.loc[u_df.index], fallback_all=fb, top_k=topk, rank_col=rcol)
            st = summarize_baskets(bdf, tot_d, cost_bps=120.0)
            st["universe"] = u_name
            st["strategy"] = s_name
            main_rows.append(st)
            if u_name in ("zsxq_full15_top1", "zsxq_c1_top1", "y2025_zsxq_top1", "y2026_zsxq_top1") and not s_name.startswith("P"):
                s1 = simulate_slot_rotation(bdf, cal, n_slots=1, cost_bps=120.0, use_col="live_ret")
                s2 = simulate_slot_rotation(bdf, cal, n_slots=2, cost_bps=120.0, use_col="live_ret")
                slot_rows.append({"universe": u_name, "strategy": s_name, **{f"s1_{k}": v for k, v in s1.items()}, **{f"s2_{k}": v for k, v in s2.items()}})

    pd.DataFrame(main_rows).to_csv(OUT_DIR / "w4_cross_matrix_results.csv", index=False)
    pd.DataFrame(slot_rows).to_csv(OUT_DIR / "w4_slot_rotation_d15.csv", index=False)

    # Hit vs Miss breakdown on zsxq_full15_top1
    u_df = df[universes["zsxq_full15_top1"]]
    hm_rows = []
    for lbl, m_key in [("AnyE_x_ZT60", df["ev_any60"] & df["yz_zt60"]), ("TamNpMa_x_ZT60", df["ev_tam_np"] & df["yz_zt60"])]:
        hit_b = eval_daily_baskets(u_df, m_key.loc[u_df.index], fallback_all=False)
        hit_dates = set(hit_b["trade_date"])
        # Track EW on hit days vs miss days
        base_b = eval_daily_baskets(u_df, pd.Series(True, index=u_df.index), fallback_all=True)
        for grp_lbl, sub_b in [
            (f"{lbl}_Resonance_HitDays", hit_b),
            (f"{lbl}_TrackEW_on_HitDays", base_b[base_b["trade_date"].isin(hit_dates)]),
            (f"{lbl}_TrackEW_on_MissDays", base_b[~base_b["trade_date"].isin(hit_dates)]),
        ]:
            st = summarize_baskets(sub_b, int(u_df["trade_date"].nunique()), cost_bps=120.0)
            st["group"] = grp_lbl
            hm_rows.append(st)
    pd.DataFrame(hm_rows).to_csv(OUT_DIR / "w4_hit_vs_miss.csv", index=False)

    # Sector / Industry camp breakdown (3 macro camps + 7 groups) on zsxq_full15_top1
    camp_map = {"科技": "科技成长", "高端制造": "科技成长", "消费": "消费医药", "医疗": "消费医药", "能源": "周期能源", "有色": "周期能源", "中国宏观": "周期能源"}
    u_df = u_df.copy()
    u_df["camp"] = u_df["group"].map(camp_map).fillna("其他")
    sec_rows = []
    sec_strats = [
        ("01_Track_EW", pd.Series(True, index=df.index)),
        ("02a_E1_Deep", df["ev_e1_deep"]),
        ("02c_E2_TAM", df["ev_e2"]),
        ("02d_E3_NetProfit", df["ev_e3_all"]),
        ("02f_E4_MA", df["ev_e4"]),
        ("03_Youzi_ZT60", df["yz_zt60"]),
        ("04_Res_AnyE_x_ZT60", df["ev_any60"] & df["yz_zt60"]),
        ("04a_Res_TamNpMa_x_ZT60", df["ev_tam_np"] & df["yz_zt60"]),
        ("04c_Res_E1Deep_x_ZT60", df["ev_e1_deep"] & df["yz_zt60"]),
        ("04d_Res_E2_x_ZT60", df["ev_e2"] & df["yz_zt60"]),
        ("04e_Res_E3_x_ZT60", df["ev_e3_all"] & df["yz_zt60"]),
        ("04f_Res_E4_x_ZT60", df["ev_e4"] & df["yz_zt60"]),
    ]
    for dim_col in ("camp", "group"):
        for dim_val, g_df in u_df.groupby(dim_col):
            tot_d = int(g_df["trade_date"].nunique())
            for s_name, s_mask in sec_strats:
                bdf = eval_daily_baskets(g_df, s_mask.loc[g_df.index], fallback_all=(s_name == "01_Track_EW"))
                st = summarize_baskets(bdf, tot_d, cost_bps=120.0)
                st["dim"] = dim_col
                st["sector"] = dim_val
                st["strategy"] = s_name
                sec_rows.append(st)
    pd.DataFrame(sec_rows).to_csv(OUT_DIR / "w4_sector_breakdown.csv", index=False)

    # Buwen Feishu 71-stock roster cross-check
    fc_df = run_feishu_crosscheck(df[df["avail_days"] >= 15])
    fc_df.to_csv(OUT_DIR / "w4_feishu_crosscheck.csv", index=False)

    print(f"[Step3 DONE in {time.time()-t0:.1f}s] Saved 5 CSVs to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
