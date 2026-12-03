#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
daily_mainline_resonance_radar.py
=================================
Production-ready, zero-lookahead (strictly PIT <= asof) daily mainline scorecard
and capital rotation radar across Dual-Layer Taxonomy (131 SW2 x 60 SUB_THEME).

Usage:
  python3.13 daily_mainline_resonance_radar.py --asof 2026-12-02
  python3.13 daily_mainline_resonance_radar.py --asof 2026-12-02 --codes 688636,300287,688386
  python3.13 daily_mainline_resonance_radar.py --asof 2026-12-03 --rebuild --json

Hard Rules:
  - D12: Never import yfinance for A-shares.
  - Strictly PIT <= asof; SQLite connections strictly mode=ro, uri=True.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
PARQUET_PATH = OUT_DIR / "daily_mainline_reflexivity_pit.parquet"
STOCK_NPZ_PATH = CACHE_DIR / "stock_theme_pit_20261202.npz"
SIM_DIR = OUT_DIR.parent.parent
PM_CACHE_JSON = SIM_DIR / "data/20cm_deepopen_premarket_cache.json"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import step1_build_pit_panel as s1  # noqa: E402
import step2_scorecard_and_ablation as s2  # noqa: E402


def _load_or_build_asof(asof: str, rebuild: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    asof = str(asof)[:10]
    if (not rebuild) and PARQUET_PATH.exists() and STOCK_NPZ_PATH.exists():
        df_all = pd.read_parquet(PARQUET_PATH)
        max_dt = str(df_all["trade_date"].max())[:10]
        if asof <= max_dt:
            sub = df_all[df_all["trade_date"] <= asof].copy()
            # Resolve effective trading date <= asof strictly without peeking ahead
            dts = sorted(sub["trade_date"].unique())
            if not dts:
                raise ValueError(f"No trading dates <= {asof}")
            eff_dt = str(dts[-1])
            npz = np.load(STOCK_NPZ_PATH, allow_pickle=True)
            cal = list(npz["cal"])
            if eff_dt in cal:
                stock_lu = {
                    "cal": cal,
                    "codes": list(npz["codes"]),
                    "sw2_list": list(npz["sw2_list"]),
                    "sub_ids": list(npz["sub_ids"]),
                    "stock_sw2": npz["stock_sw2"],
                    "sub_mask": npz["sub_mask"],
                    "is_20": npz["is_20"],
                    "is_zt": npz["is_zt"],
                    "lhb_inst_net_yi": npz["lhb_inst_net_yi"],
                    "eff_dt": eff_dt,
                }
                return sub[sub["trade_date"] == eff_dt].copy(), stock_lu

    # Fresh causal build strictly truncated at asof
    panel, _ = s1.build_pit_panel(asof, save_stock_lookup=True)
    scored = s2.score_panel_all_tracks(panel)
    dts = sorted(scored["trade_date"].unique())
    eff_dt = str(dts[-1])
    npz = np.load(CACHE_DIR / f"stock_theme_pit_{asof.replace('-', '')}.npz", allow_pickle=True)
    stock_lu = {
        "cal": list(npz["cal"]),
        "codes": list(npz["codes"]),
        "sw2_list": list(npz["sw2_list"]),
        "sub_ids": list(npz["sub_ids"]),
        "stock_sw2": npz["stock_sw2"],
        "sub_mask": npz["sub_mask"],
        "is_20": npz["is_20"],
        "is_zt": npz["is_zt"],
        "lhb_inst_net_yi": npz["lhb_inst_net_yi"],
        "eff_dt": eff_dt,
    }
    return scored[scored["trade_date"] == eff_dt].copy(), stock_lu


def score_stocks_at_date(
    df_day: pd.DataFrame,
    stock_lu: dict[str, Any],
    codes_req: list[str],
) -> list[dict[str, Any]]:
    eff_dt = stock_lu["eff_dt"]
    d2i = {d: i for i, d in enumerate(stock_lu["cal"])}
    c2j = {c: j for j, c in enumerate(stock_lu["codes"])}
    ti = d2i.get(eff_dt)
    if ti is None:
        return []

    sub_lu = df_day[df_day["theme_layer"] == "SUB_THEME"].set_index("theme_id").to_dict("index")
    sw2_lu = df_day[df_day["theme_layer"] == "SW2"].set_index("theme_id").to_dict("index")

    out = []
    for raw_c in codes_req:
        c6 = str(raw_c).strip().split(".")[0].zfill(6)
        j = c2j.get(c6)
        if j is None:
            continue
        sw2_i = int(stock_lu["stock_sw2"][ti, j])
        sw2_nm = stock_lu["sw2_list"][sw2_i] if sw2_i >= 0 else ""
        sw_r = sw2_lu.get(sw2_nm, {})
        sw_t4 = float(sw_r.get("score_track4_reflex", 50.0))
        sw_t4_nb = float(sw_r.get("score_t4_no_brk_pen", sw_t4))
        sw_brk = int(sw_r.get("F_spiral_break_alert", 0))

        mval = int(stock_lu["sub_mask"][ti, j])
        subs = []
        for si, tid in enumerate(stock_lu["sub_ids"]):
            if (mval >> si) & 1:
                sr = sub_lu.get(tid)
                if sr:
                    subs.append({
                        "theme_id": tid,
                        "theme_name": sr["theme_name"],
                        "t4_reflex": float(sr["score_track4_reflex"]),
                        "t4_no_brk": float(sr["score_t4_no_brk_pen"]),
                        "t2_money": float(sr["score_track2_money"]),
                        "quad": str(sr["quadrant"]),
                        "spiral": float(sr["F_news_to_flow_spiral"]),
                        "brk": int(sr["F_spiral_break_alert"]),
                        "bcn08_2d": int(sr["F_beacon_20cm_08_cnt_2d"]),
                    })
        subs.sort(key=lambda x: x["t4_reflex"], reverse=True)
        if subs:
            bs = subs[0]
            dual_t4 = round(0.65 * bs["t4_reflex"] + 0.35 * sw_t4, 2)
            dual_t4_nb = round(0.65 * max(x["t4_no_brk"] for x in subs) + 0.35 * sw_t4_nb, 2)
        else:
            bs = {"theme_name": sw2_nm, "t4_reflex": sw_t4, "t2_money": float(sw_r.get("score_track2_money", 50.0)), "quad": str(sw_r.get("quadrant", "Q0_Neutral")), "spiral": float(sw_r.get("F_news_to_flow_spiral", 0.0)), "brk": sw_brk, "bcn08_2d": int(sw_r.get("F_beacon_20cm_08_cnt_2d", 0))}
            dual_t4 = round(sw_t4, 2)
            dual_t4_nb = round(sw_t4_nb, 2)

        is_20_zt_inst = bool(
            stock_lu["is_20"][j]
            and stock_lu["is_zt"][ti, j]
            and float(stock_lu["lhb_inst_net_yi"][ti, j]) >= 0.8
        )
        out.append({
            "code6": c6,
            "sw2": sw2_nm,
            "sw2_t4": round(sw_t4, 2),
            "best_sub": bs["theme_name"],
            "best_sub_t4": round(bs["t4_reflex"], 2),
            "best_sub_quad": bs["quad"],
            "best_sub_spiral": round(bs["spiral"], 2),
            "dual_cross_t4": dual_t4,
            "dual_cross_t4_no_brk": dual_t4_nb,
            "any_spiral_break": int(any(x["brk"] == 1 for x in subs) or sw_brk == 1),
            "any_beacon_08": int(any(x["bcn08_2d"] >= 1 for x in subs) or int(sw_r.get("F_beacon_20cm_08_cnt_2d", 0)) >= 1),
            "is_f1_beacon_today": is_20_zt_inst,
            "lhb_inst_net_yi_today": round(float(stock_lu["lhb_inst_net_yi"][ti, j]), 3),
        })
    out.sort(key=lambda x: x["dual_cross_t4"], reverse=True)
    return out


def build_daily_brief(df_day: pd.DataFrame, stock_lu: dict[str, Any], codes_req: list[str] | None = None) -> dict[str, Any]:
    eff_dt = stock_lu["eff_dt"]
    g_sub = df_day[(df_day["theme_layer"] == "SUB_THEME") & (df_day["n_const"] >= 5)].copy()
    g_sw2 = df_day[(df_day["theme_layer"] == "SW2") & (df_day["n_const"] >= 5)].copy()

    def _pack(df: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for r in df.itertuples(index=False):
            out.append({
                "theme_id": r.theme_id,
                "theme_name": r.theme_name,
                "t4_reflex": float(r.score_track4_reflex),
                "t4_no_brk_pen": float(r.score_t4_no_brk_pen),
                "t3_static": float(r.score_track3_static),
                "t2_money": float(r.score_track2_money),
                "t1_info": float(r.score_track1_info),
                "quadrant": str(r.quadrant),
                "amt_share_pct": round(float(r.amt_share * 100.0), 2),
                "up_dn_yi": round(float(r.F_up_dn_spread_yi), 2),
                "rel_sp_2d": round(float(r.F_rel_spread_ratio_2d), 3),
                "zt_1d": int(r.F_zt_1d),
                "bcn08_2d": int(r.F_beacon_20cm_08_cnt_2d),
                "news_z7": round(float(r.F_news_delta_7d) if pd.notna(r.F_news_delta_7d) else 0.0, 2),
                "waves_10d": int(r.F_catalyst_waves_10d),
                "spiral": round(float(r.F_news_to_flow_spiral), 2),
                "spiral_break": int(r.F_spiral_break_alert),
                "diff5": round(float(r.F_diffusion_relay_5d), 3),
                "theme_r1_pct": round(float(r.theme_r1) * 100.0, 2) if ("theme_r1" in df.columns and pd.notna(r.theme_r1)) else None,
                "other_top1_r1_pct": round(float(r.other_top1_r1) * 100.0, 2) if ("other_top1_r1" in df.columns and pd.notna(r.other_top1_r1)) else None,
            })
        return out

    top5_sub = g_sub.sort_values(["score_track4_reflex", "score_track2_money"], ascending=False).head(5)
    top5_sw2 = g_sw2.sort_values(["score_track4_reflex", "score_track2_money"], ascending=False).head(5)
    bleed_sub = g_sub[(g_sub["quadrant"] == "Q4_BleedSource") | ((g_sub["F_up_dn_spread_ratio"] < 0) & (g_sub["amt_share"] >= 0.02))].sort_values(
        ["F_up_dn_spread_2d_bps", "F_up_dn_spread_ratio"], ascending=True
    ).head(3)
    noise_sub = g_sub[(g_sub["quadrant"] == "Q3_EmptyNoise") | ((g_sub["F_news_delta_7d"] >= 0.70) & (g_sub["score_track2_money"] < 38.0))].sort_values(
        ["F_news_delta_7d", "score_track2_money"], ascending=[False, True]
    ).head(3)
    brk_sub = g_sub[g_sub["F_spiral_break_alert"] == 1].sort_values("amt_share", ascending=False)

    rot_out = g_sub[g_sub["amt_share"] >= 0.015].sort_values("F_rotation_velocity", ascending=True).head(3)
    rot_in = g_sub[g_sub["score_track4_reflex"] >= 45.0].sort_values("F_rotation_velocity", ascending=False).head(3)
    rot_int = round(float(rot_in["F_rotation_velocity"].mean() - rot_out["F_rotation_velocity"].mean()), 3) if (not rot_in.empty and not rot_out.empty) else 0.0

    # F1 today signals
    is20_today = stock_lu["is_20"]
    d2i = {d: i for i, d in enumerate(stock_lu["cal"])}
    ti = d2i.get(eff_dt)
    f1_today_codes = []
    if ti is not None:
        idx_f1 = np.where(is20_today & stock_lu["is_zt"][ti] & (stock_lu["lhb_inst_net_yi"][ti] >= 0.8))[0]
        f1_today_codes = [str(stock_lu["codes"][j]) for j in idx_f1]

    # Auto-append 20cm premarket cache codes if none provided & file matches date
    req = list(codes_req or [])
    if (not req) and PM_CACHE_JSON.exists():
        try:
            pm = json.loads(PM_CACHE_JSON.read_text())
            if pm.get("signal_date") == eff_dt:
                req = [str(x["code"]).zfill(6) for x in pm.get("candidates", [])]
        except Exception:
            pass
    if f1_today_codes:
        req = list(dict.fromkeys(req + f1_today_codes))

    stock_scores = score_stocks_at_date(df_day, stock_lu, req) if req else []

    q_counts = g_sub["quadrant"].value_counts().to_dict()
    return {
        "asof_date": eff_dt,
        "mkt_amt_yi": round(float(g_sub["mkt_amt_yi"].iloc[0]), 2) if not g_sub.empty else 0.0,
        "margin_avail_flag": int(g_sub["margin_avail_flag"].iloc[0]) if not g_sub.empty else 0,
        "flash_avail_flag": int(g_sub["flash_avail_flag"].iloc[0]) if not g_sub.empty else 0,
        "quadrant_counts_sub": {str(k): int(v) for k, v in q_counts.items()},
        "top5_sub_theme": _pack(top5_sub),
        "top5_sw2": _pack(top5_sw2),
        "rotation_radar": {
            "outflow_top3": [str(x) for x in rot_out["theme_name"].tolist()],
            "inflow_top3": [str(x) for x in rot_in["theme_name"].tolist()],
            "intensity": rot_int,
        },
        "bleed_sources_top3": _pack(bleed_sub),
        "empty_noise_blacklist": _pack(noise_sub),
        "spiral_break_warnings": [str(x) for x in brk_sub["theme_name"].tolist()],
        "f1_20cm_inst08_beacons_today": f1_today_codes,
        "stock_scores": stock_scores,
    }


def print_human_brief(b: dict[str, Any]) -> None:
    print(f"\n==================== 每日真主线交叉共振雷达 ({b['asof_date']}) ====================")
    print(f"全A成交额: {b['mkt_amt_yi']:.1f}亿 | 融资可用: {b['margin_avail_flag']} | 快讯可用: {b['flash_avail_flag']} | 四象限分布: {b['quadrant_counts_sub']}")
    print(f"资金切换强度: {b['rotation_radar']['intensity']:.3f} | 抽血流出: {b['rotation_radar']['outflow_top3']}  --->  吸金流入: {b['rotation_radar']['inflow_top3']}")

    print("\n--- [Top 5 细分产业链主线 (SUB_THEME)] ---")
    for i, r in enumerate(b["top5_sub_theme"], 1):
        print(f"  {i}. {r['theme_name']:18s} | T4={r['t4_reflex']:5.2f}(无折:{r['t4_no_brk_pen']:5.2f}) T2资金={r['t2_money']:5.2f} T1信息={r['t1_info']:5.2f} | {r['quadrant']:14s} | Sp={r['spiral']:.2f} W={r['waves_10d']} Bcn={r['bcn08_2d']} Brk={r['spiral_break']} | Spread={r['up_dn_yi']:+.1f}亿")

    print("\n--- [Top 5 申万二级行业 (SW2)] ---")
    for i, r in enumerate(b["top5_sw2"], 1):
        print(f"  {i}. {r['theme_name']:14s} | T4={r['t4_reflex']:5.2f} T2={r['t2_money']:5.2f} | {r['quadrant']:14s} | Sp={r['spiral']:.2f} Bcn={r['bcn08_2d']} Brk={r['spiral_break']} | 占比={r['amt_share_pct']:.2f}%")

    if b["bleed_sources_top3"]:
        print("\n--- [抽血源警报 (BleedSource)] ---")
        for r in b["bleed_sources_top3"]:
            print(f"  * {r['theme_name']:18s} | T4={r['t4_reflex']:5.2f} | Spread={r['up_dn_yi']:+.1f}亿 | 占比={r['amt_share_pct']:.2f}%")

    if b["empty_noise_blacklist"]:
        print("\n--- [空涨信息噪音黑名单 (EmptyNoise)] ---")
        for r in b["empty_noise_blacklist"]:
            print(f"  * {r['theme_name']:18s} | NewsZ7={r['news_z7']:+.2f} 但 T2资金={r['t2_money']:5.2f} -> T4={r['t4_reflex']:5.2f}")

    if b["spiral_break_warnings"]:
        print(f"\n--- [螺旋断裂/兑现拐点警报 (SpiralBreak)] ---: {b['spiral_break_warnings']}")

    if b["f1_20cm_inst08_beacons_today"]:
        print(f"\n--- [今日 20cm涨停 + 机构>=0.8亿 灯塔标的] ---: {b['f1_20cm_inst08_beacons_today']}")

    if b["stock_scores"]:
        print("\n--- [个股双层交叉主线打分] ---")
        for s in b["stock_scores"]:
            print(f"  {s['code6']} | DualCross={s['dual_cross_t4']:5.2f} (BestSub={s['best_sub']} {s['best_sub_t4']:.2f} [{s['best_sub_quad']}], SW2={s['sw2']} {s['sw2_t4']:.2f}) | Sp={s['best_sub_spiral']:.2f} Brk={s['any_spiral_break']} Bcn={s['any_beacon_08']} F1Today={s['is_f1_beacon_today']}")
    print("==================================================================================\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="2026-12-02", help="Cutoff date YYYY-MM-DD (strictly PIT <= asof)")
    ap.add_argument("--codes", default="", help="Comma-separated 6-digit stock codes to score")
    ap.add_argument("--rebuild", action="store_true", help="Force fresh PIT rebuild through --asof")
    ap.add_argument("--json", action="store_true", help="Print JSON payload instead of formatted brief")
    args = ap.parse_args()

    df_day, stock_lu = _load_or_build_asof(args.asof, rebuild=args.rebuild)
    codes_req = [c for c in args.codes.split(",") if c.strip()] if args.codes else None
    brief = build_daily_brief(df_day, stock_lu, codes_req=codes_req)
    if args.json:
        print(json.dumps(brief, ensure_ascii=False, indent=2))
    else:
        print_human_brief(brief)


if __name__ == "__main__":
    main()
