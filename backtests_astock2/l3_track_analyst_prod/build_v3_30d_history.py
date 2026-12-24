#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Build pure V3 + rank_core5 + Top-3 stock picks history SSOT for the past 40 trading days (through 2026-12-23)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
PROD = Path(__file__).resolve().parent
ROOT = PROD.parents[2]
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
for _p in (PROD, RD086, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import POOLS_LIVE, load_daily_bars
from rd086_p3_final_e2e_eval import load_id_map
from l3_packet_builder import RD074DataStore
from v3_packet_enhancer import upgrade_packet_to_v3
from run_daily_l3_track_analyst import _call_ai_analyst
from sector_stock_picker import build_sector_stock_hint

OUT_PQ = PROD / "v3_core5_history_ssot.parquet"
BRIDGE_CACHE = PROD / "_v3_bridge_cache.json"


def main() -> None:
    l3_map_257 = load_id_map(POOLS_LIVE)
    old_217_p = POOLS_LIVE.parent / "_archive/l3_core_pools_pre_v4_257_reorg_20261223.json"
    l3_map_old = load_id_map(old_217_p) if old_217_p.exists() else l3_map_257
    alias_p = POOLS_LIVE.parent / "l3_rename_alias_20261223.json"
    al_prim = (json.loads(alias_p.read_text(encoding="utf-8")).get("alias_to_primary") or {}) if alias_p.exists() else {}
    nm2id_257 = {v["l3"]: k for k, v in l3_map_257.items()}
    # Use 217 map for historical 217-ID decoding, then resolve exact names onto 257 map!
    l3_map = l3_map_257
    all_codes = sorted({c for v in l3_map.values() for c in v["codes"]} | {c for v in l3_map_old.values() for c in v["codes"]})
    bars, all_dts = load_daily_bars(all_codes, date_min="2026-10-20")
    dt_i = {d: i for i, d in enumerate(all_dts)}
    by_c = {c: {r.dt: (float(r.aopen), float(r.aclose), float(r.volume)) for r in g.itertuples(index=False)} for c, g in bars.groupby("code")}

    # 1) Load V3 AI picks from 452d cache + fill bridge dates (e.g. 2026-12-21, 2026-12-22) with exact live V3!
    v3_picks: dict[str, list[str]] = {}
    for ln in (RD088 / "rd088_v3_ai_cache.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            if r.get("trade_date") and r.get("parsed"):
                v3_picks[r["trade_date"]] = r["parsed"]["bullish_tracks"][:3]

    bridge = json.loads(BRIDGE_CACHE.read_text(encoding="utf-8")) if BRIDGE_CACHE.exists() else {}
    v3_picks.update(bridge)
    # Needed trade_dates: last 35 trading days up to all_dts[-2] (so buy_date goes up to all_dts[-1] == 2026-12-23!)
    need_tds = all_dts[-36:-1]
    missing_tds = [d for d in need_tds if d not in v3_picks]
    if missing_tds:
        print(f"[BRIDGE] Running live V3 for missing trade_dates: {missing_tds}", flush=True)
        store = RD074DataStore(target_dates=missing_tds, load_text_sources=True, overnight_cutoff_ts=None)
        valid_ids = set(store.l3_map.keys())
        name_to_id = {v["l3"]: k for k, v in store.l3_map.items()}
        name_to_id.update({v["label"]: k for k, v in store.l3_map.items()})
        for dt in missing_tds:
            bdt = all_dts[dt_i[dt] + 1]
            base_pkt = store.build_packet(dt, section_id="#BRIDGE", anonymize=True)
            pkt = upgrade_packet_to_v3(store, base_pkt, dt, hi_ts=f"{bdt} 09:10:00", anonymize=True)
            parsed, raw, el = _call_ai_analyst(pkt["packet_text"], valid_ids, name_to_id)
            if parsed:
                v3_picks[dt] = parsed["bullish_tracks"][:3]
                bridge[dt] = v3_picks[dt]
                print(f"  [BRIDGE OK] {dt} (buy {bdt}) -> {[store.l3_map[x]['l3'] for x in v3_picks[dt]]} ({el}s)", flush=True)
        BRIDGE_CACHE.write_text(json.dumps(bridge, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2) Load SFC for rank_core5 EOD pillars on all need_tds
    sfc = (
        pl.scan_parquet(ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet")
        .filter((pl.col("date").is_in(need_tds)) & (~pl.col("is_st")) & (pl.col("mkt") != "30cm") & (pl.col("listed_days") > 5))
        .select(["date", "code6", "amt_yi", "amt_20d_mean", "ret_60d", "fund_cnt_qoq"])
        .collect().to_pandas()
    )

    recs = []
    for dt in need_tds:
        if dt not in v3_picks: continue
        bi = dt_i[dt] + 1
        if bi >= len(all_dts): continue
        bdt = all_dts[bi]
        # Decode old 217-pool IDs -> true L3 names -> map onto new 257-pool IDs cleanly!
        raw_tids = v3_picks[dt]
        names, tids = [], []
        for x in raw_tids:
            old_nm = (l3_map_old.get(x) or {}).get("l3", "")
            new_nm = old_nm if old_nm in nm2id_257 else al_prim.get(old_nm, old_nm)
            new_id = nm2id_257.get(new_nm)
            if new_id:
                names.append(new_nm); tids.append(new_id)
        if not tids: continue
        nm1 = names[0]

        sd = sfc[sfc["date"] == dt].set_index("code6")
        mg_list = []
        gaps_map: dict[str, tuple[str, float]] = {}
        for c in all_codes:
            cm = by_c.get(c, {})
            pb, bb = cm.get(dt), cm.get(bdt)
            if pb and bb and np.isfinite(pb[1]) and np.isfinite(bb[0]) and pb[1] > 0 and bb[0] > 0 and bb[2] > 0:
                g = (bb[0] / pb[1] - 1.0) * 100.0
                if np.isfinite(g):
                    gaps_map[c] = (c, g)
                    mg_list.append(g)
        mg = float(np.mean(mg_list)) if mg_list else 0.0

        r_rows = []
        for lid, info in l3_map.items():
            cs = [c for c in info["codes"] if c in sd.index]
            if len(cs) < 4: continue
            gs = [gaps_map[c][1] for c in cs if c in gaps_map]
            if len(gs) < 4: continue
            gs_s = np.sort(gs)
            sub = sd.loc[cs]
            vr = float(sub["amt_yi"].fillna(0.0).sum() / max(float(sub["amt_20d_mean"].fillna(0.0).sum()), 0.1))
            r_rows.append((info["l3"], float(gs_s[-2:].mean()), float(gs_s[:-1].mean()) - mg, float(sub["fund_cnt_qoq"].fillna(0.0).mean()), float(sub["ret_60d"].fillna(0.0).mean()) * 100.0, vr, float(gs_s.mean()) - mg))
        df_d = pd.DataFrame(r_rows, columns=["l3", "top2", "ex1", "fq", "r60", "vr", "t1_ex"])
        for col in ("top2", "ex1", "fq", "r60", "vr"):
            df_d[f"rk_{col}"] = df_d[col].rank(pct=True)
        df_d["core5"] = (df_d["rk_top2"] + df_d["rk_ex1"] + df_d["rk_fq"] + df_d["rk_r60"] + (1.0 - df_d["rk_vr"])) / 5.0
        row = df_d[df_d["l3"] == nm1]
        if row.empty: continue
        c5 = float(row["core5"].iloc[0])
        t1_ex = float(row["t1_ex"].iloc[0])
        tier = "S+档" if c5 >= 0.70 else ("S档" if c5 >= 0.65 else ("A档" if c5 >= 0.55 else ""))

        # Strictly PIT stock picks for ALL days with unified true_role (机/游/双栖) from 3,520-stock Role SSOT
        top3_stk = ""
        all_picks_str = ""
        _, sp = build_sector_stock_hint([nm1], dt, "auction", live_gaps=gaps_map)
        if sp and sp[0].get("picks"):
            pks = sp[0]["picks"][:3]
            fmt_p = []
            for p in pks:
                rs = p.get("role_short") or ("机" if "机构" in str(p.get("role", "")) else ("游" if "游" in str(p.get("role", "")) or "20cm" in str(p.get("role", "")) else "双栖"))
                fmt_p.append(f"{p['name']}({rs})")
            all_picks_str = "、".join(fmt_p)
            if tier in ("S+档", "S档", "A档"):
                top3_stk = all_picks_str

        # Realized D1 / D5 / Max15 of #1 track (raw open->close equal weight, matching 30d table spec!)
        cs1 = l3_map[tids[0]]["codes"]
        av = len(all_dts) - bi
        d1v = [(by_c[c][bdt][1] / by_c[c][bdt][0] - 1) * 100 for c in cs1 if c in by_c and bdt in by_c[c] and np.isfinite(by_c[c][bdt][0]) and np.isfinite(by_c[c][bdt][1]) and by_c[c][bdt][0] > 0]
        e5 = all_dts[bi + min(5, av) - 1]
        d5v = [(by_c[c][e5][1] / by_c[c][bdt][0] - 1) * 100 for c in cs1 if c in by_c and bdt in by_c[c] and e5 in by_c[c] and np.isfinite(by_c[c][bdt][0]) and np.isfinite(by_c[c][e5][1]) and by_c[c][bdt][0] > 0]
        d_means = []
        for k in range(min(15, av)):
            ek = all_dts[bi + k]
            vk = [(by_c[c][ek][1] / by_c[c][bdt][0] - 1) * 100 for c in cs1 if c in by_c and bdt in by_c[c] and ek in by_c[c] and np.isfinite(by_c[c][bdt][0]) and np.isfinite(by_c[c][ek][1]) and by_c[c][bdt][0] > 0]
            if vk: d_means.append(float(np.mean(vk)))
        # Also compute realized D5 of the picked core stocks (first 2 for Dual-Track, first 3 for Feishu plugins)
        stk_d5 = np.nan
        if sp and sp[0].get("picks"):
            n_eval = 2 if sp[0].get("sector_id") == "generic_v1" else 3
            p_cs = [p["code"] for p in sp[0]["picks"][:n_eval]]
            pv = [(by_c[c][e5][1] / by_c[c][bdt][0] - 1) * 100 for c in p_cs if c in by_c and bdt in by_c[c] and e5 in by_c[c] and np.isfinite(by_c[c][bdt][0]) and np.isfinite(by_c[c][e5][1]) and by_c[c][bdt][0] > 0]
            if pv: stk_d5 = round(float(np.mean(pv)), 1)
        recs.append({
            "trade_date": dt, "buy_date": bdt, "tier": tier, "core5": round(c5, 3),
            "nm1": names[0], "nm2": names[1] if len(names) > 1 else "", "nm3": names[2] if len(names) > 2 else "",
            "top3_stocks": top3_stk, "all_picks": all_picks_str, "stk_d5": stk_d5, "ex": round(t1_ex, 2),
            "d1": round(float(np.mean(d1v)), 1) if d1v else np.nan,
            "d5": round(float(np.mean(d5v)), 1) if d5v else np.nan,
            "m15": round(max(d_means), 1) if d_means else np.nan,
        })
    out = pd.DataFrame(recs)
    out.to_parquet(OUT_PQ, index=False)
    print(f"[SAVED] {OUT_PQ.name}: {len(out)} rows ({out.buy_date.min()} .. {out.buy_date.max()})")
    print(out.tail(30)[["buy_date", "tier", "core5", "nm1", "top3_stocks", "ex", "d1", "d5", "m15"]].to_string(index=False))


if __name__ == "__main__":
    main()
