#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 3D: Fair End-to-End 2Y Evaluation (Old RD076 vs New Packet V2, both through own C1 + S/A/B)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

THIS = Path(__file__).resolve().parent
BT2 = THIS.parent
PROD = BT2 / "l3_track_analyst_prod"
for _p in (THIS, PROD):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, POOLS_1215, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p1_scoring import score_v2_from_arrays
import anti_corr_radar as acr
from entry_action_grader import classify_action


def load_id_map(path: Path) -> dict[str, dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    mp, idx = {}, 1
    for l1, arr in raw["l1_segments"].items():
        for it in arr:
            mp[f"L3_{idx:03d}"] = {
                "l1": l1, "l3": str(it["seg"]).strip(),
                "codes": list(dict.fromkeys(str(c).split(".")[0].zfill(6) for c in it["codes"] if c)),
            }
            idx += 1
    return mp


def load_caches() -> tuple[dict, dict]:
    base = {}
    for src in (
        BT2 / "rd074_dual_table_allnews_20261215/rd074_validation_cache.jsonl",
        BT2 / "rd075_consecutive_top2_2y_20261215/rd075_validation_cache.jsonl",
        BT2 / "rd076_full_2y_daily_track_analyst_20261216/rd076_validation_cache.jsonl",
    ):
        if not src.exists(): continue
        for ln in src.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            try:
                r = json.loads(ln)
                if r.get("trade_date") and r.get("parsed"): base[r["trade_date"]] = r
            except Exception: pass
    v2 = {}
    p = THIS / "rd086_v2_ai_cache.jsonl"
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            try:
                r = json.loads(ln)
                if r.get("trade_date") and r.get("parsed"): v2[r["trade_date"]] = r
            except Exception: pass
    return base, v2


def eval_track_full(
    info: dict, tdt: str, bdt: str, mkt_gap: float, mats: dict,
    by_code: dict, all_dts: list[str], dt_idx: dict, csi: dict,
) -> dict | None:
    ti, bi = dt_idx.get(tdt), dt_idx.get(bdt)
    codes = info["codes"]
    if ti is None or bi is None or not codes:
        return None
    dt5 = all_dts[min(bi + 4, len(all_dts) - 1)]
    dt10 = all_dts[min(bi + 9, len(all_dts) - 1)]
    dt15 = all_dts[min(bi + 14, len(all_dts) - 1)]
    cb, c5, c10, c15 = csi.get(bdt, (0, 0)), csi.get(dt5, (0, 0)), csi.get(dt10, (0, 0)), csi.get(dt15, (0, 0))
    cd1 = (cb[1] / cb[0] - 1) * 100 if cb[0] > 0 else 0.0
    cd5 = (c5[1] / cb[0] - 1) * 100 if cb[0] > 0 and c5[1] > 0 else 0.0
    cd10 = (c10[1] / cb[0] - 1) * 100 if cb[0] > 0 and c10[1] > 0 else 0.0
    cd15 = (c15[1] / cb[0] - 1) * 100 if cb[0] > 0 and c15[1] > 0 else 0.0

    gs, mcs, t0_rs, r20s, lu_gs = [], [], [], [], []
    d1s, d5s, d10s, d15s, m15s, pks = [], [], [], [], [], []
    for c in codes:
        cm = by_code.get(c, {})
        pb, bb = cm.get(tdt), cm.get(bdt)
        if not pb or not bb or pb[3] <= 0 or bb[0] <= 0 or bb[4] <= 0:
            continue
        g = (bb[0] / pb[3] - 1.0) * 100.0
        th = limit_up_thresh(c)
        gs.append(g); mcs.append(max(pb[6], 0.0))
        if ti > 0:
            ppb = cm.get(all_dts[ti - 1])
            if ppb and ppb[3] > 0:
                t0r = (pb[3] / ppb[3] - 1.0) * 100.0
                t0_rs.append(t0r)
                if t0r >= th: lu_gs.append(g)
        if ti >= 20:
            p20 = cm.get(all_dts[ti - 20])
            if p20 and p20[3] > 0: r20s.append((pb[3] / p20[3] - 1.0) * 100.0)
        if g < th:
            d1s.append((bb[3] / bb[0] - 1.0) * 100.0)
            for lst, dh in ((d5s, dt5), (d10s, dt10), (d15s, dt15)):
                bh = cm.get(dh)
                if bh and bh[3] > 0: lst.append((bh[3] / bb[0] - 1.0) * 100.0)
            hi_r, hi_d = -999.0, 1
            for k in range(min(15, len(all_dts) - bi)):
                bk = cm.get(all_dts[bi + k])
                if bk and bk[3] > 0:
                    rk = (bk[3] / bb[0] - 1.0) * 100.0
                    if rk > hi_r: hi_r, hi_d = rk, k + 1
            if hi_r > -900: m15s.append(hi_r); pks.append(hi_d)
    if len(gs) < 3 or not d5s:
        return None
    t1_gap = float(np.mean(gs))
    t0_std = float(np.std(t0_rs, ddof=0)) if t0_rs else 0.0
    lu_med = float(np.median(lu_gs)) if lu_gs else None
    r20 = float(np.mean(r20s)) if r20s else 0.0
    sv2 = score_v2_from_arrays(np.array(gs), np.array(mcs), t0_std, len(lu_gs), lu_med, r20)
    radar = acr.compute_eod_radar(mats, tdt, info["l3"], info["l1"])
    grade = classify_action(
        radar, t1_gap=t1_gap, og_t1_gap=0.0, mkt_t1_gap=mkt_gap,
        structure={"v2_score": sv2["v2"], "std_gap": sv2["std"], "bowley": sv2["bowley"]},
    )
    return {
        "l3": info["l3"], "c1_buy": grade["category"] == "能买", "tier": grade.get("buy_tier", ""),
        "v2": sv2["v2"], "t1_ex": t1_gap - mkt_gap,
        "d1": float(np.mean(d1s)) - cd1 - COST_RT, "d5": float(np.mean(d5s)) - cd5 - COST_RT,
        "d10": float(np.mean(d10s)) - cd10 - COST_RT, "d15": float(np.mean(d15s)) - cd15 - COST_RT if d15s else np.nan,
        "max15": float(np.mean(m15s)), "pk_d": float(np.mean(pks)),
    }


def main() -> None:
    old_map = load_id_map(POOLS_1215)
    new_map = load_id_map(POOLS_LIVE)
    base_c, v2_c = load_caches()
    ssot = pd.read_parquet(SSOT_PQ)
    ssot = ssot[ssot["has_zsxq"] == True].sort_values("trade_date")
    buy_map = {str(r.trade_date)[:10]: str(r.buy_date)[:10] for r in ssot.itertuples(index=False)}
    mkt_map = {str(r.trade_date)[:10]: float(r.mkt_t1_gap) for r in ssot.itertuples(index=False)}
    pkts_v2 = json.loads((THIS / "_cache_rd086_packets_v2.json").read_text(encoding="utf-8"))
    dates = sorted(d for d in buy_map if d in base_c and d in v2_c)
    print(f"=== RD086 FINAL E2E EVALUATION: {len(dates)}/452 PAIRED DAYS ({dates[0]} .. {dates[-1]}) ===")

    # Build radar matrices for BOTH 221 and 217 pools (patch acr.L3_POOLS_JSON cleanly)
    acr.L3_POOLS_JSON = POOLS_1215
    mats_old = acr.load_daily_matrices(start_date="2024-11-15")
    acr.L3_POOLS_JSON = POOLS_LIVE
    mats_new = acr.load_daily_matrices(start_date="2024-11-15")

    all_codes = sorted({c for mp in (old_map, new_map) for v in mp.values() for c in v["codes"]})
    csi = load_csi300()
    bars_df, all_dts = load_daily_bars(all_codes)
    dt_idx = {d: i for i, d in enumerate(all_dts)}
    by_code = {
        c: {r.dt: (float(r.aopen), float(r.ahigh), float(r.alow), float(r.aclose), float(r.volume), float(r.amount or 0), float(r.mcap or 0))
            for r in g.itertuples(index=False)}
        for c, g in bars_df.groupby("code")
    }

    recs = []
    for dt in dates:
        bdt, mg = buy_map[dt], mkt_map[dt]
        oid = base_c[dt]["parsed"]["bullish_tracks"][0]
        nid = v2_c[dt]["parsed"]["bullish_tracks"][0]
        if oid not in old_map or nid not in new_map:
            continue
        ro = eval_track_full(old_map[oid], dt, bdt, mg, mats_old, by_code, all_dts, dt_idx, csi)
        rn = eval_track_full(new_map[nid], dt, bdt, mg, mats_new, by_code, all_dts, dt_idx, csi)
        if not ro or not rn:
            continue
        pv = pkts_v2.get(dt, {})
        txt = pv.get("packet_text", "")
        has_us_shock = int(any(w in txt for w in ("特朗普", "出口管制", "芯片法案", "美股", "英伟达", "关税", "反制", "美联储")))
        recs.append({
            "dt": dt, "buy_date": bdt, "yr": bdt[:4], "qtr": f"{bdt[:4]}Q{(int(bdt[5:7])-1)//3+1}",
            "changed": int(ro["l3"] != rn["l3"]), "has_us_shock": has_us_shock,
            "n_ov_flash": int(pv.get("n_ov_flash", 0)), "n_ov_zs": int(pv.get("n_ov_zs", 0)),
            "o_l3": ro["l3"], "o_c1": ro["c1_buy"], "o_tier": ro["tier"], "o_d1": ro["d1"], "o_d5": ro["d5"], "o_d10": ro["d10"], "o_m15": ro["max15"], "o_pk": ro["pk_d"],
            "n_l3": rn["l3"], "n_c1": rn["c1_buy"], "n_tier": rn["tier"], "n_d1": rn["d1"], "n_d5": rn["d5"], "n_d10": rn["d10"], "n_m15": rn["max15"], "n_pk": rn["pk_d"],
            "diff1": rn["d1"] - ro["d1"], "diff5": rn["d5"] - ro["d5"], "diff10": rn["d10"] - ro["d10"],
        })
    df = pd.DataFrame(recs)
    df.to_parquet(THIS / "rd086_final_e2e_452d.parquet", index=False)

    def _stat(s: pd.DataFrame, col_d1: str, col_d5: str, col_d10: str, col_m15: str, lbl: str):
        if len(s) == 0:
            print(f"  {lbl:34s} | n=  0")
            return
        d1, _ = clustered_t(s, col_d1)
        d5, t5 = clustered_t(s, col_d5)
        d10, t10 = clustered_t(s, col_d10)
        y25 = s[s["yr"] == "2025"][col_d5].mean()
        y26 = s[s["yr"] == "2026"][col_d5].mean()
        qp = int((s.groupby("qtr")[col_d5].mean() > 0).sum())
        qt = int(s["qtr"].nunique())
        w5 = (s[col_d5] > 0).mean() * 100
        lt5 = (s[col_m15] < 5).mean() * 100
        gt10 = (s[col_m15] >= 10).mean() * 100
        print(f"  {lbl:34s} | n={len(s):3d} | D1={d1:+5.2f}% | D5={d5:+5.2f}%(t={t5:+5.2f}) | D10={d10:+5.2f}% | w5={w5:4.1f}% | 25={y25:+5.2f}% 26={y26:+5.2f}% | Q={qp}/{qt} | m15={s[col_m15].mean():+5.2f}%(<5:{lt5:4.1f}%,>10:{gt10:4.1f}%)")

    print("\n[A] ALL 452 DAYS RAW #1 PICK (PAIRED)")
    _stat(df, "o_d1", "o_d5", "o_d10", "o_m15", "OLD Packet V1 (RD076) ALL")
    _stat(df, "n_d1", "n_d5", "n_d10", "n_m15", "NEW Packet V2 (Overnight) ALL")
    for lbl, sub in [("Paired Diff ALL", df), ("Paired Diff CHANGED", df[df["changed"] == 1]),
                     ("Paired Diff US/Macro Shock Days", df[df["has_us_shock"] == 1]),
                     ("Paired Diff Quiet Overnight", df[df["has_us_shock"] == 0]),
                     ("Paired Diff 2025", df[df["yr"] == "2025"]),
                     ("Paired Diff 2026", df[df["yr"] == "2026"])]:
        d1, t1 = clustered_t(sub, "diff1"); d5, t5 = clustered_t(sub, "diff5"); d10, t10 = clustered_t(sub, "diff10")
        print(f"  {lbl:34s} | n={len(sub):3d} | D1={d1:+5.2f}%(t={t1:+5.2f}) | D5={d5:+5.2f}%(t={t5:+5.2f}) | D10={d10:+5.2f}%(t={t10:+5.2f})")

    print("\n[B] FAIR END-TO-END OWN C1 + S/A/B GATE (EACH MODEL USES ITS OWN C1 & S/A/B!)")
    _stat(df[df["o_c1"]], "o_d1", "o_d5", "o_d10", "o_m15", "OLD V1 -> Own C1 ALL")
    _stat(df[df["n_c1"]], "n_d1", "n_d5", "n_d10", "n_m15", "NEW V2 -> Own C1 ALL")
    for tr in ("S", "A", "B"):
        _stat(df[df["o_c1"] & (df["o_tier"] == tr)], "o_d1", "o_d5", "o_d10", "o_m15", f"OLD V1 -> Own C1 [{tr}档]")
        _stat(df[df["n_c1"] & (df["n_tier"] == tr)], "n_d1", "n_d5", "n_d10", "n_m15", f"NEW V2 -> Own C1 [{tr}档]")


if __name__ == "__main__":
    main()
