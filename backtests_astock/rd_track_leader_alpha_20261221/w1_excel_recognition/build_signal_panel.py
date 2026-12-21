#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Build trade-level backtest panel for 222-segment Excel x astock2 2Y SSOT signals."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SSOT_PQ = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod/c1_2y_signals_ssot.parquet"
L3_POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
SFC_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = ROOT / "sim-portfolio/backtests_astock/sandbox_lab/index_klines_5y_cache.json"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w1_excel_recognition"
EXCEL_JSON = OUT_DIR / "excel_222_parsed.json"


def _load_matrices(needed_codes: set[str]) -> dict[str, Any]:
    sfc = (
        pl.scan_parquet(SFC_PQ)
        .filter((pl.col("date") >= "2024-12-20") & (pl.col("code6").is_in(sorted(needed_codes))))
        .select(["date", "code6", "mkt", "is_st", "listed_days", "open", "close", "pre_close", "ret", "open_ret", "intraday_ret", "amt_yi", "is_yizi"])
        .collect()
        .to_pandas()
    )
    cal = sorted(sfc["date"].unique().tolist())
    codes = sorted(needed_codes)
    d2i = {d: i for i, d in enumerate(cal)}
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(cal), len(codes)

    valid = np.zeros((T, N), dtype=bool)
    buyable = np.zeros((T, N), dtype=bool)
    open_ret = np.full((T, N), np.nan, dtype=np.float64)
    intra_ret = np.full((T, N), np.nan, dtype=np.float64)
    ret = np.full((T, N), np.nan, dtype=np.float64)

    ti = sfc["date"].map(d2i).to_numpy()
    cj = sfc["code6"].map(c2j).to_numpy()
    v_mask = (
        (~sfc["is_st"]) & (sfc["mkt"] != "30cm") & (sfc["amt_yi"] > 0)
        & (sfc["listed_days"] > 5) & sfc["ret"].notna()
        & (sfc["open"] > 0) & (sfc["close"] > 0) & (sfc["pre_close"] > 0)
    ).to_numpy()
    unbuy = (
        (sfc["is_yizi"] == 1)
        | (sfc["mkt"].isin(["SH10", "SZ10"]) & (sfc["open_ret"] >= 0.095))
        | ((sfc["mkt"] == "20cm") & (sfc["open_ret"] >= 0.195))
    ).to_numpy()

    valid[ti[v_mask], cj[v_mask]] = True
    b_mask = v_mask & (~unbuy)
    buyable[ti[b_mask], cj[b_mask]] = True
    open_ret[ti[v_mask], cj[v_mask]] = sfc["open_ret"].to_numpy(dtype=np.float64)[v_mask]
    intra_ret[ti[v_mask], cj[v_mask]] = sfc["intraday_ret"].to_numpy(dtype=np.float64)[v_mask]
    ret[ti[v_mask], cj[v_mask]] = sfc["ret"].to_numpy(dtype=np.float64)[v_mask]

    return {"cal": cal, "d2i": d2i, "codes": codes, "c2j": c2j, "buyable": buyable, "open_ret": open_ret, "intra_ret": intra_ret, "ret": ret}


def _eval_basket(mats: dict[str, Any], bi: int, js: np.ndarray, hs300_nav: np.ndarray, ti_sig: int, min_h: int = 15) -> dict[str, Any] | None:
    if len(js) == 0:
        return None
    b_js = js[mats["buyable"][bi, js]]
    if len(b_js) == 0:
        return None
    H = min(15, len(mats["cal"]) - bi)
    if H < min_h:
        return None
    nav = np.empty((H, len(b_js)), dtype=np.float64)
    nav[0, :] = 1.0 + mats["intra_ret"][bi, b_js]
    for h in range(1, H):
        r_s = np.where(np.isfinite(mats["ret"][bi + h, b_js]), mats["ret"][bi + h, b_js], 0.0)
        nav[h, :] = nav[h - 1, :] * (1.0 + r_s)
    eq = nav.mean(axis=1)
    cum = (eq - 1.0) * 100.0

    # Live exit rule (entry_action_grader.py): from held>=6, clear if 2 consecutive days nav[-1]<mean(nav[-5:]) & nav[-2]<mean(nav[-6:-1]); else day H
    live_idx = H - 1
    for h in range(5, H):
        c1 = eq[h] < eq[h - 4 : h + 1].mean()
        c2 = eq[h - 1] < eq[h - 5 : h].mean()
        if c1 and c2:
            live_idx = h
            break

    base_hs = hs300_nav[ti_sig]
    hs_d = lambda idx: float((hs300_nav[bi + idx] / base_hs - 1.0) * 100.0) if idx < H else float("nan")
    peak_idx = int(np.argmax(cum))
    return {
        "n_buy": int(len(b_js)),
        "t1_gap": float(np.mean(mats["open_ret"][bi, b_js]) * 100.0),
        "r_d3": float(cum[2]) if H >= 3 else float("nan"),
        "r_d5": float(cum[4]) if H >= 5 else float("nan"),
        "r_d10": float(cum[9]) if H >= 10 else float("nan"),
        "r_d15": float(cum[14]) if H >= 15 else float("nan"),
        "r_max15": float(cum[peak_idx]),
        "peak_day15": int(peak_idx + 1),
        "dd15": float(np.min(cum)),
        "r_live": float(cum[live_idx]),
        "live_day": int(live_idx + 1),
        "live_exit_date": mats["cal"][bi + live_idx],
        "d5_exit_date": mats["cal"][bi + 4] if H >= 5 else "",
        "d10_exit_date": mats["cal"][bi + 9] if H >= 10 else "",
        "d15_exit_date": mats["cal"][bi + 14] if H >= 15 else "",
        "hs_d3": hs_d(2),
        "hs_d5": hs_d(4),
        "hs_d10": hs_d(9),
        "hs_d15": hs_d(14),
        "hs_max15": hs_d(peak_idx),
        "hs_live": hs_d(live_idx),
    }


def main() -> None:
    pools = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    seg_codes = {s["seg"]: [str(c).zfill(6) for c in s["codes"]] for segs in pools["l1_segments"].values() for s in segs}
    excel_map = json.loads(EXCEL_JSON.read_text(encoding="utf-8"))

    needed = {c for cs in seg_codes.values() for c in cs}
    for v in excel_map.values():
        for k in ("youzi", "youzi_2019", "jigou", "jingqi"):
            needed.update(x["code"] for x in v[k])

    mats = _load_matrices(needed)
    c2j, d2i, cal = mats["c2j"], mats["d2i"], mats["cal"]

    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    hs_ser = pd.Series({str(k): float(v) for k, v in idx_raw.items()}).reindex(cal).ffill()
    hs_nav = hs_ser.to_numpy(dtype=np.float64)

    ssot = pl.read_parquet(SSOT_PQ).to_dicts()
    # Log parity vs SSOT across all 461 full-15d days (same Dec 18 pools; minor diffs only where SSOT didn't filter T+1 yizi)
    ssot_diffs = []
    for r in ssot:
        if r["avail_days"] < 15:
            continue
        ti, bi = d2i[r["trade_date"]], d2i[r["buy_date"]]
        js = np.array([c2j[c] for c in seg_codes[r["l3_name_1"]]], dtype=np.int32)
        ev = _eval_basket(mats, bi, js, hs_nav, ti)
        assert ev is not None
        ssot_diffs.append(abs(ev["r_max15"] - r["track_max15"]))
    exact_cnt = sum(1 for d in ssot_diffs if d < 0.02)
    print(f"[Parity Check] vs SSOT (461d): median_diff={float(np.median(ssot_diffs)):.4f} pp, exact(<0.02pp)={exact_cnt}/{len(ssot_diffs)}")

    # Compute continuity flags matching rd076_eval.py on top2 tracks (over all avail>=5 rows)
    rows_d5 = [r for r in ssot if r["avail_days"] >= 5]
    cont_flags: dict[tuple[str, int], bool] = {}
    for i, cur in enumerate(rows_d5):
        top2 = [cur["l3_name_1"], cur["l3_name_2"]]
        prev_t2 = [rows_d5[i - 1]["l3_name_1"], rows_d5[i - 1]["l3_name_2"]] if i >= 1 else []
        for rank_idx, nm in enumerate(top2, 1):
            st = 1
            j = i - 1
            while j >= 0 and nm in (rows_d5[j]["l3_name_1"], rows_d5[j]["l3_name_2"]):
                st += 1
                j -= 1
            p_rank = (prev_t2.index(nm) + 1) if nm in prev_t2 else None
            is_d2_or_2to1 = (i >= 2 and st == 2) or (p_rank == 2 and rank_idx == 1)
            cont_flags[(cur["trade_date"], rank_idx)] = bool(is_d2_or_2to1)

    def _picks_for(seg: str, buy_date: str) -> dict[str, list[str]]:
        info = excel_map[seg]
        yz_all = sorted({x["code"] for x in info["youzi"]})
        yz_pit = sorted({x["code"] for x in info["youzi"] if x["end"] and x["end"] < buy_date})
        yz_ctm = sorted({x["code"] for x in info["youzi"] if (not x["end"]) or x["end"] >= buy_date})
        y19_all = sorted({x["code"] for x in info["youzi_2019"]})
        y19_pit = sorted({x["code"] for x in info["youzi_2019"] if x["end"] and x["end"] < buy_date})
        y19_ctm = sorted({x["code"] for x in info["youzi_2019"] if (not x["end"]) or x["end"] >= buy_date})
        jg_all = sorted({x["code"] for x in info["jigou"]})
        jq_all = sorted({x["code"] for x in info["jingqi"]})
        jq_pit = sorted({x["code"] for x in info["jingqi"] if x["end"] and x["end"] < buy_date})
        jq_ctm = sorted({x["code"] for x in info["jingqi"] if (not x["end"]) or x["end"] >= buy_date})
        strict_yzjg_pit = sorted(set(yz_pit) | set(jg_all)) if (yz_pit and jg_all) else []
        strict_3_pit = sorted(set(yz_pit) | set(jg_all) | set(jq_pit)) if (yz_pit and jg_all and jq_pit) else []
        return {
            "track_ew": seg_codes[seg],
            "youzi": yz_all, "youzi_pit": yz_pit, "youzi_contam": yz_ctm,
            "youzi_2019": y19_all, "youzi_2019_pit": y19_pit, "youzi_2019_contam": y19_ctm,
            "jigou": jg_all,
            "jingqi": jq_all, "jingqi_pit": jq_pit, "jingqi_contam": jq_ctm,
            "yz_jg_ew": sorted(set(yz_all) | set(jg_all)),
            "yz_jg_ew_pit": sorted(set(yz_pit) | set(jg_all)),
            "yz_jg_ew_pit_strict": strict_yzjg_pit,
            "three_ew": sorted(set(yz_all) | set(jg_all) | set(jq_all)),
            "three_ew_pit": sorted(set(yz_pit) | set(jg_all) | set(jq_pit)),
            "three_ew_pit_strict": strict_3_pit,
        }

    records: list[dict[str, Any]] = []
    for r in rows_d5:
        td, bd, ym = r["trade_date"], r["buy_date"], r["ym"]
        ti, bi = d2i[td], d2i[bd]
        avail = int(r["avail_days"])
        tracks = [(1, r["l3_name_1"]), (2, r["l3_name_2"]), (3, r["l3_name_3"])]
        for rk, seg in tracks:
            if not seg or seg not in excel_map:
                continue
            grp = excel_map[seg]["group"]
            pdict = _picks_for(seg, bd)
            base_ev = _eval_basket(mats, bi, np.array([c2j[c] for c in pdict["track_ew"]], dtype=np.int32), hs_nav, ti, min_h=5)
            assert base_ev is not None
            for strat, clist in pdict.items():
                js = np.array([c2j[c] for c in clist], dtype=np.int32) if clist else np.zeros(0, dtype=np.int32)
                ev = base_ev if strat == "track_ew" else _eval_basket(mats, bi, js, hs_nav, ti, min_h=5)
                if ev is None:
                    continue
                records.append({
                    "trade_date": td, "buy_date": bd, "ym": ym, "yr": td[:4], "avail_days": avail,
                    "has_zsxq": bool(r["has_zsxq"]), "c1_buy": bool(r["c1_buy"]),
                    "rank": rk, "is_d2_or_2to1": cont_flags.get((td, rk), False),
                    "seg": seg, "group": grp, "strategy": strat,
                    "n_pick_codes": len(clist),
                    **ev,
                    "base_r_d3": base_ev["r_d3"], "base_r_d5": base_ev["r_d5"],
                    "base_r_d10": base_ev["r_d10"], "base_r_d15": base_ev["r_d15"],
                    "base_r_max15": base_ev["r_max15"], "base_r_live": base_ev["r_live"],
                })

    df_24m = pl.DataFrame(records)
    df_24m.write_parquet(OUT_DIR / "trades_panel_24m_d5.parquet")
    df_15 = df_24m.filter(pl.col("avail_days") >= 15)
    df_15.write_parquet(OUT_DIR / "trades_panel.parquet")
    print(f"[Saved] trades_panel.parquet shape={df_15.shape}, 24m_d5 shape={df_24m.shape}")


if __name__ == "__main__":
    main()
