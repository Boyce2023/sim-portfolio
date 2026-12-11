#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_b2_paofu_5m")
DATA_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data")
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from step2a_blind_oos_d15_and_l51 import eval_variant_trigger, load_full_cache  # noqa: E402
from w2b2_data_lib import build_w1b_top1_bars  # noqa: E402
from w2b2_exec_eval_lib import eval_fills_ew_and_slots, slice_metrics  # noqa: E402
from w1b_exec_lib import calc_fee_rates  # noqa: E402


def run_mc50_5m(d: dict[str, Any], frozen: dict[str, Any]) -> dict[str, Any]:
    """50x +-10% joint parameter perturbation on frozen 5m variants (80bps EW_Top1)."""
    px, cands = d["px"], d["cands"]
    dates, c300 = px["dates"], px["c300_c"]
    i1_full = int(px["T"]) - 1
    rng = np.random.default_rng(42)

    out: dict[str, Any] = {}
    for vnm in ("V1_N1_EARLY_940", "V2_N2A_PAOFU_BREAK", "V2_N2A_PAOFU_D1", "V4_N3B_1345_NODE_D1"):
        cfg0 = dict(frozen["variants"][vnm])
        fb0, pf0, _ = eval_variant_trigger(d, cfg0)
        r0 = eval_fills_ew_and_slots(px, cands, fb0, pf0, cfg0["exit_mode"], float(cfg0["cut_thr"]), 80.0, 0, i1_full, True)
        dr0, hf0, tr0 = r0["EW_Top1"]
        bf = slice_metrics(dates, dr0, hf0, c300, tr0, "2021-01-04", "2026-12-10", True)
        bo = slice_metrics(dates, dr0, hf0, c300, tr0, "2026-01-01", "2026-12-10", True)

        full_m, oos_m, full_xs, oos_xs = [], [], [], []
        for _ in range(50):
            ci = dict(cfg0)
            for k in ("open_lo", "open_hi", "ret_lo", "ret_hi", "vr_thr", "cut_thr"):
                ci[k] = float(cfg0[k]) * (1.0 + float(rng.uniform(-0.10, 0.10)))
            if ci["ret_lo"] >= ci["ret_hi"]:
                ci["ret_lo"] = ci["ret_hi"] - 0.01
            fbi, pfi, _ = eval_variant_trigger(d, ci)
            ri = eval_fills_ew_and_slots(px, cands, fbi, pfi, ci["exit_mode"], float(ci["cut_thr"]), 80.0, 0, i1_full, True)
            dri, hfi, tri = ri["EW_Top1"]
            mf = slice_metrics(dates, dri, hfi, c300, tri, "2021-01-04", "2026-12-10", True)
            mo = slice_metrics(dates, dri, hfi, c300, tri, "2026-01-01", "2026-12-10", True)
            full_m.append(mf["mult"])
            oos_m.append(mo["mult"])
            full_xs.append(mf["ex300_pct"])
            oos_xs.append(mo["ex300_pct"])

        med_f, med_o = float(np.median(full_m)), float(np.median(oos_m))
        out[vnm] = {
            "base_full_ew1_80": bf["mult"], "med_full_ew1_80": round(med_f, 4),
            "p10_full": round(float(np.percentile(full_m, 10)), 4), "p90_full": round(float(np.percentile(full_m, 90)), 4),
            "full_retention": round(med_f / max(float(bf["mult"]), 1e-9), 3),
            "pct_beat_c300_full": round(float(np.mean(np.array(full_xs) > 0) * 100.0), 1),
            "base_oos_ew1_80": bo["mult"], "med_oos_ew1_80": round(med_o, 4),
            "p10_oos": round(float(np.percentile(oos_m, 10)), 4), "p90_oos": round(float(np.percentile(oos_m, 90)), 4),
            "oos_retention": round(med_o / max(float(bo["mult"]), 1e-9), 3),
            "pct_beat_c300_oos": round(float(np.mean(np.array(oos_xs) > 0) * 100.0), 1),
        }
    return out


def run_physical_truncation_2024_5m(d_full: dict[str, Any], frozen: dict[str, Any]) -> dict[str, Any]:
    """Delete all rows > 2024-12-31 from ALL raw sources + 5m union, rebuild from scratch, verify drift == 0.0."""
    cut = "2024-12-31"
    d_24 = build_w1b_top1_bars(cut, "V1_PWL_STRICT", excl_924=True)
    # Note: build_pool_by_ent uses ent_ti < i1_cut, so cutoff 2024-12-31 covers entry_date <= 2024-12-30 (953 pairs)
    m_24 = d_full["cands"]["entry_date"].to_numpy() <= "2024-12-30"
    c_24, c_f24 = d_24["cands"], d_full["cands"].loc[m_24].reset_index(drop=True)
    assert len(c_24) == len(c_f24) == 953, f"Count mismatch: {len(c_24)} vs {len(c_f24)}"
    assert (c_24["entry_date"].to_numpy() == c_f24["entry_date"].to_numpy()).all()
    assert (c_24["code6"].to_numpy() == c_f24["code6"].to_numpy()).all()

    frac_diff = float(np.max(np.abs(d_24["frac_is"] - d_full["frac_is"])))
    vr_diff = float(np.max(np.abs(d_24["proj_vol_ratio"] - d_full["proj_vol_ratio"][m_24])))
    vwap_diff = float(np.max(np.abs(d_24["vwap"] - d_full["vwap"][m_24])))

    out: dict[str, Any] = {
        "n_pairs_2024": int(len(c_24)),
        "max_frac_is_diff": frac_diff,
        "max_proj_vr_diff": vr_diff,
        "max_vwap_diff": vwap_diff,
        "variants": {},
    }
    for vnm in ("V1_N1_EARLY_940", "V2_N2A_PAOFU_BREAK", "V3_N2B_1040_NODE", "V4_N3B_1345_NODE_D1"):
        cfg = frozen["variants"][vnm]
        fb_24, pfq_24, _ = eval_variant_trigger(d_24, cfg)
        fb_f, pfq_f, _ = eval_variant_trigger(d_full, cfg)
        fb_f24 = fb_f[m_24]
        fb_diff = int(np.max(np.abs(fb_24 - fb_f24)))
        trig_ok = fb_24 >= 0
        p_raw_24 = np.where(trig_ok, d_24["op"][np.arange(len(c_24)), np.maximum(fb_24, 0)], 0.0)
        p_raw_f = np.where(trig_ok, d_full["op"][m_24][np.arange(len(c_24)), np.maximum(fb_f24, 0)], 0.0)
        raw_px_diff = float(np.max(np.abs(p_raw_24 - p_raw_f)))
        out["variants"][vnm] = {
            "max_fill_bar_diff": fb_diff,
            "max_p_fill_raw_diff": raw_px_diff,
            "pass": bool(frac_diff == 0.0 and vr_diff == 0.0 and fb_diff == 0 and raw_px_diff == 0.0),
        }
    del d_24
    gc.collect()
    return out


def spot_check_5_trades_raw(tr_df: pd.DataFrame, exit_mode: str = "D3", bps: float = 80.0) -> list[dict[str, Any]]:
    """Verify 5 extreme 5m trades directly from raw 5m parquets + raw a_daily/a_delisted_daily (error < 1e-6)."""
    s_df = tr_df.sort_values("ret", ascending=False)
    extremes = pd.concat([s_df.head(3), s_df.tail(2)], ignore_index=True)
    req_keys = set(zip(extremes["entry_date"].astype(str), extremes["code6"].astype(str).str.zfill(6)))

    cols5 = ["c6", "date", "open", "high", "low", "close", "volume", "amount", "hhmm_int"]
    p1 = pd.read_parquet(DATA_DIR / "wave2_astock2_5m_pit.parquet", columns=cols5)
    p2 = pd.read_parquet(DATA_DIR / "all_strategies_5m_complete_pit.parquet", columns=cols5)
    u = pd.concat([p1, p2], ignore_index=True)
    u["date"] = u["date"].astype(str).str[:10]
    u["c6"] = u["c6"].astype(str).str.zfill(6)
    u = u[u.set_index(["date", "c6"]).index.isin(req_keys)].drop_duplicates(["date", "c6", "hhmm_int"], keep="first")

    ad = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"])
    adl = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"])
    raw = pd.concat([ad, adl], ignore_index=True)
    raw["ds"] = pd.to_datetime(raw["date"]).dt.strftime("%Y-%m-%d")
    raw["c6"] = raw["ticker"].astype(str).str[:6]
    raw = raw[raw["c6"].isin(extremes["code6"].astype(str).str.zfill(6))].drop_duplicates(["ticker", "ds"], keep="first")

    cb, cs = calc_fee_rates(bps)
    hhmm_list = sorted(u["hhmm_int"].unique().tolist())
    out = []
    for _, r in extremes.iterrows():
        c6 = str(r["code6"]).zfill(6)
        tk = f"{c6}.{'SH' if c6.startswith(('6', '9')) else 'SZ'}"
        d_in, d_out = str(r["entry_date"]), str(r["exit_date"])
        fb = int(r["fill_bar"])
        hhmm_fill = hhmm_list[fb]

        g5 = u[(u["date"] == d_in) & (u["c6"] == c6) & (u["hhmm_int"] == hhmm_fill)].iloc[0]
        p_fill_raw = float(g5["open"])

        g_in = raw[(raw["ticker"] == tk) & (raw["ds"] == d_in)].iloc[0]
        g_out = raw[(raw["ticker"] == tk) & (raw["ds"] == d_out)].iloc[0]
        qf_in = float(g_in["qfq_factor"]) if pd.notna(g_in["qfq_factor"]) and g_in["qfq_factor"] > 0 else float(g_in["close"] / g_in["adj_close"])
        qr_in = (float(g_in["adj_close"]) if pd.notna(g_in["adj_close"]) and g_in["adj_close"] > 0 else float(g_in["close"])) / float(g_in["close"])
        p_fill_qfq = p_fill_raw * qr_in

        if r["reason"] in ("ASYM_N1_CUT", "DEFER_OPEN"):
            qr_out = (float(g_out["adj_close"]) if pd.notna(g_out["adj_close"]) and g_out["adj_close"] > 0 else float(g_out["close"])) / float(g_out["close"])
            ex_qfq = float(g_out["open"]) * qr_out
        else:
            ex_qfq = float(g_out["adj_close"] if pd.notna(g_out["adj_close"]) and g_out["adj_close"] > 0 else g_out["close"])

        nr_raw = (ex_qfq * (1.0 - cs)) / (p_fill_qfq * (1.0 + cb)) - 1.0
        diff = abs(float(r["ret"]) - nr_raw)
        out.append({
            "code6": c6, "name": str(r["name"]), "entry": d_in, "fill_hhmm": int(hhmm_fill),
            "p_fill_raw": round(p_fill_raw, 4), "qfq_factor_T0": round(qf_in, 6), "p_fill_qfq": round(p_fill_qfq, 4),
            "exit": d_out, "reason": str(r["reason"]),
            "bt_ret_pct": round(float(r["ret"]) * 100.0, 4),
            "raw_ret_pct": round(float(nr_raw) * 100.0, 4),
            "diff": float(f"{diff:.2e}"), "pass": bool(diff < 1e-6),
        })
    return out


def main() -> None:
    t0 = time.time()
    frozen = json.loads((OUT_DIR / "frozen_w2b2_isval.json").read_text(encoding="utf-8"))
    d = load_full_cache()

    print("[Step2b] Running 50x +-10% joint MC perturbation...")
    mc50 = run_mc50_5m(d, frozen)
    print(json.dumps(mc50, indent=2))

    print("\n[Step2b] Running 2024-12-31 physical truncation test (rebuilding raw sources <= 2024-12-31)...")
    trunc = run_physical_truncation_2024_5m(d, frozen)
    print(json.dumps(trunc, indent=2))

    print("\n[Step2b] Spot checking 5 extreme V2_N2A_PAOFU_BREAK trades against raw 5m + a_daily...")
    tr_best = pd.read_csv(OUT_DIR / "trades_best.csv", dtype={"code6": str})
    spot5 = spot_check_5_trades_raw(tr_best, "D3", 80.0)
    print(pd.DataFrame(spot5).to_string(index=False))

    corrs = json.loads((OUT_DIR / "_cache/l51_corrs.json").read_text(encoding="utf-8"))
    summary = {
        "track": "W2_B2_PAOFU_5M",
        "verdict": "FAIL / FALSIFIED",
        "coverage_v1_top1_pct": 100.0,
        "n_candidates": int(len(d["cands"])),
        "vol_unit_check": "shares (median amount/(vol*close) = 1.000060)",
        "frozen_spec": frozen,
        "corr_vs_l51": corrs,
        "mc50_perturbation": mc50,
        "truncation_2024_12_31": trunc,
        "spot_check_5_extreme": spot5,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "w2_b2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step2b Complete] Saved w2_b2_summary.json in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
