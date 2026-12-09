"""Layer 1 Audit: Full-pool & F5A branch single-factor tests (Turnover share, Margin/LHB Flows, Real Turnover)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/flow_amtshare_turnover_l47_20261209"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for p in (str(OUT_DIR), str(SEESAW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_block1_l47_joint as rj  # noqa: E402
import l47_common as c2  # noqa: E402
import step2_s2_zsxq as s2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402
import flow_pit_loader as fpl  # noqa: E402
import flow_eval_lib as fel  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def build_pools(ctx: dict, pctx: dict, zf: dict) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    b = ctx["b"]
    df, feat = b["df"], b["feat"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    pf_cfg = c2.build_pf_specs()["PF7b_PM0_CounterGate"]
    sc, _, _, br, _ = c2.apply_l47_scheme(ctx, pctx, sp, pf_cfg, abl=rpit.SLIM4)
    sc = s2.apply_zsxq_overlay(sc, br, zf, rpit.ZCFG)

    def _a(col: str, d: float = 0.0) -> np.ndarray:
        v = pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)
        return np.where(np.isfinite(v), v, np.float32(d))

    clean = (_a("buyable_t1o") == 1) & (_a("tox_90d_t1_0925") == 0) & (_a("reg_risk_10d") == 0) & (_a("is_yizi") == 0)
    f95 = clean & (sc >= 95.0)
    c8, iw = feat["comp8"], feat["in_w8"]
    pools = {
        "CLEAN_DF": clean,
        "F5A_95": f95,
        "95_POL": f95 & (br == "POL"),
        "95_US": f95 & (br == "US"),
        "95_SG": f95 & (br == "SG"),
        "95_PB": f95 & (br == "PB"),
        "95_ROT": f95 & (br == "ROT"),
        "ELIG_POL": clean & iw & (c8["sc_pol"] > -1e8),
        "ELIG_US": clean & iw & (c8["sc_us"] > -1e8),
        "ELIG_SG": clean & iw & (c8["sc_sg"] > -1e8),
        "ELIG_PB": clean & iw & (c8["sc_pb"] > -1e8),
        "ELIG_ROT": clean & (feat["sc_rot_v10"] > -1e8),
    }
    return sc, br, pools


def run_all_factor_tests(
    ds: np.ndarray, pools: dict[str, np.ndarray], flow: dict[str, np.ndarray],
    df: pd.DataFrame, fwd: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    r10, ex10 = fwd["fwd_10d"], fwd["ex300_10d"]
    r15, ex15 = fwd["fwd_15d"], fwd["ex300_15d"]
    abps = pd.to_numeric(df["stk_amt_mkt_bps"], errors="coerce").to_numpy(np.float32)

    all_bins: list[dict] = []
    all_ics: list[dict] = []
    main_pools = ["CLEAN_DF", "F5A_95", "95_POL", "95_US", "95_SG", "95_PB", "95_ROT",
                  "ELIG_POL", "ELIG_US", "ELIG_SG", "ELIG_PB", "ELIG_ROT"]
    core_pools = ["CLEAN_DF", "F5A_95", "95_POL", "95_SG", "95_ROT", "ELIG_POL", "ELIG_US", "ELIG_SG", "ELIG_ROT"]

    # 1. Turnover Share & Size
    amt = flow["amt_yi"]
    sw2s = flow["amt_share_sw2"]
    sw2ex = flow["amt_share_sw2_ex"]
    mktc = flow["amt_share_mkt_chg20"]

    for pnm in main_pools:
        bm = pools[pnm]
        all_bins.extend(fel.eval_bins("D1_AmtShare", "stk_amt_mkt_bps", pnm, abps, [
            ("<2bps", abps < 2.0), ("2-5bps", (abps >= 2.0) & (abps < 5.0)),
            ("5-10bps", (abps >= 5.0) & (abps < 10.0)), ("10-20bps", (abps >= 10.0) & (abps < 20.0)),
            (">=20bps", abps >= 20.0),
        ], ds, bm, r10, ex10, r15, ex15))
        all_bins.extend(fel.eval_bins("D1_AmtShare", "amt_yi_size", pnm, amt, [
            ("<5亿", amt < 5.0), ("5-15亿", (amt >= 5.0) & (amt < 15.0)), (">=15亿", amt >= 15.0),
        ], ds, bm, r10, ex10, r15, ex15))
        _, ic_ab = fel.eval_quintiles_and_ic("D1_AmtShare", "stk_amt_mkt_bps", pnm, abps, ds, bm, r10, ex10, r15, ex15)
        all_ics.append(ic_ab)

    for pnm in core_pools:
        bm = pools[pnm]
        all_bins.extend(fel.eval_bins("D1_AmtShare", "amt_share_sw2", pnm, sw2s, [
            ("<0.5%", sw2s < 0.5), ("0.5-1.5%", (sw2s >= 0.5) & (sw2s < 1.5)),
            ("1.5-3.5%", (sw2s >= 1.5) & (sw2s < 3.5)), ("3.5-8%", (sw2s >= 3.5) & (sw2s < 8.0)),
            (">=8%", sw2s >= 8.0),
        ], ds, bm, r10, ex10, r15, ex15))
        all_bins.extend(fel.eval_bins("D1_AmtShare", "amt_share_sw2_ex", pnm, sw2ex, [
            ("<0.8x", sw2ex < 0.8), ("0.8-1.5x", (sw2ex >= 0.8) & (sw2ex < 1.5)),
            ("1.5-3.0x", (sw2ex >= 1.5) & (sw2ex < 3.0)), (">=3.0x", sw2ex >= 3.0),
        ], ds, bm, r10, ex10, r15, ex15))
        all_bins.extend(fel.eval_bins("D1_AmtShare", "amt_share_mkt_chg20", pnm, mktc, [
            ("<0.8x", mktc < 0.8), ("0.8-1.2x", (mktc >= 0.8) & (mktc < 1.2)),
            ("1.2-2.0x", (mktc >= 1.2) & (mktc < 2.0)), ("2.0-3.5x", (mktc >= 2.0) & (mktc < 3.5)),
            (">=3.5x", mktc >= 3.5),
        ], ds, bm, r10, ex10, r15, ex15))
        for fn, arr in [("amt_share_sw2", sw2s), ("amt_share_sw2_ex", sw2ex), ("amt_share_mkt_chg20", mktc)]:
            qb, icr = fel.eval_quintiles_and_ic("D1_AmtShare", fn, pnm, arr, ds, bm, r10, ex10, r15, ex15)
            all_ics.append(icr)
            if pnm in ("CLEAN_DF", "F5A_95"):
                all_bins.extend(qb)

    # 2. Flows: Margin & LHB (L4.7 unused dimensions)
    mg = flow["margin_elig"]
    for fn, arr, bins in [
        ("rzjme_to_amt", flow["rzjme_to_amt"], [
            ("<-3%", flow["rzjme_to_amt"] < -3.0), ("-3..-0.5%", (flow["rzjme_to_amt"] >= -3.0) & (flow["rzjme_to_amt"] < -0.5)),
            ("-0.5..0.5%", (flow["rzjme_to_amt"] >= -0.5) & (flow["rzjme_to_amt"] < 0.5)), ("0.5..3%", (flow["rzjme_to_amt"] >= 0.5) & (flow["rzjme_to_amt"] < 3.0)),
            (">=3%", flow["rzjme_to_amt"] >= 3.0),
        ]),
        ("rzjme_to_mamt", flow["rzjme_to_mamt"], [
            ("<-3%", flow["rzjme_to_mamt"] < -3.0), ("-3..-0.5%", (flow["rzjme_to_mamt"] >= -3.0) & (flow["rzjme_to_mamt"] < -0.5)),
            ("-0.5..0.5%", (flow["rzjme_to_mamt"] >= -0.5) & (flow["rzjme_to_mamt"] < 0.5)), ("0.5..3%", (flow["rzjme_to_mamt"] >= 0.5) & (flow["rzjme_to_mamt"] < 3.0)),
            (">=3%", flow["rzjme_to_mamt"] >= 3.0),
        ]),
        ("rzjme_5d_to_rfmv", flow["rzjme_5d_to_rfmv"], [
            ("<-0.5%", flow["rzjme_5d_to_rfmv"] < -0.5), ("-0.5..-0.1%", (flow["rzjme_5d_to_rfmv"] >= -0.5) & (flow["rzjme_5d_to_rfmv"] < -0.1)),
            ("-0.1..0.1%", (flow["rzjme_5d_to_rfmv"] >= -0.1) & (flow["rzjme_5d_to_rfmv"] < 0.1)), ("0.1..0.5%", (flow["rzjme_5d_to_rfmv"] >= 0.1) & (flow["rzjme_5d_to_rfmv"] < 0.5)),
            (">=0.5%", flow["rzjme_5d_to_rfmv"] >= 0.5),
        ]),
        ("rz_amt_share_pct", flow["rz_amt_share_pct"], [
            ("<4%", flow["rz_amt_share_pct"] < 4.0), ("4-8%", (flow["rz_amt_share_pct"] >= 4.0) & (flow["rz_amt_share_pct"] < 8.0)),
            ("8-12%", (flow["rz_amt_share_pct"] >= 8.0) & (flow["rz_amt_share_pct"] < 12.0)), ("12-18%", (flow["rz_amt_share_pct"] >= 12.0) & (flow["rz_amt_share_pct"] < 18.0)),
            (">=18%", flow["rz_amt_share_pct"] >= 18.0),
        ]),
        ("rzye_to_rfmv", flow["rzye_to_rfmv"], [
            ("<2%", flow["rzye_to_rfmv"] < 2.0), ("2-5%", (flow["rzye_to_rfmv"] >= 2.0) & (flow["rzye_to_rfmv"] < 5.0)),
            ("5-10%", (flow["rzye_to_rfmv"] >= 5.0) & (flow["rzye_to_rfmv"] < 10.0)), ("10-16%", (flow["rzye_to_rfmv"] >= 10.0) & (flow["rzye_to_rfmv"] < 16.0)),
            (">=16%", flow["rzye_to_rfmv"] >= 16.0),
        ]),
    ]:
        for pnm in ["CLEAN_DF", "F5A_95", "95_POL", "95_SG", "95_ROT", "ELIG_POL", "ELIG_SG", "ELIG_ROT"]:
            bm = pools[pnm] & mg
            all_bins.extend(fel.eval_bins("D2_Margin", fn, pnm, arr, bins, ds, bm, r10, ex10, r15, ex15))
            _, icr = fel.eval_quintiles_and_ic("D2_Margin", fn, pnm, arr, ds, bm, r10, ex10, r15, ex15)
            all_ics.append(icr)
    for pnm in ["CLEAN_DF", "F5A_95"]:
        all_bins.extend(fel.eval_bins("D2_Margin", "margin_elig", pnm, mg.astype(float), [
            ("margin=False", ~mg), ("margin=True", mg),
        ], ds, pools[pnm], r10, ex10, r15, ex15))

    lhb = flow["lhb_listed"]
    lhb5 = flow["lhb_listed_5d"]
    for fn, arr, bm_flag, bins in [
        ("lhb_youzi_to_amt", flow["lhb_youzi_to_amt"], lhb, [
            ("<-2%", flow["lhb_youzi_to_amt"] < -2.0), ("-2..0%", (flow["lhb_youzi_to_amt"] >= -2.0) & (flow["lhb_youzi_to_amt"] < -1e-6)),
            ("==0", np.abs(flow["lhb_youzi_to_amt"]) <= 1e-6), ("0..3%", (flow["lhb_youzi_to_amt"] > 1e-6) & (flow["lhb_youzi_to_amt"] < 3.0)),
            (">=3%", flow["lhb_youzi_to_amt"] >= 3.0),
        ]),
        ("lhb_quant_to_amt", flow["lhb_quant_to_amt"], lhb, [
            ("<-2%", flow["lhb_quant_to_amt"] < -2.0), ("-2..0%", (flow["lhb_quant_to_amt"] >= -2.0) & (flow["lhb_quant_to_amt"] < -1e-6)),
            ("==0", np.abs(flow["lhb_quant_to_amt"]) <= 1e-6), ("0..2%", (flow["lhb_quant_to_amt"] > 1e-6) & (flow["lhb_quant_to_amt"] < 2.0)),
            (">=2%", flow["lhb_quant_to_amt"] >= 2.0),
        ]),
        ("lhb_north_to_amt", flow["lhb_north_to_amt"], lhb, [
            ("<-2%", flow["lhb_north_to_amt"] < -2.0), ("-2..0%", (flow["lhb_north_to_amt"] >= -2.0) & (flow["lhb_north_to_amt"] < -1e-6)),
            ("==0", np.abs(flow["lhb_north_to_amt"]) <= 1e-6), ("0..2%", (flow["lhb_north_to_amt"] > 1e-6) & (flow["lhb_north_to_amt"] < 2.0)),
            (">=2%", flow["lhb_north_to_amt"] >= 2.0),
        ]),
        ("lhb_inst_to_amt", flow["lhb_inst_to_amt"], lhb, [
            ("<-2%", flow["lhb_inst_to_amt"] < -2.0), ("-2..0%", (flow["lhb_inst_to_amt"] >= -2.0) & (flow["lhb_inst_to_amt"] < -1e-6)),
            ("==0", np.abs(flow["lhb_inst_to_amt"]) <= 1e-6), ("0..4%", (flow["lhb_inst_to_amt"] > 1e-6) & (flow["lhb_inst_to_amt"] < 4.0)),
            (">=4%", flow["lhb_inst_to_amt"] >= 4.0),
        ]),
        ("lhb_youzi_5d_to_rfmv", flow["lhb_youzi_5d_to_rfmv"], lhb5, [
            ("<0", flow["lhb_youzi_5d_to_rfmv"] < -1e-6), ("==0", np.abs(flow["lhb_youzi_5d_to_rfmv"]) <= 1e-6),
            ("0..1%", (flow["lhb_youzi_5d_to_rfmv"] > 1e-6) & (flow["lhb_youzi_5d_to_rfmv"] < 1.0)), (">=1%", flow["lhb_youzi_5d_to_rfmv"] >= 1.0),
        ]),
        ("lhb_quant_5d_to_rfmv", flow["lhb_quant_5d_to_rfmv"], lhb5, [
            ("<0", flow["lhb_quant_5d_to_rfmv"] < -1e-6), ("==0", np.abs(flow["lhb_quant_5d_to_rfmv"]) <= 1e-6),
            ("0..0.5%", (flow["lhb_quant_5d_to_rfmv"] > 1e-6) & (flow["lhb_quant_5d_to_rfmv"] < 0.5)), (">=0.5%", flow["lhb_quant_5d_to_rfmv"] >= 0.5),
        ]),
        ("lhb_north_5d_to_rfmv", flow["lhb_north_5d_to_rfmv"], lhb5, [
            ("<0", flow["lhb_north_5d_to_rfmv"] < -1e-6), ("==0", np.abs(flow["lhb_north_5d_to_rfmv"]) <= 1e-6),
            ("0..0.5%", (flow["lhb_north_5d_to_rfmv"] > 1e-6) & (flow["lhb_north_5d_to_rfmv"] < 0.5)), (">=0.5%", flow["lhb_north_5d_to_rfmv"] >= 0.5),
        ]),
    ]:
        for pnm in ["CLEAN_DF", "F5A_95", "ELIG_POL", "ELIG_SG", "ELIG_ROT"]:
            bm = pools[pnm] & bm_flag
            all_bins.extend(fel.eval_bins("D2_LHB", fn, pnm, arr, bins, ds, bm, r10, ex10, r15, ex15))
            _, icr = fel.eval_quintiles_and_ic("D2_LHB", fn, pnm, arr, ds, bm, r10, ex10, r15, ex15)
            all_ics.append(icr)

    # 3. Real Turnover (strictly top10 lockup deducted real_free_mcap_yi)
    rt = flow["real_turn_pit"]
    rt20 = flow["real_turn_20d_pit"]
    rtr = flow["real_turn_ratio20"]
    rf_ok = np.isfinite(rt)
    for fn, arr, ok_f, bins in [
        ("real_turn", rt, rf_ok, [
            ("<2%", rt < 2.0), ("2-5%", (rt >= 2.0) & (rt < 5.0)), ("5-10%", (rt >= 5.0) & (rt < 10.0)),
            ("10-18%", (rt >= 10.0) & (rt < 18.0)), (">=18%", rt >= 18.0),
        ]),
        ("real_turn_ratio20", rtr, rf_ok & np.isfinite(rtr), [
            ("<0.7x", rtr < 0.7), ("0.7-1.1x", (rtr >= 0.7) & (rtr < 1.1)), ("1.1-1.8x", (rtr >= 1.1) & (rtr < 1.8)),
            ("1.8-3.0x", (rtr >= 1.8) & (rtr < 3.0)), (">=3.0x", rtr >= 3.0),
        ]),
        ("real_turn_20d", rt20, rf_ok & np.isfinite(rt20), [
            ("<2%", rt20 < 2.0), ("2-5%", (rt20 >= 2.0) & (rt20 < 5.0)), ("5-10%", (rt20 >= 5.0) & (rt20 < 10.0)),
            ("10-18%", (rt20 >= 10.0) & (rt20 < 18.0)), (">=18%", rt20 >= 18.0),
        ]),
    ]:
        for pnm in main_pools:
            bm = pools[pnm] & ok_f
            all_bins.extend(fel.eval_bins("D3_RealTurn", fn, pnm, arr, bins, ds, bm, r10, ex10, r15, ex15))
            _, icr = fel.eval_quintiles_and_ic("D3_RealTurn", fn, pnm, arr, ds, bm, r10, ex10, r15, ex15)
            all_ics.append(icr)

    # 2D Grid: amt_share_sw2 x real_turn
    sw_tiers = [("LowSW2(<1%)", sw2s < 1.0), ("MidSW2(1-3.5%)", (sw2s >= 1.0) & (sw2s < 3.5)), ("HiSW2(>=3.5%)", sw2s >= 3.5)]
    rt_tiers = [("Dead(<2%)", rt < 2.0), ("Sweet(2-10%)", (rt >= 2.0) & (rt < 10.0)), ("Warm(10-18%)", (rt >= 10.0) & (rt < 18.0)), ("Hot(>=18%)", rt >= 18.0)]
    grid_rows: list[dict] = []
    for pnm in ["CLEAN_DF", "F5A_95", "ELIG_POL", "ELIG_SG", "ELIG_ROT"]:
        bm = pools[pnm] & rf_ok & np.isfinite(sw2s)
        gb = [(f"{sn} & {rn}", sm & rm) for sn, sm in sw_tiers for rn, rm in rt_tiers]
        grid_rows.extend(fel.eval_bins("D3_2D_SW2xRT", "sw2_x_rt", pnm, rt, gb, ds, bm, r10, ex10, r15, ex15))

    return pd.DataFrame(all_bins), pd.DataFrame(all_ics), pd.DataFrame(grid_rows)


def main() -> None:
    t0 = time.time()
    print("[L1 1/4] Building F5A context (cutoff=2026-12-08)...")
    (_, _, _), (ctx, pctx, zf) = rj.build_f5a_pair("2026-12-08", "full")
    b = ctx["b"]
    df, px, ctx43 = b["df"], b["px"], b["ctx43"]
    sc, br, pools = build_pools(ctx, pctx, zf)
    ds = df["date"].astype(str).to_numpy()

    print("[L1 2/4] Loading stock_flow_chip_pit & computing PIT flow/turnover + true fwd...")
    sf = fpl.load_pit_flow_table("2026-12-08", need_fwd=True)
    flow = fpl.attach_sw2_and_align_df(df, px, ctx43, sf)
    fwd = fpl.compute_true_fwd_and_c300(df, sf, horizons=(10, 15))
    del sf
    gc.collect()

    print("[L1 3/4] Running single-factor & 2D audit across 12 pools...")
    bins_df, ic_df, grid_df = run_all_factor_tests(ds, pools, flow, df, fwd)
    bins_df.to_csv(OUT_DIR / "layer1_bins_summary.csv", index=False)
    ic_df.to_csv(OUT_DIR / "layer1_ic_summary.csv", index=False)
    grid_df.to_csv(OUT_DIR / "layer1_2d_sw2_turn.csv", index=False)

    print(f"[L1 4/4] Done in {time.time()-t0:.1f}s. Key IC summary (CLEAN_DF & F5A_95):")
    sub_ic = ic_df[ic_df["pool"].isin(["CLEAN_DF", "F5A_95", "95_POL", "ELIG_POL", "ELIG_SG", "ELIG_ROT"])]
    print(sub_ic.to_string(index=False))


if __name__ == "__main__":
    main()
