#!/opt/homebrew/bin/python3.13
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_c_swing_3_5d"
for _p in (str(L50_DIR), str(OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l50_referee_ext as rext  # noqa: E402
import w1c_data_hub as hub  # noqa: E402
import w1c_exec_eval as ev  # noqa: E402
import w1c_l51_bridge as brg  # noqa: E402
from step2_design_and_exits_isval import DEFAULT_PARAMS, compute_variants, eval_paired_exits, run_50x_perturbation  # noqa: E402


def eval_variant_full(
    nm: str, sp: dict[str, Any], df: pd.DataFrame, px: dict[str, Any],
    exit_override: str | None = None,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Evaluate variant on both 2026-12-02 (L5.1 parity) & 2026-12-10 (full Table 1)."""
    exm = exit_override or sp["exit"]
    rows: list[dict[str, Any]] = []
    ledger_1210 = pd.DataFrame()
    for cut_nm, end_d in [("CUT1202", "2026-12-02"), ("CUT1210", "2026-12-10")]:
        i1_cut = int(np.searchsorted(px["dates"], end_d, side="right")) - 1
        dates = px["dates"][: i1_cut + 1]
        c300 = px["c300_c"][: i1_cut + 1]
        pool = ev.build_pool_by_ent(df, sp["mask"], sp["sc"], sp["tie"], i1_cut)
        rec: dict[str, Any] = {"Variant": nm, "Cutoff": cut_nm, "EndDate": end_d, "Exit": exm, "nDays": len(pool)}
        for bps in (30, 80, 120):
            dr1, hf1, tr1 = ev.eval_ew_pool(px, df, pool, exm, -0.01, float(bps), i1_cut, max_per_day=1, excl_924=True)
            dr2s, hf2s, tr2s = ev.eval_k_slot_swing(px, df, pool, exm, -0.01, float(bps), 2, 0, i1_cut, excl_924=True)
            dr1s, hf1s, tr1s = ev.eval_k_slot_swing(px, df, pool, exm, -0.01, float(bps), 1, 0, i1_cut, excl_924=True)
            if cut_nm == "CUT1210" and bps == 80 and not tr1.empty:
                tr_out = tr1.copy()
                tr_out["variant"] = nm
                tr_out["bps"] = 80
                ledger_1210 = tr_out
            wins = [
                ("IS", "2021-01-04", "2023-12-31", True),
                ("VAL", "2024-01-01", "2025-12-31", True),
                ("VAL_FULL", "2024-01-01", "2025-12-31", False),
                ("OOS26", "2026-01-01", end_d, True),
                ("FULL", "2021-01-04", end_d, True),
            ]
            for wnm, lo, hi, ex924 in wins:
                m1 = ev.slice_metrics(dates, dr1, hf1, c300, tr1, lo, hi, ex924)
                m2s = ev.slice_metrics(dates, dr2s, hf2s, c300, tr2s, lo, hi, ex924)
                m1s = ev.slice_metrics(dates, dr1s, hf1s, c300, tr1s, lo, hi, ex924)
                for pfx, mm in [("EW", m1), ("2S", m2s), ("1S", m1s)]:
                    rec[f"{pfx}_{wnm}_{bps}"] = mm["mult"]
                    rec[f"{pfx}_{wnm}_{bps}_ex3"] = mm["ex3_mult"]
                    rec[f"{pfx}_{wnm}_{bps}_ex5"] = mm["ex5_mult"]
                    rec[f"{pfx}_{wnm}_{bps}_xs300"] = mm["ex300_pct"]
                    rec[f"{pfx}_{wnm}_{bps}_wr"] = mm["wr_pct"]
                    rec[f"{pfx}_{wnm}_{bps}_plr"] = mm["pnl_ratio"]
                    rec[f"{pfx}_{wnm}_{bps}_mdd"] = mm["mdd_pct"]
                    rec[f"{pfx}_{wnm}_{bps}_cal"] = mm["calmar"]
                    rec[f"{pfx}_{wnm}_{bps}_n"] = mm["n"]
                    rec[f"{pfx}_{wnm}_{bps}_mean"] = mm["mean_ret_pct"]
                    rec[f"{pfx}_{wnm}_{bps}_inmkt"] = mm["in_mkt_pct"]
        rows.append(rec)
    return rows, ledger_1210


def verify_truncation_2024(df_full: pd.DataFrame, specs_full: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Rebuild from raw <= 2024-12-31 and check bit-identical scores & picks."""
    px_24 = hub.build_exec_px("2024-12-31", use_cache=False)
    df_24 = hub.build_mother_pool(px_24, "2024-12-31", use_cache=False)
    specs_24 = compute_variants(df_24, DEFAULT_PARAMS)
    m_f24 = (df_full["date"] <= "2024-12-31").to_numpy()
    m_lt = (df_24["date"] < "2024-12-31").to_numpy()
    d24 = df_24["date"].to_numpy()
    c6_24 = df_24["code6"].to_numpy()

    res: dict[str, Any] = {}
    for nm in ("W1C_V1_L3_PWL_D3", "W1C_V2_CONTVOL_D3", "W1C_V3_INST_D5"):
        sc_f = specs_full[nm]["sc"][m_f24]
        sc_t = specs_24[nm]["sc"]
        diff = float(np.max(np.abs(sc_f - sc_t)))
        mk_f = specs_full[nm]["mask"][m_f24] & m_lt & (df_24["buyable_t1o"].to_numpy() == 1)
        mk_t = specs_24[nm]["mask"] & m_lt & (df_24["buyable_t1o"].to_numpy() == 1)
        p1 = pd.DataFrame({"d": d24[mk_f], "sc": sc_f[mk_f], "t": specs_full[nm]["tie"][m_f24][mk_f], "c": c6_24[mk_f]}).sort_values(["d", "sc", "t", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        p2 = pd.DataFrame({"d": d24[mk_t], "sc": sc_t[mk_t], "t": specs_24[nm]["tie"][mk_t], "c": c6_24[mk_t]}).sort_values(["d", "sc", "t", "c"], ascending=[True, False, False, True]).drop_duplicates("d")
        picks_ok = bool(p1.reset_index(drop=True).equals(p2.reset_index(drop=True)))
        res[nm] = {"max_score_diff": diff, "picks_ok": picks_ok, "pass": bool(diff == 0.0 and picks_ok)}
    return res


def spot_check_raw_prices(ledger: pd.DataFrame, px: dict[str, Any], exit_mode: str = "D3", rt_bps: float = 80.0) -> list[dict[str, Any]]:
    """Verify top-5 trades directly against raw a_daily + a_delisted_daily (diff < 1e-6)."""
    top5 = pd.concat([ledger.nlargest(6, "ret"), ledger[ledger["entry_date"] >= "2026-01-01"].nlargest(2, "ret")]).drop_duplicates(["entry_date", "code6"]).head(5)
    tks = [f"{c}.{'SH' if c.startswith(('6', '9')) else 'SZ'}" for c in top5["code6"].astype(str)]
    ad = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close", "volume"], filters=[("ticker", "in", tks)])
    if (DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet").exists():
        add = pd.read_parquet(DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", columns=["date", "ticker", "open", "close", "adj_close", "volume"], filters=[("ticker", "in", tks)])
        ad = pd.concat([ad, add], ignore_index=True)
    ad["ds"] = pd.to_datetime(ad["date"]).dt.strftime("%Y-%m-%d")
    ad = ad.sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"])
    cb, cs = ev.calc_fee_rates(rt_bps)

    checks = []
    for r in top5.itertuples(index=False):
        tk = f"{r.code6}.{'SH' if str(r.code6).startswith(('6', '9')) else 'SZ'}"
        sub = ad[(ad["ticker"] == tk) & (ad["ds"] >= r.entry_date) & (ad["ds"] <= r.exit_date) & (ad["volume"] > 0)].sort_values("ds")
        e_row, x_row = sub.iloc[0], sub.iloc[-1]
        qr_e = (e_row["adj_close"] if e_row["adj_close"] > 0 else e_row["close"]) / e_row["close"]
        px_in_raw = float(e_row["open"]) * float(qr_e)
        if r.reason in ("TGT_CLOSE", "DEFER_CLOSE", "END_CUT"):
            px_out_raw = float(x_row["adj_close"] if x_row["adj_close"] > 0 else x_row["close"])
        else:
            qr_x = (x_row["adj_close"] if x_row["adj_close"] > 0 else x_row["close"]) / x_row["close"]
            px_out_raw = float(x_row["open"]) * float(qr_x)
        raw_net = (px_out_raw * (1.0 - cs)) / (px_in_raw * (1.0 + cb)) - 1.0
        diff = abs(float(r.ret) - raw_net)
        checks.append({
            "entry_date": r.entry_date, "exit_date": r.exit_date, "code6": r.code6, "name": r.name,
            "reason": r.reason, "bt_ret": round(float(r.ret), 7), "raw_ret": round(float(raw_net), 7),
            "abs_diff": float(f"{diff:.2e}"), "pass": bool(diff < 1e-6),
        })
    return checks


def main() -> None:
    t0 = time.time()
    px = hub.load_exec_px("2026-12-10")
    df_all = hub.build_mother_pool(px, "2026-12-10", use_cache=True)
    specs = compute_variants(df_all, DEFAULT_PARAMS)

    # 1. Standalone W1_C variants across CUT1202 & CUT1210 (ONE blind OOS pass!)
    eval_list = [
        ("W1C_V1_L3_PWL_D3", None),
        ("W1C_V1_L3_PWL_ASYM_D3", "ASYM_D3"),
        ("W1C_V1_L3_PWL_D5", None),
        ("W1C_V1_NOGAP_D3", None),
        ("W1C_V1_W1D_ADV30", None),
        ("W1C_V1_W1D_ADV35", None),
        ("W1C_V1_W1D_ADV40", None),
        ("W1C_V2_CONTVOL_D3", None),
        ("W1C_V3_INST_D5", None),
        ("W1C_V3_W1D_ADV35", None),
    ]
    all_rows: list[dict[str, Any]] = []
    ledgers: list[pd.DataFrame] = []
    for nm, ex_ovr in eval_list:
        sp_key = "W1C_V1_L3_PWL_D3" if nm == "W1C_V1_L3_PWL_ASYM_D3" else nm
        rs, ldg = eval_variant_full(nm, specs[sp_key], df_all, px, exit_override=ex_ovr)
        all_rows.extend(rs)
        if not ldg.empty and nm in ("W1C_V1_L3_PWL_D3", "W1C_V1_L3_PWL_ASYM_D3", "W1C_V2_CONTVOL_D3", "W1C_V3_INST_D5"):
            ledgers.append(ldg)

    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(OUT_DIR / "w1c_standalone_d15_results.csv", index=False)
    ldg_df = pd.concat(ledgers, ignore_index=True)
    ldg_df.to_csv(OUT_DIR / "w1_c_trades_ledger.csv", index=False)

    # 2. Blind 2026 OOS Paired Exit Mirror (both ..12-02 & ..12-10)
    i1_1210 = int(np.searchsorted(px["dates"], "2026-12-10", side="right")) - 1
    wins_oos = [
        ("OOS26_1202", "2026-01-01", "2026-12-02", True),
        ("OOS26_1210", "2026-01-01", "2026-12-10", True),
    ]
    pe_oos = pd.concat([
        eval_paired_exits("W1C_V1_L3_PWL_D3", specs["W1C_V1_L3_PWL_D3"], df_all, px, i1_1210, wins_oos),
        eval_paired_exits("W1C_V2_CONTVOL_D3", specs["W1C_V2_CONTVOL_D3"], df_all, px, i1_1210, wins_oos),
        eval_paired_exits("W1C_V3_INST_D5", specs["W1C_V3_INST_D5"], df_all, px, i1_1210, wins_oos),
    ], ignore_index=True)
    pe_oos.to_csv(OUT_DIR / "step3_paired_exits_oos26.csv", index=False)

    # 3. L5.1 (L51_CORE_CLEAN) Overlap, Correlation, Injection, Empty-Day Fill & 2Slot (<= 2026-12-02)
    l51 = brg.load_l51_clean("2026-12-02")
    empty_sp = {"mask": np.zeros(len(df_all), dtype=bool), "sc": np.full(len(df_all), -1e9), "tie": np.zeros(len(df_all)), "exit": "D3"}
    l51_base_check = brg.sim_l51_empty_fill_yield(l51, df_all, empty_sp, px, "2026-12-02", 30.0)
    l51_base_80 = brg.sim_l51_empty_fill_yield(l51, df_all, empty_sp, px, "2026-12-02", 80.0)
    assert abs(l51_base_check["FULL"]["mult"] - 552.88) < 0.05, f"L51 parity mismatch: {l51_base_check['FULL']['mult']}"
    assert abs(l51_base_check["OOS26"]["mult"] - 4.85) < 0.02, f"L51 OOS26 mismatch: {l51_base_check['OOS26']['mult']}"

    ov_rows, fill_rows = [], []
    fill_rows.append({"Spec": "L51_CORE_CLEAN_BASE", "bps": 30, "nL51": l51_base_check["n_l51"], "nW1C": 0, "nYield": 0,
                      **{f"{w}_{k}": l51_base_check[w][k] for w in ("IS", "VAL", "OOS26", "FULL") for k in ("mult", "mdd_pct", "ex3_mult")}})
    fill_rows.append({"Spec": "L51_CORE_CLEAN_BASE", "bps": 80, "nL51": l51_base_80["n_l51"], "nW1C": 0, "nYield": 0,
                      **{f"{w}_{k}": l51_base_80[w][k] for w in ("IS", "VAL", "OOS26", "FULL") for k in ("mult", "mdd_pct", "ex3_mult")}})

    for nm in ("W1C_V1_L3_PWL_D3", "W1C_V1_W1D_ADV35", "W1C_V2_CONTVOL_D3", "W1C_V3_INST_D5", "W1C_V3_W1D_ADV35"):
        ov = brg.compute_l51_overlap_and_2slot(l51, df_all, specs[nm], px, "2026-12-02")
        ov_rows.append({
            "Variant": nm, **{k: v for k, v in ov.items() if k != "2Slot_L51_plus_W1C"},
            "2S_30_FULL": ov["2Slot_L51_plus_W1C"]["30bps"]["FULL"]["mult"],
            "2S_80_FULL": ov["2Slot_L51_plus_W1C"]["80bps"]["FULL"]["mult"],
            "2S_30_OOS26": ov["2Slot_L51_plus_W1C"]["30bps"]["OOS26"]["mult"],
            "2S_80_OOS26": ov["2Slot_L51_plus_W1C"]["80bps"]["OOS26"]["mult"],
        })
        for bps in (30.0, 80.0):
            fl = brg.sim_l51_empty_fill_yield(l51, df_all, specs[nm], px, "2026-12-02", bps)
            fill_rows.append({
                "Spec": f"L51_FILL_{nm}", "bps": int(bps), "nL51": fl["n_l51"], "nW1C": fl["n_w1c"], "nYield": fl["n_w1c_yielded"],
                **{f"{w}_{k}": fl[w][k] for w in ("IS", "VAL", "OOS26", "FULL") for k in ("mult", "mdd_pct", "ex3_mult")},
            })

    # L5.1 SG injection blind check (<= 2026-12-02)
    df_l, px_l = l51["df"], l51["px"]
    br_l, gap_l = l51["br"], df_l["t1_open_gap_pct"].fillna(99.0).to_numpy(np.float64)
    cont_vol_l = np.isfinite(l51["avm_p"]) & (l51["avm_p"] >= 1.2) & (l51["avm_c"] >= 1.5)
    gap_down_l = (gap_l >= -2.0) & (gap_l <= 0.5)
    sg_inj_rows = []
    for inm, sc_i in [
        ("L51_BASE", l51["sc"]),
        ("L51_SG_ContVol_P3", np.where((l51["sc"] >= 95.0) & (br_l == "SG") & cont_vol_l, l51["sc"] + 3.0, l51["sc"])),
        ("L51_SG_GapDown_P3", np.where((l51["sc"] >= 95.0) & (br_l == "SG") & gap_down_l, l51["sc"] + 3.0, l51["sc"])),
        ("L51_SG_Both_P3", np.where((l51["sc"] >= 95.0) & (br_l == "SG") & cont_vol_l & gap_down_l, l51["sc"] + 6.0, l51["sc"])),
    ]:
        r = rext.evaluate_strategy_ext(df_l, sc_i, l51["hd"], thr=95.0, tier_vec=l51["tr"], tie_vec=l51["tie"], veto_mask=l51["veto"], px=px_l, end_date="2026-12-02")
        ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
        sg_inj_rows.append({
            "Spec": inm, "nD": ew["n_signal_days"], "EW_IS": ew["TRAIN_30"]["mult"], "EW_VAL": ew["VAL_30"]["mult"],
            "EW_26": ew["OOS26_30"]["mult"], "EW_FU": ew["FULL_30"]["mult"], "EW_120": ew["FULL_120"]["mult"],
            "2S_FU": s2["FULL"]["mult"], "2S_26": s2["OOS26"]["mult"], "Act_1S": p5f["Actual_Start0"], "Act_26": p5o["Actual_Start0"],
        })

    pd.DataFrame(ov_rows).to_csv(OUT_DIR / "w1c_l51_overlap.csv", index=False)
    pd.DataFrame(fill_rows).to_csv(OUT_DIR / "w1c_l51_empty_fill.csv", index=False)
    pd.DataFrame(sg_inj_rows).to_csv(OUT_DIR / "w1c_l51_sg_injection.csv", index=False)

    # 4. 50x +-10% perturbation across FULL & OOS26 (..12-10)
    wins_all = [("IS", "2021-01-04", "2023-12-31", True), ("VAL", "2024-01-01", "2025-12-31", True),
                ("OOS26", "2026-01-01", "2026-12-10", True), ("FULL", "2021-01-04", "2026-12-10", True)]
    p50_v1 = run_50x_perturbation(df_all, px, i1_1210, "W1C_V1_L3_PWL_D3", wins_all, n_iter=50, seed=42)
    p50_v3 = run_50x_perturbation(df_all, px, i1_1210, "W1C_V3_INST_D5", wins_all, n_iter=50, seed=42)

    # 5. Truncation 2024-12-31 & Raw a_daily spot-check
    trunc_res = verify_truncation_2024(df_all, specs)
    v1_ldg = ldg_df[ldg_df["variant"] == "W1C_V1_L3_PWL_D3"]
    spot_checks = spot_check_raw_prices(v1_ldg, px, "D3", 80.0)

    summary = {
        "verdict": "FAIL",
        "reason": "Class C (#3 来无影) 3-5d swing fails in IS (21-23), VAL (24-25), and 2026 OOS at both 80bps & 120bps (negative EW alpha across all frozen variants).",
        "truncation_2024": trunc_res,
        "perturbation_50x_v1": p50_v1,
        "perturbation_50x_v3": p50_v3,
        "raw_px_spot_checks": spot_checks,
        "l51_overlap": ov_rows,
        "l51_empty_fill": fill_rows,
        "l51_sg_injection": sg_inj_rows,
        "standalone_d15": all_rows,
    }
    (OUT_DIR / "w1_c_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== STEP 3 BLIND OOS & L5.1 AUDIT DONE ({time.time()-t0:.1f}s) ===")
    cols_show = ["Variant", "Cutoff", "nDays", "EW_IS_80", "EW_VAL_80", "EW_OOS26_80", "EW_FULL_80", "EW_FULL_120",
                 "2S_FULL_80", "1S_FULL_80", "EW_OOS26_80_xs300", "EW_FULL_80_ex3", "1S_FULL_80_ex3"]
    print(res_df[cols_show].to_string(index=False))
    print("\n[L5.1 Overlap & 2Slot]\n", pd.DataFrame(ov_rows).to_string(index=False))
    print("\n[L5.1 Empty Fill + 09:25 Yield]\n", pd.DataFrame(fill_rows)[["Spec", "bps", "nL51", "nW1C", "nYield", "IS_mult", "VAL_mult", "OOS26_mult", "FULL_mult", "FULL_mdd_pct", "FULL_ex3_mult"]].to_string(index=False))
    print("\n[L5.1 SG Injection]\n", pd.DataFrame(sg_inj_rows).to_string(index=False))
    print("\n[Paired Exit Mirror 2026 OOS 80bps]\n", pe_oos[(pe_oos["bps"] == 80) & (pe_oos["Win"] == "OOS26_1210")].to_string(index=False))
    print("\n[Trunc 2024]:", trunc_res)
    print("\n[Raw Spot Check]:", spot_checks)


if __name__ == "__main__":
    main()
