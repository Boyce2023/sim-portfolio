#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_stage2_merged_l47.py — Stage 2 full L4.7 merged validation, trunc-2024, plateau & 12-08 check."""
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
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l47_attention_split_and_merged_20261209"
SEESAW_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
for p in (str(OUT_DIR), str(SEESAW_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import attention_pit_lib as apl  # noqa: E402
import eval_l47_helpers as evh  # noqa: E402
import stage2_schemes as s2s  # noqa: E402
import run_block1_l47_joint as rb1  # noqa: E402
import block1_eval_lib as b1e  # noqa: E402
import l47_common as c2  # noqa: E402
import rolling_pit_bt_lib as rpit  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"

SCHEMES = [
    "S0_BASE",
    "S1_A_SIL_YIELD", "S1b_A_HOT_SIL_C", "S1c_A_SIL_PEN5_U",
    "S2_BC_6Y_UNIFORM_C", "S2b_BC_6Y_UNIFORM_U",
    "S3_ABCD_UNIFORM_C",
    "S4_BRANCH_ABCD_C", "S4b_BRANCH_ABCD_U",
    "S5_BRANCH_ABCDE_C", "S5b_BRANCH_ABCDE_U",
    "S6_LEAN_CORE_E", "S6c_LEAN_CLAMP_ALL", "S6b_A_E_MINIMAL", "S7_E_ONLY_CONTROL",
]


def _load_bun(npz_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    z = np.load(npz_path, allow_pickle=False)
    return z["sc0"], z["tr0"], z["br0"], z["hd0"], {k: z[k] for k in z.files if k not in ("sc0", "tr0", "br0", "hd0")}


def _check_20261208_live(schemes: list[str]) -> pd.DataFrame:
    live_csv = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/latest_eod_candidates.csv"
    df_l = pd.read_csv(live_csv)
    df_l["code6"] = df_l["code"].astype(str).str.zfill(6)
    df_l["date"] = "2026-12-08"
    ds = df_l["date"].to_numpy()
    c6 = df_l["code6"].to_numpy()

    zs = apl.query_zsxq_pit(ds, c6, "2026-12-08")
    lh = apl.query_lhb_pit(ds, c6, "2026-12-08")
    zt = apl.query_zt_pit(ds, c6, "2026-12-08")
    bk = apl.query_brok_pit(ds, c6, "2026-12-08")

    fh = pd.read_parquet(apl.DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rdate"] = fh["report_date"].astype(str).str[:10]
    fh["avail"] = fh["pit_avail_date"].astype(str).str[:10]
    fh = fh[(fh["avail"] <= "2026-12-08") & fh["rdate"].str[5:7].isin(["06", "12"]) & fh["c6"].isin(set(c6))]
    lat_rd = fh["rdate"].max()
    fc_map = dict(zip(fh[fh["rdate"] == lat_rd]["c6"], fh[fh["rdate"] == lat_rd]["fund_cnt"]))

    pm = pd.read_parquet(apl.DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet")
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"] <= "2026-12-08")]
    pm_rd = pm["report_date"].max()
    pm_s = pm[pm["report_date"] == pm_rd].copy()
    pm_s["c6"] = pm_s["stock_code"].astype(str).str[:6].str.zfill(6)
    pm_nh_map = dict(zip(pm_s["c6"], pm_s["n_top_pm_new_or_heavy_add"]))

    bun = {**zs, **lh, **zt, **bk,
           "fc_full": np.array([float(fc_map.get(c, 0.0)) for c in c6], dtype=np.float32),
           "pm_nh": np.array([float(pm_nh_map.get(c, 0.0)) for c in c6], dtype=np.float32)}
    sc0 = df_l["score"].to_numpy(np.float64)
    br0 = df_l["branch"].astype(str).to_numpy()
    tier0 = df_l["tier"].to_numpy(np.int32)
    tie0 = df_l["tie_ortho"].to_numpy(np.float64)

    out_rows = []
    for sid in schemes:
        sc = s2s.apply_stage2_scheme(sid, sc0, br0, bun)
        ord_i = np.lexsort((c6, -tie0, -sc, -tier0))
        passed = [i for i in ord_i if sc[i] >= 95.0]
        top1 = c6[passed[0]] + "_" + str(df_l["name"].iat[passed[0]]) if passed else "CASH"
        s_xr = float(sc[c6 == "688257"][0])
        s_mr = float(sc[c6 == "688795"][0])
        out_rows.append({"id": sid, "top1_1208": top1, "sc_688257": round(s_xr, 2), "sc_688795": round(s_mr, 2),
                         "mr_beats_xr": bool(s_mr > s_xr and top1.startswith("688795"))})
    return pd.DataFrame(out_rows)


def _plateau_specs() -> list[tuple[str, str, dict[str, float]]]:
    out = []
    for sil in (3.0, 5.0, 8.0):
        out.append((f"S5_sil{int(sil)}", "S5_BRANCH_ABCDE_C", {"p_sil": sil}))
    for hot in (0.0, 3.0, 5.0):
        out.append((f"S5_hot{int(hot)}", "S5_BRANCH_ABCDE_C", {"p_hot": hot}))
    for brk in (2.0, 3.0, 4.0):
        out.append((f"S5_brk{int(brk)}", "S5_BRANCH_ABCDE_C", {"p_brk": brk}))
    for cth, cw in [(300.0, 3.5), (350.0, 2.5), (350.0, 3.5), (350.0, 5.0), (400.0, 3.5)]:
        out.append((f"S5_cr{int(cth)}_w{cw}", "S5_BRANCH_ABCDE_C", {"cr_th": cth, "cr_w": cw}))
    for sil in (3.0, 5.0, 8.0):
        out.append((f"S6_sil{int(sil)}", "S6_LEAN_CORE_E", {"p_sil": sil}))
    for brk in (2.0, 3.0, 4.0):
        out.append((f"S6_brk{int(brk)}", "S6_LEAN_CORE_E", {"p_brk": brk}))
    for cth, cw in [(300.0, 3.5), (350.0, 2.5), (350.0, 5.0), (400.0, 3.5)]:
        out.append((f"S6_cr{int(cth)}_w{cw}", "S6_LEAN_CORE_E", {"cr_th": cth, "cr_w": cw}))
    return out


def main() -> None:
    t0 = time.time()
    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    tm = pd.read_parquet(ROOT / "sim-portfolio/data/local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    (_, _, _), (f5a_ctx, _, _) = rb1.build_f5a_pair(full_cut, "full")
    qs_f = c2.build_fast_queue_static(f5a_ctx, full_cut)
    rc_f = f5a_ctx["b"]["rc0"]
    sp = c2.FROZEN_FINAL_SPECS["T10_Lean4_Spread"]
    top_k = int(sp["cfg"].get("top_k", 999))
    sc0_f, tr0_f, br0_f, hd0_f, bun_f = _load_bun(OUT_DIR / "_cache/attn_full.npz")

    rows, pre24_map, all_diffs = [], {}, []
    base_tr = base_t1 = None
    for sid in SCHEMES:
        sc_m = s2s.apply_stage2_scheme(sid, sc0_f, br0_f, bun_f)
        row, tr_df, t1 = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_m, tr0_f, br0_f, hd0_f, rc_f, top_k)
        if sid == "S0_BASE":
            assert abs(row["FULL_30x"] - 828.79) < 0.02 and abs(row["VLT_30x"] - 6.81) < 0.02, row
            base_tr, base_t1 = tr_df.copy(), t1
            diffs = []
        else:
            diffs = rpit.diff_trades_full(sid, base_tr, tr_df)
            all_diffs.extend(diffs)
        p_dev = b1e.paired_top1_summary(base_t1, t1, c2.IS_LO, "2025-12-31")
        p_z25 = b1e.paired_top1_summary(base_t1, t1, evh.Z25_LO, full_cut)
        p_vlt = b1e.paired_top1_summary(base_t1, t1, c2.VLT_LO, full_cut)
        p_26 = b1e.paired_top1_summary(base_t1, t1, "2026-01-01", full_cut)
        row.update({
            "id": sid, "n_diff_all": len(diffs),
            "n_diff_z25": sum(1 for d in diffs if d["entry_date"] >= evh.Z25_LO),
            "n_diff_vlt": sum(1 for d in diffs if d["entry_date"] >= c2.VLT_LO),
            "n_diff_26": sum(1 for d in diffs if d["entry_date"] >= "2026-01-01"),
            "p_dev_bw": f"{p_dev['better']}/{p_dev['worse']}", "p_dev_pp": p_dev["d_mean_pp"],
            "p_z25_bw": f"{p_z25['better']}/{p_z25['worse']}", "p_z25_pp": p_z25["d_mean_pp"],
            "p_vlt_bw": f"{p_vlt['better']}/{p_vlt['worse']}", "p_vlt_pp": p_vlt["d_mean_pp"],
            "p_26_bw": f"{p_26['better']}/{p_26['worse']}", "p_26_pp": p_26["d_mean_pp"],
        })
        rows.append(row)
        pre24_map[sid] = tr_df[tr_df["entry_date"] <= trunc_cut].reset_index(drop=True)
        print(
            f"  {sid:20s} | DEV={row['DEV5Y_30x']:6.2f}x Z25={row['Z25_30x']:4.2f}x(solo={row['Z25_solo_30x']:4.2f}x) "
            f"26={row['OOS26_30x']:4.2f}x VLT={row['VLT_30x']:4.2f}x FULL={row['FULL_30x']:7.2f}x(120={row['FULL_120x']:6.2f}x ex3={row['FULL_ex3x']:6.2f}x cal={row['FULL_cal']:4.2f}) "
            f"| EW_DEV={row['EW_DEV5Y_30x']:5.2f}x EW_Z25={row['EW_Z25_30x']:4.2f}x EW_26={row['EW_OOS26_30x']:4.2f}x | dZ25={row['n_diff_z25']}"
        )

    plat_rows = []
    for plbl, psid, pkw in _plateau_specs():
        sc_p = s2s.apply_stage2_scheme(psid, sc0_f, br0_f, bun_f, **pkw)
        rp, _, _ = evh.eval_full_l47(f5a_ctx, qs_f, sw1_map, full_cut, sc_p, tr0_f, br0_f, hd0_f, rc_f, top_k)
        rp["plateau_id"] = plbl
        plat_rows.append(rp)

    del f5a_ctx, qs_f
    gc.collect()

    # Truncation 2024-12-31 zero-drift verification
    (_, _, _), (tr_ctx, _, _) = rb1.build_f5a_pair(trunc_cut, "trunc")
    qs_t = c2.build_fast_queue_static(tr_ctx, trunc_cut)
    rc_t = tr_ctx["b"]["rc0"]
    sc0_t, tr0_t, br0_t, hd0_t, bun_t = _load_bun(OUT_DIR / "_cache/attn_trunc.npz")
    vf = lambda top: (str(top["branch"]) == "ROT") and (sw1_map.get(str(top["code"]).zfill(6), "") in rpit.CONS_SW1)
    for r in rows:
        sid = r["id"]
        sc_mt = s2s.apply_stage2_scheme(sid, sc0_t, br0_t, bun_t)
        qd_t = c2.build_queue_fast(qs_t, sc_mt, tr0_t, br0_t, hd0_t, rc_t, 95.0, top_k=top_k)
        rt = rpit.run_l47_sim_h4(tr_ctx, qd_t, c2.IS_LO, trunc_cut, 30.0, 95.0, vf, None)["trades"].reset_index(drop=True)
        tf24 = pre24_map[sid]
        r["trunc_ok"] = bool((len(tf24) == len(rt)) and all(
            a.code == b.code and a.entry_date == b.entry_date and (
                (str(a.exit_date) <= trunc_cut and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                or (str(a.exit_date) > trunc_cut and str(b.exit_reason) == "HOLDING_OPEN_EOD")
            ) for a, b in zip(tf24.itertuples(index=False), rt.itertuples(index=False))
        ))

    live_df = _check_20261208_live(SCHEMES)
    res_df = pd.DataFrame(rows).merge(live_df, on="id", how="left")
    res_df.to_csv(OUT_DIR / "stage2_merged_results.csv", index=False)
    pd.DataFrame(plat_rows).to_csv(OUT_DIR / "stage2_plateau_results.csv", index=False)
    diff_df = pd.DataFrame(all_diffs)
    diff_df.to_csv(OUT_DIR / "stage2_all_trade_diffs.csv", index=False)
    if not diff_df.empty:
        diff_df[diff_df["entry_date"] >= evh.Z25_LO].to_csv(OUT_DIR / "stage2_z25_trade_diffs.csv", index=False)
        diff_df[diff_df["entry_date"] >= c2.VLT_LO].to_csv(OUT_DIR / "stage2_vlt_trade_diffs.csv", index=False)
        diff_df[diff_df["entry_date"] >= "2026-01-01"].to_csv(OUT_DIR / "stage2_oos26_trade_diffs.csv", index=False)
    print("\n=== 2026-12-08 LIVE CHECK (688257 新锐股份 vs 688795 摩尔线程) ===")
    print(live_df.to_string(index=False))
    print(f"All trunc_ok: {bool(res_df['trunc_ok'].all())} | Done Stage 2 in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
