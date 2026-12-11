import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import factors_track1 as ft1  # noqa: E402
import l51_lab_core as core  # noqa: E402

DEFAULT_OUT = core.ROOT / "sim-portfolio/backtests_astock2/l51_three_track_audit_20261211/track1_injection"


def _parse_gates(s: str) -> set[int]:
    return {int(x.strip()) for x in s.split(",") if x.strip()}


def _build_report_md(
    summary: dict[str, Any], g0_df: pd.DataFrame, g1_sum: pd.DataFrame,
    g23_sum: pd.DataFrame, g4_sum: pd.DataFrame, g5_df: pd.DataFrame,
    spot_checks: dict[str, list[dict[str, Any]]], elapsed: float,
) -> str:
    par = summary["parity"]
    lines = [
        "# L5.1 轨一（Track 1）13 因子分分支定向平滑阶梯注入全量审计报告",
        "",
        f"> **总结论**：`{summary['headline_verdict']}`（严格锁定 `IS 2021-2023` + `VAL 2024-2025 剔924` 后单次开箱盲盒 `2026 OOS <= 2026-12-02`；耗时 `{elapsed:.1f}s`；零 `yfinance`、零财务估值低波、零 `.BJ`、零 Table 2 `fwd_*`、零 `fund_cnt_qoq`、SQLite `?mode=ro`）。",
        "",
        "## 0. `L5.1`（`L51_CORE_CLEAN`）基线 100% 对账验证",
        "",
        f"- 信号日数 `nDays = {par['nDays']}`，`EW` 全期 `30/80/120bps = {par['EW_FULL_30']:.2f}x / {par['EW_FULL_80']:.2f}x / {par['EW_FULL_120']:.2f}x`，"
        f"`2Slot = {par['2Slot_FULL_30']:.2f}x`，`Act_1S = {par['Act_1S_FULL_30']:.2f}x`（`Ex3 = {par['Act_1S_Ex3']:.2f}x`），"
        f"`MC50 Med / P10 = {par['MC50_Med']:.2f}x / {par['MC50_P10']:.2f}x`，`2026 OOS = {par['OOS26_1S_30']:.2f}x`（100% 零误差复现）。",
        "",
        "## 1. Gate 0 & Gate 1 & Gate 4 洁净、无偏母池扫描与共线性总表",
        "",
        "| 因子 | 时间类 | 覆盖(IS/VAL/26) | 12月极差 | 2024截断漂移 | Gate0 | Gate1(HYG/ELIG) | Gate4 max|r| (最高原子) | 路线裁决 |",
        "|---|---|---|---:|---:|---|---|---|---|",
    ]
    g1_m = {(r["fid"], r["pool"]): r for r in g1_sum.to_dict("records")}
    g4_m = {r["fid"]: r for r in g4_sum.to_dict("records")}
    for r in g0_df.to_dict("records"):
        fid = r["fid"]
        gh = g1_m.get((fid, "FULL_HYG"), {})
        ge = g1_m.get((fid, "L51_ELIG"), {})
        g4 = g4_m.get(fid, {})
        lines.append(
            f"| `{fid}` | {r['time_class']} | {r['cov_is_pct']:.1f}%/{r['cov_vl_pct']:.1f}%/{r['cov_26_pct']:.1f}% | "
            f"{r['seas_12m_range']:.4f} | {r['trunc_2024_drift']:.1e} | {'PASS' if r['gate0_pass'] else 'FAIL'} | "
            f"{gh.get('dir_obs','?')}/{ge.get('dir_obs','?')} | {g4.get('max_abs_r',0):.4f} (`{g4.get('top_elig_atom','')}`) | "
            f"`{g4.get('route','')}` |"
        )
    lines.extend(["", "## 2. 13 因子 × 5 分支（`ALL / POL / US / SG / PB`）IS+VAL Gate 2+3 总记分板", "",
                  "| 因子 | ALL | POL | US | SG | PB | 最优 IS+VAL 候选与死因/陷阱诊断 |",
                  "|---|---|---|---|---|---|---|"])
    by_fb = {(r["fid"], r["branch"]): r for r in g23_sum.to_dict("records")}
    for fid in g0_df["fid"].tolist():
        cells = []
        notes = []
        for br in ("ALL", "POL", "US", "SG", "PB"):
            rec = by_fb.get((fid, br), {})
            if rec.get("gate23_pass"):
                cells.append(f"**PASS**({rec['best_step']})")
            else:
                cells.append("FAIL")
            if rec.get("flags"):
                notes.append(f"{br}:{','.join(rec['flags'][:2])}")
        g4 = g4_m.get(fid, {})
        if g4.get("route") == "ROUTE_TO_TRACK3_REPLACEMENT":
            notes.insert(0, f"Gate4={g4.get('top_elig_atom','')}")
        lines.append(f"| `{fid}` | " + " | ".join(cells) + f" | {'; '.join(notes[:4])} |")
    return "\n".join(lines) + "\n"


def _append_gate5_md(
    md_head: str, g23_df: pd.DataFrame, g5_df: pd.DataFrame,
    spot_checks: dict[str, list[dict[str, Any]]],
) -> str:
    lines = [md_head, "## 3. IS+VAL 边际单解剖摘要（Top 候选与主要误杀/假增案例）", ""]
    lines.append("| 因子 | 分支 | 档位 | IS80 | VL80 | DEV80 | 2S80 | Act1S80 | MC50Med | add_n(WR/均80) | drop_n(WR/均80) | diff_d(d80/dEx1) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|")
    b_row = g23_df.iloc[0]
    def _fmt_row(r: pd.Series) -> str:
        add_s = f"{int(r['add_n'])}({r['add_wr80']}/{r['add_mean80']})" if int(r["add_n"]) > 0 else "0"
        drp_s = f"{int(r['drop_n'])}({r['drop_wr80']}/{r['drop_mean80']})" if int(r["drop_n"]) > 0 else "0"
        dif_s = f"{int(r['diff_days'])}({r['diff_dmean80']}/{r['diff_d_ex1_80']})" if int(r["diff_days"]) > 0 else "0"
        return (f"| `{r['fid']}` | {r['branch']} | `{r['step']}` | {r['EW_IS_80']:.2f}x | {r['EW_VL_80']:.2f}x | "
                f"{r['EW_DEV_80']:.2f}x | {r['2S_DEV_80']:.2f}x | {r['Act1S_DEV_80']:.2f}x | {r['MC50_Med']:.2f}x | "
                f"{add_s} | {drp_s} | {dif_s} |")
    lines.append(_fmt_row(b_row))
    sub = g23_df[g23_df["step"] != "00_BASE"].copy()
    sub["score_rank"] = sub["EW_DEV_80"] * 0.5 + sub["MC50_Med"] * 0.2
    top_show = sub[(sub["diff_days"] > 0) | (sub["add_n"] > 0) | (sub["drop_n"] > 0)].sort_values("score_rank", ascending=False).head(25)
    for _, r in top_show.iterrows():
        lines.append(_fmt_row(r))

    lines.extend(["", "## 4. Gate 5 全量 D15 对照、50x ±10% 联合扰动与单次盲盒 2026 OOS 验收", ""])
    lines.append("| 方案 | 角色 | nD | EW30/80/120 | Ex3/Ex5 | 2S30/80/120 (MDD/Cal) | Act1S 30/80/120 | OOS26 1S(WR/Ex300) | MC50 Med/P10 | Joint50 Med(Retain%) | SpotMaxDiff |")
    lines.append("|---|---|---:|---|---|---|---|---|---|---|---|")
    for _, r in g5_df.iterrows():
        lines.append(
            f"| `{r['Spec']}` | {r['Role']} | {int(r['nDays'])} | {r['EW_FU_30']:.2f}x/{r['EW_FU_80']:.2f}x/{r['EW_FU_120']:.2f}x | "
            f"{r['EW_Ex3']:.2f}x/{r['EW_Ex5']:.2f}x | {r['2S_FU_30']:.2f}x/{r['2S_FU_80']:.2f}x/{r['2S_FU_120']:.2f}x ({r['2S_MDD']:.1f}%/{r['2S_Cal']:.2f}) | "
            f"{r['Act1S_30']:.2f}x/{r['Act1S_80']:.2f}x/{r['Act1S_120']:.2f}x | {r['OOS26_1S_30']:.2f}x ({r['OOS26_1S_WR']:.1f}%/{r['OOS26_Ex300']:+.1f}%) | "
            f"{r['MC50_Med']:.2f}x/{r['MC50_P10']:.2f}x | {r['Joint50_Act1S_Med']:.2f}x ({r['Joint50_Retain_Pct']:.1f}%) | {r['SpotCheck_MaxDiff']:.2e} |"
        )
    lines.extend(["", "## 5. 物理原盘 `a_daily` 前 5 变动单核价取证", ""])
    for nm, scs in spot_checks.items():
        if not scs:
            continue
        lines.append(f"### `{nm}`")
        for s in scs:
            lines.append(f"- {s['ticker']} {s['name']} ({s['entry_date']}->{s['exit_date']}): BT={s['bt_ret_pct']:+.4f}% vs Raw={s['raw_ret_pct']:+.4f}% | diff={s['abs_diff']:.2e} | pass={s['pass']}")
    return "\n".join(lines) + "\n"


def run_track1(gates: set[int], fids: list[str], out_dir: Path) -> None:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(core.L50_DIR / "l50_master_panel_2021_2026.parquet")
    px = core.ref._get_px(core.FULL_END)
    print(f"[Boot] Master panel={df.shape}, px dates={len(px['dates'])} (<= {px['dates'][-1]})", flush=True)

    base = core.build_l51_base(df, px, core.FULL_END)
    base_par = core.verify_l51_baseline_parity(df, base, px, core.FULL_END)
    print(f"[Parity PASS] {base_par['parity']}", flush=True)

    specs_all = ft1.get_factor_specs()
    specs = {k: specs_all[k] for k in fids}
    fdf = ft1.compute_all_13_factors(df, px, base, core.FULL_END)

    # Physical 2024-12-31 truncation recompute
    df_24 = df[df["date"] <= "2024-12-31"].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    px_24 = core.ref._get_px("2024-12-31")
    base_24 = core.build_l51_base(df_24, px_24, "2024-12-31")
    fdf_24 = ft1.compute_all_13_factors(df_24, px_24, base_24, "2024-12-31")
    del df_24, base_24
    gc.collect()

    g0_rows = core.run_gate0_audit(df, fdf, fdf_24, specs, px) if 0 in gates else []
    g0_df = pd.DataFrame(g0_rows)
    if 1 in gates:
        g1_bkts, g1_sum = core.run_gate1_unbiased_scan(df, fdf, base, specs, px)
        g1_b_df, g1_s_df = pd.DataFrame(g1_bkts), pd.DataFrame(g1_sum)
        if not g0_df.empty:
            g1_b_df = g1_b_df.merge(g0_df[["fid", "time_class", "cov_is_pct", "cov_vl_pct", "cov_26_pct", "seas_12m_range", "trunc_2024_drift", "gate0_pass"]], on="fid", how="left")
        g1_b_df.to_csv(out_dir / "gate0_1_scan.csv", index=False)
    else:
        g1_s_df = pd.DataFrame()

    g4_rows, g4_map = core.run_gate4_collinearity(df, fdf, base, specs) if 4 in gates else ([], {})
    g4_s_df = pd.DataFrame([{"fid": k, **v} for k, v in g4_map.items()])
    if 4 in gates:
        pd.DataFrame(g4_rows).to_csv(out_dir / "gate4_collinearity.csv", index=False)

    g23_rows, g23_sum_rows = [], []
    if 2 in gates or 3 in gates:
        ev = core.Dev25Evaluator(df, base, px)
        b_d = {k: v for k, v in ev.base_res.items() if not k.startswith("_")}
        base_aut = {"add_n": 0, "add_is_n": 0, "add_vl_n": 0, "add_wr80": np.nan, "add_mean30": np.nan, "add_mean80": np.nan, "add_exTop1_80": np.nan,
                    "drop_n": 0, "drop_is_n": 0, "drop_vl_n": 0, "drop_wr80": np.nan, "drop_mean30": np.nan, "drop_mean80": np.nan, "drop_exTop1_80": np.nan,
                    "diff_days": 0, "diff_is_days": 0, "diff_vl_days": 0, "to_cash": 0, "rerank_days": 0, "diff_dmean80": 0.0, "diff_d_ex1_80": np.nan, "diff_win_pct": np.nan}
        for fid, meta in specs.items():
            ladders = ft1.build_factor_ladders(fid, fdf)
            tc = meta["time_class"]
            for br_t in ("ALL", "POL", "US", "SG", "PB"):
                br_rows = [{"fid": fid, "branch": br_t, "step": "00_BASE", **b_d, **base_aut}]
                for st in ladders:
                    sc_n = core.inject_factor_scores(df, base, st["delta"], st["veto"], br_t, tc)
                    res_v = ev.eval_variant(sc_n)
                    aut_v = ev.autopsy_trades(sc_n, res_v["_top1"])
                    v_d = {k: v for k, v in res_v.items() if not k.startswith("_")}
                    br_rows.append({"fid": fid, "branch": br_t, "step": st["step"], **v_d, **aut_v})
                br_df = pd.DataFrame(br_rows)
                jd = core.judge_track1_gate23(br_df)
                g23_sum_rows.append({"fid": fid, "branch": br_t, **jd})
                g23_rows.extend(br_rows)
            print(f"[Gate2+3 DONE] {fid}", flush=True)
    g23_df = pd.DataFrame(g23_rows)
    g23_s_df = pd.DataFrame(g23_sum_rows)
    if not g23_df.empty:
        g23_df.to_csv(out_dir / "gate23_branch_ladders.csv", index=False)


    g5_df, spot_checks = pd.DataFrame(), {}
    survivor_keys: list[tuple[str, str, str]] = []
    if 5 in gates and not g23_s_df.empty:
        g0_pass_set = set(g0_df.loc[g0_df["gate0_pass"], "fid"]) if not g0_df.empty else set(fids)
        cands: list[dict[str, Any]] = [{"name": "L51_BASELINE", "sc_full": base["sc_l51"], "role": "BASELINE", "perturb_fn": None}]
        seen_names: set[str] = set()
        for r in g23_s_df[g23_s_df["gate23_pass"]].to_dict("records"):
            fid, br_t, step = r["fid"], r["branch"], r["best_step"]
            if fid not in g0_pass_set or not step:
                continue
            g4_ok = g4_map.get(fid, {}).get("gate4_pass", True)
            role = "SURVIVOR" if g4_ok else "DIAG_ROUTE_TRACK3"
            if g4_ok:
                survivor_keys.append((fid, br_t, step))
            st_obj = next(x for x in ft1.build_factor_ladders(fid, fdf) if x["step"] == step)
            sc_f = core.inject_factor_scores(df, base, st_obj["delta"], st_obj["veto"], br_t, specs[fid]["time_class"])
            nm = f"{fid[:8]}_{br_t}_{step}"
            seen_names.add(nm)
            cands.append({
                "name": nm, "sc_full": sc_f, "role": role,
                "perturb_fn": ft1.build_perturb_fn(fid, step, fdf, df, base, br_t, specs[fid]["time_class"]),
            })
        # Diagnostic runner-ups strictly ranked on IS+VAL (zero 2026 peeking!)
        sub_r = g23_df[(g23_df["step"] != "00_BASE") & (g23_df["diff_days"] >= 3)].copy()
        if not sub_r.empty:
            b_ew, b_is, b_vl = float(g23_df.iloc[0]["EW_DEV_80"]), float(g23_df.iloc[0]["EW_IS_80"]), float(g23_df.iloc[0]["EW_VL_80"])
            sub_r = sub_r[(sub_r["EW_IS_80"] >= b_is * 0.96) & (sub_r["EW_VL_80"] >= b_vl * 0.96)]
            sub_r["rank_s"] = sub_r["EW_DEV_80"] / max(b_ew, 1.0) + sub_r["MC50_Med"] / max(float(g23_df.iloc[0]["MC50_Med"]), 1.0)
            for _, rr in sub_r.sort_values("rank_s", ascending=False).drop_duplicates("fid").head(5).iterrows():
                fid, br_t, step = str(rr["fid"]), str(rr["branch"]), str(rr["step"])
                nm = f"{fid[:8]}_{br_t}_{step}"
                if nm in seen_names:
                    continue
                seen_names.add(nm)
                st_obj = next(x for x in ft1.build_factor_ladders(fid, fdf) if x["step"] == step)
                sc_f = core.inject_factor_scores(df, base, st_obj["delta"], st_obj["veto"], br_t, specs[fid]["time_class"])
                cands.append({
                    "name": nm, "sc_full": sc_f, "role": "DIAG_RUNNER_UP",
                    "perturb_fn": ft1.build_perturb_fn(fid, step, fdf, df, base, br_t, specs[fid]["time_class"]),
                })
        g5_rows, spot_checks = core.run_gate5_full_oos_and_mc(df, base, px, base_par, cands, core.FULL_END)
        g5_df = pd.DataFrame(g5_rows)
        g5_df.to_csv(out_dir / "gate5_oos26_survivors.csv", index=False)
        print("\n=== GATE 5 BLIND 2026 OOS & 50x JOINT PERTURB ===", flush=True)
        print(g5_df[["Spec", "Role", "nDays", "EW_FU_30", "EW_FU_80", "EW_FU_120", "2S_FU_30", "Act1S_30", "Act1S_Ex3", "OOS26_1S_30", "MC50_Med", "MC50_P10", "Joint50_Act1S_Med", "Joint50_Retain_Pct", "SpotCheck_MaxDiff"]].to_string(index=False), flush=True)

    # Check if any SURVIVOR also passed Gate 5 (beats MC50 Med 361.66 / P10 207.62, Joint50 Med/P10/2S >= base, OOS26 >= 4.85)
    g5_pass_list: list[str] = []
    if not g5_df.empty:
        b_row5 = g5_df[g5_df["Spec"] == "L51_BASELINE"].iloc[0]
        b_j50 = float(b_row5["Joint50_Act1S_Med"])
        b_j50_p10 = float(b_row5["Joint50_Act1S_P10"])
        b_j50_2s = float(b_row5["Joint50_2S_Med"])
        for r in g5_df[g5_df["Role"] == "SURVIVOR"].to_dict("records"):
            if (r["MC50_Med"] >= 361.66 and r["MC50_P10"] >= 207.62 and r["OOS26_1S_30"] >= 4.85
                    and r["EW_FU_80"] >= 70.40 and r["EW_FU_120"] >= 50.39 and r["2S_FU_30"] >= 69.54
                    and r["Act1S_30"] >= 552.88 and r["Joint50_Retain_Pct"] >= 60.0
                    and r["Joint50_Act1S_Med"] >= b_j50 and r["Joint50_Act1S_P10"] >= b_j50_p10
                    and r["Joint50_2S_Med"] >= b_j50_2s and r["SpotCheck_MaxDiff"] < 1e-6):
                g5_pass_list.append(r["Spec"])

    verdict = f"{len(g5_pass_list)}/13 PASS ({','.join(g5_pass_list)})" if g5_pass_list else "0/13 PASS (KEEP L5.1 UNCHANGED)"
    summary = {
        "mode": "track1", "headline_verdict": verdict, "parity": base_par["parity"],
        "is_val_survivors": survivor_keys, "gate5_pass": g5_pass_list,
        "gate0": g0_rows, "gate1_summary": g1_s_df.to_dict("records") if not g1_s_df.empty else [],
        "gate23_summary": g23_sum_rows, "gate4_summary": g4_map,
        "gate5": g5_df.to_dict("records") if not g5_df.empty else [],
        "spot_checks": spot_checks,
    }
    (out_dir / "track1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if not g0_df.empty and not g23_df.empty and not g5_df.empty:
        md_head = _build_report_md(summary, g0_df, g1_s_df, g23_s_df, g4_s_df, g5_df, spot_checks, time.time() - t0)
        md_full = _append_gate5_md(md_head, g23_df, g5_df, spot_checks)
        (out_dir / "TRACK1_INJECTION_REPORT.md").write_text(md_full, encoding="utf-8")
    print(f"[DONE] Verdict={verdict} | out={out_dir} | elapsed={time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="L5.1 New-Factor Lab Standardized Runner")
    ap.add_argument("--mode", choices=("track1",), default="track1")
    ap.add_argument("--gates", default="0,1,2,3,4,5")
    ap.add_argument("--factors", default="ALL")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    specs = ft1.get_factor_specs()
    fids = list(specs.keys()) if args.factors.upper() == "ALL" else [x.strip() for x in args.factors.split(",") if x.strip()]
    run_track1(_parse_gates(args.gates), fids, Path(args.out_dir))


if __name__ == "__main__":
    main()
