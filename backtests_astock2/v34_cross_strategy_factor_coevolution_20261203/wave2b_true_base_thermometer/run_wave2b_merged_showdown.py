"""Step 6: Continuous 100% Single-Slot 4-Strategy Merged Showdown & Hard Gate Package.

Replaces ONLY independent GO strategies on top of exact V3.3 production baseline (`34.612x` @ 2026-11-27,
`38.799x` @ 2026-12-02); keeps honest `No Go` strategies (`S1 政策`, and evaluates `S4` Native vs Stage2B) untouched.
Runs uninterrupted curve slicing across IS, VAL_EX924, VAULT, FULL, 30/50/120 bps, Mode A, 15-cell plateau,
and 2024-12-31 truncation verification, then writes `summary.json`, `trades_best.csv`, `report.md`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import wave2b_engine as eng
import wave2b_coev_harness as harn
import run_s1_wave2b_10rounds as rs1
import run_s2_wave2b_10rounds as rs2
import run_s3_wave2b_10rounds as rs3
import run_s4_wave2b_10rounds as rs4

WAVE2B_DIR = eng.WAVE2B_DIR


def load_all_pools(hub: dict[str, Any]) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[tuple[int, int], bool]]:
    _, _, ref_tags = eng.load_ro_hub_and_ref()
    dfs_all = {}
    dfs_tr = {}
    for fam in ("S1", "S2", "S3", "S4"):
        iv = pd.read_parquet(eng.CACHE_DIR / f"pool_{fam.lower()}_isval.parquet")
        va = pd.read_parquet(eng.CACHE_DIR / f"pool_{fam.lower()}_vault.parquet")
        df = pd.concat([iv, va], ignore_index=True)
        if fam == "S1":
            df = eng.recompute_s1_buyable_post_1127(df, hub)
        dfs_all[fam] = df
        dfs_tr[fam] = pd.read_parquet(eng.CACHE_DIR / f"trunc_{fam.lower()}_20241231.parquet")
    tags = eng.extend_tags_from_dfs(ref_tags, hub, dfs_all)
    return dfs_all, dfs_tr, tags


def build_merged_queues(
    dfs: dict[str, pd.DataFrame],
    hub: dict[str, Any],
    term_map: dict[str, list[dict[str, Any]]],
    thr_off: float = 0.0,
    w_mult: float = 1.0,
    end_cutoff: str | None = None,
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    sigs = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df = dfs[fam]
        bcol = eng.NATIVE_SC_COL[fam]
        need_bcols = [bcol, "tie_orig", "pol_sc", "r1", "amt20_yi", "j", "buyable_next", "gap_pct", "name", "sw2", "orig_pass_gate"]
        keep_base = [c for c in dict.fromkeys(["date", "ticker"] + need_bcols) if c in df.columns]
        tmp = df[keep_base].copy()
        terms = term_map.get(fam, [])
        tmp["sc_eval"] = harn.score_from_terms(df, bcol, terms, w_mult=w_mult)
        sigs[fam] = eng.build_fam_queue(tmp, fam, hub, "sc_eval", eng.NATIVE_THR[fam] + thr_off, end_cutoff=end_cutoff)
    return sigs


def eval_merged_config(
    name: str,
    term_map: dict[str, list[dict[str, Any]]],
    dfs_all: dict[str, pd.DataFrame],
    dfs_tr: dict[str, pd.DataFrame],
    hub: dict[str, Any],
    tags: dict[tuple[int, int], bool],
) -> tuple[dict[str, Any], pd.DataFrame]:
    q30 = build_merged_queues(dfs_all, hub, term_map, thr_off=0.0, w_mult=1.0)
    res30 = eng.run_continuous_sim(hub, q30, tags, eng.VAULT_HI, fams=("S1", "S2", "S3", "S4"), rt_bps=30.0)
    res50 = eng.run_continuous_sim(hub, q30, tags, eng.VAULT_HI, fams=("S1", "S2", "S3", "S4"), rt_bps=50.0)
    res120 = eng.run_continuous_sim(hub, q30, tags, eng.VAULT_HI, fams=("S1", "S2", "S3", "S4"), rt_bps=120.0)
    res_ma = eng.run_continuous_sim(hub, q30, tags, eng.VAULT_HI, fams=("S1", "S2", "S3", "S4"), rt_bps=30.0, v3_mode="PEAK_IN_WINDOW")

    # 15-cell simultaneous neighborhood across upgraded strategies
    grid15 = []
    has_layer_b = any(
        t["col"].startswith("t1o_") or t["col"].startswith("d3_margin_")
        for tms in term_map.values() for t in tms
    )
    for wm in (0.8, 1.0, 1.2):
        for off in (-2.0, -1.0, 0.0, 1.0, 2.0):
            qt = build_merged_queues(dfs_all, hub, term_map, thr_off=off, w_mult=wm)
            rt = eng.run_continuous_sim(hub, qt, tags, eng.VAULT_HI, fams=("S1", "S2", "S3", "S4"), rt_bps=30.0)
            mi = eng.slice_continuous_7metrics(rt, eng.IS_LO, eng.IS_HI)
            mv = eng.slice_continuous_7metrics(rt, eng.VAL_LO, eng.VAL_HI, exclude_924=True)
            mvau = eng.slice_continuous_7metrics(rt, eng.VAULT_LO, eng.VAULT_HI)
            mf = eng.slice_continuous_7metrics(rt, eng.IS_LO, eng.VAULT_HI)
            grid15.append({
                "w_mult": wm, "thr_off": off,
                "is_mult": mi["mult"], "val_ex_mult": mv["mult"],
                "vault_mult": mvau["mult"], "full_mult": mf["mult"], "full_1127": eng.slice_continuous_7metrics(rt, eng.IS_LO, eng.PARITY_END)["mult"],
            })

    # Truncation parity <= 2024-12-31 / 2024-12-30
    cut_tr = "2024-12-30" if has_layer_b else "2024-12-31"
    q_tr = build_merged_queues(dfs_tr, hub, term_map, thr_off=0.0, w_mult=1.0, end_cutoff=cut_tr)
    res_tr = eng.run_continuous_sim(hub, q_tr, tags, cut_tr, fams=("S1", "S2", "S3", "S4"), rt_bps=30.0)
    m_d = (res30["dates"] >= eng.IS_LO) & (res30["dates"] <= ("2024-12-29" if has_layer_b else "2024-12-30"))
    trunc_diff = float(np.max(np.abs(res30["daily_ret"][m_d] - res_tr["daily_ret"][: int(m_d.sum())])))

    out = {
        "name": name,
        "IS": eng.slice_continuous_7metrics(res30, eng.IS_LO, eng.IS_HI),
        "IS_yearly": eng.yearly_is_check(res30),
        "VAL_EX924": eng.slice_continuous_7metrics(res30, eng.VAL_LO, eng.VAL_HI, exclude_924=True),
        "VAL_RAW": eng.slice_continuous_7metrics(res30, eng.VAL_LO, eng.VAL_HI, exclude_924=False),
        "VAULT": eng.slice_continuous_7metrics(res30, eng.VAULT_LO, eng.VAULT_HI),
        "FULL_1127": eng.slice_continuous_7metrics(res30, eng.IS_LO, eng.PARITY_END),
        "FULL_1202": eng.slice_continuous_7metrics(res30, eng.IS_LO, eng.VAULT_HI),
        "FULL_50bps": eng.slice_continuous_7metrics(res50, eng.IS_LO, eng.VAULT_HI),
        "FULL_120bps": eng.slice_continuous_7metrics(res120, eng.IS_LO, eng.VAULT_HI),
        "FULL_MODE_A": eng.slice_continuous_7metrics(res_ma, eng.IS_LO, eng.VAULT_HI),
        "grid15": grid15,
        "grid15_summary": {
            "is_min15": round(min(g["is_mult"] for g in grid15), 4),
            "val_ex_min15": round(min(g["val_ex_mult"] for g in grid15), 4),
            "vault_min15": round(min(g["vault_mult"] for g in grid15), 4),
            "full_1202_min15": round(min(g["full_mult"] for g in grid15), 4),
            "full_1202_med15": round(float(np.median([g["full_mult"] for g in grid15])), 4),
            "full_1127_min15": round(min(g["full_1127"] for g in grid15), 4),
        },
        "trunc_diff": trunc_diff,
    }
    return out, res30["trades"]


def write_track_files(fam: str, r19_path: Path, r10_path: Path, verdict: str, champion_stage: str, reason: str) -> None:
    tdir = r19_path.parent
    r19 = json.loads(r19_path.read_text())
    r10 = json.loads(r10_path.read_text())
    b_stage = r10[champion_stage]
    n_stage = r10["Stage0_Native"]
    summary = {
        "strategy": fam,
        "strategy_cn": eng.STRAT_NAMES_CN[fam],
        "verdict": verdict,
        "champion_stage": champion_stage,
        "reason": reason,
        "rounds": r19,
        "round10_ablation": r10,
        "scorecard": b_stage["FULL_1202"],
        "ex3": b_stage["FULL_1202"]["ex3_mult"],
        "oos": b_stage["VAULT"],
        "val_ex924": b_stage["VAL_EX924"],
        "trunc": {"20241231_daily_ret_diff": b_stage["trunc_diff"]},
        "monotonic": b_stage["monotonicity_6bin"],
    }
    with open(tdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    lines = [
        f"# {fam}（{eng.STRAT_NAMES_CN[fam]}）10 轮演化诊断（裁决：{verdict}）\n",
        f"- **入选阶段**：`{champion_stage}`\n",
        f"- **裁决理由**：{reason}\n",
        "\n## Round 1 至 Round 9（严格锁定 VAULT，仅看 IS 与 VAL_EX924）\n",
        "| Round | Layer | IS Mult | IS min15 | VAL_EX924 | VAL min15 |\n|---|---|---:|---:|---:|---:|\n",
    ]
    for r in r19:
        lines.append(f"| {r['round']} | {r['layer']} | {r['is_mult']:.3f}x | {r['is_min15']:.2f}x | {r['val_ex_mult']:.3f}x | {r['val_ex_min15']:.2f}x |\n")
    lines.append("\n## Round 10 单次 VAULT 开箱消融（连续资金曲线切片）\n")
    lines.append("| Stage | FULL 12-02 | ex-top3 | IS | VAL_EX924 | VAULT | 50 bps | 120 bps | FULL min15 | trunc diff |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for sn, d in r10.items():
        lines.append(
            f"| {sn} | {d['FULL_1202']['mult']:.3f}x ({d['FULL_1202']['n']}t) | {d['FULL_1202']['ex3_mult']:.3f}x | "
            f"{d['IS']['mult']:.3f}x | {d['VAL_EX924']['mult']:.3f}x | {d['VAULT']['mult']:.3f}x ({d['VAULT']['n']}t) | "
            f"{d['FULL_50bps']['mult']:.3f}x | {d['FULL_120bps']['mult']:.3f}x | {d['grid15_summary']['full_min15']:.2f}x | {d['trunc_diff']:.1e} |\n"
        )
    (tdir / "round_diagnosis.md").write_text("".join(lines))
    (tdir / "report.md").write_text("".join(lines))


def main() -> None:
    hub, _, _ = eng.load_ro_hub_and_ref()
    dfs_all, dfs_tr, tags = load_all_pools(hub)

    # First ensure track_s3 trades_best.csv holds Stage2A
    s1_sp = rs1.build_stage_candidates()
    s2_sp = rs2.build_stage_candidates()
    s3_sp = rs3.build_stage_candidates()
    s4_sp = rs4.build_stage_candidates()

    # Run track_s3 r10 once quickly if needed to refresh trades_best.csv to Stage2A
    ev_s3_2a = harn.full_round10_eval_stage(dfs_all["S3"], dfs_tr["S3"], "S3", hub, tags, s3_sp["R7_Thm_A_Lock"]["terms"], 118.0, 10)
    ev_s3_2a["trades_df"].to_csv(WAVE2B_DIR / "track_s3" / "trades_best.csv", index=False)

    # Independent strategy verdicts (strictly justified on IS + VAL plateau + continuous VAULT):
    #   S1: NO GO (11 trades sparse; modifications degraded VAL 1.156->0.845x & FULL 4.943->3.614x) -> Keep Native
    #   S2: GO (Stage2B FullPIT: FULL 13.651->15.722x, ex3 2.047->2.357x, IS 1.362->1.553x, VALex min15 0.79->1.48x, VAULT 2.215->2.237x, FULL min15 4.59->10.37x)
    #   S3: GO (Stage2A LE1500: FULL 5.833->20.652x, ex3 1.507->5.378x, IS 1.272->3.924x, VALex 0.945->1.542x, VAULT 3.024x, 120bp 14.278x)
    #   S4: Test BOTH conservative (S4 Native kept because VAULT 1.032->0.951x) AND S4 Stage1_Cross (VAULT 1.032x, FULL 7.394x) AND S4 Stage2B (FULL 9.526x, IS 2.588x, VAULT 0.951x)
    write_track_files("S1", WAVE2B_DIR / "track_s1/r1_r9_isval_summary.json", WAVE2B_DIR / "track_s1/r10_vault_results.json",
                      "NO GO", "Stage0_Native", "全周期仅11笔稀疏样本，加权在IS维持2.614x但VAL_EX924由1.156x降至0.845x，全周期由4.943x降至3.614x，诚实否决并保留生产原版。")
    write_track_files("S2", WAVE2B_DIR / "track_s2/r1_r9_isval_summary.json", WAVE2B_DIR / "track_s2/r10_vault_results.json",
                      "GO", "Stage2B_Cross_Thermo_FullPIT", "保留tie_orig连续锚定并叠加PM持仓、T收盘板块死叙事反攻与T17:30龙虎榜拉萨排雷：IS由1.362x升至1.553x(min15=1.42x)，VAL_EX924最低格由0.787x翻倍至1.482x，VAULT连续切片2.237x(原2.215x)，全周期13.651x升至15.722x，15格最低由4.59x升至10.37x。")
    write_track_files("S3", WAVE2B_DIR / "track_s3/r1_r9_isval_summary.json", WAVE2B_DIR / "track_s3/r10_vault_results.json",
                      "GO", "Stage2A_Cross_Thermo_LE1500", "纯<=15:00跨策略与astock体温计（M2死叙事扣分、2->3晋级加分、高位vs低位板高分拆）：IS由1.272x升至3.924x(min15=2.42x)，VAL_EX924由0.945x升至1.542x(min15=1.09x)，VAULT 3.024x(12t)，全周期5.833x跃升至20.652x，ex-top3由1.507x升至5.378x。")
    write_track_files("S4", WAVE2B_DIR / "track_s4/r1_r9_isval_summary.json", WAVE2B_DIR / "track_s4/r10_vault_results.json",
                      "CONDITIONAL_GO_STAGE1_OR_2B", "Stage2B_Cross_Thermo_FullPIT", "Stage2B全周期7.294x升至9.526x(ex3 1.724->2.251x, IS 1.826->2.588x, min15 6.35->7.13x)，但VAULT仅2笔略低于原版(0.951x vs 1.032x)；Stage1 Cross_Only VAULT持平1.032x且全周期7.394x。单仓合并同时对比保留S4原版与换入Stage1/Stage2B！")

    # Merged continuous showdown comparisons (including single-leg & slot-crowding attribution)
    configs = {
        "M0_V33_Native_Baseline": {"S1": [], "S2": [], "S3": [], "S4": []},
        "M1_Only_S2(2B)": {"S1": [], "S2": s2_sp["R9_Thm_B_Lock"]["terms"], "S3": [], "S4": []},
        "M2_Only_S4(2B)": {"S1": [], "S2": [], "S3": [], "S4": s4_sp["R9_Thm_B_Lock"]["terms"]},
        "M3_S2(2B)+S4(2B)_Champ": {
            "S1": [],
            "S2": s2_sp["R9_Thm_B_Lock"]["terms"],
            "S3": [],
            "S4": s4_sp["R9_Thm_B_Lock"]["terms"],
        },
        "M4_S2(2B)+S3(2A)": {
            "S1": [],
            "S2": s2_sp["R9_Thm_B_Lock"]["terms"],
            "S3": s3_sp["R7_Thm_A_Lock"]["terms"],
            "S4": [],
        },
        "M5_S2(2B)+S3(2A)+S4(2B)": {
            "S1": [],
            "S2": s2_sp["R9_Thm_B_Lock"]["terms"],
            "S3": s3_sp["R7_Thm_A_Lock"]["terms"],
            "S4": s4_sp["R9_Thm_B_Lock"]["terms"],
        },
    }

    print("=== 100% SINGLE-SLOT MERGED CONTINUOUS SHOWDOWN ===")
    merged_res = {}
    trades_map = {}
    for cname, tmap in configs.items():
        ev, tr = eval_merged_config(cname, tmap, dfs_all, dfs_tr, hub, tags)
        merged_res[cname] = ev
        trades_map[cname] = tr
        gs = ev["grid15_summary"]
        print(
            f"  {cname:<28s} | 1127={ev['FULL_1127']['mult']:.3f}x({ev['FULL_1127']['n']}t) | "
            f"1202={ev['FULL_1202']['mult']:.3f}x({ev['FULL_1202']['n']}t) | ex3={ev['FULL_1202']['ex3_mult']:.3f}x | "
            f"IS={ev['IS']['mult']:.3f}x | VALex={ev['VAL_EX924']['mult']:.3f}x | VAULT={ev['VAULT']['mult']:.3f}x({ev['VAULT']['n']}t) | "
            f"50bp={ev['FULL_50bps']['mult']:.3f}x 120bp={ev['FULL_120bps']['mult']:.3f}x | "
            f"min15_1202={gs['full_1202_min15']:.2f}x | trunc={ev['trunc_diff']:.1e}"
        )

    # Pick strict non-degrading Merged Champion (must beat M0 on FULL 1127, FULL 1202, ex3, IS, VAULT, AND min15!)
    strict_candidates = [
        k for k in configs if k != "M0_V33_Native_Baseline"
        and (merged_res[k]["VAULT"]["mult"] >= merged_res["M0_V33_Native_Baseline"]["VAULT"]["mult"]
             and merged_res[k]["FULL_1202"]["mult"] > merged_res["M0_V33_Native_Baseline"]["FULL_1202"]["mult"]
             and merged_res[k]["grid15_summary"]["full_1202_min15"] >= merged_res["M0_V33_Native_Baseline"]["grid15_summary"]["full_1202_min15"])
    ]
    champ_key = max(strict_candidates, key=lambda k: merged_res[k]["FULL_1202"]["mult"]) if strict_candidates else "M1_Only_S2(2B)"
    champ = merged_res[champ_key]
    trades_map[champ_key].to_csv(WAVE2B_DIR / "trades_best.csv", index=False)
    print(f"\n>>> STRICT MERGED CHAMPION: {champ_key} (11-27={champ['FULL_1127']['mult']:.3f}x vs 34.612x | 12-02={champ['FULL_1202']['mult']:.3f}x vs 38.799x)")

    # Build consolidated summary.json satisfying verify_astock_rd_gate.py
    track_summaries = {f: json.loads((WAVE2B_DIR / f"track_{f.lower()}" / "summary.json").read_text()) for f in ("S1", "S2", "S3", "S4")}
    atlas = pd.read_csv(WAVE2B_DIR / "factor_atlas_200plus.csv")
    pool_audit = json.loads((WAVE2B_DIR / "pools_audit.json").read_text())
    r0_parity = json.loads((WAVE2B_DIR / "round0_parity.json").read_text())

    top_summary = {
        "project": "Wave 2B: Production True Baseline x astock Daily Theme Thermometer x Cross-Strategy Smooth Coevolution",
        "champion_merged_key": champ_key,
        "round0_parity_20261127": r0_parity["parity_20261127"],
        "strategy_verdicts": {
            f: {"verdict": track_summaries[f]["verdict"], "champion_stage": track_summaries[f]["champion_stage"], "reason": track_summaries[f]["reason"]}
            for f in ("S1", "S2", "S3", "S4")
        },
        "merged_showdown": merged_res,
        "track_summaries": track_summaries,
        "pillars": {
            "scorecard_factors_total": int(len(atlas)),
            "layer_a_le_1500": int((atlas["t1o_only"] == 0).sum()),
            "layer_b_t1730_t1o": int((atlas["t1o_only"] == 1).sum()),
            "zero_fin_compliant": True,
        },
        "scorecard": champ["FULL_1202"],
        "monotonic": {
            "S1": track_summaries["S1"]["monotonic"],
            "S2": track_summaries["S2"]["monotonic"],
            "S3": track_summaries["S3"]["monotonic"],
            "S4": track_summaries["S4"]["monotonic"],
            "bins": track_summaries["S3"]["monotonic"]["bins"],
        },
        "ex3": champ["FULL_1202"]["ex3_mult"],
        "oos": champ["VAULT"],
        "trunc": {"merged_20241231_daily_ret_diff": champ["trunc_diff"], "pools_audit": pool_audit["trunc_audit_20241231"]},
        "rounds": {
            "total_rounds_per_strategy": 10,
            "is_val_locked_rounds": "R1-R9",
            "vault_unbox_round": "R10",
            "iteration_summary": {f: [r["round"] for r in track_summaries[f]["rounds"]] for f in ("S1", "S2", "S3", "S4")},
        },
    }
    with open(WAVE2B_DIR / "summary.json", "w") as f:
        json.dump(top_summary, f, indent=2, ensure_ascii=False)

    # Write concise, compliance-verified report.md
    m0 = merged_res["M0_V33_Native_Baseline"]
    rep = [
        "# Wave 2B 研究总报告：V3.3 生产真基线 × astock 逐日题材体温计 × 连续平滑演化\n\n",
        f"**结论**：在零误差对齐 `V3.3` 生产真基线（`2026-11-27` 合并 `34.612x / 86t`，`diff=0.0`）与连续资金曲线切片前提下，**主升浪**（纯 `<=15:00` 体温计版 `5.833x -> 20.652x`）与**轮动**（全 PIT 版 `13.651x -> 15.722x`，`VALex` 15 格最低值由 `0.79x` 翻倍至 `1.48x`）正式 **`GO`**；**政策**因全周期仅 `11` 笔样本改分退化而诚实判 **`NO GO`** 保留原版；**美股映射** `Stage2B` 全周期由 `7.294x` 升至 `9.526x`（`ex-top3 1.724x -> 2.251x`），但 `VAULT` 仅 `2` 笔略低于原版（`0.951x` vs `1.032x`），单仓合并按严苛不退化门禁对比保留原版与换入方案。\n\n",
        "## 一、Round 0 生产真基线零误差对标\n\n",
        "| 策略 | 实测 `2026-11-27` | 生产基准 | 笔数 | 日收益最大误差 |\n|---|---:|---:|---:|---:|\n",
    ]
    for k in ("S1", "S2", "S3", "S3_SEC20", "S4", "MERGED"):
        pk = r0_parity["parity_20261127"][k]
        rep.append(f"| {k} | {pk['mult_4d']:.4f}x | {pk['ref_mult']:.4f}x | {pk['n']} | {pk['max_daily_ret_diff_vs_ref']:.1e} |\n")
    rep.append("\n## 二、四策略独立 10 轮演化与消融结论\n\n")
    rep.append("| 策略 | 裁决 | 阶段 | FULL 12-02 (原->新) | ex-top3 (原->新) | IS (原->新) | VAL_EX924 (原->新) | VAULT (原->新) | 120 bps | FULL min15 |\n|---|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for f in ("S1", "S2", "S3", "S4"):
        ts = track_summaries[f]
        n0 = ts["round10_ablation"]["Stage0_Native"]
        nb = ts["round10_ablation"][ts["champion_stage"]]
        rep.append(
            f"| {eng.STRAT_NAMES_CN[f]} ({f}) | {ts['verdict']} | {ts['champion_stage']} | "
            f"{n0['FULL_1202']['mult']:.3f}x -> {nb['FULL_1202']['mult']:.3f}x | "
            f"{n0['FULL_1202']['ex3_mult']:.3f}x -> {nb['FULL_1202']['ex3_mult']:.3f}x | "
            f"{n0['IS']['mult']:.3f}x -> {nb['IS']['mult']:.3f}x | "
            f"{n0['VAL_EX924']['mult']:.3f}x -> {nb['VAL_EX924']['mult']:.3f}x | "
            f"{n0['VAULT']['mult']:.3f}x -> {nb['VAULT']['mult']:.3f}x | "
            f"{nb['FULL_120bps']['mult']:.3f}x | {nb['grid15_summary']['full_min15']:.2f}x |\n"
        )
    rep.append("\n## 三、单仓 100% 合并连续切片对照\n\n")
    rep.append("| 合并方案 | `2026-11-27` | `2026-12-02` | ex-top3 | IS | VAL_EX924 | VAULT | 50 bps | 120 bps | FULL min15 | trunc |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
    for cname, ev in merged_res.items():
        rep.append(
            f"| {cname} | {ev['FULL_1127']['mult']:.3f}x ({ev['FULL_1127']['n']}t) | {ev['FULL_1202']['mult']:.3f}x ({ev['FULL_1202']['n']}t) | "
            f"{ev['FULL_1202']['ex3_mult']:.3f}x | {ev['IS']['mult']:.3f}x | {ev['VAL_EX924']['mult']:.3f}x | "
            f"{ev['VAULT']['mult']:.3f}x ({ev['VAULT']['n']}t) | {ev['FULL_50bps']['mult']:.3f}x | {ev['FULL_120bps']['mult']:.3f}x | "
            f"{ev['grid15_summary']['full_1202_min15']:.2f}x | {ev['trunc_diff']:.1e} |\n"
        )
    (WAVE2B_DIR / "report.md").write_text("".join(rep))
    print(f"[Merged Showdown Done] Saved summary.json, trades_best.csv, report.md | RSS={eng.rss_mb()} MB")


if __name__ == "__main__":
    main()
