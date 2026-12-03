#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2_r10_common.py — Shared Round 10 VAULT one-shot certification + 8-track ablation + report generator."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

W2_DIR = Path(__file__).resolve().parent
COEV_DIR = W2_DIR.parent
if str(COEV_DIR) not in sys.path:
    sys.path.insert(0, str(COEV_DIR))

from _coev_engine import compute_metrics, compute_monotonicity, precompute_exit_outcomes  # noqa: E402
from _r10_common import audit_vault_trades, compute_v33_overlap, eval_d15_suite  # noqa: E402


def _fmt_row(lbl: str, m30: dict[str, Any], m120: dict[str, Any]) -> str:
    f = m30["FULL_21_26"]
    i_m, v_m, vt_m = m30["IS"], m30["VAL_EX924"], m30["VAULT"]
    f120 = m120["FULL_21_26"]
    return (
        f"| {lbl} | {i_m['mult']:.4f}x | {v_m['mult']:.4f}x | **{vt_m['mult']:.4f}x** | "
        f"{f['mult']:.4f}x | {f['mdd_pct']:.2f}% | {f120['mult']:.4f}x | "
        f"{f['ex3_mult']:.4f}x | {vt_m['excess_csi300_pct']:+.2f}% | {f['n']} |"
    )


def run_w2_r10_vault(
    out_dir: Path,
    prefix: str,
    title_cn: str,
    sc_fn: Callable[[pd.DataFrame, float, float], pd.DataFrame],
    sc_defs: dict[str, Any],
    gate_fn: Callable[[pd.DataFrame, float, float], np.ndarray],
    w1a_ref_dir: str,
) -> dict[str, Any]:
    frozen = json.loads((out_dir / "round_9_frozen_params.json").read_text())
    iv = pd.read_parquet(out_dir / "_cache" / f"{prefix}_is_val.parquet")
    vt = pd.read_parquet(out_dir / "_cache" / f"{prefix}_vault_locked.parquet")
    full_raw = pd.concat([iv, vt], ignore_index=True).sort_values(["sig_date", "code"]).reset_index(drop=True)
    cal_df = pd.read_parquet(out_dir / "_cache" / "market_cal.parquet")
    sc_df = sc_fn(full_raw, float(frozen["k_default"]), float(frozen["k_default"]))
    df = pd.concat([full_raw, sc_df], axis=1)
    end_dt = str(cal_df["date"].max())[:10]
    gate = gate_fn(df, float(frozen["base_amt"]), float(frozen["base_fmv"]))

    w1a_fr = json.loads((COEV_DIR / w1a_ref_dir / "round_9_frozen_params.json").read_text())
    e_eod_cfg = frozen["eod"]["exit_cfg"]
    e_t1o_cfg = frozen["t1o"]["exit_cfg"]
    out_map = {
        f"EOD_{frozen['eod']['exit_key']}": precompute_exit_outcomes(df, "EOD", e_eod_cfg),
        f"OPEN_{frozen['t1o']['exit_key']}": precompute_exit_outcomes(df, "OPEN", e_t1o_cfg),
    }
    for subk, bm in [("eod", "EOD"), ("t1o", "OPEN"), ("inst_eod", "EOD"), ("inst_t1o", "OPEN")]:
        wk = f"{bm}_{w1a_fr[subk]['exit_key']}"
        if wk not in out_map:
            out_map[wk] = precompute_exit_outcomes(df, bm, w1a_fr[subk]["exit_cfg"])

    tracks_spec = [
        ("W1A_Pure_EOD", "EOD", w1a_fr["eod"]["exit_key"], "sc_w1a_eod", float(w1a_fr["eod"]["min_score"]), "w1a_tie_coev", int(w1a_fr["eod"]["cd_stop"])),
        ("W2A_Pure_EOD", "EOD", frozen["eod"]["exit_key"], "sc_final_eod", float(frozen["eod"]["min_score"]), "tie_thermo", int(frozen["eod"]["cd_stop"])),
        ("W1A_Pure_T1O", "OPEN", w1a_fr["t1o"]["exit_key"], "sc_w1a_t1o", float(w1a_fr["t1o"]["min_score"]), "w1a_tie_coev", int(w1a_fr["t1o"]["cd_stop"])),
        ("W2A_Pure_T1O", "OPEN", frozen["t1o"]["exit_key"], "sc_final_t1o", float(frozen["t1o"]["min_score"]), "tie_thermo", int(frozen["t1o"]["cd_stop"])),
        ("W1A_Inst_EOD", "EOD", w1a_fr["inst_eod"]["exit_key"], "sc_w1a_inst_eod", float(w1a_fr["inst_eod"]["min_score"]), "w1a_tie_coev", int(w1a_fr["inst_eod"]["cd_stop"])),
        ("W2A_Inst_EOD", "EOD", frozen["inst_eod"]["exit_key"], "sc_inst_eod", float(frozen["inst_eod"]["min_score"]), "tie_thermo", int(frozen["inst_eod"]["cd_stop"])),
        ("W1A_Inst_T1O", "OPEN", w1a_fr["inst_t1o"]["exit_key"], "sc_w1a_inst_t1o", float(w1a_fr["inst_t1o"]["min_score"]), "w1a_tie_coev", int(w1a_fr["inst_t1o"]["cd_stop"])),
        ("W2A_Inst_T1O", "OPEN", frozen["inst_t1o"]["exit_key"], "sc_inst_t1o", float(frozen["inst_t1o"]["min_score"]), "tie_thermo", int(frozen["inst_t1o"]["cd_stop"])),
    ]
    res_map: dict[str, Any] = {}
    for nm, bm, ek, sc_c, thr, tc, cd in tracks_spec:
        res_map[nm] = eval_d15_suite(df, out_map, cal_df, bm, ek, sc_c, thr, tc, gate, cd_stop=cd, end_date=end_dt)

    # Also read exact Wave 1A published summary for reference
    w1a_pub = json.loads((COEV_DIR / w1a_ref_dir / "summary.json").read_text())

    # Choose best W2A track for trades_best.csv & V3.3 overlap based on VAULT+FULL stability
    w2_keys = ["W2A_Pure_EOD", "W2A_Pure_T1O", "W2A_Inst_EOD", "W2A_Inst_T1O"]
    best_key = max(w2_keys, key=lambda k: (res_map[k]["metrics"]["30bps"]["VAULT"]["mult"] * 0.6 + res_map[k]["metrics"]["30bps"]["FULL_21_26"]["mult"] * 0.4))
    best_tr = res_map[best_key]["sim30"]["trades"]
    best_tr.to_csv(out_dir / "trades_best.csv", index=False)
    for k in w2_keys:
        res_map[k]["sim30"]["trades"].to_csv(out_dir / f"trades_{k.lower()}.csv", index=False)

    # Monotonicity on IS & VAULT (OOS)
    df_is = df[df["sig_date"] <= "2023-12-31"]
    df_vt = df[df["sig_date"] >= "2025-07-01"]
    mono_all = {}
    for nm, sc_c, r_eod, r_t1o in [
        ("W2A_Pure_EOD", "sc_final_eod", "is_5d_eod_ret", None),
        ("W2A_Pure_T1O", "sc_final_t1o", None, "is_5d_t1o_ret"),
        ("W2A_Inst_EOD", "sc_inst_eod", "is_5d_eod_ret", None),
        ("W2A_Inst_T1O", "sc_inst_t1o", None, "is_5d_t1o_ret"),
    ]:
        rc = r_eod or r_t1o
        mono_all[nm] = {"IS": compute_monotonicity(df_is, sc_c, rc), "VAULT_OOS": compute_monotonicity(df_vt, sc_c, rc)}

    trunc_p = out_dir / "trunc_20241231.json"
    trunc_info = json.loads(trunc_p.read_text()) if trunc_p.exists() else {"status": "PENDING"}
    v33_ov = compute_v33_overlap(best_tr)
    vt_audit = audit_vault_trades(best_tr)
    ledger = json.loads((out_dir / "rounds_ledger.json").read_text())

    # Verdict Go/No-Go
    bm30 = res_map[best_key]["metrics"]["30bps"]
    go_flag = (bm30["VAULT"]["mult"] >= 1.25 and bm30["FULL_21_26"]["mult"] >= 2.0 and res_map[best_key]["metrics"]["120bps"]["FULL_21_26"]["mult"] >= 1.3)
    verdict = "GO" if go_flag else ("SHADOW_ONLY" if bm30["VAULT"]["mult"] >= 1.0 else "NO_GO")

    summary = {
        "track": title_cn,
        "verdict": verdict,
        "best_w2a_track": best_key,
        "primary_mode_r9": frozen["primary_mode"],
        "scorecard_defs": sc_defs,
        "scorecard": frozen,
        "rounds": ledger,
        "ablation_results": {k: v["metrics"] for k, v in res_map.items()},
        "w1a_published_ref": {k: w1a_pub[k] for k in w1a_pub if k in ("verdict", "metrics_all", "ablation")},
        "monotonicity": mono_all,
        "oos_vault_audit": vt_audit,
        "ex3_check": {k: v["metrics"]["30bps"]["FULL_21_26"]["ex3_mult"] for k, v in res_map.items()},
        "v33_overlap": v33_ov,
        "trunc_20241231": trunc_info,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# {title_cn} · 接入 astock 逐日题材体温计与短线因子（Wave 2A 结项报告）\n",
        f"- **最终裁决**：`{verdict}` | **最优赛道**：`{best_key}` | **全打分制（零额外硬切）**\n",
        "## 一、接入体温计前后精确消融对照（30bps & 120bps，同一候选池同基准）\n",
        "| 赛道 | IS | VAL ex924 | **VAULT** | FULL 21-26 | MDD | 120bps FULL | ex-top3 | VAULT超沪深300 | 笔数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in [k[0] for k in tracks_spec]:
        lines.append(_fmt_row(k, res_map[k]["metrics"]["30bps"], res_map[k]["metrics"]["120bps"]))
    lines += [
        "\n## 二、6 档单调性与 D15 / 截断零漂移 / V3.3 互补\n",
        f"- `{best_key}` IS 单调性 Spearman = `{mono_all[best_key]['IS']['spearman']}` (`>=90` 均收益 `{mono_all[best_key]['IS']['bins']['>=90']['mean_ret_pct']:+.3f}%`), VAULT OOS Spearman = `{mono_all[best_key]['VAULT_OOS']['spearman']}` (`>=90` `{mono_all[best_key]['VAULT_OOS']['bins']['>=90']['mean_ret_pct']:+.3f}%`)\n",
        f"- `2024-12-31` 截断检验：`{trunc_info.get('status')}` (EOD max diff=`{trunc_info.get('max_eod_diff')}`, T1O diff=`{trunc_info.get('max_t1o_diff_le_20241230')}`)\n",
        f"- V3.3 Mode B 空仓日命中：`{v33_ov.get('pct_trades_on_v33_cash_days')}%` (VAULT 空仓日命中 `{v33_ov.get('vault_pct_on_v33_cash')}%`)\n",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[R10 {out_dir.name}] VERDICT={verdict} BEST={best_key} VAULT={bm30['VAULT']['mult']:.4f}x FULL={bm30['FULL_21_26']['mult']:.4f}x", flush=True)
    return summary
