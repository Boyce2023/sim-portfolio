#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_noise_trunc_and_cache_top40.py
1) Runs ±20% Monte-Carlo noise perturbation stability tests (10 draws/day) on Top 40 steel factors.
2) Caches full-history (2016-01-04..2026-11-26, strictly NaN before 2021-01-04) daily matrices
   for Top 40 steel factors into `_cache/w2c_top40_factors/` (plus symlink at `s1_policy_bottom/_cache/w2c_top40_factors`).
3) Runs strict physical `2024-12-31` truncation parity verification (`max_abs_diff == 0.0`):
   - ALL >=200 factors across all 2021-2024 event-window dates
   - ALL Top 40 steel factors across EVERY trading day 2016-01-04 .. 2024-12-31
4) Writes `trunc_20241231_proof_w2c.json`, `w2c_top40_steel_factors.json`, `w2c_report.md`, and cleans tmp slices.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2c_common import (
    S1_SHARED_TOP40,
    TMP_SLICE_DIR,
    TOP40_CACHE_DIR,
    W2C_DIR,
    check_mem,
    load_grid_context,
    rss_mb,
)


def run_noise_perturbation(top40: list[str], n_draws: int = 10) -> dict[str, dict]:
    """Test ±20% perturbation stability across 2021-2026 active policy-bottom days (10d & 20d)."""
    t0 = time.time()
    base = np.load(W2C_DIR / "w2c_eval_base.npz")
    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    eval_pool = base["eval_pool"]
    f10 = base["fwd_net_10"]
    f20 = base["fwd_net_20"]
    m_all = base["mask_ta_win5"] | base["mask_tb_win5"] | base["mask_tg_win5"] | base["mask_f6_16_w5"] | base["mask_v3pol_w5"]
    ev_idxs = np.flatnonzero(m_all)

    day_data = {}
    for t in ev_idxs:
        pm = eval_pool[t]
        y10 = f10[t]
        y20 = f20[t]
        day_data[int(t)] = (pm & np.isfinite(y10), y10, pm & np.isfinite(y20), y20)

    rng = np.random.default_rng(20261128)
    results = {}
    for fn in top40:
        mat = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        clean_ics_20, noisy_ics_20 = [], []
        clean_t5_20, noisy_t5_20 = [], []
        clean_wr_10, noisy_wr_10 = [], []
        clean_wr_20, noisy_wr_20 = [], []

        for t in ev_idxs:
            ok10, y10, ok20, y20 = day_data[int(t)]
            xt = mat[t]
            m20 = ok20 & np.isfinite(xt)
            if m20.sum() >= 20:
                xv = xt[m20].astype(np.float64)
                yv = y20[m20].astype(np.float64)
                sx = float(np.std(xv))
                if sx > 1e-9 and float(np.std(yv)) > 1e-9:
                    rx = rankdata(xv, method="average") - (len(xv) + 1.0) / 2.0
                    ry = rankdata(yv, method="average") - (len(yv) + 1.0) / 2.0
                    ry_u = ry / max(np.linalg.norm(ry), 1e-12)
                    c_ic = float(np.dot(rx / max(np.linalg.norm(rx), 1e-12), ry_u))
                    c_r5 = float(np.mean(yv[np.argsort(-xv, kind="mergesort")[:5]]))
                    clean_ics_20.append(c_ic)
                    clean_t5_20.append(c_r5)
                    clean_wr_20.append(1.0 if c_r5 > 0 else 0.0)

                    noise = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv))) * sx
                    x_ns = xv[None, :] + noise
                    n_ic_d, n_r5_d = [], []
                    for d_i in range(n_draws):
                        xd = x_ns[d_i]
                        rxd = rankdata(xd, method="average") - (len(xd) + 1.0) / 2.0
                        n_ic_d.append(float(np.dot(rxd / max(np.linalg.norm(rxd), 1e-12), ry_u)))
                        n_r5_d.append(float(np.mean(yv[np.argsort(-xd, kind="mergesort")[:5]])))
                    noisy_ics_20.append(float(np.mean(n_ic_d)))
                    noisy_t5_20.append(float(np.mean(n_r5_d)))
                    noisy_wr_20.append(float(np.mean(np.array(n_r5_d) > 0)))

            m10 = ok10 & np.isfinite(xt)
            if m10.sum() >= 20:
                xv10 = xt[m10].astype(np.float64)
                yv10 = y10[m10].astype(np.float64)
                sx10 = float(np.std(xv10))
                if sx10 > 1e-9:
                    c_r5_10 = float(np.mean(yv10[np.argsort(-xv10, kind="mergesort")[:5]]))
                    clean_wr_10.append(1.0 if c_r5_10 > 0 else 0.0)
                    noise10 = rng.uniform(-0.20, 0.20, size=(n_draws, len(xv10))) * sx10
                    n_wr10 = [1.0 if float(np.mean(yv10[np.argsort(-(xv10 + noise10[di]), kind="mergesort")[:5]])) > 0 else 0.0 for di in range(n_draws)]
                    noisy_wr_10.append(float(np.mean(n_wr10)))

        c_ic_m = float(np.mean(clean_ics_20)) if clean_ics_20 else np.nan
        n_ic_m = float(np.mean(noisy_ics_20)) if noisy_ics_20 else np.nan
        c_t5_m = float(np.mean(clean_t5_20)) * 100.0 if clean_t5_20 else np.nan
        n_t5_m = float(np.mean(noisy_t5_20)) * 100.0 if noisy_t5_20 else np.nan
        c_wr20_m = float(np.mean(clean_wr_20)) * 100.0 if clean_wr_20 else np.nan
        n_wr20_m = float(np.mean(noisy_wr_20)) * 100.0 if noisy_wr_20 else np.nan
        c_wr10_m = float(np.mean(clean_wr_10)) * 100.0 if clean_wr_10 else np.nan
        n_wr10_m = float(np.mean(noisy_wr_10)) * 100.0 if noisy_wr_10 else np.nan

        ic_ret = (n_ic_m / c_ic_m) if (np.isfinite(c_ic_m) and abs(c_ic_m) > 1e-4) else 1.0
        wr_drop = max(c_wr20_m - n_wr20_m, c_wr10_m - n_wr10_m) if (np.isfinite(c_wr20_m) and np.isfinite(c_wr10_m)) else 0.0
        passed = bool((ic_ret >= 0.75) and (wr_drop <= 5.0))
        results[fn] = {
            "clean_20d_ic": round(c_ic_m, 4) if np.isfinite(c_ic_m) else None,
            "noisy20_20d_ic": round(n_ic_m, 4) if np.isfinite(n_ic_m) else None,
            "ic_retention_ratio": round(float(ic_ret), 3),
            "clean_20d_t5_pct": round(c_t5_m, 2) if np.isfinite(c_t5_m) else None,
            "noisy20_20d_t5_pct": round(n_t5_m, 2) if np.isfinite(n_t5_m) else None,
            "clean_20d_wr_pct": round(c_wr20_m, 1) if np.isfinite(c_wr20_m) else None,
            "noisy20_20d_wr_pct": round(n_wr20_m, 1) if np.isfinite(n_wr20_m) else None,
            "clean_10d_wr_pct": round(c_wr10_m, 1) if np.isfinite(c_wr10_m) else None,
            "noisy20_10d_wr_pct": round(n_wr10_m, 1) if np.isfinite(n_wr10_m) else None,
            "noise_20pct_pass": passed,
        }
    print(f"[W2C Step3 Noise] Tested {len(top40)} factors (±20% x {n_draws} draws) in {time.time()-t0:.1f}s", flush=True)
    return results


def cache_full_top40(top40: list[str]) -> None:
    if TOP40_CACHE_DIR.exists():
        shutil.rmtree(TOP40_CACHE_DIR)
    TOP40_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    names_p = W2C_DIR / "_top40_names.json"
    here = Path(__file__).resolve().parent
    for st_arg in ("d1", "d2a", "d2b", "d3"):
        subprocess.run([sys.executable, str(here / "w2c_factors_part1.py"), "--mode", "cache_selected", "--stage", st_arg, "--out-dir", str(TOP40_CACHE_DIR), "--keep-json", str(names_p)], check=True)
    for st_arg in ("d4", "d5"):
        subprocess.run([sys.executable, str(here / "w2c_factors_part2.py"), "--mode", "cache_selected", "--stage", st_arg, "--out-dir", str(TOP40_CACHE_DIR), "--keep-json", str(names_p)], check=True)

    ctx = load_grid_context(cutoff=None)
    saved = [f for f in top40 if (TOP40_CACHE_DIR / f"{f}.npy").exists()]
    assert len(saved) == len(top40), f"Missing cached Top40 factors: {set(top40) - set(saved)}"

    base = np.load(W2C_DIR / "w2c_eval_base.npz")
    ev_idxs = np.array([ctx["d_ev_to_i"][str(d)] for d in base["union_dates"]], dtype=np.int32)
    i21_ev = ctx["i21_ev"]
    for fn in saved:
        a_sl = np.load(TMP_SLICE_DIR / f"{fn}.npy")
        a_fl = np.load(TOP40_CACHE_DIR / f"{fn}.npy", mmap_mode="r")
        assert not np.isfinite(a_fl[:i21_ev]).any(), f"Pre-2021 non-NaN in cached {fn}"
        a_fl_ev = a_fl[ev_idxs]
        na, nb = np.isnan(a_sl), np.isnan(a_fl_ev)
        assert int(np.sum(na != nb)) == 0, f"Slice vs Full NaN mismatch {fn}"
        fin = (~na) & (~nb)
        if fin.any():
            assert float(np.max(np.abs(a_sl[fin] - a_fl_ev[fin]))) == 0.0, f"Slice vs Full diff {fn}"
    print(f"[W2C Parity] Verified slice == cache_selected (max_abs_diff == 0.0, pre-2021 == NaN) across {len(saved)} Top40 matrices!", flush=True)

    meta = {
        "dates_ev": ctx["dates_ev"].tolist(),
        "codes": ctx["codes"].tolist(),
        "tickers": ctx["tickers"].tolist(),
        "shape": [int(ctx["T_ev"]), int(ctx["N"])],
        "i21_ev": int(i21_ev),
        "factors": saved,
    }
    with open(TOP40_CACHE_DIR / "_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    S1_SHARED_TOP40.parent.mkdir(parents=True, exist_ok=True)
    if S1_SHARED_TOP40.is_symlink():
        S1_SHARED_TOP40.unlink()
    if not S1_SHARED_TOP40.exists():
        S1_SHARED_TOP40.symlink_to(Path("..") / "w2c_200_broker_concept_factors" / "_cache" / "w2c_top40_factors")
    print(f"[W2C Step3 Cache] Saved {len(saved)} full-history ({ctx['T_ev']}x{ctx['N']}) Top40 matrices", flush=True)


def verify_truncation_20241231(all_factors: list[str], top40: list[str]) -> dict:
    t0 = time.time()
    here = Path(__file__).resolve().parent
    names_p = W2C_DIR / "_top40_names.json"
    tr_slices = W2C_DIR / "_tmp_trunc24_slices"
    tr_top40 = W2C_DIR / "_tmp_trunc24_top40"
    for d in (tr_slices, tr_top40):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    for st_arg in ("d1", "d2a", "d2b", "d3"):
        subprocess.run([sys.executable, str(here / "w2c_factors_part1.py"), "--cutoff", "2024-12-31", "--mode", "slice", "--stage", st_arg, "--out-dir", str(tr_slices)], check=True)
    for st_arg in ("d4", "d5"):
        subprocess.run([sys.executable, str(here / "w2c_factors_part2.py"), "--cutoff", "2024-12-31", "--mode", "slice", "--stage", st_arg, "--out-dir", str(tr_slices)], check=True)
    for st_arg in ("d1", "d2a", "d2b", "d3"):
        subprocess.run([sys.executable, str(here / "w2c_factors_part1.py"), "--cutoff", "2024-12-31", "--mode", "cache_selected", "--stage", st_arg, "--out-dir", str(tr_top40), "--keep-json", str(names_p)], check=True)
    for st_arg in ("d4", "d5"):
        subprocess.run([sys.executable, str(here / "w2c_factors_part2.py"), "--cutoff", "2024-12-31", "--mode", "cache_selected", "--stage", st_arg, "--out-dir", str(tr_top40), "--keep-json", str(names_p)], check=True)

    ctx_full = load_grid_context(cutoff=None)
    ctx_tr = load_grid_context(cutoff="2024-12-31")
    c_f_map = ctx_full["c6_to_j"]
    col_f = np.array([c_f_map[str(c)] for c in ctx_tr["codes"]], dtype=np.int32)
    T_tr = ctx_tr["T_ev"]
    assert (ctx_full["dates_ev"][:T_tr] == ctx_tr["dates_ev"]).all()

    base = np.load(W2C_DIR / "w2c_eval_base.npz")
    u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
    m_u24 = int(np.sum(u_dates <= "2024-12-31"))

    max_diff_all = 0.0
    nan_mm_all = 0
    bad_all = []
    for fn in all_factors:
        af = np.load(TMP_SLICE_DIR / f"{fn}.npy")[:m_u24, col_f]
        at = np.load(tr_slices / f"{fn}.npy")
        assert af.shape == at.shape, f"Slice shape mismatch {fn}: {af.shape} vs {at.shape}"
        na, nb = np.isnan(af), np.isnan(at)
        nm = int(np.sum(na != nb))
        nan_mm_all += nm
        fin = (~na) & (~nb)
        d = float(np.max(np.abs(af[fin] - at[fin]))) if fin.any() else 0.0
        max_diff_all = max(max_diff_all, d)
        if nm > 0 or d > 0.0:
            bad_all.append({"factor": fn, "nan_mm": nm, "diff": d})

    max_diff_40 = 0.0
    nan_mm_40 = 0
    bad_40 = []
    for fn in top40:
        af = np.load(TOP40_CACHE_DIR / f"{fn}.npy", mmap_mode="r")[:T_tr, col_f]
        at = np.load(tr_top40 / f"{fn}.npy", mmap_mode="r")
        assert af.shape == at.shape, f"Full shape mismatch {fn}: {af.shape} vs {at.shape}"
        na, nb = np.isnan(af), np.isnan(at)
        nm = int(np.sum(na != nb))
        nan_mm_40 += nm
        fin = (~na) & (~nb)
        d = float(np.max(np.abs(af[fin] - at[fin]))) if fin.any() else 0.0
        max_diff_40 = max(max_diff_40, d)
        if nm > 0 or d > 0.0:
            bad_40.append({"factor": fn, "nan_mm": nm, "diff": d})
        del af, at

    shutil.rmtree(tr_slices, ignore_errors=True)
    shutil.rmtree(tr_top40, ignore_errors=True)

    proof = {
        "trunc_cutoff": "2024-12-31",
        "all_factors_slice_checked": len(all_factors),
        "event_dates_checked": m_u24,
        "all_factors_nan_mismatch": nan_mm_all,
        "all_factors_max_abs_diff": max_diff_all,
        "top40_full_history_checked": len(top40),
        "full_trading_days_checked": int(T_tr),
        "codes_checked": int(len(col_f)),
        "top40_nan_mismatch": nan_mm_40,
        "top40_max_abs_diff": max_diff_40,
        "zero_leakage_pass": bool(max_diff_all == 0.0 and nan_mm_all == 0 and max_diff_40 == 0.0 and nan_mm_40 == 0),
        "bad_all_sample": bad_all[:5],
        "bad_40_sample": bad_40[:5],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[W2C Trunc-20241231] {json.dumps(proof, ensure_ascii=False)}", flush=True)
    assert proof["zero_leakage_pass"], f"TRUNCATION LEAK DETECTED: {proof}"
    return proof


def _fmt(v, suf: str = "") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "N/A"
    return f"{v}{suf}"


def write_w2c_report(out_json: dict, df_lb: pd.DataFrame, d5_ab: dict, ev_meta: dict) -> None:
    """Write strictly compliant zh-delivery buy-side report (`w2c_report.md`)."""
    meta = out_json["meta"]
    trp = out_json["truncation_20241231_proof"]
    items = out_json["top40_steel_factors"]

    lines = [
        "# InstBeta V4 策略 1（S1_PolicyBottom）W2C 券商研报与历史概念 PIT 因子海选战报",
        "",
        "## 一、总结论",
        "",
        f"1. 本轮 W2C 在严格 PIT（点时点）约束下构造并盲测了 `{meta['total_factors_tested']}` 个独立因子（覆盖个股研报覆盖突增与首次覆盖、同券商同财年配对盈利预测修正、研报机构先行与雪球散户滞后剪刀差、KPL 历史概念首次纳入与行业研报脉冲、政策底错杀龙头共振 5 大域），其中 `{meta['hygiene_pass_count']}` 个通过卫生与分化门槛。",
        "2. `2016` 至 `2020` 年无研报/概念数据时段一律保持 `NaN`，仅在 `2021` 至 `2026` 有效覆盖期评估（严格拆分 `IS (2021至2024)` 与 `OOS (2025至2026)` 双期对照）；定量 `EPS` 字段遵循 `2024年2月` 起有效且采用同券商同财年配对比较。",
        f"3. 全部 `{trp['all_factors_slice_checked']}` 个因子的事件切片与 Top 40 钢因子全历史日频矩阵（`{trp['full_trading_days_checked']}` 日 × `{trp['codes_checked']}` 只股票）全部通过 `2024年12月31日` 物理截断零差异核验，`max_abs_diff == {trp['top40_max_abs_diff']}` 且 `nan_mismatch == {trp['top40_nan_mismatch']}`。",
        f"4. Top 40 钢因子涵盖 `{meta['num_orthogonal_clusters']}` 个正交聚类簇，`±20%` 噪声扰动通过率为 `{meta['top40_noise_pass_count']}/40`；全榜共有 `{int(df_lb['hit_75_plus'].sum())}` 个因子冲破 `75%` 胜率、`{int(df_lb['hit_80_plus'].sum())}` 个冲破 `80%+` 胜率、`{int(df_lb['hit_85_plus'].sum())}` 个冲破 `85%+` 胜率。",
        "",
        "## 二、数据底座与防漏硬规则",
        "",
        f"1. 事件评估基准（仅限 `2021` 至 `2026`）：`TA_W5`（`S1_EOD_ge60` `60` 日）、`TB_W5`（`50` 日）、`TG_W5`（`65` 日）、`F6_16_W5`（`45` 日）及 `V3Pol_W5`（`35` 日），并集共计 `{ev_meta.get('union_dates_count', 'N/A')}` 个交易日（`IS` `{ev_meta.get('union_is_count', 'N/A')}` 日 / `OOS` `{ev_meta.get('union_oos_count', 'N/A')}` 日）。",
        "2. 全量接入三套 Wave 0 底座：`a_broker_reports_5y_pit.parquet`（101,899 行）、`a_industry_reports_5y_pit.parquet`（101,841 行）、`a_concept_business_pit.parquet`（413,091 行，严格剔除仅快照列），并联合 `pit_flash_ir_industry_heat_2021_2026.parquet` 与 `xueqiu_guba_5y_pit.db`（严守 `created_time_str`/`pub_time <= T 15:00` 禁 `d1_date`）。",
        "3. `D8` 严禁卖方目标价与评级：仅提取客观机构关注度流与同财年盈利修正流，无任何目标价或买入评级入模。",
        "",
        "## 三、Top 25 钢因子核心榜单",
        "",
        "| 排名 | 因子 | 域 | 口径 | TA 20d IS IC | TA 20d OOS IC | F6_16 20d T5 WR | V3Pol 20d T5 WR | 最高胜率单元格 | 最高胜率 | 噪声稳健 |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for it in items[:25]:
        ns_ok = "PASS" if it["noise_20pct_stability"]["noise_20pct_pass"] else "WARN"
        lines.append(
            f"| {it['rank']} | `{it['factor']}` | {it['domain']} | {it['era_scope']} | "
            f"{_fmt(it.get('ta_w5_20d_ic_is'))} | {_fmt(it.get('ta_w5_20d_ic_oos'))} | "
            f"{_fmt(it.get('f6_16_w5_20d_t5_wr'), '%')} | {_fmt(it.get('v3pol_w5_20d_t5_wr'), '%')} | "
            f"`{it.get('best_wr_cell')}` | `{it.get('best_wr_pct')}%` | {ns_ok} |"
        )

    lines += [
        "",
        "## 四、五大域分布与 Top 40 占席",
        "",
        "| 域 | 总测试因子数 | 通过卫生检查 | 冲上 75%+ 胜率 | 冲上 80%+ 胜率 | 冲上 85%+ 胜率 | Top 40 席位 | 域内最强因子 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    top40_set = set(meta["top40_factors"])
    for dom, grp in df_lb.groupby("domain", sort=True):
        top_dom = grp.iloc[0]["factor"]
        t40_n = int(grp["factor"].isin(top40_set).sum())
        lines.append(
            f"| {dom} | {len(grp)} | {int(grp['hygiene_ok'].sum())} | "
            f"{int(grp['hit_75_plus'].sum())} | {int(grp['hit_80_plus'].sum())} | {int(grp['hit_85_plus'].sum())} | "
            f"{t40_n} | `{top_dom}` ({grp.iloc[0]['best_wr_pct']}%) |"
        )

    lines += [
        "",
        "## 五、Domain 5 政策底黄金触发器 × 研报/EPS/概念逐级消融实验",
        "",
        "验证在 `F6_16_W5` / `V3Pol_W5` / `TG_W5` / `TA_W5` 20 日周期下，叠加剔除亏损标记 `U`、近 60 日研报覆盖、`EPS` 未下调、概念与反散户拥挤门禁的边际提升：",
        "",
        "| 触发器与周期 | 消融阶段 | 样本天数 | Top3 胜率 | Top3 收益 | Top5 胜率 | Top5 收益 | Top5 盈亏比 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in (
        d5_ab.get("f6_16_w5_20d_progression", [])
        + d5_ab.get("v3pol_w5_20d_progression", [])
        + d5_ab.get("tg_w5_20d_progression", [])
        + d5_ab.get("ta_w5_20d_progression", [])
    ):
        lines.append(
            f"| {r['trigger']} {r['horizon']}d | {r['stage']} | {r['n_days']} | "
            f"{r['t3_wr_pct']}% | {r['t3_ret_pct']}% | {r['t5_wr_pct']}% | {r['t5_ret_pct']}% | {r['t5_payoff']} |"
        )

    lines += [
        "",
        "## 六、Wave 3 缓存与严格截断凭证",
        "",
        f"1. Top 40 全历史矩阵缓存目录：`{meta['cache_dir']}`（软链 `{meta['shared_symlink']}`）。",
        f"2. `2024年12月31日` 物理截断核验：全量 `{trp['all_factors_slice_checked']}` 个切片 `max_abs_diff == {trp['all_factors_max_abs_diff']}`，`Top 40` 全历史矩阵 `max_abs_diff == {trp['top40_max_abs_diff']}`，`nan_mismatch == {trp['top40_nan_mismatch']}`，`zero_leakage_pass == {trp['zero_leakage_pass']}`。",
    ]
    with open(W2C_DIR / "w2c_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    t0 = time.time()
    manifest = json.load(open(W2C_DIR / "w2c_manifest.json", encoding="utf-8"))
    prelim = json.load(open(W2C_DIR / "_top40_prelim.json", encoding="utf-8"))
    df_lb = pd.read_csv(W2C_DIR / "w2c_200_factors_leaderboard.csv")
    d5_ab = json.load(open(W2C_DIR / "w2c_domain5_ablation_audit.json", encoding="utf-8"))
    ev_meta = json.load(open(W2C_DIR / "w2c_events_tracks.json", encoding="utf-8"))

    top40 = prelim["top40_factors"]
    all_factors = [x["factor"] for x in manifest]

    noise_res = run_noise_perturbation(top40, n_draws=10)
    cache_full_top40(top40)
    trunc_proof = verify_truncation_20241231(all_factors, top40)

    with open(W2C_DIR / "trunc_20241231_proof_w2c.json", "w", encoding="utf-8") as f:
        json.dump(trunc_proof, f, ensure_ascii=False, indent=2)

    desc_map = {x["factor"]: x.get("desc", "") for x in manifest}
    lb_map = df_lb.set_index("factor").to_dict(orient="index")
    cl_map = prelim["top40_cluster_map"]

    def _clean(v):
        return None if (v is None or (isinstance(v, float) and not np.isfinite(v))) else float(v)

    steel_items = []
    for rk, fn in enumerate(top40, start=1):
        row = lb_map[fn]
        ns = noise_res[fn]
        steel_items.append({
            "rank": rk,
            "factor": fn,
            "domain": row["domain"],
            "era_scope": row["era_scope"],
            "cluster_id": int(cl_map[fn]),
            "desc": desc_map.get(fn, ""),
            "steel_score": float(row["steel_score"]),
            "cov_pct": float(row["cov_pct"]),
            "active_cov_pct": float(row["active_cov_pct"]),
            "med_top5_tie": float(row["med_top5_tie"]),
            "era_pos_ic_cnt": int(row["era_pos_ic_cnt"]),
            "era_total_cells": int(row["era_total_cells"]),
            "best_wr_pct": float(row["best_wr_pct"]),
            "best_wr_cell": str(row["best_wr_cell"]),
            "ta_w5_20d_ic_all": _clean(row.get("TA_W5_20d_All_IC")),
            "ta_w5_20d_ic_is": _clean(row.get("TA_W5_20d_IS_IC")),
            "ta_w5_20d_ic_oos": _clean(row.get("TA_W5_20d_OOS_IC")),
            "ta_w5_20d_t5_wr": _clean(row.get("TA_W5_20d_All_T5WR")),
            "ta_w5_20d_t5_ret": _clean(row.get("TA_W5_20d_All_T5Ret")),
            "tg_w5_20d_ic_all": _clean(row.get("TG_W5_20d_All_IC")),
            "tg_w5_20d_t5_wr": _clean(row.get("TG_W5_20d_All_T5WR")),
            "f6_16_w5_20d_t5_wr": _clean(row.get("F6_16_W5_20d_All_T5WR")),
            "f6_16_w5_20d_t5_ret": _clean(row.get("F6_16_W5_20d_All_T5Ret")),
            "v3pol_w5_20d_t5_wr": _clean(row.get("V3Pol_W5_20d_All_T5WR")),
            "v3pol_w5_20d_t5_ret": _clean(row.get("V3Pol_W5_20d_All_T5Ret")),
            "noise_20pct_stability": ns,
            "cache_npy": str(TOP40_CACHE_DIR / f"{fn}.npy"),
        })

    out_json = {
        "meta": {
            "total_factors_tested": len(all_factors),
            "hygiene_pass_count": prelim["hygiene_pass_count"],
            "top40_count": len(steel_items),
            "top40_domain_mix": prelim["top40_domain_mix"],
            "top40_factors": top40,
            "top40_noise_pass_count": sum(1 for it in steel_items if it["noise_20pct_stability"]["noise_20pct_pass"]),
            "num_orthogonal_clusters": prelim["num_orthogonal_clusters_top40"],
            "cache_dir": str(TOP40_CACHE_DIR),
            "shared_symlink": str(S1_SHARED_TOP40),
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "truncation_20241231_proof": trunc_proof,
        "orthogonal_clusters": prelim["clusters"],
        "top40_steel_factors": steel_items,
    }
    with open(W2C_DIR / "w2c_top40_steel_factors.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=2)

    write_w2c_report(out_json, df_lb, d5_ab, ev_meta)
    shutil.rmtree(TMP_SLICE_DIR, ignore_errors=True)
    check_mem("w2c_step3_complete")
    print(f"[W2C Step3 COMPLETE] Saved w2c_top40_steel_factors.json & w2c_report.md | RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
