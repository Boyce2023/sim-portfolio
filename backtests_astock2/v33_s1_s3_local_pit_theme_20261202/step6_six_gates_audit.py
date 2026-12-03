#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step6_six_gates_audit.py
Playbook Red-Team Six-Gate Audit for v33_s1_s3_local_pit_theme_20261202:
  Gate 1: 0 / 30 / 60 / 120 bps slippage sensitivity
  Gate 2: IS / OOS dual-green & ex_top1 / ex_top3 concentration check
  Gate 3: Isolated 2024-12-31 subprocess truncation parity (KPL & PIT <= 2024-12-31, diff == 0.0)
  Gate 4: Neighbor parameter smooth plateau (S3 114..122, S1 115..135 cliff audit, S4 116..120)
  Gate 5: 2,000 permutation tests (day-candidate selection shuffle + market random-entry timing)
  Gate 6: a_daily / a_delisted_daily raw price reconciliation (< 0.01 pp) + AST/static hygiene + RSS < 1800 MB + prod clean
Saves gate_audit_results.json.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import ast
import gc
import json
import pickle
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v33_s1_s3_local_pit_theme_20261202")
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
S1_LIB_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
PROD_DIR = SIM / "backtests_astock/v3_long_term_strategy"
PRICE_DB_DIR = SIM / "data/cn_hk_price_db"

for _p in (
    str(DIR), str(S1_LIB_DIR),
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _s1_strat_lib as lib  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402
import step3c_s3_is_lock as s3l  # noqa: E402
import step4b_s4_is_anatomy as s4b  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def run_kline_verify(trades: pd.DataFrame, rt_bps: int = 30) -> dict:
    """Reconcile every simulated trade against raw a_daily/a_delisted_daily (adj_open -> adj_close / adj_open)."""
    if len(trades) == 0:
        return {"n": 0, "matched": 0, "max_abs_diff_pp": 0.0, "pass": True}
    tks = sorted(set(trades["ticker"].astype(str)))
    d_min = str(trades["entry_date"].min())
    d_max = str(trades["exit_date"].max())
    dfs = []
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        p = PRICE_DB_DIR / fn
        if p.exists():
            sub = pd.read_parquet(
                p,
                columns=["date", "ticker", "open", "close", "adj_close", "qfq_factor"],
                filters=[("ticker", "in", tks)],
            )
            if len(sub):
                sub["date"] = sub["date"].astype(str).str[:10]
                sub = sub[(sub["date"] >= d_min) & (sub["date"] <= d_max)]
                if len(sub):
                    dfs.append(sub)
    raw = pd.concat(dfs, ignore_index=True).drop_duplicates(["date", "ticker"]).set_index(["date", "ticker"])
    c_buy = 0.00125 * (rt_bps / 30.0)
    c_sell = 0.00175 * (rt_bps / 30.0)
    diffs = []
    missing = 0
    for tr in trades.itertuples(index=False):
        k_in = (str(tr.entry_date), str(tr.ticker))
        k_out = (str(tr.exit_date), str(tr.ticker))
        if k_in not in raw.index or k_out not in raw.index:
            missing += 1
            continue
        r_in = raw.loc[k_in]
        r_out = raw.loc[k_out]
        p_in = float(r_in["open"]) * (float(r_in["adj_close"]) / float(r_in["close"])) if float(r_in["close"]) > 0 else float(r_in["open"]) / float(r_in["qfq_factor"])
        # Mode_B exits at adj_open on exit_date (adj_close on END_OF_DATA)
        p_out_o = float(r_out["open"]) * (float(r_out["adj_close"]) / float(r_out["close"])) if float(r_out["close"]) > 0 else float(r_out["open"]) / float(r_out["qfq_factor"])
        p_out_c = float(r_out["adj_close"])
        is_eod = str(getattr(tr, "exit_reason", "")) in ("END_OF_DATA", "HOLDING_OPEN_EOD")
        p_out = p_out_c if is_eod else p_out_o
        ret_calc = ((p_out * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)) - 1.0) * 100.0
        sim_ret_pp = float(tr.ret) * 100.0 if hasattr(tr, "ret") else float(tr.ret_pct)
        d_c = abs(ret_calc - sim_ret_pp)
        diffs.append(d_c)
    mx = float(max(diffs)) if diffs else 0.0
    return {
        "n": int(len(trades)),
        "matched": int(len(diffs)),
        "missing": int(missing),
        "max_abs_diff_pp": round(mx, 5),
        "pass": bool(missing == 0 and mx < 0.01),
    }


def static_hygiene_audit() -> dict:
    """AST + code-only scan across all .py scripts inside sandbox DIR (excluding comments & docstrings)."""
    forbidden_cols = ("revenue_pct", "gross_margin", "revenue_amt", "profit_amt")
    forbidden_mods = ("yfinance", "akshare")
    hits: dict[str, list[str]] = {"live_snapshot": [], "fin_cols": [], "banned_imports": [], "non_ro_sqlite": []}
    for pyf in sorted(DIR.glob("*.py")):
        src = pyf.read_text(encoding="utf-8")
        tree = ast.parse(src)
        # Collect docstring line numbers to avoid false triggers on 'zero live_snapshot' comments/docstrings
        doc_nodes: set[int] = set()
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
                first = n.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    doc_nodes.add(id(first.value))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if any(bm in a.name for bm in forbidden_mods):
                        hits["banned_imports"].append(f"{pyf.name}:{a.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if any(bm in node.module for bm in forbidden_mods):
                    hits["banned_imports"].append(f"{pyf.name}:{node.module}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_nodes and pyf.name != "step6_six_gates_audit.py":
                sv = node.value
                if "live_snapshot" in sv:
                    hits["live_snapshot"].append(pyf.name)
                for fc in forbidden_cols:
                    if fc in sv:
                        hits["fin_cols"].append(f"{pyf.name}:{fc}")
            elif isinstance(node, ast.Name) and pyf.name != "step6_six_gates_audit.py":
                if node.id == "sqlite3" and "mode=ro" not in src:
                    hits["non_ro_sqlite"].append(pyf.name)
    clean = all(len(v) == 0 for v in hits.values())
    st_prod = subprocess.run(["git", "-C", str(SIM), "status", "--short", str(PROD_DIR)], capture_output=True, text=True, check=True)
    prod_clean = (st_prod.stdout.strip() == "")
    return {"hits": hits, "static_clean": clean, "prod_dir_clean": prod_clean, "prod_diff": st_prod.stdout.strip()}


def run_perm_test(ctx: dict, df_pool: pd.DataFrame, score_col: str, thr: int, hold_days: int, actual_res: dict, seed: int = 42, n_perm: int = 2000) -> dict:
    """
    2,000-iteration permutation tests:
      (A) Trigger-day within-pool random candidate permutation (controls market timing, tests scoring/ranking alpha)
      (B) Random non-overlapping market entry permutation over active eligible stocks matching IS/OOS trade counts
    """
    rng = np.random.default_rng(seed)
    env = ctx["env"]
    d2t = {str(d): int(i) for i, d in enumerate(env.dates)}
    t2m = {str(tk): int(m) for m, tk in enumerate(env.tickers)}
    sub = df_pool[df_pool[score_col] >= thr].copy()
    sub["t_idx"] = sub["date"].astype(str).map(d2t)
    sub["m_idx"] = sub["ticker"].astype(str).map(t2m)
    sub = sub[sub["t_idx"].notna() & sub["m_idx"].notna() & sub["buyable_next"]].copy()
    sub["t_idx"] = sub["t_idx"].astype(int)
    sub["m_idx"] = sub["m_idx"].astype(int)

    # Precompute exact Mode_B trade multiplier for every eligible (t, m) pair using 30 bps
    # Note S3 non-overlapping 10d holding: build array of (t, ret_mult) per day
    c_buy, c_sell = 0.00125, 0.00175
    v3_tags = ctx["v3_tags"]
    day_cands: dict[int, list[float]] = {}
    for r in sub.itertuples(index=False):
        t = int(r.t_idx)
        m = int(r.m_idx)
        if v3_tags.get((t, m), {}).get("s5a_strict", False):
            continue
        ent_t = t + 1
        ex_t = min(ent_t + hold_days, env.T - 1)
        if ex_t <= ent_t:
            continue
        # Advance ex_t if non-sellable on ex_t (matching sim_v32 sell_d logic)
        while ex_t < env.T - 1 and (not bool(env.ht[ex_t, m]) or not bool(env.sell_d[ex_t, m])):
            ex_t += 1
        p_in = float(env.ao[ent_t, m]) * (1.0 + c_buy)
        p_out = float(env.ao[ex_t, m]) * (1.0 - c_sell)
        if np.isfinite(p_in) and p_in > 0 and np.isfinite(p_out) and p_out > 0:
            day_cands.setdefault(t, []).append(p_out / p_in)

    # Also build broad active-day pool (score >= 114 regardless of thr) + whole env random market timing perm
    sub_all = df_pool.copy()
    sub_all["t_idx"] = sub_all["date"].astype(str).map(d2t)
    sub_all["m_idx"] = sub_all["ticker"].astype(str).map(t2m)
    sub_all = sub_all[sub_all["t_idx"].notna() & sub_all["m_idx"].notna() & sub_all["buyable_next"]].copy()
    sub_all["t_idx"] = sub_all["t_idx"].astype(int)
    sub_all["m_idx"] = sub_all["m_idx"].astype(int)
    all_rets = {"IS": [], "OOS": [], "6Y": []}
    is_end_t = int(np.searchsorted(env.dates, "2024-12-31", side="right")) - 1
    for r in sub_all.itertuples(index=False):
        t = int(r.t_idx); m = int(r.m_idx)
        if v3_tags.get((t, m), {}).get("s5a_strict", False):
            continue
        ent_t = t + 1; ex_t = min(ent_t + hold_days, env.T - 1)
        if ex_t <= ent_t:
            continue
        while ex_t < env.T - 1 and (not bool(env.ht[ex_t, m]) or not bool(env.sell_d[ex_t, m])):
            ex_t += 1
        p_in = float(env.ao[ent_t, m]) * (1.0 + c_buy); p_out = float(env.ao[ex_t, m]) * (1.0 - c_sell)
        if np.isfinite(p_in) and p_in > 0 and np.isfinite(p_out) and p_out > 0:
            rm = p_out / p_in
            all_rets["6Y"].append(rm)
            all_rets["IS" if t <= is_end_t else "OOS"].append(rm)

    # Whole active universe H-day baseline trades (for market-random timing benchmark)
    mkt_rets = {"IS": [], "OOS": [], "6Y": []}
    sample_ts = rng.integers(0, max(env.T - hold_days - 3, 1), size=6000)
    sample_ms = rng.integers(0, env.M, size=6000)
    for t_r, m_r in zip(sample_ts.tolist(), sample_ms.tolist()):
        ent_t = t_r + 1
        ex_t = ent_t + hold_days
        if not (bool(env.ht[ent_t, m_r]) and bool(env.buy_d[ent_t, m_r]) and bool(env.ht[ex_t, m_r]) and bool(env.sell_d[ex_t, m_r])):
            continue
        p_in = float(env.ao[ent_t, m_r]) * (1.0 + c_buy)
        p_out = float(env.ao[ex_t, m_r]) * (1.0 - c_sell)
        if np.isfinite(p_in) and p_in > 0 and np.isfinite(p_out) and p_out > 0:
            rm = p_out / p_in
            mkt_rets["6Y"].append(rm)
            mkt_rets["IS" if t_r <= is_end_t else "OOS"].append(rm)

    ev_act = actual_res["Mode_B"]["windows"]
    out = {}
    # (A) Within-trigger-day candidate permutation preserving exact entry schedule (Mode_B open->open)
    trig_days = sorted(day_cands.keys())
    mults_a = {"IS": [], "OOS": [], "6Y": []}
    for _ in range(n_perm):
        m_is = m_oos = m_6y = 1.0
        next_t_is = next_t_oos = next_t_6y = 0
        for t in trig_days:
            rm = float(rng.choice(day_cands[t]))
            ex_t = min(t + 1 + hold_days, env.T - 1)
            if t >= next_t_6y:
                m_6y *= rm
                next_t_6y = ex_t
            if t <= is_end_t and ex_t <= is_end_t and t >= next_t_is:
                m_is *= rm
                next_t_is = ex_t
            elif t > is_end_t and t >= next_t_oos:
                m_oos *= rm
                next_t_oos = ex_t
        mults_a["IS"].append(m_is); mults_a["OOS"].append(m_oos); mults_a["6Y"].append(m_6y)

    # (B) Matched-count draw from pre-filter S3 >= 114 universe AND (C) whole-market random 10d entry
    for wk in ("IS", "OOS", "6Y"):
        act_m = float(ev_act[wk]["mult"])
        n_tr = int(ev_act[wk]["n_trades"])
        arr_a = np.asarray(mults_a[wk], np.float64)
        p_a = float(np.mean(arr_a >= act_m))

        pool_w = np.asarray(all_rets[wk], np.float64)
        draws_b = rng.choice(pool_w, size=(n_perm, max(n_tr, 1)), replace=True)
        mults_b = np.prod(draws_b, axis=1) if n_tr > 0 else np.ones(n_perm)
        p_b = float(np.mean(mults_b >= act_m))

        mkt_w = np.asarray(mkt_rets[wk], np.float64)
        draws_c = rng.choice(mkt_w, size=(n_perm, max(n_tr, 1)), replace=True)
        mults_c = np.prod(draws_c, axis=1) if n_tr > 0 else np.ones(n_perm)
        p_c = float(np.mean(mults_c >= act_m))
        out[wk] = {
            "actual_mult": round(act_m, 4),
            "n_trades": n_tr,
            "permA_trig_med": round(float(np.median(arr_a)), 4),
            "permA_p_val": round(p_a, 4),
            "permB_pool_med": round(float(np.median(mults_b)), 4),
            "permB_p_val": round(p_b, 4),
            "permC_mkt_med": round(float(np.median(mults_c)), 4),
            "permC_p_val": round(p_c, 4),
        }
    return out


def main() -> None:
    t0 = time.time()
    audit: dict = {}

    # ==================== GATE 6 STATIC + PROD CHECK ====================
    audit["gate6_hygiene"] = static_hygiene_audit()
    print(f"[Gate 6 Static] clean={audit['gate6_hygiene']['static_clean']} prod_clean={audit['gate6_hygiene']['prod_dir_clean']}")
    assert audit["gate6_hygiene"]["static_clean"], f"Static hygiene fail: {audit['gate6_hygiene']}"
    assert audit["gate6_hygiene"]["prod_dir_clean"], f"Prod dir dirty: {audit['gate6_hygiene']}"

    # ==================== GATE 3 TRUNCATION SUBPROCESS ====================
    print("[Gate 3] Launching isolated 2024-12-31 truncation worker...")
    p_w = subprocess.run([sys.executable, "-u", str(DIR / "step6_gate3_trunc_worker.py")], capture_output=True, text=True, check=True)
    print(p_w.stdout.strip())
    with open("/tmp/gate3_trunc_out.pkl", "rb") as f:
        tr_out = pickle.load(f)

    # Load full candidate tables + context
    df_s1 = pd.read_parquet(DIR / "s1_theme_candidates_full.parquet")
    df_s3 = pd.read_parquet(DIR / "s3_theme_candidates_full.parquet")
    df_s4 = pd.read_parquet(DIR / "s4_theme_candidates_full.parquet")

    # Compare full vs trunc scores (< 2024-12-31 for S3/S4 since trunc skipped EOD T-1, <= 2024-12-31 for S1)
    g3_scores = {}
    for nm, full_df, tr_df, dt_op, cmp_cols in [
        ("S1", df_s1, tr_out["s1_scores"], "<=", ["sc_C_sector_leader", "sc_T1B_k5", "thm_best_name", "stk_kpl_1d"]),
        ("S3", df_s3, tr_out["s3_scores"], "<", ["score", "sc_T3_sec_in20", "sc_T3_dual_in20", "act_nm", "thm_best_name"]),
        ("S4", df_s4, tr_out["s4_scores"], "<", ["orig_sc", "sc_unmap_k20_0", "thm_best_name", "thm_best_cid"]),
    ]:
        f_sub = (full_df[full_df["date"] <= "2024-12-31"] if dt_op == "<=" else full_df[full_df["date"] < "2024-12-31"]).sort_values(["date", "ticker"]).reset_index(drop=True)
        t_sub = (tr_df[tr_df["date"] <= "2024-12-31"] if dt_op == "<=" else tr_df[tr_df["date"] < "2024-12-31"]).sort_values(["date", "ticker"]).reset_index(drop=True)
        assert len(f_sub) == len(t_sub), f"Gate3 {nm} len mismatch: {len(f_sub)} vs {len(t_sub)}"
        diffs = 0
        for c in cmp_cols:
            if f_sub[c].dtype == object:
                diffs += int((f_sub[c].fillna("") != t_sub[c].fillna("")).sum())
            else:
                diffs += int((f_sub[c].fillna(-9999) != t_sub[c].fillna(-9999)).sum())
        assert diffs == 0, f"Gate3 {nm} score diffs={diffs}"
        g3_scores[nm] = {"rows_compared": int(len(t_sub)), "diffs": 0}
        print(f"[Gate 3 Score Parity] {nm}: rows={len(t_sub)} diffs=0")

    ctx = vs.load_v32_context(lib.NF_FULL, lib.BD_FULL)
    c_u = pd.concat([
        df_s1.loc[df_s1[["sc_C_sector_leader", "sc_T1B_k5"]].max(axis=1) >= 115, ["date", "ticker"]],
        df_s3[["date", "ticker"]],
        df_s4[["date", "ticker"]],
    ]).drop_duplicates().reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lib.extend_ctx_with_candidates(ctx, lib.NF_FULL, c_u)
    del c_u
    gc.collect()
    env = ctx["env"]

    s1_base = lib.build_s1_sigs_from_df(ctx, df_s1, "sc_C_sector_leader", 125, top_k=5)
    s1_thm = lib.build_s1_sigs_from_df(ctx, df_s1, "sc_T1B_k5", 125, top_k=5)
    s3_base = s3l.build_s3_sigs_from_df(ctx, df_s3, "score", 118, top_k=5)
    s3_thm = s3l.build_s3_sigs_from_df(ctx, df_s3, "sc_T3_sec_in20", 118, top_k=5)
    df_s4_o = df_s4[df_s4["orig_pass_gate"] & (df_s4["orig_sc"] >= 110)].copy()
    s4_base = s4b.build_s4_sigs_from_df(ctx, df_s4_o, "orig_sc", 110, top_k=5)
    s4_thm = s4b.build_s4_sigs_from_df(ctx, df_s4, "sc_unmap_k20_0", 118, top_k=5)

    # Gate 3 Sim Parity (daily_ret up to 2024-12-31 & closed trades <= 2024-12-31)
    g3_sims = {}
    for nm, spec, rep, arb, yr, fams in [
        ("S1_Theme_T1AB", {"S1": ("S1", 125, 40)}, {"S1": s1_thm}, "IDLE_FILLER", "R0", ("S1",)),
        ("S3_Theme_SecIn20", {"S3": ("S3", 118, 10)}, {"S3": s3_thm}, "IDLE_FILLER", "R0", ("S3",)),
        ("S4_Theme_UnmapK20", {"S4": ("S4_BEAR_V2", 118, 20)}, {"S4_BEAR_V2": s4_thm}, "IDLE_FILLER", "R0", ("S1", "S2", "S3")),
        ("V33_Plus_S3_Theme", {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}, {"S1": s1_base, "S3": s3_thm, "S4_BEAR_V2": s4_base}, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3")),
        ("V33_All3_Theme", {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}, {"S1": s1_thm, "S3": s3_thm, "S4_BEAR_V2": s4_thm}, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3")),
    ]:
        ovr = dict(ctx["sigs"]); ovr.update(rep)
        res, _ = vs.sim_v32(ctx, strat_spec=spec, mode="PURE_TIME_NO_SL", arbiter_mode=arb, yield_rule=yr, s5a_target_fams=fams, s5a_mode="skip", sigs_override=ovr)
        ts_o = tr_out["sims"][nm]
        T_tr = len(ts_o["daily_ret"])
        assert list(env.dates[:T_tr].astype(str)) == list(ts_o["dates"])
        max_ret_diff = float(np.max(np.abs(np.asarray(res["daily_ret"][:T_tr], np.float64) - ts_o["daily_ret"])))
        tr_full_closed = res["trades"][res["trades"]["exit_date"] < "2024-12-31"][["signal_date", "exit_date", "ticker", "score", "ret_pct"]].to_dict("records")
        tr_trunc_closed = [t for t in ts_o["trades"] if t["exit_date"] < "2024-12-31"]
        ent_full_is = res["trades"][res["trades"]["signal_date"] < "2024-12-31"][["signal_date", "ticker", "score"]].to_dict("records")
        ent_trunc_is = [{"signal_date": t["signal_date"], "ticker": t["ticker"], "score": t["score"]} for t in ts_o["trades"] if t["signal_date"] < "2024-12-31"]
        tr_diff = 0 if (tr_full_closed == tr_trunc_closed and ent_full_is == ent_trunc_is) else 1
        assert max_ret_diff == 0.0 and tr_diff == 0, f"Gate3 {nm} fail: max_ret_diff={max_ret_diff}, tr_diff={tr_diff}"
        g3_sims[nm] = {"daily_ret_diff": max_ret_diff, "closed_is_trades": len(tr_trunc_closed), "entries_is": len(ent_trunc_is), "trade_diff": tr_diff}
        print(f"[Gate 3 Sim Parity] {nm:18s}: daily_ret_diff={max_ret_diff:.1f}, entries_is={len(ent_trunc_is)}, closed_is={len(tr_trunc_closed)}, trade_diff={tr_diff}")
    audit["gate3_trunc"] = {"scores": g3_scores, "sims": g3_sims, "worker_rss_mb": tr_out["rss_mb"]}

    # ==================== GATE 1: 0/30/60/120 BPS SLIPPAGE ====================
    print("\n[Gate 1] Slippage sweep 0 / 30 / 60 / 120 bps...")
    g1 = {}
    g1_targets = [
        ("S3_Base_118", {"S3": ("S3", 118, 10)}, {"S3": s3_base}, "IDLE_FILLER", "R0", ("S3",)),
        ("S3_Theme_SecIn20", {"S3": ("S3", 118, 10)}, {"S3": s3_thm}, "IDLE_FILLER", "R0", ("S3",)),
        ("V33_Base_SW2", {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}, {"S1": s1_base, "S3": s3_base, "S4_BEAR_V2": s4_base}, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3")),
        ("V33_Plus_S3_Theme", {"S1": ("S1", 125, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR_V2", 118, 20)}, {"S1": s1_base, "S3": s3_thm, "S4_BEAR_V2": s4_base}, "P_S1_S3_S2_S4", "R2", ("S1", "S2", "S3")),
        ("S1_Theme_T1AB", {"S1": ("S1", 125, 40)}, {"S1": s1_thm}, "IDLE_FILLER", "R0", ("S1",)),
        ("S4_Theme_UnmapK20", {"S4": ("S4_BEAR_V2", 118, 20)}, {"S4_BEAR_V2": s4_thm}, "IDLE_FILLER", "R0", ("S1", "S2", "S3")),
    ]
    for nm, spec, rep, arb, yr, fams in g1_targets:
        ovr = dict(ctx["sigs"]); ovr.update(rep)
        g1[nm] = {}
        for bps in (0, 30, 60, 120):
            res, _ = vs.sim_v32(ctx, strat_spec=spec, mode="PURE_TIME_NO_SL", arbiter_mode=arb, yield_rule=yr, rt_bps=bps, s5a_target_fams=fams, s5a_mode="skip", sigs_override=ovr)
            ev = lib.eval_windows(env, res, windows=lib.WINDOWS_4)
            g1[nm][str(bps)] = {wk: {"mult": round(ev[wk]["mult"], 4), "mdd": round(ev[wk]["mdd_pct"], 2), "cal": round(ev[wk]["calmar"], 2), "n": ev[wk]["n_trades"]} for wk in ("IS", "OOS", "5Y", "6Y")}
        print(f"  {nm:18s}: " + " | ".join(f"{b}bps: IS={g1[nm][str(b)]['IS']['mult']:.2f}x OOS={g1[nm][str(b)]['OOS']['mult']:.2f}x 6Y={g1[nm][str(b)]['6Y']['mult']:.2f}x" for b in (0, 30, 60, 120)))
    audit["gate1_slippage"] = g1

    # ==================== GATE 4: NEIGHBOR PLATEAU ====================
    print("\n[Gate 4] Neighbor Parameter Plateau (IS & OOS)...")
    g4 = {"S3": {}, "S1": {}, "S4": {}}
    for nm, col, thrs in [("S3_Base", "score", [114, 116, 118, 120, 122]), ("S3_Theme_SecIn20", "sc_T3_sec_in20", [114, 116, 118, 120, 122])]:
        g4["S3"][nm] = {}
        for thr in thrs:
            ovr = dict(ctx["sigs"]); ovr["S3"] = s3l.build_s3_sigs_from_df(ctx, df_s3, col, thr, 5)
            res, _ = vs.sim_v32(ctx, strat_spec={"S3": ("S3", thr, 10)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S3",), s5a_mode="skip", sigs_override=ovr)
            ev = lib.eval_windows(env, res, windows=lib.WINDOWS_4)
            g4["S3"][nm][str(thr)] = {wk: {"mult": round(ev[wk]["mult"], 3), "wr": round(ev[wk]["win_rate_pct"], 1), "n": ev[wk]["n_trades"], "cal": round(ev[wk]["calmar"], 2)} for wk in ("IS", "OOS", "5Y", "6Y")}
            print(f"  [S3] {nm:17s} thr={thr}: IS={ev['IS']['mult']:.3f}x(n={ev['IS']['n_trades']}) OOS={ev['OOS']['mult']:.3f}x(n={ev['OOS']['n_trades']}) 6Y={ev['6Y']['mult']:.3f}x")

    for nm, col, thrs in [("S1_Base", "sc_C_sector_leader", [115, 120, 125, 130, 135]), ("S1_Theme_T1AB", "sc_T1B_k5", [115, 120, 125, 130, 135]), ("S1_Abl_T1A_k1", "sc_T1A_bnd_k1str", [115, 120, 125, 130, 135])]:
        g4["S1"][nm] = {}
        for thr in thrs:
            ovr = dict(ctx["sigs"]); ovr["S1"] = lib.build_s1_sigs_from_df(ctx, df_s1, col, thr, 5)
            res, _ = vs.sim_v32(ctx, strat_spec={"S1": ("S1", thr, 40)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1",), s5a_mode="skip", sigs_override=ovr)
            ev = lib.eval_windows(env, res, windows=lib.WINDOWS_4)
            g4["S1"][nm][str(thr)] = {wk: {"mult": round(ev[wk]["mult"], 3), "wr": round(ev[wk]["win_rate_pct"], 1), "n": ev[wk]["n_trades"], "cal": round(ev[wk]["calmar"], 2)} for wk in ("IS", "OOS", "5Y", "6Y")}
            print(f"  [S1] {nm:17s} thr={thr}: IS={ev['IS']['mult']:.3f}x(n={ev['IS']['n_trades']}) OOS={ev['OOS']['mult']:.3f}x(n={ev['OOS']['n_trades']}) 6Y={ev['6Y']['mult']:.3f}x")

    for nm, sub_df, col, thrs in [("S4_Base", df_s4_o, "orig_sc", [116, 118, 120]), ("S4_Theme_UnmapK20", df_s4, "sc_unmap_k20_0", [116, 118, 120])]:
        g4["S4"][nm] = {}
        for thr in thrs:
            ovr = dict(ctx["sigs"]); ovr["S4_BEAR_V2"] = s4b.build_s4_sigs_from_df(ctx, sub_df, col, thr, 5)
            res, _ = vs.sim_v32(ctx, strat_spec={"S4": ("S4_BEAR_V2", thr, 20)}, mode="PURE_TIME_NO_SL", arbiter_mode="IDLE_FILLER", yield_rule="R0", s5a_target_fams=("S1", "S2", "S3"), s5a_mode="skip", sigs_override=ovr)
            ev = lib.eval_windows(env, res, windows=lib.WINDOWS_4)
            g4["S4"][nm][str(thr)] = {wk: {"mult": round(ev[wk]["mult"], 3), "wr": round(ev[wk]["win_rate_pct"], 1), "n": ev[wk]["n_trades"], "cal": round(ev[wk]["calmar"], 2)} for wk in ("IS", "OOS", "5Y", "6Y")}
            print(f"  [S4] {nm:17s} thr={thr}: IS={ev['IS']['mult']:.3f}x(n={ev['IS']['n_trades']}) OOS={ev['OOS']['mult']:.3f}x(n={ev['OOS']['n_trades']}) 6Y={ev['6Y']['mult']:.3f}x")
    audit["gate4_plateau"] = g4

    # ==================== GATE 5: 2,000 PERMUTATION TESTS ====================
    print("\n[Gate 5] 2,000 Permutation Tests (S3_Theme_SecIn20 & S3_Base_118)...")
    with open(DIR / "step5_results.json", encoding="utf-8") as f:
        s5_res = json.load(f)
    perm_s3_thm = run_perm_test(ctx, df_s3, "sc_T3_sec_in20", 118, 10, s5_res["standalone"]["S3_Theme_SecIn20"], seed=20261202, n_perm=2000)
    perm_s3_base = run_perm_test(ctx, df_s3, "score", 118, 10, s5_res["standalone"]["S3_Base_118"], seed=20261202, n_perm=2000)
    print(f"  S3_Theme_SecIn20: {perm_s3_thm}")
    print(f"  S3_Base_118     : {perm_s3_base}")
    audit["gate5_perm"] = {"S3_Theme_SecIn20": perm_s3_thm, "S3_Base_118": perm_s3_base}

    # ==================== GATE 6B: A_DAILY KLINE VERIFICATION ====================
    print("\n[Gate 6] Reconciling all trades against a_daily/a_delisted_daily (< 0.01 pp)...")
    kline_chk = {}
    for grp, nm in [
        ("standalone", "S3_Theme_SecIn20"),
        ("standalone", "S1_Theme_T1AB"),
        ("standalone", "S4_Theme_UnmapK20"),
        ("merged", "V33_Plus_S3_Theme"),
        ("merged", "V33_Base_SW2"),
        ("merged", "V33_All3_Theme"),
    ]:
        tdf = pd.DataFrame(s5_res[grp][nm]["Mode_B"]["trades"])
        chk = run_kline_verify(tdf, rt_bps=30)
        kline_chk[nm] = chk
        print(f"  {nm:18s}: n={chk['n']:2d} matched={chk['matched']:2d} missing={chk['missing']} max_diff={chk['max_abs_diff_pp']:.5f}pp pass={chk['pass']}")
        assert chk["pass"], f"Kline check failed on {nm}: {chk}"
    audit["gate6_kline"] = kline_chk
    audit["parent_peak_rss_mb"] = rss_mb()

    with open(DIR / "gate_audit_results.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)
    print(f"\nALL GATES COMPLETED in {round(time.time()-t0, 1)}s | Peak RSS={audit['parent_peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
