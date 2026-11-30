#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step4_verify_loo_trunc_and_export.py
1. Fixes Plus_M3_Defense LOO check (m3.score_min=0.70) & runs +/-18% plateau on M3/DualRail champions.
2. Exports s2_a2_w2_champion_trades.csv for the IS-locked Frontier Champion suite.
3. Builds isolated 2024-12-31 physically truncated pillar cache, frees full env, runs S2FrontierEnv(cutoff_date='2024-12-31'),
   proves max_abs_nav_diff == 0.0 & trade_mismatches == 0 across all champions, and cleans temp dir.
ZERO yfinance, ZERO akshare, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import copy
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_frontier_env import FRONTIER_DIR, S2FrontierEnv, cost_pair, rss_mb
from s2_frontier_engine import build_dual_rail_blend, simulate_s2_frontier, summarize_full_blind, summarize_window
from step3_blind_eval_plateau_loo import build_is_locked_candidates, run_plateau_check


CHAMPION_IDS = [
    "S2_DR40_SHDA_x_BSTB",
    "S2_DR50_SHDA_x_BSTB",
    "S2_DR50_SHDB_x_BSTB",
    "S2_SHD_C_R8F40_F15_M3",
    "S2_SHD_A_R8F40_F15",
    "S2_SHD_B_R8F40_F20",
    "S2_BST_E_B110_M3",
    "S2_BST_B_B110_F15",
]

REQ_COLS = [
    "config_id", "signal_date", "entry_date", "exit_date", "ticker", "name",
    "sw2", "state", "mode", "hold_days", "reason", "alloc_frac", "ret", "score", "dt_defer_days",
]


def main() -> None:
    t0 = time.time()
    cfgs, blends = build_is_locked_candidates()
    cfg_map = {c["config_id"]: c for c in cfgs}
    bc30, sc30 = cost_pair(30)

    # Phase A: Full env simulation + M3 LOO fix + extra plateaus + export trades CSV
    env = S2FrontierEnv(cutoff_date=None, load_w1a=True, load_pm=True, load_pillars=True)

    # Extra plateau checks for M3 champions & Dual-Rail
    extra_plats = {}
    for anc in ("S2_SHD_C_R8F40_F15_M3", "S2_BST_E_B110_M3"):
        pr = run_plateau_check(env, cfg_map[anc], bc30, sc30)
        extra_plats[anc] = pr
        print(f"[Plateau {anc}] pass={pr['pass_cnt']}/{pr['total']} plat={pr['plat']}", flush=True)

    # Fix Plus_M3_Defense in LOO CSV (explicitly set m3.score_min=0.70 when testing Plus_M3_Defense)
    loo_path = FRONTIER_DIR / "s2_a2_w2_ablation_loo.csv"
    df_loo = pd.read_csv(loo_path)
    df_loo = df_loo[df_loo["ablation"] != "Plus_M3_Defense"].copy()
    shd_m3 = copy.deepcopy(cfg_map["S2_SHD_A_R8F40_F15"]); shd_m3["m3"]["score_min"] = 0.70
    bst_m3 = copy.deepcopy(cfg_map["S2_BST_B_B110_F15"]); bst_m3["m3"]["score_min"] = 0.70
    b_sh = float(df_loo[(df_loo["ablation"] == "FULL_BASELINE") & (df_loo["leg"] == "SHD_A")]["ret_10y"].iloc[0])
    b_bs = float(df_loo[(df_loo["ablation"] == "FULL_BASELINE") & (df_loo["leg"] == "BST_B")]["ret_10y"].iloc[0])
    b_dr = float(df_loo[(df_loo["ablation"] == "FULL_BASELINE") & (df_loo["leg"] == "DR40")]["ret_10y"].iloc[0])
    s_sh_m3 = simulate_s2_frontier(env, shd_m3, bc30, sc30, abl={"enable_m3": True})
    s_bs_m3 = simulate_s2_frontier(env, bst_m3, bc30, sc30, abl={"enable_m3": True})
    s_dr_m3 = build_dual_rail_blend(s_sh_m3, s_bs_m3, 0.40, "DR40_Plus_M3_Defense")
    new_m3_rows = []
    for leg, sim_x, b_r in [("SHD_A", s_sh_m3, b_sh), ("BST_B", s_bs_m3, b_bs), ("DR40", s_dr_m3, b_dr)]:
        st = summarize_full_blind(env, sim_x, bc30, sc30)
        f, o, i = st["Full_10Y"], st["OOS_24_26"], st["IS_16_23"]
        new_m3_rows.append({
            "ablation": "Plus_M3_Defense_c70", "leg": leg,
            "n_10y": f["n"], "wr_10y": f["wr"], "ret_10y": f["ret"], "delta_ret_10y": round(f["ret"] - b_r, 1),
            "ex2_10y": f["ex2"], "sh_10y": f["sharpe"], "mdd_10y": f["mdd"],
            "is1623_ret": i["ret"], "oos2426_ret": o["ret"], "oos2426_ex": o["excess"], "oos2426_wr": o["wr"],
        })
    df_loo = pd.concat([df_loo, pd.DataFrame(new_m3_rows)], ignore_index=True)
    df_loo.to_csv(loo_path, index=False)
    print("\n[LOO M3 c70]:\n" + pd.DataFrame(new_m3_rows).to_string(index=False), flush=True)
    del s_sh_m3, s_bs_m3, s_dr_m3

    # Simulate needed single-leg champions & build Dual-Rail champions on FULL env
    needed_singles = ["S2_SHD_A_R8F40_F15", "S2_SHD_B_R8F40_F20", "S2_SHD_C_R8F40_F15_M3", "S2_BST_B_B110_F15", "S2_BST_E_B110_M3"]
    full_sims = {sid: simulate_s2_frontier(env, cfg_map[sid], bc30, sc30) for sid in needed_singles}
    for bid, c_sh, c_bu, w_sh in blends:
        if bid in CHAMPION_IDS:
            full_sims[bid] = build_dual_rail_blend(full_sims[c_sh], full_sims[c_bu], w_sh, bid)

    # Export champion trades CSV
    tr_parts = []
    for cid in CHAMPION_IDS:
        df_t = full_sims[cid]["trades"].copy()
        tr_parts.append(df_t[REQ_COLS])
    df_champ = pd.concat(tr_parts, ignore_index=True)
    champ_csv = FRONTIER_DIR / "s2_a2_w2_champion_trades.csv"
    df_champ.to_csv(champ_csv, index=False)
    print(f"[Exported] {champ_csv.name}: {len(df_champ)} total trades across {len(CHAMPION_IDS)} strategies", flush=True)

    # Store full pre-cutoff metrics & daily NAV slice <= 2024-12-30 (prior to EOD_OPEN forced sell on 2024-12-31)
    idx_2024_end = int(np.searchsorted(env.dates, "2024-12-31", side="right"))  # 2187
    from s2_frontier_engine import _score_mode_candidates
    t_sig_24 = idx_2024_end - 2
    t_cur_24 = idx_2024_end - 1
    cands_24 = np.flatnonzero(env.sig_liq[t_sig_24] & env.buy_ok[t_cur_24])
    m3_j_full, m3_sc_full = _score_mode_candidates(env, t_sig_24, t_cur_24, "MODE_3_PHARMA", cands_24, cfg_map["S2_SHD_C_R8F40_F15_M3"], {})

    full_ref = {}
    for cid in needed_singles:
        tr = full_sims[cid]["trades"]
        full_ref[cid] = {
            "nav": full_sims[cid]["nav"][:idx_2024_end].tolist(),
            "trades_closed_pre": tr[tr["exit_date"] <= "2024-12-30"].to_dict(orient="records"),
            "trades_entered_pre": tr[tr["entry_date"] <= "2024-12-30"][["entry_date", "signal_date", "ticker", "sw2", "score"]].to_dict(orient="records"),
        }
    for cid in CHAMPION_IDS:
        if cid not in needed_singles:
            tr = full_sims[cid]["trades"]
            full_ref[cid] = {
                "nav": None,
                "trades_closed_pre": tr[tr["exit_date"] <= "2024-12-30"].to_dict(orient="records"),
                "trades_entered_pre": tr[tr["entry_date"] <= "2024-12-30"][["entry_date", "signal_date", "ticker", "sw2", "score"]].to_dict(orient="records"),
                "win_1624": summarize_window(env, full_sims[cid], "2016-01-04", "2024-12-30", bc30, sc30),
            }

    dates_24 = env.dates[:idx_2024_end].tolist()
    ref_p = FRONTIER_DIR / "_tmp_full_ref_2024.json"
    ref_p.write_text(json.dumps({
        "idx_2024_end": idx_2024_end,
        "dates_24": dates_24,
        "m3_j_full": m3_j_full.tolist(),
        "m3_sc_full": m3_sc_full.tolist(),
        "full_ref": full_ref,
    }), encoding="utf-8")

    peak_full_rss = rss_mb()
    del full_sims, env
    gc.collect()

    # Phase B: Build physically truncated 2024-12-31 pillar cache & run S2FrontierEnv(cutoff='2024-12-31') in clean subprocesses!
    tmp_p24 = FRONTIER_DIR / "_tmp_pillars_trunc2024"
    if tmp_p24.exists():
        shutil.rmtree(tmp_p24)
    cmd_p = [
        sys.executable, "-c",
        (
            f"import sys; sys.path.insert(0, '{FRONTIER_DIR}'); "
            "from pathlib import Path; from build_pillar_cache import build_cache; "
            f"build_cache(Path('{tmp_p24}'), cutoff_date='2024-12-31')"
        ),
    ]
    subprocess.run(cmd_p, check=True)

    proof_out = FRONTIER_DIR / "_trunc_20241231_proof.json"
    sub_code = f"""
import gc, json, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, '{FRONTIER_DIR}')
from s2_frontier_env import S2FrontierEnv, cost_pair, rss_mb
from s2_frontier_engine import _score_mode_candidates, build_dual_rail_blend, simulate_s2_frontier, summarize_window
from step3_blind_eval_plateau_loo import build_is_locked_candidates

ref_all = json.loads(Path('{ref_p}').read_text())
idx_2024_end = ref_all['idx_2024_end']
dates_24 = np.array(ref_all['dates_24'], dtype='<U10')
full_ref = ref_all['full_ref']
cfgs, blends = build_is_locked_candidates()
cfg_map = {{c['config_id']: c for c in cfgs}}
bc30, sc30 = cost_pair(30)
needed_singles = {needed_singles!r}
CHAMPION_IDS = {CHAMPION_IDS!r}

env_tr = S2FrontierEnv(cutoff_date='2024-12-31', load_w1a=True, load_pm=True, load_pillars=True, pillar_cache_dir=Path('{tmp_p24}'))
assert len(env_tr.dates) == idx_2024_end and np.array_equal(env_tr.dates, dates_24)

# Also prove exact 2024-12-30 EOD signal score parity for 2024-12-31 open
t_sig_24 = idx_2024_end - 2
t_cur_24 = idx_2024_end - 1
cands_24 = np.flatnonzero(env_tr.sig_liq[t_sig_24] & env_tr.buy_ok[t_cur_24])
m3_j_tr, m3_sc_tr = _score_mode_candidates(env_tr, t_sig_24, t_cur_24, 'MODE_3_PHARMA', cands_24, cfg_map['S2_SHD_C_R8F40_F15_M3'], {{}})
sig24_score_diff = float(np.max(np.abs(m3_sc_tr - np.array(ref_all['m3_sc_full'])))) if np.array_equal(m3_j_tr, np.array(ref_all['m3_j_full'])) else 999.0

trunc_sims = {{sid: simulate_s2_frontier(env_tr, cfg_map[sid], bc30, sc30) for sid in needed_singles}}
for bid, c_sh, c_bu, w_sh in blends:
    if bid in CHAMPION_IDS:
        trunc_sims[bid] = build_dual_rail_blend(trunc_sims[c_sh], trunc_sims[c_bu], w_sh, bid)

max_nav_diff = 0.0
max_ret_diff = 0.0
trade_mismatches = 0
per_strat_proof = {{}}

for cid in CHAMPION_IDS:
    tr_t = trunc_sims[cid]['trades']
    ref = full_ref[cid]
    ent_t = tr_t[tr_t['entry_date'] <= '2024-12-30'][['entry_date', 'signal_date', 'ticker', 'sw2', 'score']].reset_index(drop=True)
    ent_f = pd.DataFrame(ref['trades_entered_pre'])
    ent_match = (len(ent_t) == len(ent_f)) and ent_t[['entry_date', 'signal_date', 'ticker', 'sw2']].equals(ent_f[['entry_date', 'signal_date', 'ticker', 'sw2']])
    if not ent_match:
        trade_mismatches += abs(len(ent_t) - len(ent_f)) + 1

    cls_t = tr_t[tr_t['exit_date'] <= '2024-12-30'].reset_index(drop=True)
    cls_f = pd.DataFrame(ref['trades_closed_pre'])
    if len(cls_t) != len(cls_f):
        trade_mismatches += abs(len(cls_t) - len(cls_f)) + 1
        r_diff = 999.0
    else:
        cols_cmp = ['signal_date', 'entry_date', 'exit_date', 'ticker', 'reason', 'alloc_frac']
        if not cls_t[cols_cmp].equals(cls_f[cols_cmp]):
            trade_mismatches += int((cls_t[cols_cmp] != cls_f[cols_cmp]).any(axis=1).sum())
        r_diff = float(np.max(np.abs(cls_t['ret'].to_numpy() - cls_f['ret'].to_numpy()))) if len(cls_t) else 0.0
        max_ret_diff = max(max_ret_diff, r_diff)
        if r_diff > 0.0:
            trade_mismatches += 1

    if ref['nav'] is not None:
        nav_f = np.array(ref['nav'], dtype=np.float64)
        nd = float(np.max(np.abs(trunc_sims[cid]['nav'][:idx_2024_end - 1] - nav_f[:idx_2024_end - 1])))
        max_nav_diff = max(max_nav_diff, nd)
    else:
        w_tr = summarize_window(env_tr, trunc_sims[cid], '2016-01-04', '2024-12-30', bc30, sc30)
        nd = float(abs(w_tr['ret'] - ref['win_1624']['ret']))
        max_nav_diff = max(max_nav_diff, nd)

    per_strat_proof[cid] = {{
        'entries_le_2024_12_30': int(len(ent_t)),
        'closed_le_2024_12_30': int(len(cls_t)),
        'entry_exact_match': bool(ent_match),
        'max_abs_nav_diff': nd,
        'max_abs_trade_ret_diff': r_diff,
    }}

if sig24_score_diff > 0.0:
    trade_mismatches += 1
proof = {{
    'cutoff_date': '2024-12-31',
    'trading_days_checked': int(idx_2024_end - 1),
    'sig_20241230_score_max_diff': sig24_score_diff,
    'trunc_max_abs_diff': max_nav_diff,
    'max_abs_nav_diff': max_nav_diff,
    'max_abs_trade_ret_diff': max_ret_diff,
    'trade_mismatches': int(trade_mismatches),
    'status': 'PASS' if (max_nav_diff == 0.0 and max_ret_diff == 0.0 and sig24_score_diff == 0.0 and trade_mismatches == 0) else 'FAIL',
    'per_strategy': per_strat_proof,
    'trunc_subproc_peak_rss_mb': rss_mb(),
}}
Path('{proof_out}').write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding='utf-8')
"""
    subprocess.run([sys.executable, "-c", sub_code], check=True)
    proof = json.loads(proof_out.read_text(encoding="utf-8"))
    proof["extra_plateaus"] = extra_plats
    proof["full_proc_peak_rss_mb"] = max(peak_full_rss, rss_mb())
    proof["elapsed_sec"] = round(time.time() - t0, 2)
    proof_out.write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")

    shutil.rmtree(tmp_p24, ignore_errors=True)
    ref_p.unlink(missing_ok=True)
    print(f"\n[2024-12-31 TRUNCATION PROOF] status={proof['status']} | max_abs_nav_diff={proof['max_abs_nav_diff']} | sig24_score_diff={proof['sig_20241230_score_max_diff']} | trade_mismatches={proof['trade_mismatches']} | fullRSS={proof['full_proc_peak_rss_mb']} MB | truncRSS={proof['trunc_subproc_peak_rss_mb']} MB | {proof['elapsed_sec']}s", flush=True)
    assert proof["status"] == "PASS", f"Truncation failed: {proof}"


if __name__ == "__main__":
    main()
