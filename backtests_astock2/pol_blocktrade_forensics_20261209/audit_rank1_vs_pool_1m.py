#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Check on every passed day in the last 1 month (2026-11-09..2026-12-03): how did #1 perform vs ALL buyable passed stocks on that same day?"""
from __future__ import annotations
import os, sys, time
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
OUT = ROOT / "sim-portfolio/backtests_astock2/pol_blocktrade_forensics_20261209"
OV_TMP = OUT / "_ov_1m_cache"
sys.path.insert(0, str(PROD))

import l41_live_engine as l41
import l46_rules as l46
import l48_attention_rules as l48


def eval_stock_l48_ret(env, cal, d2i, c2j, bd: str, c6: str, strat: str) -> tuple[float | None, float | None]:
    ti0 = d2i.get(bd)
    j = c2j.get(c6)
    if ti0 is None or j is None:
        return None, None
    op_in = float(env["ao"][ti0, j])
    if not (np.isfinite(op_in) and op_in > 0):
        return None, None
    t5 = min(ti0 + 4, len(cal) - 1)
    c5 = float(env["ac_ff"][t5, j])
    ret5 = (c5 / op_in - 1.0) * 100.0 if (np.isfinite(c5) and c5 > 0) else None

    q_ent = float(env["cl_raw"][ti0, j] / env["ac_ff"][ti0, j]) if (
        np.isfinite(env["cl_raw"][ti0, j]) and np.isfinite(env["ac_ff"][ti0, j]) and env["ac_ff"][ti0, j] > 0
    ) else 1.0
    pos = {"ticker": str(env["tickers"][j]), "entry_date": bd, "entry_px": op_in * q_ent, "strat": strat}
    for ti in range(ti0, len(cal)):
        ev = l41.evaluate_held_position_l41(env, cal[ti], pos)
        if ev.get("exit_signal_reason") and ti + 1 < len(cal):
            op_ex = float(env["ao"][ti + 1, j])
            if np.isfinite(op_ex) and op_ex > 0:
                return (op_ex / op_in - 1.0) * 100.0, ret5
            break
    c_end = float(env["ac_ff"][-1, j])
    return ((c_end / op_in - 1.0) * 100.0 if (np.isfinite(c_end) and c_end > 0) else None), ret5


def main() -> None:
    t0 = time.time()
    all_dates = sorted(
        pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mainline_reflexivity_pit.parquet", columns=["trade_date"])["trade_date"]
        .astype(str).str[:10].unique().tolist()
    )
    eval_dates = [d for d in all_dates if "2026-11-09" <= d <= "2026-12-03"]
    env = l41.build_l41_env(as_of_date="2026-12-08", eval_dates=eval_dates, warmup_cal_days=580, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env, "2026-12-08")
    l48_ctx = l48.build_l48_ctx("2026-12-08")

    cal = [str(d)[:10] for d in env["cal"]]
    d2i, c2j = env["d2i"], env["c2j"]
    O, PAC, YIZI = env["ao"], env["pac"], env["is_yizi"]

    day_rows, all_buy_rows = [], []
    for d in eval_dates:
        ov = OV_TMP / f"ov_{d.replace('-', '')}.parquet"
        res = l41.score_day(env, d, apply_t1_open_filter=False, aux=aux, overlay_pq=ov, l48_ctx=l48_ctx)
        passed = res["passed"]
        if not passed:
            continue
        ti = d2i[d]
        t1 = ti + 1
        bd = cal[t1]
        buyable = []
        for orig_rk, it in enumerate(passed, 1):
            c6 = str(it["code"]).zfill(6)
            j = c2j.get(c6)
            if j is None:
                continue
            pc, op = float(PAC[t1, j]), float(O[t1, j])
            if not (np.isfinite(pc) and pc > 0 and np.isfinite(op) and op > 0):
                continue
            gp = (op / pc - 1.0) * 100.0
            if (-2.0 <= gp <= 4.5) and (not bool(YIZI[t1, j])):
                r_l48, r5 = eval_stock_l48_ret(env, cal, d2i, c2j, bd, c6, str(it["branch"]))
                if r_l48 is not None:
                    buyable.append({
                        "signal_date": d, "buy_date": bd, "orig_rk": orig_rk, "buy_rk": len(buyable) + 1,
                        "code": c6, "name": it["name"], "branch": it["branch"], "score": float(it["score"]),
                        "gap": gp, "ret_l48": r_l48, "ret5": r5,
                    })
        if not buyable:
            continue
        all_buy_rows.extend(buyable)
        rets = np.array([x["ret_l48"] for x in buyable], dtype=np.float64)
        p1 = buyable[0]
        r1 = p1["ret_l48"]
        mean_r = float(rets.mean())
        med_r = float(np.median(rets))
        top3_r = float(rets[:3].mean())
        best_x = max(buyable, key=lambda x: x["ret_l48"])
        worst_x = min(buyable, key=lambda x: x["ret_l48"])
        # Rank of #1 by realized return (1 = best)
        ret_rank = int((rets > r1 + 1e-9).sum()) + 1
        pct_beat = float((rets < r1 - 1e-9).sum() / max(len(rets) - 1, 1) * 100.0) if len(rets) > 1 else np.nan
        day_rows.append({
            "signal_date": d, "n_pass": len(passed), "n_buy": len(buyable),
            "pick1": f"{p1['code']}{p1['name']}", "pick1_ret": round(r1, 2),
            "pool_mean": round(mean_r, 2), "pool_med": round(med_r, 2), "top3_mean": round(top3_r, 2),
            "spread_vs_mean": round(r1 - mean_r, 2), "ret_rank": f"{ret_rank}/{len(buyable)}",
            "pct_beat": round(pct_beat, 1) if np.isfinite(pct_beat) else np.nan,
            "best": f"{best_x['code']}{best_x['name']}({best_x['ret_l48']:+.1f}%,#{best_x['buy_rk']})",
            "worst": f"{worst_x['code']}{worst_x['name']}({worst_x['ret_l48']:+.1f}%,#{worst_x['buy_rk']})",
        })

    ddf = pd.DataFrame(day_rows)
    bdf = pd.DataFrame(all_buy_rows)
    ddf.to_csv(OUT / "rank1_vs_pool_1m_days.csv", index=False)
    bdf.to_csv(OUT / "rank1_vs_pool_1m_all.csv", index=False)
    print(ddf[["signal_date", "n_pass", "n_buy", "pick1", "pick1_ret", "pool_mean", "pool_med", "spread_vs_mean", "ret_rank", "best"]].to_string(index=False))

    multi = ddf[ddf["n_buy"] >= 2]
    big = ddf[ddf["n_buy"] >= 5]
    print("\n=== 过去1个月 #1 vs 同日全部可买过线池汇总 ===")
    for nm, g in [("全部18日", ddf), ("多票日(可买>=2, N=" + str(len(multi)) + ")", multi), ("大池日(可买>=5, N=" + str(len(big)) + ")", big)]:
        print(f"  {nm:<22} | #1均={g['pick1_ret'].mean():+6.2f}% | 同日池均={g['pool_mean'].mean():+6.2f}% | 同日池中位={g['pool_med'].mean():+6.2f}% | #1超池均={g['spread_vs_mean'].mean():+6.2f}% | #1跑赢池均={(g['spread_vs_mean']>0).sum()}/{len(g)} | #1平均击败同日={g['pct_beat'].mean():.1f}%")

    print("\n=== 过去1个月 按甜区可买名次分档均收益 (所有多票日) ===")
    multi_ds = set(multi["signal_date"])
    bm = bdf[bdf["signal_date"].isin(multi_ds)].copy()
    bm["rk_bkt"] = np.where(bm["buy_rk"] == 1, "1_第1名",
                   np.where(bm["buy_rk"] == 2, "2_第2名",
                   np.where(bm["buy_rk"] == 3, "3_第3名",
                   np.where(bm["buy_rk"] <= 5, "4_第4至5名",
                   np.where(bm["buy_rk"] <= 10, "5_第6至10名", "6_第11名及以后")))))
    for k, g in bm.groupby("rk_bkt"):
        print(f"  {k:<14} N={len(g):3d} | L4.8均收益={g['ret_l48'].mean():+6.2f}% | 中位数={g['ret_l48'].median():+6.2f}% | 胜率={(g['ret_l48']>0).mean()*100:5.1f}%")
    print(f"[DONE in {time.time()-t0:.1f}s]")

if __name__ == "__main__":
    main()
