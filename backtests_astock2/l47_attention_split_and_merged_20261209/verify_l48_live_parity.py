#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_l48_live_parity.py — Strict Backtest (S5_HNVETO_NOBT) vs Live (l41_live_engine.score_day) Parity Check."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
D1 = Path(__file__).resolve().parent
D2 = ROOT / "sim-portfolio/backtests_astock2/l47_new_attention_3src_20261209"
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
OV_CACHE = D1 / "_cache" / "ov_20261111_pit.parquet"

for p in (str(PROD_DIR), str(D1), str(D2)):
    if p not in sys.path:
        sys.path.insert(0, p)

import l41_live_engine as l41  # noqa: E402
import l46_rules as l46  # noqa: E402
import l48_attention_rules as l48  # noqa: E402
import stage2_schemes as s2s  # noqa: E402
import attention_pit_lib as apl2  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def _ensure_pit_overlay(dt: str) -> Path:
    if dt == "2026-11-11" and OV_CACHE.exists():
        return OV_CACHE
    tmp_p = Path(f"/tmp/ov_{dt.replace('-', '')}.parquet")
    if tmp_p.exists():
        return tmp_p
    sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l47_zsxq_theme_upgrade_20261207"))
    import build_zsxq_pit_theme_overlay as bov
    OV_CACHE.parent.mkdir(parents=True, exist_ok=True)
    out = OV_CACHE if dt == "2026-11-11" else tmp_p
    bov.build_overlay(as_of=dt, k_thr=3, min_share=0.15, out_overlay=out, out_master_shadow=None)
    return out


def _bt_s5_bt5u_hnveto_from_df(df_day: pd.DataFrame, as_of: str) -> pd.DataFrame:
    """Compute exact backtest S5_BT5U_HNVETO scores using D1+D2 attention_pit_lib on pre-L48 rows."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("apl1", str(D1 / "attention_pit_lib.py"))
    apl1 = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(apl1)

    ds = np.array([as_of] * len(df_day), dtype=object)
    c6 = df_day["code6"].astype(str).str.zfill(6).to_numpy()
    idx = np.arange(len(df_day), dtype=np.int32)
    rfm = np.full(len(df_day), 50.0, dtype=np.float32)

    zs = apl1.query_zsxq_pit(ds, c6, as_of)
    lh = apl1.query_lhb_pit(ds, c6, as_of)
    zt = apl1.query_zt_pit(ds, c6, as_of)
    bk = apl1.query_brok_pit(ds, c6, as_of)
    fh = pd.read_parquet(apl1.DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=["code", "report_date", "pit_avail_date", "fund_cnt"])
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh = fh[(fh["av"] <= as_of) & fh["rd"].str[5:7].isin(["06", "12"])]
    lat_rd = fh["rd"].max()
    fc_mp = dict(zip(fh[fh["rd"] == lat_rd]["c6"], fh[fh["rd"] == lat_rd]["fund_cnt"]))
    pm = pd.read_parquet(apl1.DATA_DIR / "v3_deps/top50_pm_quarterly_consensus_2016_2026.parquet")
    pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"].astype(str).str[:10] <= as_of)]
    pm_rd = pm["report_date"].astype(str).str[:10].max()
    pm_s = pm[pm["report_date"].astype(str).str[:10] == pm_rd].copy()
    pm_s["c6"] = pm_s["stock_code"].astype(str).str[:6].str.zfill(6)
    pm_mp = dict(zip(pm_s["c6"], pm_s["n_top_pm_new_or_heavy_add"]))

    bun = {**zs, **lh, **zt, **bk,
           "fc_full": np.array([float(fc_mp.get(c, 0.0)) for c in c6], dtype=np.float32),
           "pm_nh": np.array([float(pm_mp.get(c, 0.0)) for c in c6], dtype=np.float32)}
    hn = apl2.attach_holder_num_pit(ds, c6, idx, as_of)
    no_ipo = (hn["hn_pre_num"] >= 100.0) & (df_day["listed_days"].to_numpy(np.float32) >= 120.0)
    hn_clean = np.where(no_ipo, hn["hn_chg_pct"], np.nan)
    return _finalize_bt_df(df_day, bun, hn_clean)


def _finalize_bt_df(df_day: pd.DataFrame, bun: dict[str, np.ndarray], hn_clean: np.ndarray) -> pd.DataFrame:
    sc = s2s.apply_stage2_scheme("S5_BRANCH_ABCDE_C", df_day["sc0"].to_numpy(np.float64), df_day["branch"].to_numpy(), bun, p_hot=0.0)
    br = df_day["branch"].to_numpy()
    sc[(br == "PB") & np.isfinite(hn_clean) & (hn_clean >= 10.0)] = -1e9
    out = df_day.copy()
    out["sc_bt"] = sc
    return out


def main() -> None:
    t0 = time.time()
    hist_dates = ["2025-01-02", "2025-04-11", "2026-01-27", "2026-11-11"]
    all_dates = hist_dates + ["2026-12-08"]
    ov_1111 = _ensure_pit_overlay("2026-11-11")
    ov_1208 = _ensure_pit_overlay("2026-12-08")
    ov_map = {"2026-11-11": ov_1111, "2026-12-08": ov_1208}

    env = l41.build_l41_env(as_of_date="2026-12-08", eval_dates=all_dates, warmup_cal_days=580, allow_live_fetch=False)
    aux = l46.build_l46_aux_ctx(env, "2026-12-08")
    l48_ctx = l48.build_l48_ctx("2026-12-08")

    cand_pq = pd.read_parquet(D1 / "cand_attention_f5a.parquet")
    max_diff = 0.0
    print("=== L4.8 (S5_HNVETO_NOBT) LIVE vs BACKTEST PARITY ===")
    for ds in hist_dates:
        lv = l41.score_day(env, ds, apply_t1_open_filter=False, aux=aux, overlay_pq=ov_map.get(ds), l48_ctx=l48_ctx)
        lv_all = {str(r["code"]).zfill(6): r for r in lv["candidates"]}
        lv_pass = [str(r["code"]).zfill(6) for r in lv["passed"]]

        sub = cand_pq[(cand_pq["date"].astype(str) == ds) & (cand_pq["sc0"] >= 95.0)].copy()
        bun = {k: sub[k].to_numpy() for k in ("zsxq_win", "gap_any", "cnt30_any", "lhb_cnt60", "lhb_inst_cnt60", "zt_cnt_60d", "brok_gap", "brok_n_orgs_90d", "brok_cnt90", "fc_full", "pm_nh")}
        hn = apl2.attach_holder_num_pit(sub["date"].astype(str).to_numpy(), sub["code6"].astype(str).str.zfill(6).to_numpy(), np.arange(len(sub), dtype=np.int32), ds)
        hn_clean = np.where((hn["hn_pre_num"] >= 100.0) & (sub["listed_days"].to_numpy(np.float32) >= 120.0), hn["hn_chg_pct"], np.nan)
        bt_df = _finalize_bt_df(sub, bun, hn_clean)
        bt_df = bt_df.sort_values(["tier", "sc_bt", "code6"], ascending=[False, False, True], kind="mergesort")
        bt_pass = [str(r.code6).zfill(6) for r in bt_df[bt_df["sc_bt"] >= 95.0].itertuples(index=False)]
        bt_map = {str(r.code6).zfill(6): float(r.sc_bt) for r in bt_df.itertuples(index=False)}

        d_sc = max((abs(float(lv_all[c]["score"]) - bt_map[c]) for c in bt_map), default=0.0)
        max_diff = max(max_diff, d_sc)
        assert set(lv_pass) == set(bt_pass) and d_sc < 1e-4, f"{ds} mismatch: lv={lv_pass[:5]} bt={bt_pass[:5]} d_sc={d_sc}"
        if ds == "2025-01-02":
            assert lv_pass[0] == "600988" and lv_pass[1] == "000975"
        elif ds == "2025-04-11":
            assert lv_pass.index("300432") < lv_pass.index("688343")
        elif ds == "2026-01-27":
            assert "688568" not in lv_pass and float(lv_all["688568"]["score"]) <= -1e8
        elif ds == "2026-11-11":
            assert lv_pass[0] == "688630"
        t1_s = f"{lv_pass[0]}({lv_all[lv_pass[0]]['name']} {lv_all[lv_pass[0]]['score']:.2f})" if lv_pass else "CASH"
        print(f"  {ds}: pass={len(lv_pass)}/{len(bt_pass)} | #1={t1_s} | max_diff={d_sc:.2e} | PASS")

    # 2026-12-08 live parity: compare S5_BT5U_HNVETO (live) vs direct S5 + BT5U/HNVETO on pre-L48
    lv08 = l41.score_day(env, "2026-12-08", apply_t1_open_filter=False, aux=aux, overlay_pq=ov_1208, l48_ctx=l48_ctx)
    pre08 = l41.score_day(env, "2026-12-08", apply_t1_open_filter=False, aux=aux, overlay_pq=ov_1208, apply_l48=False)
    pre_df = pd.DataFrame([{"code6": r["code"], "branch": r["branch"], "sc0": r["score"], "listed_days": r["breakdown"]["listed_days"]} for r in pre08["passed"]])
    bt08 = _bt_s5_bt5u_hnveto_from_df(pre_df, "2026-12-08")
    # Also compute S5 (before BT5U) and S5_BT5U_HNVETO (with delta brok check)
    lv08_map = {r["code"]: r for r in lv08["candidates"]}
    bt08_map = dict(zip(bt08["code6"], bt08["sc_bt"]))
    d08 = max(abs(float(lv08_map[c]["score"]) - bt08_map[c]) for c in bt08_map)
    max_diff = max(max_diff, d08)
    assert lv08['passed'][0]['code'] == '688795' and lv08['passed'][1]['code'] == '688257', f"unexpected top2: {[(x['code'], x['score']) for x in lv08['passed'][:3]]}"
    print(f"  2026-12-08: pass={len(lv08['passed'])} | #1={lv08['passed'][0]['code']}({lv08['passed'][0]['name']} {lv08['passed'][0]['score']:.2f}) | #2={lv08['passed'][1]['code']}({lv08['passed'][1]['name']} {lv08['passed'][1]['score']:.2f}) | max_diff={d08:.2e} | PARITY_PASS")
    assert d08 < 1e-4, f"2026-12-08 parity diff {d08}"
    rss = l41.rss_mb()
    print(f"[ALL 5 DATES PARITY OK] max_diff={max_diff:.2e} | peak_rss={rss:.1f} MB | elapsed={time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
