#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
fast_v22_shadow_today.py — 极简纯血版 V22.0 (Pure_V21_P2_SJ114_E4_Pos5) 只读影子总引擎
=========================================================================================
⛔ 安全红线：
  1. 严格只读，零修改现役 V20.0（6 大策略）及 `[7.5] 影子 V21.0` 判断；
  2. 严禁 `import yfinance`（D12），腾讯直连走 `ProxyHandler({})`，SQLite 强制 `?mode=ro`；
  3. 完整整合 09:25:05 统一决策流：
     - Base: V25.0 现役七策略底子（`20cm stack_c50_avg>=80` / `3to4 clean >=90 已剔除m4_4way_bl15` / `2to3 m2_pair_cold45_d15` / `high m1_causal_cold_drop40_t0` / `1to2` / `4to5` / `fangong`；`pry` 已于 2026-12-03 永久退役）
     - S6.2 [A2] 三进四对齐 S4.5 平槛 >= 90（已拆 RD049 五档升门槛与 P2 pos750 < 0.50 挽救分支；RD049 仅保留作宏观状态播报）
     - Pos5 (Empty Fill): 全 V21 空仓（含无 Tier1/A档条件单预约占槽）时，用 `fast_4to5_today` (RD048 SJ114, 默认114, 代码级硬锁 >=110) 补位
  4. 顺位表采用独立常量字典 `V22_PRIORITY_CONFIG`，便于后续 P5 撞车排序终审一键同步。
  5. 支持 `--premarket`、默认 09:25 实时、`--verify-parity` 历史零偏差单测，只读写入 `shadow_v22_ledger.jsonl`。
"""
import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import csv
import datetime
import glob
import json
import pickle
import re
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 violation: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM_DIR}/data"
SCRIPTS_DIR = f"{SIM_DIR}/scripts"

if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import fast_shadow_4piece_today as sh21
import fast_rd049_regime_today as rd49
import fast_4to5_today as f45

assert "yfinance" not in sys.modules, "D12 violation after imports"

from astock_mac.shadow_config import (  # noqa: E402
    BACKFILL_WHITELIST_STRATEGIES,
    LEDGER_V22_JSONL,
    PARITY_OUT_DIR,
    PARITY_REPORT_JSON,
    STRATEGY_SHORT_NAMES,
    V22_5Y_STATS,
    V22_PRIORITY_CONFIG,
    _arbitrate_v22,
    eval_pry_v22_gate,
)
_CSRC_IND_CACHE: Optional[dict[str, str]] = None
_THS_LATEST_CONCEPT_CACHE: Optional[dict[str, tuple[str, str]]] = None


# ---------------------------------------------------------------------------
# Gap 2 Reusable Helpers: pos750 < 0.50 & pry panic climax rescue
# ---------------------------------------------------------------------------


from astock_mac.shadow_evaluators import (  # noqa: E402
    eval_20cm_shadow,
    eval_2to3_shadow,
    eval_3to4_shadow,
    eval_high_dragon_shadow,
)
from astock_mac.shadow_cards import (  # noqa: E402
    _build_order_spec,
    _build_top3_cards,
    _clean_no_hyphen,
    _evaluate_backfill_verdict,
    _load_csrc_ind_map,
    _load_ths_recent_concepts,
    _query_zt_tape_latest_concept,
    _resolve_prices,
    _resolve_stock_concept,
    _round_zt_px,
    format_v22_compact_card,
    format_v22_top3_operation_cards,
    write_idempotent_v22_ledger,
)
from astock_mac.shadow_parity import (  # noqa: E402
    _infer_strategy_from_ssot_or_ledger,
    _lazy_load_v22_assets,
    run_hold_router,
    run_verify_parity,
)


def _fetch_tencent_qfq_30d(c6: str) -> list[dict[str, Any]]:
    sym = f"{'sh' if c6.startswith(('6', '9')) else 'sz'}{c6}"
    url = f"https://web.ifzq.gtimg.cn/appstock/app/newfqkline/get?param={sym},day,,,35,qfq"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=2.0) as resp:
            raw = resp.read().decode("utf-8", "ignore")
        js = json.loads(raw)
        rows = (((js.get("data") or {}).get(sym) or {}).get("qfqday")) or (((js.get("data") or {}).get(sym) or {}).get("day")) or []
        out = []
        for r in rows:
            if len(r) >= 5:
                out.append({
                    "dt": str(r[0])[:10],
                    "high": float(r[3]),
                    "low": float(r[4]),
                    "close": float(r[2]),
                })
        return out
    except Exception as exc_qfq:
        print(f"[WARN_TENCENT_QFQ_30D] {c6}: {type(exc_qfq).__name__}:{exc_qfq}", file=sys.stderr)
        return []


def compute_pos750_t1(
    codes: list[str],
    sig_date: str,
    allow_tencent_splice: bool = True,
    include_delisted: bool = False,
) -> dict[str, float]:
    """
    精准计算截至 T-1 收盘（`<= sig_date`）的近 3 年（750 交易日）前复权价格区间位置 `L3_pos_750d_t1`。
    基于 `a_daily.parquet` + 可选退市表 + 腾讯近 35 日增量拼接（零 yfinance，D12）。
    """
    uniq = sorted({str(c).zfill(6) for c in codes if c})
    if not uniq:
        return {}
    tkrs = [f"{c}.SH" if c.startswith("6") else f"{c}.SZ" for c in uniq]
    end_d = datetime.date.fromisoformat(sig_date)
    cols = ["date", "ticker", "high", "low", "close", "adj_close"]

    parts = [
        ds.dataset(f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet", format="parquet")
        .scanner(columns=cols, filter=(ds.field("ticker").isin(tkrs)) & (ds.field("date") <= ds.scalar(end_d)))
        .to_table()
        .to_pandas()
    ]
    if include_delisted:
        dl_p = f"{DATA_DIR}/cn_hk_price_db/a_delisted_daily.parquet"
        if os.path.exists(dl_p):
            dp = (
                ds.dataset(dl_p, format="parquet")
                .scanner(columns=cols, filter=(ds.field("ticker").isin(tkrs)) & (ds.field("date") <= ds.scalar(end_d)))
                .to_table()
                .to_pandas()
            )
            if not dp.empty:
                dp["dl"] = 1
                parts[0]["dl"] = 0
                parts.append(dp)

    df = pd.concat(parts, ignore_index=True)
    if df.empty:
        return {c: float("nan") for c in uniq}
    df["c6"] = df["ticker"].astype(str).str[:6].str.zfill(6)
    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    sort_cols = ["c6", "dt", "dl"] if "dl" in df.columns else ["c6", "dt"]
    df = df[df["close"] > 0].sort_values(sort_cols).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)

    out: dict[str, float] = {}
    for c6 in uniq:
        g = df[df["c6"] == c6].tail(750)
        if g.empty:
            out[c6] = float("nan")
            continue
        sc = g["adj_close"].to_numpy(float) / g["close"].to_numpy(float)
        ah = (g["high"].to_numpy(float) * sc).tolist()
        al = (g["low"].to_numpy(float) * sc).tolist()
        ac = g["adj_close"].to_numpy(float).tolist()
        dts_g = g["dt"].tolist()
        last_dt = dts_g[-1]

        # 若 parquet 尚未同步到 sig_date，用腾讯近 35 日日线连续拼接补齐
        if allow_tencent_splice and last_dt < sig_date:
            kl = _fetch_tencent_qfq_30d(c6)
            kl_new = [x for x in kl if last_dt < x["dt"] <= sig_date]
            if kl_new:
                ratio_k = 1.0
                same_last = [x for x in kl if x["dt"] == last_dt]
                if same_last and same_last[0]["close"] > 0:
                    ratio_k = ac[-1] / float(same_last[0]["close"])
                for x in kl_new:
                    ah.append(float(x["high"]) * ratio_k)
                    al.append(float(x["low"]) * ratio_k)
                    ac.append(float(x["close"]) * ratio_k)
                ah, al, ac = ah[-750:], al[-750:], ac[-750:]

        if len(ac) < 120:
            out[c6] = float("nan")
            continue
        hi_v = max(ah)
        lo_v = min(al)
        out[c6] = float(np.clip((ac[-1] - lo_v) / (hi_v - lo_v), 0.0, 1.0)) if hi_v > lo_v else float("nan")
    return out


# eval_pry_v22_gate & _arbitrate_v22 imported from astock_mac.shadow_config above.


def run_v22_shadow(args, return_details: bool = False) -> dict[str, Any]:
    t0 = time.time()
    thr_45 = f45.validate_4to5_threshold(getattr(args, "threshold", f45.DEFAULT_4TO5_THRESHOLD))

    from live_3to4_v40_engine import score_single_3to4_v40_row
    from fast_2to3_today import evaluate_2to3_candidate
    from fast_1to2_today import evaluate_1to2_v19_df
    from fast_20cm_deepopen_today import evaluate_20cm_candidates
    assert "yfinance" not in sys.modules, "D12 violation"

    def _load_cache(fname: str) -> dict[str, Any]:
        p = f"{DATA_DIR}/{fname}"
        if not os.path.exists(p):
            return {"candidates": []}
        with open(p, encoding="utf-8") as f:
            return json.load(f)

    c1 = _load_cache("1to2_premarket_cache.json")
    c3 = _load_cache("3to4_premarket_cache.json")
    ch = _load_cache("high_dragon_premarket_cache.json")
    c23 = _load_cache("2to3_premarket_cache.json")
    c45_raw = _load_cache("4to5_premarket_cache.json")

    d1_str = c1.get("d1_date", "")
    d3_str = c3.get("d3_date", "")
    dhd_str = ch.get("as_of_d1", "")
    d23_str = c23.get("data_as_of_date") or c23.get("sig_date", "")
    d45_str = c45_raw.get("sig_date", "")
    all_dates = [d1_str, d3_str, dhd_str, d23_str, d45_str]
    dates_nonempty = [d for d in all_dates if d]
    all_aligned = bool(d1_str and len(set(all_dates)) == 1)

    if getattr(args, "strict", False):
        assert not c1.get("used_ths_plate_fallback", False), (
            "[S15真源阻断] 1to2_premarket_cache 仍为同花顺临时兜底，开盘啦官方题材未落地，阻断出表！"
        )
        assert all_aligned, (
            f"[S15基准日硬断言阻断] 五大现役盘前缓存基准日不一致或为空: 1to2={d1_str}, 3to4={d3_str}, "
            f"hd={dhd_str}, 2to3={d23_str}, 4to5={d45_str}，请先运行 rd_master_trading_data_sync.py 全量同步"
        )
    assert dates_nonempty, "[ERR] 五大现役盘前缓存全部缺失或基准日为空"

    sig_date = max(dates_nonempty)
    # s_20cm_deepopen 已在 S6.0 退役，不再由 rd_master_trading_data_sync 重建；仅当日恰好同日才读取，否则置空防旧缓存污染
    c20_raw = _load_cache("20cm_deepopen_premarket_cache.json")
    d20_raw = c20_raw.get("sig_date", "")
    c20 = c20_raw if (d20_raw and d20_raw == sig_date) else {"candidates": []}
    d20_str = d20_raw if (d20_raw and d20_raw == sig_date) else ""

    from cn_trading_calendar import next_cn_trading_day as _next_cn_td
    buy_date = c3.get("buy_date") or c23.get("buy_date") or c45_raw.get("buy_date") or _next_cn_td(sig_date)

    # Load V21 causal models + T-1 snapshot + RD049 regime
    causal = sh21.build_or_load_causal_cache(force_refresh=args.refresh_cache)
    st_set = sh21._load_st_set()

    shadow_cands = []
    pre_lock_map: dict[str, float] = {}
    for x in c20.get("candidates", []):
        shadow_cands.append(x["code"])
        if x.get("lock_pct") is not None:
            pre_lock_map[str(x["code"]).zfill(6)] = float(x["lock_pct"])
    for x in c3.get("candidates", []):
        shadow_cands.append(x["code"])
        if x.get("lock_top10") is not None:
            pre_lock_map[str(x["code"]).zfill(6)] = float(x["lock_top10"])
    for x in c23.get("candidates", []):
        shadow_cands.append(x["code"])
        if x.get("lock_top10") is not None:
            pre_lock_map[str(x["code"]).zfill(6)] = float(x["lock_top10"])
    for x in ch.get("candidates", []):
        shadow_cands.append(x["code"])

    t1_snap = sh21.build_or_load_t1_cache(sig_date, buy_date, shadow_cands, causal["refs"], st_set, pre_lock_map, force_refresh=args.refresh_cache)
    mkt_f = t1_snap["mkt"]
    stocks_f = t1_snap["stocks"]
    yest_10cm_zt = int(round(float(mkt_f.get("mkt10_zt_est_t1", c20.get("mkt10_zt_cnt", 50)))))

    cands3 = c3.get("candidates", [])
    c45 = f45.enrich_4to5_cache_if_needed(c45_raw)

    # Mock-open map
    cache_pre_map = {}
    for lst, key_c, key_p in [
        (ch.get("candidates", []), "code", "close_d1"),
        (c3.get("candidates", []), "code", "px_d3"),
        (c23.get("candidates", []), "code", "prev_close"),
        (c1.get("candidates", []), "c6", "pre_c"),
        (c20.get("candidates", []), "code", "prev_close"),
        (c45.get("candidates", []), "code", "px_d4"),
    ]:
        for x in lst:
            if x.get(key_p):
                cache_pre_map[str(x[key_c]).zfill(6)] = float(x[key_p])

    mock_map = {}
    if args.mock_open:
        for pair in args.mock_open.split(","):
            if "=" in pair:
                km, vm = pair.split("=", 1)
                mock_map[km.strip().zfill(6)] = float(vm.strip())

    fetch_list = []
    all20_fetch_list = []
    if (not args.premarket) or bool(mock_map):
        for x in c1.get("candidates", []):
            fetch_list.append(("sh" if x["c6"].startswith("6") else "sz") + x["c6"])
        for x in c3.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
            for fc in x.get("plate_fb_codes", []) + x.get("plate_zt_codes", []):
                fetch_list.append(("sh" if fc.startswith("6") else "sz") + fc)
        for x in ch.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
        for x in c23.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
        for x in c20.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
            for pc in stocks_f.get(x["code"], {}).get("_peers_10_on_sig", []):
                fetch_list.append(("sh" if pc.startswith("6") else "sz") + pc)
            for pc in x.get("peer_codes", []):
                pc6 = str(pc).zfill(6)
                fetch_list.append(("sh" if pc6.startswith("6") else "sz") + pc6)
        for x in c45.get("candidates", []):
            fetch_list.append(("sh" if x["code"].startswith("6") else "sz") + x["code"])
        if not c1.get("fb20_cln_blocked_by_16", False):
            for x in c1.get("fb20_cln_pool", []):
                fetch_list.append(("sh" if x["c6"].startswith("6") else "sz") + x["c6"])
        if (not args.premarket) and (not c20.get("halt_ge16", False)) and c20.get("candidates"):
            all20_c = [str(it[0]).zfill(6) for it in c20.get("all_20cm_codes", [])]
            if all20_c:
                all20_fetch_list = [("sh" if mc.startswith("6") else "sz") + mc for mc in all20_c]

    # Run RD049, pos750, and Tencent quote batches concurrently
    q = {}
    all20_q_map = None
    with ThreadPoolExecutor(max_workers=4) as ex:
        fut_rd49 = ex.submit(rd49.compute_rd049_regime, sig_date=sig_date, buy_date=buy_date, premarket=args.premarket, allow_net=True)
        fut_pos750 = ex.submit(compute_pos750_t1, [r["code"] for r in cands3], sig_date, True)
        fut_q = ex.submit(sh21.fetch_qq, fetch_list) if (not args.premarket and fetch_list) else None
        fut_all20 = ex.submit(sh21.fetch_qq, all20_fetch_list) if all20_fetch_list else None
        reg_v22 = fut_rd49.result()
        pos750_map = fut_pos750.result()
        if fut_q is not None:
            q = fut_q.result()
        if fut_all20 is not None:
            all20_q_map = fut_all20.result()

    light_5 = reg_v22["light_5"]
    dt_cnt_t1 = float(reg_v22["dt_cnt_t1"])
    # [A2] S6.2 对齐 S4.5 平槛 >=90 (已拆RD049+P2)
    min_34_rd049 = 90.0
    af03_req = False

    if (not args.premarket) or bool(mock_map):
        for c6m, opv in mock_map.items():
            pre_m = float(q.get(c6m, {}).get("pre") or cache_pre_map.get(c6m) or 10.0)
            op_m = round(pre_m * (1.0 + opv), 2)
            lim_m = 1.20 if c6m.startswith(("30", "688", "689")) else 1.10
            zt_m = float(np.floor(pre_m * lim_m * 100.0 + 0.5) / 100.0)
            q[c6m] = {
                **q.get(c6m, {}),
                "name": q.get(c6m, {}).get("name", c6m),
                "pre": pre_m, "open": op_m, "cur": op_m, "hi": op_m, "lo": op_m,
                "b1": 0.0, "s1": 0.0, "opct": opv, "cpct": opv,
                "zt": zt_m, "is_yizi": bool(op_m >= zt_m - 0.005), "q_dt": "9999-12-31",
            }

    v22_diffs: list[dict[str, Any]] = []

    # 1. 高标首阴 + 2. 三进四 (委托至 astock_mac.shadow_evaluators)
    s_high_cb_state, hd_eval, hd_v21 = eval_high_dragon_shadow(
        ch, q, causal, args, mock_map, dhd_str, yest_10cm_zt, v22_diffs,
    )
    t34_eval, t34_v21, t34_v22 = eval_3to4_shadow(
        c3, cands3, q, args, mock_map, d3_str, pos750_map,
        min_34_rd049, af03_req, light_5, V22_PRIORITY_CONFIG["p2_pos750_cut"],
        score_single_3to4_v40_row, v22_diffs,
    )

    # 3. 一进二 (V20原版)
    df1, meta1 = evaluate_1to2_v19_df(c1, q, mock_map=mock_map)
    p_12 = (
        df1[df1["passed_base"]].sort_values(["rank_sv", "tot_v18", "c6"], ascending=[False, False, True]).to_dict("records")
        if not df1.empty
        else []
    )

    # 4. 超跌撬板 (2026-12-03 永久退役: N/DOF=0.44, >=160斜率倒挂, 剥离后 V25 OOS 0.00% 损耗)
    pry_cands = []
    need_pry_mkt = []
    zt_open_cnt = 0
    valid_mkt_cnt = 0
    pry_ok_v22 = False
    pry_gate_reason = "已退役(2026/12/03 RETIRED)"
    pry_eval, p_pry_v21, p_pry_v22 = [], [], []

    # 5. 二进三 + 6. 20cm (委托至 astock_mac.shadow_evaluators)
    e23_eval, p23_v21, p23_96, s5_2to3_rank1_res = eval_2to3_shadow(
        c23, q, causal, mkt_f, stocks_f, args, mock_map, d23_str,
        yest_10cm_zt, sig_date, evaluate_2to3_candidate, v22_diffs,
    )
    meta20, c20_v22_eval, p20_v21, p20_obs = eval_20cm_shadow(
        c20, q, all20_q_map, causal, mkt_f, stocks_f, args, mock_map, d20_str,
        yest_10cm_zt, evaluate_20cm_candidates, v22_diffs,
    )

    # 7. 四进五 (RD048 SJ114 @ Pos5 Empty Fill)
    q_for_45 = {c6: {**v, "cur": v.get("cur", 0.0), "high": v.get("hi", 0.0), "low": v.get("lo", 0.0), "pre_c": v.get("pre", 0.0), "open_pct": v.get("opct", 0.0)} for c6, v in q.items()}
    eval45 = f45.evaluate_4to5_candidates(c45, q_map=q_for_45, threshold=thr_45, premarket=args.premarket, mock_map=mock_map)
    p_45 = eval45["passed"]

    v21_pick_str, v21_pick_obj = _arbitrate_v22(t34_v21, hd_v21, p_pry_v21, p23_v21, p_12, p20_v21, [])
    v22_pick_str, v22_pick_obj = _arbitrate_v22(t34_v22, hd_v21, p_pry_v22, p23_v21, p_12, p20_v21, p_45)
    top3_cards = _build_top3_cards(
        p_34=t34_v22,
        p_hd=hd_v21,
        p_pry=p_pry_v22,
        p_23=p23_v21,
        p_12=p_12,
        p_20=p20_v21,
        p_45=p_45,
        q=q,
        cache_pre_map=cache_pre_map,
        sig_date=sig_date,
        c1_cands=c1.get("candidates", []),
        c3_cands=c3.get("candidates", []),
        ch_cands=ch.get("candidates", []),
        cpry_cands=[],
        c23_cands=c23.get("candidates", []),
        c20_cands=c20.get("candidates", []),
        c45_cands=c45.get("candidates", []),
    )

    for ev4 in eval45["evaluated"]:
        if ev4["passed"]:
            if v22_pick_obj is not None and v22_pick_obj.get("strategy") == "4to5" and v22_pick_obj.get("code") == str(ev4["code"]).zfill(6):
                v22_diffs.append({"strategy": "4to5", "code": ev4["code"], "name": ev4["name"], "type": "S6.0四进五胜出", "v20_score": (v21_pick_obj["strategy"] if v21_pick_obj else "空仓"), "shadow_score": ev4["score"], "reason": f"四进五得{ev4['score']}分>={thr_45}且优先于一进二"})
            elif v22_pick_obj is not None:
                v22_diffs.append({"strategy": "4to5", "code": ev4["code"], "name": ev4["name"], "type": "核心顺位让行", "v20_score": "不上实盘", "shadow_score": ev4["score"], "reason": f"四进五过线但今日已有更高顺位({v22_pick_obj['strategy']})占槽"})
        elif ev4["score"] < -500 or args.premarket:
            v22_diffs.append({"strategy": "4to5", "code": ev4["code"], "name": ev4["name"], "type": "4to5预检", "v20_score": "无", "shadow_score": ev4["score"], "reason": f"状态={ev4['gate_status']}"})

    is_same_v21_v22 = (
        (v21_pick_obj is None and v22_pick_obj is None)
        or (v21_pick_obj is not None and v22_pick_obj is not None and v21_pick_obj["strategy"] == v22_pick_obj["strategy"] and v21_pick_obj["code"] == v22_pick_obj["code"])
    )

    elapsed = round(time.time() - t0, 3)
    res_out = {
        "date": buy_date,
        "sig_date": sig_date,
        "mode": "premarket" if args.premarket else "0925_live",
        "mode_label": "盘前备战" if args.premarket else "09:25 实时对照",
        "run_ts": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": elapsed,
        "version": V22_PRIORITY_CONFIG["version"],
        "rd049": {
            "light_5": light_5,
            "X_score": reg_v22["X_score"],
            "Y_score": reg_v22["Y_score"],
            "zt_cnt_t1": int(reg_v22["zt_cnt_t1"]),
            "mkt10_zt_cnt_t1": int(reg_v22["mkt10_zt_cnt_t1"]),
            "dt_cnt_t1": int(dt_cnt_t1),
            "min_34_score": 90,
            "af03_req": False,
            "s62_gate_note": "S6.2 平槛 >=90 (已拆RD049+P2)",
        },
        "s3to4_gate_note": "S6.2 平槛 >=90 (已拆RD049+P2)",
        "pry_gate": pry_gate_reason,
        "v21_pick": v21_pick_str,
        "v22_pick": v22_pick_str,
        "v21_pick_obj": v21_pick_obj,
        "v22_pick_obj": v22_pick_obj,
        "top3_cards": top3_cards,
        "is_same_vs_v21": is_same_v21_v22,
        "v22_diffs": v22_diffs,
        "s_high_cb_state": s_high_cb_state,
        "s5_2to3_rank1": s5_2to3_rank1_res,
        "cand_4to5": eval45["evaluated"],
        "pos750_3to4": {k: (round(v, 4) if np.isfinite(v) else None) for k, v in pos750_map.items()},
        "obs_20cm_76_79": [
            {"code": str(r["code"]).zfill(6), "name": str(r["name"]), "score": int(r.get("score_thm_gate", r["score"])), "base_score": int(r["score"]), "s20_theme_delta": int(r.get("s20_theme_delta", 0)), "open_pct": round(float(r["open_pct"]), 5)}
            for r in p20_obs
        ],
        "high_wr_2to3_96": [
            {"code": str(r["code"]).zfill(6), "name": str(r["name"]), "score": int(r["score"]), "open_pct": round(float(r["open_pct"]), 5), "plate": str(r.get("plate", ""))}
            for r in p23_96
        ],
    }
    if return_details:
        res_out["_details"] = {
            "c1": c1, "c3": c3, "ch": ch, "cpry": {"candidates": []}, "c23": c23, "c20": c20, "c45": c45,
            "dates_map": {"1to2": d1_str, "3to4": d3_str, "high": dhd_str, "pry": "", "2to3": d23_str, "20cm": d20_str, "4to5": d45_str},
            "all_aligned": all_aligned,
            "q": q,
            "yest_10cm_zt": yest_10cm_zt,
            "hd_eval": hd_eval,
            "s_high_cb_state": s_high_cb_state,
            "t34_eval": t34_eval,
            "df1": df1, "meta1": meta1, "p_12": p_12,
            "pry_eval": pry_eval, "p_pry_v22": p_pry_v22, "pry_ok_v22": pry_ok_v22,
            "need_pry_mkt": bool(need_pry_mkt), "zt_open_cnt": zt_open_cnt, "valid_mkt_cnt": valid_mkt_cnt,
            "e23_eval": e23_eval, "p23_v21": p23_v21, "p23_96": p23_96, "s5_2to3_rank1": s5_2to3_rank1_res,
            "c20_v22_eval": c20_v22_eval, "p20_v21": p20_v21, "p20_obs": p20_obs, "meta20": meta20,
            "eval45": eval45, "p_45": p_45, "thr_45": thr_45,
        }
    return res_out


def main() -> int:
    ap = argparse.ArgumentParser(description="极简纯血版 V22.0 (Pure_V21_P2_SJ114_E4_Pos5) 实盘总引擎")
    ap.add_argument("--premarket", action="store_true", help="盘前备战模式")
    ap.add_argument("--strict", action="store_true", help="强校6大盘前缓存同日且禁止 used_ths_plate_fallback")
    ap.add_argument("--dry-run", action="store_true", help="只打印与校验，不写入保存影子台账")
    ap.add_argument("--json-only", action="store_true", help="仅输出机器可读 JSON")
    ap.add_argument("--refresh-cache", action="store_true", help="强制刷新因果模型与T-1特征缓存")
    ap.add_argument("--verify-parity", "--self-test", dest="verify_parity", action="store_true", help="执行 30日+2026 全部差异日零偏差历史对账与门槛硬锁单测")
    ap.add_argument("--threshold", type=int, default=f45.DEFAULT_4TO5_THRESHOLD, help="4to5 入围门槛（默认 114，代码级硬锁 >=110）")
    ap.add_argument("--mock-open", type=str, default="", help="测试用模拟竞价涨跌幅，如 '600814=0.045'")
    ap.add_argument("--hold", type=str, default="", help="统一持仓卖点核查入口：--hold CODE [--strategy s_3to4|s_high|s_2to3|s_1to2|s_20cm|s_4to5] (s_pry已退役)")
    ap.add_argument("--strategy", type=str, default="", help="配合 --hold 指定所属策略")
    ap.add_argument("--buy-date", type=str, default="", help="配合 --hold 指定买入日期 YYYY-MM-DD")
    ap.add_argument("--buy-px", type=float, default=0.0, help="配合 --hold 指定买入成交价")
    args = ap.parse_args()

    f45.validate_4to5_threshold(args.threshold)

    if args.hold:
        return run_hold_router(args.hold, strategy=args.strategy, buy_date=args.buy_date, buy_px=args.buy_px)

    if args.verify_parity:
        return run_verify_parity()

    res = run_v22_shadow(args)
    if not args.dry_run:
        write_idempotent_v22_ledger(res)

    if args.json_only:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(format_v22_compact_card(res))
        print(f"三进四口径: {res.get('s3to4_gate_note', 'S6.2 平槛 >=90 (已拆RD049+P2)')}")
        print("\n" + format_v22_top3_operation_cards(res))
    return 0


if __name__ == "__main__":
    main()
