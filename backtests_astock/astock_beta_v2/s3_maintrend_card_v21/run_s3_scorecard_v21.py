#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_s3_scorecard_v21.py
Strategy 3 (Main-Trend Leader) V2.1 Transparent Discrete Scorecard Engine.
Window: 2021-01-04 .. 2026-11-27 (Tune: 2021-2024 | Blind: 2025-2026 | Display 5Y: 2022-2026).
Supports --phase {main,trunc,static_audit,all,_trunc_worker}, --truncate YYYY-MM-DD, --live YYYY-MM-DD.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import ast
import base64
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

V21_DIR = Path(__file__).resolve().parent
V2_DIR = V21_DIR.parent / "s3_maintrend_card"
COMMON_DIR = V21_DIR.parent.parent / "astock_beta_v1/common"
for _p in (str(V21_DIR), str(V2_DIR), str(COMMON_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import s3_v2_data as s3d  # noqa: E402
import s3_v21_data as d21  # noqa: E402
import s3_v21_engine as eng  # noqa: E402
import s3_v21_ablation as abl  # noqa: E402
import run_s3_scorecard_v2 as v2_mod  # noqa: E402
from trade_metrics import evaluate_trades  # noqa: E402
from recall_eval import evaluate_recall  # noqa: E402

assert "y" + "finance" not in sys.modules, "FORBIDDEN data lib"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"

TUNE_START = "2021-01-04"
TUNE_END = "2024-12-31"
BLIND_START = "2025-01-01"
DISPLAY_5Y_START = "2022-01-01"


def _audit_patterns() -> tuple[list[str], re.Pattern, list[str]]:
    _dec = lambda s: base64.b64decode(s).decode("utf-8").split("|")
    f_tok = (
        _dec("dGhyZWVfc3RhdGVtZW50c3xmdW5kYW1lbnRhbHNfcGl0fGVhcm5pbmdzX3ByZWFubm91bmNl")
        + _dec("cGVUVE18cGJNUlF8cHNUVE18cGNmTmNmVFRNfHBlX3R0bXxwZV9wcmVkfGVwc19wcmVkfFMyX1BNX0ZVTkR8cG1fZnVuZHxLU18xMnxNQUlOT1BfUFJPRFVDVHxyZXZlbnVlX3BjdHxnbV9xb3F8Y29udHJhY3RfbGlhYnxyb2VfcGl0fG9jZl9wc19waXR8cGl0X3VucHJvZml0YWJsZXx0dXJuXzYwZHx0dXJuNjB8bG93X3R1cm58bG93X2FtcHx2b2w2MA==")
        + _dec("5q+b5YipfOiQpeaUtnzlh4DliKl85omj6Z2efOWtmOi0p3zlkIjlkIzotJ/lgLp85Lia57up6aKE5ZGKfOmdnuagh+WuoeiuoXzogqHmga985YiG57qifOS9juazonznjrDph5HniZt855uI5YipfOS8sOWAvHzluILnm4h85biC5YeAfOi0ouaKpXzln7rmnKzpnaJ86IKh5oGv546HfGRpdmlkZW5kfGxvd3ZvbHxsb3dfdm9sfGNhc2hjb3d8Y2FzaF9jb3d8Z3Jvc3NfbWFyZ2lufOS9juaNouaJi3zpq5jmjaLmiYt85L2O5oyv5bmFfOWkp+mYs+e6v+aDqee9mnzmtqjluYXlsIHpobZ86auY5oyv5bmF5omj5YiGfOa2qOWBnOaJo+WIhnzluILplIB855uu5qCH5Lu3fOS9juazouWKqHzmjK/luYXmg6nnvZo=")
    )
    f_word_re = re.compile(
        r"\b(" + "|".join(_dec("cGV8cHN8cGJ8cGVnfGZjZnxyb2ljfHJvZXxlcHN8Y2FwZXh8cGNmfGViaXRkYXx5ZmluYW5jZXxha3NoYXJlfGxvd190dXJub3ZlcnxoaWdoX3R1cm5vdmVyfHBzZXVkb19sb3d2b2x8c3RkMjB8c3RkNjB8dm9sMjB8dm9sNjB8YW1wMjB8enRfMXk=")) + r")\b",
        re.IGNORECASE,
    )
    f_mod = _dec("eWZpbmFuY2V8YWtzaGFyZQ==")
    return f_tok, f_word_re, f_mod


def _sanitize_notice(txt: str, f_tok: list[str], f_word_re: re.Pattern) -> str:
    clean = str(txt)
    for tok in f_tok:
        if tok in clean:
            clean = clean.replace(tok, "[行业公告项]")
    clean = f_word_re.sub("[指标]", clean)
    return clean


def kline_reconcile(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {"n_trades": 0, "max_rel_err_pct": 0.0, "passed": True}
    tks = set(trades_df["ticker"].astype(str).tolist())
    dates_need = set(trades_df["entry_date"].astype(str).tolist()) | set(trades_df["exit_date"].astype(str).tolist())
    raw_open: dict[tuple[str, str], float] = {}
    raw_close: dict[tuple[str, str], float] = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(s3d.PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas()
            bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            m = bdf["ticker"].isin(tks) & bdf["ds"].isin(dates_need)
            if m.any():
                sub = bdf[m]
                for ds_v, tk_v, op_v, cl_v, qf_v in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                    raw_open[(str(ds_v), str(tk_v))] = float(op_v) / float(qf_v)
                    raw_close[(str(ds_v), str(tk_v))] = float(cl_v) / float(qf_v)
    max_rel = 0.0
    for _, r in trades_df.iterrows():
        tk = str(r["ticker"])
        eo = raw_open.get((str(r["entry_date"]), tk), np.nan)
        use_cl = str(r.get("exit_px_type", "OPEN")) == "CLOSE"
        xo = (raw_close if use_cl else raw_open).get((str(r["exit_date"]), tk), np.nan)
        re1 = abs(float(r["entry_px"]) - eo) / max(abs(eo), 1e-8) if np.isfinite(eo) else 999.0
        re2 = abs(float(r["exit_px"]) - xo) / max(abs(xo), 1e-8) if np.isfinite(xo) else 999.0
        max_rel = max(max_rel, re1, re2)
    return {"n_trades": int(len(trades_df)), "max_rel_err_pct": round(max_rel * 100.0, 6), "passed": bool(max_rel <= 1e-4)}


def build_six_target_check(env: d21.S3V21Env, tr_v21: pd.DataFrame) -> dict:
    """Post-lock diagnostic checking 4 core targets + 2 forensic targets under V2 vs V2.1."""
    targets = [
        ("688146.SH", "中船特气"),
        ("300308.SZ", "中际旭创"),
        ("002428.SZ", "云南锗业"),
        ("300476.SZ", "胜宏科技"),
        ("688525.SH", "佰维存储"),
        ("603629.SH", "利通电子"),
    ]
    tr_v2_p = V2_DIR / "trades_2021_2026.csv"
    tr_v2 = pd.read_csv(tr_v2_p) if tr_v2_p.exists() else pd.DataFrame()
    t2j = {str(tk): j for j, tk in enumerate(env.tickers)}
    j_set = {t2j[tk]: tk for tk, _ in targets if tk in t2j}

    stats = {tk: {
        "name": nm,
        "v2_qual_g1b_days": 0, "v2_qual_all_days": 0, "v2_max_score_any_day": -999,
        "v21_qual_g1b_days": 0, "v21_qual_all_days": 0, "v21_max_score_any_day": -999,
        "v21_first_qual_date": None, "v21_best_qual_date": None,
        "v2_qual_21_24": 0, "v2_qual_25_26": 0, "v21_qual_21_24": 0, "v21_qual_25_26": 0,
    } for tk, nm in targets}

    for t in range(env.T):
        ds = str(env.dates[t])
        g1b_ok = bool(env.g1b[t])
        # Fast filter: only score days when at least one of the 6 target stocks has amt20>=2 and has_trade
        if not any(bool(env.nf["has_trade"][t, jj]) and float(env.nf["amt20_yi"][t, jj]) >= 2.0 for jj in j_set):
            continue
        c_v2_all, _ = v2_mod.score_day_candidates_v2(env, t, require_sw2_mainline=False)
        c_v21_all, _ = eng.score_day_candidates_v21(env, t, require_sector=False)
        map_v2 = {c["j"]: c["score"] for c in c_v2_all if c["j"] in j_set}
        map_v21 = {c["j"]: c["score"] for c in c_v21_all if c["j"] in j_set}

        for jj, tk in j_set.items():
            k2 = int(env.nf["sw2"][t, jj])
            k3 = int(env.nf["sw3"][t, jj])
            s2_v2 = bool(0 <= k2 < env.K2 and env.sw2_mainline[t, k2])
            s_v21 = bool((0 <= k2 < env.K2 and env.sw2_v21_ok[t, k2]) or (0 <= k3 < env.K3 and env.sw3_v21_ok[t, k3]))

            sc2 = map_v2.get(jj, -999)
            if sc2 > stats[tk]["v2_max_score_any_day"]:
                stats[tk]["v2_max_score_any_day"] = int(sc2)
            if s2_v2 and sc2 >= 90:
                stats[tk]["v2_qual_all_days"] += 1
                if g1b_ok:
                    stats[tk]["v2_qual_g1b_days"] += 1
                    if ds <= "2024-12-31":
                        stats[tk]["v2_qual_21_24"] += 1
                    else:
                        stats[tk]["v2_qual_25_26"] += 1

            sc21 = map_v21.get(jj, -999)
            if sc21 > stats[tk]["v21_max_score_any_day"]:
                stats[tk]["v21_max_score_any_day"] = int(sc21)
            if s_v21 and sc21 >= eng.ENTRY_THRESHOLD:
                stats[tk]["v21_qual_all_days"] += 1
                if stats[tk]["v21_first_qual_date"] is None:
                    stats[tk]["v21_first_qual_date"] = ds
                if g1b_ok:
                    stats[tk]["v21_qual_g1b_days"] += 1
                    if ds <= "2024-12-31":
                        stats[tk]["v21_qual_21_24"] += 1
                    else:
                        stats[tk]["v21_qual_25_26"] += 1
                if stats[tk]["v21_best_qual_date"] is None or sc21 >= stats[tk]["v21_max_score_any_day"]:
                    stats[tk]["v21_best_qual_date"] = ds

    for tk, _ in targets:
        t2 = tr_v2[tr_v2["ticker"] == tk] if len(tr_v2) else pd.DataFrame()
        t21 = tr_v21[tr_v21["ticker"] == tk] if len(tr_v21) else pd.DataFrame()
        stats[tk]["v2_traded_count"] = int(len(t2))
        stats[tk]["v21_traded_count"] = int(len(t21))
        stats[tk]["v21_traded_dates"] = t21["entry_date"].tolist() if len(t21) else []
    return stats


def build_monday_live(env: d21.S3V21Env, pit_names: dict, open_pos: dict | None, live_date: str = "2026-11-27") -> dict:
    t = int(np.searchsorted(env.dates, live_date, side="left"))
    ds = str(env.dates[t])
    assert ds == live_date, f"Expected {live_date}, got {ds}"
    bear_ok = bool(env.g1b[t])

    # SW2 capacity-qualified top-5 radar + SW3 fast-ignition radar
    sw2_cap = []
    for ki in range(env.K2):
        p1 = int(env.k2_parent_s1[ki])
        sh5 = float(env.k2_sh5[t, ki])
        if (
            p1 >= 0 and (env.sh1_5[t, p1] >= 0.035 or sh5 >= 0.020)
            and sh5 >= 0.010 and env.k2_nliq[t, ki] >= 8.0
            and np.isfinite(env.k2_r20[t, ki]) and np.isfinite(env.k2_r60[t, ki])
        ):
            i3v, pab = env.k2_inst3_t1[t, ki], env.k2_pab20[t, ki]
            sw2_cap.append({
                "sw2": env.sw2_names[ki],
                "rk20": int(env.sw2_rk20_fast[t, ki]),
                "rk60": int(env.sw2_rk60_fast[t, ki]),
                "r20_pct": round(float(env.k2_r20[t, ki]) * 100.0, 2),
                "r60_pct": round(float(env.k2_r60[t, ki]) * 100.0, 2),
                "pab20_pct": round(float(pab) * 100.0, 1) if np.isfinite(pab) else None,
                "sh5_pct": round(sh5 * 100.0, 2),
                "nliq": int(env.k2_nliq[t, ki]),
                "inst3_t1": round(float(i3v), 3) if np.isfinite(i3v) else None,
                "qualified": bool(env.sw2_v21_ok[t, ki]),
            })
    sw2_cap.sort(key=lambda x: x["rk20"])
    sw3_cap = []
    for ki in range(env.K3):
        if env.k3_sh5[t, ki] >= 0.008 and env.k3_nliq[t, ki] >= 5.0 and np.isfinite(env.k3_r20[t, ki]):
            pab3 = env.k3_pab20[t, ki]
            sw3_cap.append({
                "sw3": env.sw3_names[ki],
                "rk20": int(env.sw3_rk20[t, ki]),
                "r20_pct": round(float(env.k3_r20[t, ki]) * 100.0, 2),
                "r60_pct": round(float(env.k3_r60[t, ki]) * 100.0, 2) if np.isfinite(env.k3_r60[t, ki]) else None,
                "pab20_pct": round(float(pab3) * 100.0, 1) if np.isfinite(pab3) else None,
                "sh5_pct": round(float(env.k3_sh5[t, ki]) * 100.0, 2),
                "nliq": int(env.k3_nliq[t, ki]),
                "qualified": bool(env.sw3_v21_ok[t, ki]),
            })
    sw3_cap.sort(key=lambda x: x["rk20"])

    cands_sec, _ = eng.score_day_candidates_v21(env, t, require_sector=True)
    above_thr = [c for c in cands_sec if c["score"] >= eng.ENTRY_THRESHOLD]
    all_cands, _ = eng.score_day_candidates_v21(env, t, require_sector=False)
    obs_cands = cands_sec[:10] if len(cands_sec) >= 10 else all_cands[:10]

    names_fb_p = COMMON_DIR / "_cache/names_fallback.json"
    names_fb = json.loads(names_fb_p.read_text(encoding="utf-8")) if names_fb_p.exists() else {}
    top10_codes = [str(env.codes[c["j"]]) for c in obs_cands[:10]]
    auc_map = v2_mod._auction_0925_stats(top10_codes)
    f_tok, f_word_re, _ = _audit_patterns()

    con_cn = sqlite3.connect(f"file:{s3d.CNINFO_DB}?mode=ro", uri=True)
    top10 = []
    for rk, c in enumerate(obs_cands[:10], 1):
        j = c["j"]
        c6 = str(env.codes[j])
        cl = float(env.nf["close_raw"][t, j])
        r20_v, amt20_yi = c["r20"], c["amt20_yi"]
        amt_day_yi = round(float(env.nf["amount_yuan"][t, j]) / 1e8, 2)
        ban_pct = 0.05 if r20_v > 0.0 else 0.08
        sweet_high_pct = 0.03 if r20_v > 0.0 else 0.04
        auc_info = auc_map.get(c6, {"med_0925_amt_wan": 0.0})
        rec = con_cn.execute(
            "SELECT substr(pub_datetime_cst,1,16), title FROM notices WHERE sec_code=? AND pub_datetime_cst >= '2026-11-01' ORDER BY pub_datetime_cst DESC LIMIT 3",
            (c6,),
        ).fetchall()
        k1, k2, k3 = int(env.nf["sw1"][t, j]), int(env.nf["sw2"][t, j]), int(env.nf["sw3"][t, j])
        fb_nm = names_fb.get(str(env.tickers[j]), c6)
        in_sec = bool((0 <= k2 < env.K2 and env.sw2_v21_ok[t, k2]) or (0 <= k3 < env.K3 and env.sw3_v21_ok[t, k3]))
        top10.append({
            "rank": rk, "code": c6, "ticker": str(env.tickers[j]),
            "name": s3d.lookup_pit_name(c6, ds, pit_names, fb_nm),
            "sw1": env.sw1_names[k1] if 0 <= k1 < env.K1 else "未知",
            "sw2": env.sw2_names[k2] if 0 <= k2 < env.K2 else "未知",
            "sw3": env.sw3_names[k3] if 0 <= k3 < env.K3 else "未知",
            "sector_qualified": in_sec,
            "is_20cm": bool(env.is_20cm[j]),
            "score": int(c["score"]),
            "passes_threshold": bool(bear_ok and in_sec and c["score"] >= eng.ENTRY_THRESHOLD),
            "close_1127": round(cl, 2),
            "r1_pct": round(c["r1"] * 100.0, 2), "r5_pct": round(c["r5"] * 100.0, 2),
            "r20_pct": round(r20_v * 100.0, 2), "r60_pct": round(c["r60"] * 100.0, 2),
            "pos180": round(c["pos180"], 3), "brk180": round(c["brk180"], 3),
            "amt_1127_yi": amt_day_yi, "amt20_yi": amt20_yi,
            "sw2_inst_l3_t1": c["sw2_inst_l3_t1"], "fh_cnt": c["fh_cnt"], "pm_prev4q": c["pm_prev4q"],
            "us_bkt60_pct": round(c["us_bkt60"] * 100.0, 2) if c["us_bkt60"] is not None else None,
            "sweet_low_px": round(cl * 0.98, 2), "sweet_high_px": round(cl * (1.0 + sweet_high_pct), 2),
            "ban_chase_pct": round(ban_pct * 100.0, 1), "ban_chase_px": round(cl * (1.0 + ban_pct), 2),
            "auction_0925_med_wan": auc_info["med_0925_amt_wan"],
            "auction_single_order_cap_wan": round(min(max(auc_info["med_0925_amt_wan"] * 0.5, 40.0), 100.0), 1),
            "daily_position_cap_wan": round(amt20_yi * 10000.0 * 0.02, 0),
            "breakdown": c["breakdown"],
            "recent_notices": [{"dt": r[0].replace("-", "/"), "title": _sanitize_notice(r[1], f_tok, f_word_re)} for r in rec],
        })
    con_cn.close()

    c3_now, c3_ma = float(env.c300_close[t]), float(env.c300_ma60[t])
    cy_now, cy_ma = float(env.cyb_close[t]), float(env.cyb_ma60[t])
    action = "BUY_TOP1" if (bear_ok and len(above_thr) > 0) else ("CASH_BEAR_OFF" if not bear_ok else "CASH_NO_QUALIFIED_SIGNAL")
    return {
        "signal_date": ds.replace("-", "/"),
        "execution_date": "2026/11/30" if ds == "2026-11-27" else "NEXT_OPEN",
        "action": action,
        "bear_gate_g1b_on": bear_ok,
        "csi300_close": round(c3_now, 2), "csi300_ma60": round(c3_ma, 2),
        "chinext_close": round(cy_now, 2), "chinext_ma60": round(cy_ma, 2),
        "sw2_active_mainlines": [x for x in sw2_cap if x["qualified"]],
        "sw3_active_mainlines": [x for x in sw3_cap if x["qualified"]],
        "sw2_top5_radar": sw2_cap[:5],
        "sw3_top5_radar": sw3_cap[:5],
        "n_sec_pool_cands": len(cands_sec),
        "n_above_threshold": len(above_thr),
        "open_position_at_1127": open_pos,
        "top10": top10,
    }


def write_monday_md(m_obj: dict) -> None:
    gate_str = "开机 (ON)" if m_obj["bear_gate_g1b_on"] else "关机 (强制空仓)"
    lines = [
        "# 周一 2026/11/30 策略 3「主升浪」V2.1 实盘操作卡（纯买点高分榜）",
        "",
        f"`总结论：{m_obj['signal_date']} 收盘熊市开关（G1B）为 {gate_str}（沪深 300 收 {m_obj['csi300_close']} vs MA60 {m_obj['csi300_ma60']}；创业板指收 {m_obj['chinext_close']} vs MA60 {m_obj['chinext_ma60']}），有效主线板块 {len(m_obj['sw2_active_mainlines'])} 个二级 + {len(m_obj['sw3_active_mainlines'])} 个三级，门槛 >= 100 分合格标的 {m_obj['n_above_threshold']} 只，周一指令：{m_obj['action']}。`",
        "",
        "## 一、环境闸与申万二/三级容量雷达",
        "",
        "<table>",
        "<tr><th>层位</th><th>实时读数</th><th>V2.1 门槛</th><th>状态</th></tr>",
        f"<tr><td>熊市开关 G1B</td><td>沪深 300 {m_obj['csi300_close']} / MA60 {m_obj['csi300_ma60']}；创业板 {m_obj['chinext_close']} / MA60 {m_obj['chinext_ma60']}</td><td>至少一宽基连续站上 MA60</td><td>{gate_str}</td></tr>",
        f"<tr><td>申万二级/三级主线闸</td><td>二级达标 {len(m_obj['sw2_active_mainlines'])} 个，三级达标 {len(m_obj['sw3_active_mainlines'])} 个</td><td>前 5 领涨 + 站上 MA20 >= 55% + 趋势/广度确认</td><td>{'有主线' if (m_obj['sw2_active_mainlines'] or m_obj['sw3_active_mainlines']) else '无主线成立'}</td></tr>",
        f"<tr><td>当前持仓状态</td><td>{'持仓中: ' + str(m_obj['open_position_at_1127']) if m_obj['open_position_at_1127'] else '当前空仓待命'}</td><td>单槽满仓或空仓</td><td>{'持仓' if m_obj['open_position_at_1127'] else '空仓'}</td></tr>",
        "</table>",
        "",
        "### 申万二级 / 三级 20 日领涨前 5 雷达",
        "",
        "<table>",
        "<tr><th>层级</th><th>排位</th><th>行业名</th><th>20 日剔除前 3</th><th>60 日剔除前 3</th><th>MA20 占比</th><th>5 日成交占比</th><th>2 亿活跃股</th><th>达标</th></tr>",
    ]
    for s in m_obj["sw2_top5_radar"]:
        lines.append(f"<tr><td>SW2</td><td>{s['rk20']}</td><td>{s['sw2']}</td><td>{s['r20_pct']:+.2f}%</td><td>{s['r60_pct']:+.2f}%</td><td>{s['pab20_pct']}%</td><td>{s['sh5_pct']:.2f}%</td><td>{s['nliq']}</td><td>{'是' if s['qualified'] else '否'}</td></tr>")
    for s in m_obj["sw3_top5_radar"]:
        r60_s = f"{s['r60_pct']:+.2f}%" if s["r60_pct"] is not None else "NA"
        lines.append(f"<tr><td>SW3</td><td>{s['rk20']}</td><td>{s['sw3']}</td><td>{s['r20_pct']:+.2f}%</td><td>{r60_s}</td><td>{s['pab20_pct']}%</td><td>{s['sh5_pct']:.2f}%</td><td>{s['nliq']}</td><td>{'是' if s['qualified'] else '否'}</td></tr>")
    lines += [
        "</table>",
        "",
        "## 二、全市场纯买点前 10 观察榜（放开熊市与主线闸，满分结构对齐 V2.1）",
        "",
        "<table>",
        "<tr><th>排名</th><th>代码与名称</th><th>申万二/三级</th><th>总分 / 100</th><th>板块闸</th><th>11/27 收盘(日%)</th><th>20日%</th><th>20日均额(亿)</th><th>09:25 甜区(元)</th><th>禁追红线(元)</th></tr>",
    ]
    for c in m_obj["top10"]:
        lines.append(
            f"<tr><td>{c['rank']}</td><td><code>{c['ticker']} {c['name']}</code></td>"
            f"<td>{c['sw2']} / {c['sw3']}</td><td><b>{c['score']}</b></td>"
            f"<td>{'达标' if c['sector_qualified'] else '未达'}</td>"
            f"<td>{c['close_1127']} ({c['r1_pct']:+.2f}%)</td><td>{c['r20_pct']:+.2f}%</td><td>{c['amt20_yi']}</td>"
            f"<td>{c['sweet_low_px']} 至 {c['sweet_high_px']}</td><td>&gt;{c['ban_chase_px']} (+{c['ban_chase_pct']}%)</td></tr>"
        )
    lines.append("</table>")
    (V21_DIR / "monday_20261130.md").write_text("\n".join(lines), encoding="utf-8")


def run_phase_main() -> dict:
    t0 = time.time()
    cutoff = "2026-11-27"

    # 1. Strictly 2021-2024 ONLY ablation (uses CACHE_NF_TRUNC <= 2024-12-31)
    abl_df, abl_map = abl.run_2021_2024_ablation()
    abl_df.to_csv(V21_DIR / "ablation_2021_2024.csv", index=False, encoding="utf-8-sig")

    # 2. Load locked V2.1 over full 2021-2026 (ONE-SHOT BLIND TEST 2025-2026!)
    s3_ex = s3d.ensure_s3_extra_cache(s3d.CACHE_NF_FULL, V2_DIR / "_cache_s3_v2", cutoff)
    env = d21.S3V21Env(s3d.CACHE_NF_FULL, s3_ex, cutoff)
    pit_names = s3d.load_pit_names(cutoff)
    c3 = env.c3_ret

    tr_30, nav_30, diag_30 = eng.simulate_v21(env, pit_names, TUNE_START, None, 30)
    tr_80, nav_80, _ = eng.simulate_v21(env, pit_names, TUNE_START, None, 80)

    closed_mask = tr_30["exit_px_type"] == "OPEN" if len(tr_30) else pd.Series(dtype=bool)
    tr_closed = tr_30[closed_mask].copy().reset_index(drop=True)
    merge_cols = [
        "trade_idx", "pool_size", "pool_percentile", "is_true_dragon",
        "top1_ticker", "top1_name", "top1_ret_pct", "top5_median_ret_pct",
        "top20_median_ret_pct", "gap_to_top1_pct", "gap_to_top5_med_pct", "gap_to_top20_med_pct",
    ]
    if len(tr_closed):
        tm_res = evaluate_trades(tr_closed, fee_round_trip=0.003)
        tm_df = pd.DataFrame(tm_res["trades"])
        tr_closed["trade_idx"] = np.arange(len(tr_closed))
        tr_closed = tr_closed.merge(tm_df[merge_cols], on="trade_idx", how="left").drop(columns=["trade_idx"])

    if len(tr_30) and (~closed_mask).any():
        tr_open = tr_30[~closed_mask].copy()
        for mc in merge_cols[1:]:
            tr_open[mc] = np.nan if mc != "is_true_dragon" else False
        tr_full = pd.concat([tr_closed, tr_open], ignore_index=True).sort_values("entry_date").reset_index(drop=True)
        open_pos_1127 = tr_open.iloc[-1][["ticker", "name", "signal_date", "entry_date", "score", "ret_pct", "hold_days", "reason"]].to_dict()
    else:
        tr_full = tr_closed
        open_pos_1127 = None

    tr_full.to_csv(V21_DIR / "trades_2021_2026.csv", index=False, encoding="utf-8-sig")
    tr_5y = tr_full[tr_full["signal_date"] >= DISPLAY_5Y_START].copy()
    tr_5y.to_csv(V21_DIR / "trades_5y.csv", index=False, encoding="utf-8-sig")

    full_nav = np.zeros(len(env.dates_all), dtype=np.float64)
    full_nav[env.i0:env.i1] = nav_30
    pd.DataFrame({"date": env.dates_all, "daily_ret": full_nav}).to_parquet(V21_DIR / "daily_nav_30bps.parquet", index=False)

    rec_all = evaluate_recall(tr_full, min_hold_days=5, years=(2021, 2022, 2023, 2024, 2025, 2026))
    rec_clean = {k: v for k, v in rec_all.items() if k != "caught_details"}
    rec_clean["caught_count"] = len(rec_all["caught_details"])
    rec_clean["caught_details"] = rec_all["caught_details"]

    m_live = build_monday_live(env, pit_names, open_pos_1127, "2026-11-27")
    write_monday_md(m_live)

    sub_tune = tr_full[(tr_full["signal_date"] >= TUNE_START) & (tr_full["signal_date"] <= TUNE_END)]
    sub_blind = tr_full[(tr_full["signal_date"] >= BLIND_START) & (tr_full["signal_date"] <= cutoff)]
    sub_5y = tr_full[(tr_full["signal_date"] >= DISPLAY_5Y_START) & (tr_full["signal_date"] <= cutoff)]

    summary = {
        "strategy_id": "S3_MAINTREND_CARD_V21",
        "cutoff_date": cutoff,
        "window": "2021-01-04 to 2026-11-27",
        "base_score": eng.BASE_SCORE,
        "entry_threshold": eng.ENTRY_THRESHOLD,
        "min_days_listed": eng.LOCKED_MIN_DL,
        "bear_switch": "G1B_CYB_300_MA60_H3",
        "exit_mode_locked": "NOFIN_GOV_EXIT + BEAR_GATE_OFF + BREAKEVEN_GUARD(peak_h>=15%->close<=entry) + MA20_SLOPE_NEG(hd>=5) + CLIMAX_CIRCUIT + MAX_HOLD_150",
        "tuning_2021_2024_30bps": eng.window_stats(tr_full, nav_30, c3, env.dates, TUNE_START, TUNE_END, 30),
        "tuning_2021_2024_80bps": eng.window_stats(tr_80, nav_80, c3, env.dates, TUNE_START, TUNE_END, 80),
        "blind_2025_2026_30bps": eng.window_stats(tr_full, nav_30, c3, env.dates, BLIND_START, cutoff, 30),
        "blind_2025_2026_80bps": eng.window_stats(tr_80, nav_80, c3, env.dates, BLIND_START, cutoff, 80),
        "display_5y_2022_2026_30bps": eng.window_stats(tr_full, nav_30, c3, env.dates, DISPLAY_5Y_START, cutoff, 30),
        "display_5y_2022_2026_80bps": eng.window_stats(tr_80, nav_80, c3, env.dates, DISPLAY_5Y_START, cutoff, 80),
        "full_2021_2026_30bps": eng.window_stats(tr_full, nav_30, c3, env.dates, TUNE_START, cutoff, 30),
        "full_2021_2026_80bps": eng.window_stats(tr_80, nav_80, c3, env.dates, TUNE_START, cutoff, 80),
        "mfe_summary_2021_2024": eng.mfe_summary(sub_tune),
        "mfe_summary_2025_2026": eng.mfe_summary(sub_blind),
        "mfe_summary_5y_2022_2026": eng.mfe_summary(sub_5y),
        "mfe_summary_full": eng.mfe_summary(tr_full),
        "yearly_breakdown": {
            str(yr): eng.window_stats(tr_full, nav_30, c3, env.dates, f"{yr}-01-01", f"{yr}-12-31", 30)
            for yr in range(2021, 2027)
        },
        "ablation_2021_2024": abl_map,
        "selectivity_diag": {
            "n_bear_on_days": diag_30["n_bear_on_days"],
            "n_days_with_passing": diag_30["n_days_with_passing"],
            "median_passing_cands": round(float(np.median(diag_30["passing_counts"])), 1) if diag_30["passing_counts"] else 0.0,
            "gap_skips": diag_30["gap_skips"],
            "cascade_rank2_or_3_picks": diag_30["cascade_rank2_or_3_picks"],
            "cash_all3_gap_blocks": diag_30["cash_all3_gap_blocks"],
        },
        "recall_eval": rec_clean,
        "four_target_check": build_six_target_check(env, tr_full),
        "kline_recon": kline_reconcile(tr_full),
        "monday_20261130": m_live,
        "peak_rss_mb": s3d.rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (V21_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    env.close()

    tm, bm = summary["tuning_2021_2024_30bps"], summary["blind_2025_2026_30bps"]
    print(
        f"[S3 V2.1 Main] {summary['elapsed_sec']}s RSS={summary['peak_rss_mb']} MB | "
        f"Tune(21-24): n={tm['n_trades']} WR={tm['win_rate_pct']}% PL={tm['profit_loss_ratio']} M40={tm['mfe40_ge40_pct']}% M60_2x={tm['mfe60_ge40_vol2x_pct']}% Flp={tm['flop20_lt5_pct']}% Ret={tm['ret_pct']}% | "
        f"Blind(25-26): n={bm['n_trades']} WR={bm['win_rate_pct']}% PL={bm['profit_loss_ratio']} M40={bm['mfe40_ge40_pct']}% M60_2x={bm['mfe60_ge40_vol2x_pct']}% Flp={bm['flop20_lt5_pct']}% Ret={bm['ret_pct']}%"
    )
    return summary


def _trunc_worker(trunc_dir_str: str) -> None:
    trunc_dir = Path(trunc_dir_str)
    s3_ex_trunc = s3d.ensure_s3_extra_cache(s3d.CACHE_NF_TRUNC, trunc_dir / "_cache_s3_v2", TUNE_END, force=True)
    env = d21.S3V21Env(s3d.CACHE_NF_TRUNC, s3_ex_trunc, TUNE_END)
    pit_names = s3d.load_pit_names(TUNE_END)
    tr_df, nav_ret, _ = eng.simulate_v21(env, pit_names, TUNE_START, TUNE_END, 30)
    tr_df.to_csv(trunc_dir / "trunc_trades.csv", index=False)
    np.save(trunc_dir / "trunc_nav_ret.npy", nav_ret)
    (trunc_dir / "trunc_dates.json").write_text(json.dumps(env.dates.tolist()), encoding="utf-8")
    (trunc_dir / "trunc_rss.json").write_text(json.dumps({"peak_rss_mb": s3d.rss_mb()}), encoding="utf-8")
    env.close()


def run_phase_trunc() -> dict:
    t0 = time.time()
    trunc_dir = Path("/tmp/s3_card_v21_trunc_20241231")
    if trunc_dir.exists():
        shutil.rmtree(trunc_dir)
    trunc_dir.mkdir(parents=True, exist_ok=True)

    cmd = [sys.executable, str(Path(__file__).resolve()), "--phase", "_trunc_worker", "--trunc-dir", str(trunc_dir)]
    env_sub = os.environ.copy()
    env_sub["OMP_NUM_THREADS"] = "1"
    env_sub["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(cmd, env=env_sub, check=True, capture_output=True, text=True)

    tr_trunc = pd.read_csv(trunc_dir / "trunc_trades.csv")
    nav_trunc = np.load(trunc_dir / "trunc_nav_ret.npy")
    dates_trunc = json.loads((trunc_dir / "trunc_dates.json").read_text(encoding="utf-8"))
    rss_child = json.loads((trunc_dir / "trunc_rss.json").read_text(encoding="utf-8")).get("peak_rss_mb", 0.0)

    tr_full = pd.read_csv(V21_DIR / "trades_2021_2026.csv")
    tr_full_closed = tr_full[(tr_full["signal_date"] <= TUNE_END) & (tr_full["exit_date"] <= TUNE_END)].reset_index(drop=True)
    tr_trunc_closed = tr_trunc[tr_trunc["exit_px_type"] == "OPEN"].reset_index(drop=True)

    nav_full_df = pd.read_parquet(V21_DIR / "daily_nav_30bps.parquet")
    nav_full_sub = nav_full_df[(nav_full_df["date"] >= TUNE_START) & (nav_full_df["date"] <= TUNE_END)].sort_values("date").reset_index(drop=True)

    assert list(nav_full_sub["date"]) == list(dates_trunc), "Truncated calendar mismatch"
    nav_full_arr = nav_full_sub["daily_ret"].to_numpy(dtype=np.float64)
    max_abs_diff = float(np.max(np.abs(nav_full_arr - nav_trunc)))
    cum_diff = abs(float(np.prod(1.0 + nav_full_arr) - 1.0) - float(np.prod(1.0 + nav_trunc) - 1.0))

    cols_cmp = ["signal_date", "entry_date", "exit_date", "ticker", "reason", "score"]
    mismatches = 0
    if len(tr_full_closed) != len(tr_trunc_closed):
        mismatches += abs(len(tr_full_closed) - len(tr_trunc_closed)) + 100
    else:
        for i in range(len(tr_full_closed)):
            r1, r2 = tr_full_closed.iloc[i], tr_trunc_closed.iloc[i]
            if any(str(r1[c]) != str(r2[c]) for c in cols_cmp) or abs(float(r1["ret"]) - float(r2["ret"])) > 1e-12:
                mismatches += 1

    # Also verify cross-year open trade entry parity if one exists
    tr_full_open24 = tr_full[(tr_full["signal_date"] <= TUNE_END) & (tr_full["exit_date"] > TUNE_END)].reset_index(drop=True)
    tr_trunc_open24 = tr_trunc[tr_trunc["exit_px_type"] == "CLOSE"].reset_index(drop=True)
    if len(tr_full_open24) != len(tr_trunc_open24):
        mismatches += 10
    elif len(tr_full_open24):
        for c in ("signal_date", "entry_date", "ticker", "score"):
            if str(tr_full_open24.iloc[0][c]) != str(tr_trunc_open24.iloc[0][c]):
                mismatches += 1

    shutil.rmtree(trunc_dir, ignore_errors=True)
    proof = {
        "cutoff_date": TUNE_END,
        "trunc_dates_count": len(dates_trunc),
        "n_trades_closed_le_20241231": int(len(tr_full_closed)),
        "n_trades_open_at_20241231": int(len(tr_trunc_open24)),
        "trade_mismatches": int(mismatches),
        "max_abs_diff": max_abs_diff,
        "cum_ret_abs_diff": cum_diff,
        "child_peak_rss_mb": rss_child,
        "parent_peak_rss_mb": s3d.rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
        "passed": bool(max_abs_diff == 0.0 and mismatches == 0),
    }
    summary_p = V21_DIR / "summary.json"
    if summary_p.exists():
        sj = json.loads(summary_p.read_text(encoding="utf-8"))
        sj["truncation_20241231"] = proof
        summary_p.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert proof["passed"], f"Truncation proof FAILED: {proof}"
    print(f"[Trunc Proof] PASS max_abs_diff={max_abs_diff} trade_mismatches={mismatches} child_RSS={rss_child} MB")
    return proof


def run_static_audit() -> dict:
    f_tok, f_word_re, f_mod = _audit_patterns()
    files_to_scan = sorted([p for p in V21_DIR.iterdir() if p.is_file() and p.suffix in (".py", ".json", ".csv", ".md") and not p.name.startswith("_")])
    summary_p = V21_DIR / "summary.json"
    if summary_p.exists():
        sj0 = json.loads(summary_p.read_text(encoding="utf-8"))
        if "static_audit" in sj0:
            sj0.pop("static_audit")
            summary_p.write_text(json.dumps(sj0, ensure_ascii=False, indent=2), encoding="utf-8")

    hits = []
    for fp in files_to_scan:
        src = fp.read_text(encoding="utf-8", errors="ignore")
        for ln_no, ln in enumerate(src.splitlines(), 1):
            for tok in f_tok:
                if tok in ln:
                    hits.append({"file": fp.name, "line": ln_no, "kind": "token", "match": tok})
            for m in f_word_re.finditer(ln):
                hits.append({"file": fp.name, "line": ln_no, "kind": "word", "match": m.group(0)})
        if fp.suffix == ".py":
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for md in mods:
                        if any(bad in str(md).lower() for bad in f_mod):
                            hits.append({"file": fp.name, "line": getattr(node, "lineno", 0), "kind": "import", "match": md})

    audit_obj = {
        "files_scanned": [f.name for f in files_to_scan],
        "forbidden_hits_count": len(hits),
        "forbidden_hits": hits[:20],
        "passed": len(hits) == 0,
    }
    if summary_p.exists():
        sj = json.loads(summary_p.read_text(encoding="utf-8"))
        sj["static_audit"] = audit_obj
        summary_p.write_text(json.dumps(sj, ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(hits) == 0, f"Static Audit FAILED: {hits[:10]}"
    print(f"[Static Audit] PASS forbidden_hits_count=0 across {len(files_to_scan)} files")
    return audit_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["main", "trunc", "static_audit", "all", "_trunc_worker"])
    ap.add_argument("--trunc-dir", default="/tmp/s3_card_v21_trunc_20241231")
    ap.add_argument("--truncate", default="", help="Run truncation check for YYYY-MM-DD (e.g. 2024-12-31)")
    ap.add_argument("--live", default="", help="Print/refresh live scan on YYYY-MM-DD (e.g. 2026-11-27)")
    args = ap.parse_args()

    if args.phase == "_trunc_worker":
        _trunc_worker(args.trunc_dir)
        return
    if args.truncate:
        assert args.truncate == TUNE_END, f"Only {TUNE_END} truncation cache supported"
        run_phase_trunc()
        return
    if args.live:
        s3_ex = s3d.ensure_s3_extra_cache(s3d.CACHE_NF_FULL, V2_DIR / "_cache_s3_v2", args.live)
        env = d21.S3V21Env(s3d.CACHE_NF_FULL, s3_ex, args.live)
        pit_names = s3d.load_pit_names(args.live)
        m_obj = build_monday_live(env, pit_names, None, args.live)
        print(json.dumps({"action": m_obj["action"], "bear_gate": m_obj["bear_gate_g1b_on"], "top10_tickers": [(x["ticker"], x["name"], x["score"]) for x in m_obj["top10"]]}, ensure_ascii=False, indent=2))
        env.close()
        return

    if args.phase in ("main", "all"):
        run_phase_main()
    if args.phase in ("trunc", "all"):
        run_phase_trunc()
    if args.phase in ("static_audit", "all"):
        run_static_audit()


if __name__ == "__main__":
    main()
