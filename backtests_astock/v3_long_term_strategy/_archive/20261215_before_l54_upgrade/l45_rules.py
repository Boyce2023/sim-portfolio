#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l45_rules.py — Self-contained L4.5 (S3_C2_Rot: M1 + A1c + ROT_AvoidDead) rules module.

Zero yfinance (D12). Zero fwd_* columns. Zero fund_cnt_qoq. Zero backtest _cache dependencies.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
QMT_BRIDGE_DIR = ROOT / "sim-portfolio" / "qmt" / "qmt_bridge"

FROZEN_L45_SPEC: dict[str, Any] = {
    "strategy_version": "L4.5",
    "model_id": "S3_C2_Rot: L45_M1_A1c_ROT_AvoidDead",
    "m_mode": "m1_gate",
    "a_mode": "a1c_nonpol",
    "tier_mode": "a1c_then_rot",
    "m1_mk_t4": 60.0,
    "m1_mk_t2": 55.0,
    "m1_t4": 35.0,
    "m1_sw": 0.50,
    "a1_top_rk": 0.80,
    "w_op": 0.40,
    "w_zt": 0.30,
    "w_t4": 0.30,
    "rot_amp_min": 0.030,
    "rot_beta_min": 0.70,
    "top_k": 999,
}


def compute_stock_amp_beta(
    ac_ff: np.ndarray, ah: np.ndarray, al: np.ndarray, pac: np.ndarray,
    ht: np.ndarray, c3_r: np.ndarray, t: int, j: int,
) -> tuple[float, float]:
    """Causal 20-day intraday amplitude mean and CSI300 beta up to bar t."""
    if t < 25 or j < 0:
        return 0.04, 1.0
    lo = t - 19
    ac_s = ac_ff[lo : t + 1, j]
    ah_s = ah[lo : t + 1, j]
    al_s = al[lo : t + 1, j]
    pa_s = pac[lo : t + 1, j]
    ht_s = ht[lo : t + 1, j]
    valid = ht_s & np.isfinite(ac_s) & np.isfinite(pa_s) & (pa_s > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r20 = np.where(valid, ac_s / pa_s - 1.0, np.nan).astype(np.float32).astype(np.float64)
        a20 = np.where(
            valid & np.isfinite(ah_s) & np.isfinite(al_s),
            np.clip((ah_s - al_s) / pa_s, 0.0, 0.5),
            np.nan,
        ).astype(np.float32).astype(np.float64)
    m20 = c3_r[lo : t + 1]
    ok = np.isfinite(r20) & np.isfinite(a20)
    if int(ok.sum()) < 12:
        return 0.04, 1.0
    rv, av, mv = r20[ok], a20[ok], m20[ok]
    amp20 = float(np.mean(av))
    vm_var = float(np.var(mv))
    beta = float(np.cov(rv, mv)[0, 1] / vm_var) if vm_var > 1e-10 else 1.0
    return amp20, float(np.clip(beta, -2.0, 5.0))


def apply_m1_gate(
    branch: str, mkt_has_strong_t4: bool, row_sw2_t4: float, sw2_pct_r20: float, res_cnt: int,
    spec: dict[str, Any] = FROZEN_L45_SPEC,
) -> bool:
    """Return True if POL candidate should be blocked on a strong mainline day."""
    if branch != "POL" or not mkt_has_strong_t4:
        return False
    ok_pol = (
        (float(row_sw2_t4) >= float(spec["m1_t4"]))
        or (float(sw2_pct_r20) >= float(spec["m1_sw"]))
        or (int(res_cnt) >= 1)
    )
    return not ok_pol


def compute_non_dead(
    branch: str, amp20: float, beta_20d: float, spec: dict[str, Any] = FROZEN_L45_SPEC,
) -> int:
    """Return 0 if ROT candidate is low-volatility/low-beta dead water, else 1."""
    if branch != "ROT":
        return 1
    if float(amp20) < float(spec["rot_amp_min"]) or float(beta_20d) < float(spec["rot_beta_min"]):
        return 0
    return 1


def build_a1c_eod_ctx(env: dict[str, Any], t: int, sub_theme_ids: tuple[str, ...]) -> dict[str, Any]:
    """Pack T-day SW2/SUB_THEME memberships & T-day t4 ranks for T+1 09:25 A1c scoring."""
    sw2_list = [str(x) for x in env["sw2_list"]]
    unk_idx = sw2_list.index("未知") if "未知" in sw2_list else -1
    sw2_t4_sig = np.asarray(env["sw2_t4_zero"][t], dtype=np.float32)
    sub_t4_sig = np.asarray(env["sub_t4_zero"][t], dtype=np.float32)
    sw2_t4_rk = pd.Series(sw2_t4_sig).rank(pct=True, method="average").to_numpy(np.float32)
    sub_t4_rk = pd.Series(sub_t4_sig).rank(pct=True, method="average").to_numpy(np.float32)
    return {
        "schema": "l45_a1c_ctx_v1",
        "as_of_date": str(env["cal"][t]),
        "sw2_list": sw2_list,
        "unk_idx": unk_idx,
        "sw2_t4_rk": [float(x) for x in sw2_t4_rk],
        "sub_ids": list(sub_theme_ids),
        "sub_t4_rk": [float(x) for x in sub_t4_rk],
        "codes": [str(c) for c in env["codes"]],
        "sw2_idx": [int(x) for x in env["stock_sw2"][t]],
        "sub_mask": [int(x) for x in env["sub_mask"][t]],
        "is_20": [int(x >= 2) for x in env["board_id"]],
        "is_st": [int(bool(x)) for x in env["is_st"][t]],
        "names": [str(x or "") for x in env["names_last"]],
    }


def compute_a1c_0925_ranks(
    a1c_ctx: dict[str, Any], open_px: np.ndarray, prev_close: np.ndarray, valid_mask: np.ndarray,
    spec: dict[str, Any] = FROZEN_L45_SPEC,
) -> dict[str, Any]:
    """Compute exact L4.4/L4.5 T+1 09:25 composite percentile ranks across SW2 & SUB_THEME."""
    sw_p = np.asarray(a1c_ctx["sw2_idx"], dtype=np.int16)
    sub_mask_sig = np.asarray(a1c_ctx["sub_mask"], dtype=np.uint64)
    is_20 = np.asarray(a1c_ctx["is_20"], dtype=bool)
    K2 = len(a1c_ctx["sw2_list"])
    unk_k = int(a1c_ctx.get("unk_idx", -1))
    KS = len(a1c_ctx["sub_ids"])
    w_op, w_zt, w_t4 = float(spec["w_op"]), float(spec["w_zt"]), float(spec["w_t4"])

    valid = (
        np.asarray(valid_mask, dtype=bool)
        & np.isfinite(open_px) & (open_px > 0)
        & np.isfinite(prev_close) & (prev_close > 0)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(valid, open_px / prev_close - 1.0, 0.0).astype(np.float64)
        op_zt = valid & np.where(is_20, op_ret >= 0.195, op_ret >= 0.096)

    sw2_open_mean = np.zeros(K2, dtype=np.float32)
    sw2_open_zt = np.zeros(K2, dtype=np.float32)
    m_sw = valid & (sw_p >= 0) & (sw_p != unk_k)
    if m_sw.any():
        kv = sw_p[m_sw]
        cnt = np.bincount(kv, minlength=K2)
        sw2_open_mean = np.where(
            cnt >= 3,
            np.bincount(kv, weights=op_ret[m_sw], minlength=K2) / np.maximum(cnt, 1),
            0.0,
        ).astype(np.float32)
        sw2_open_zt = np.bincount(kv, weights=op_zt[m_sw].astype(np.float64), minlength=K2).astype(np.float32)

    sw2_op_rk = pd.Series(sw2_open_mean).rank(pct=True, method="average").to_numpy(np.float32)
    sw2_zt_rk = pd.Series(sw2_open_zt).rank(pct=True, method="average").to_numpy(np.float32)
    sw2_t4_rk = np.asarray(a1c_ctx["sw2_t4_rk"], dtype=np.float32)
    sw2_rk = pd.Series(w_op * sw2_op_rk + w_zt * sw2_zt_rk + w_t4 * sw2_t4_rk).rank(pct=True, method="average").to_numpy(np.float32)

    sub_open_mean = np.zeros(KS, dtype=np.float32)
    sub_open_zt = np.zeros(KS, dtype=np.float32)
    for s in range(KS):
        bit = np.uint64(1) << np.uint64(s)
        ms = valid & ((sub_mask_sig & bit) != 0)
        cs = int(ms.sum())
        sub_open_mean[s] = float(op_ret[ms].sum() / cs) if cs >= 3 else 0.0
        sub_open_zt[s] = float((ms & op_zt).sum())

    sub_op_rk = pd.Series(sub_open_mean).rank(pct=True, method="average").to_numpy(np.float32)
    sub_zt_rk = pd.Series(sub_open_zt).rank(pct=True, method="average").to_numpy(np.float32)
    sub_t4_rk = np.asarray(a1c_ctx["sub_t4_rk"], dtype=np.float32)
    sub_rk = pd.Series(w_op * sub_op_rk + w_zt * sub_zt_rk + w_t4 * sub_t4_rk).rank(pct=True, method="average").to_numpy(np.float32)

    return {
        "sw2_rk": sw2_rk, "sub_rk": sub_rk,
        "sw2_op_rk": sw2_op_rk, "sw2_zt_rk": sw2_zt_rk,
        "sub_op_rk": sub_op_rk, "sub_zt_rk": sub_zt_rk,
        "valid_count": int(valid.sum()), "open_zt_total": int(op_zt.sum()),
    }


def score_a1c_candidates(
    cands: list[dict[str, Any]], a1c_ctx: dict[str, Any], a1c_ranks: dict[str, Any],
    spec: dict[str, Any] = FROZEN_L45_SPEC,
) -> tuple[list[dict[str, Any]], int]:
    """Compute best_comp_rk, a1c_flag, Tier = 2*a1c_flag + non_dead, and re-sort queue."""
    if not cands:
        return [], 0
    c2j = {str(c).zfill(6): idx for idx, c in enumerate(a1c_ctx["codes"])}
    sw2_idx_arr = a1c_ctx["sw2_idx"]
    sub_mask_arr = a1c_ctx["sub_mask"]
    unk_k = int(a1c_ctx.get("unk_idx", -1))
    K2 = len(a1c_ctx["sw2_list"])
    KS = len(a1c_ctx["sub_ids"])
    sw2_rk = a1c_ranks["sw2_rk"]
    sub_rk = a1c_ranks["sub_rk"]
    top_thr = float(spec["a1_top_rk"])

    out = [dict(c) for c in cands]
    for r in out:
        c6 = str(r.get("code") or "").zfill(6)
        j = c2j.get(c6, -1)
        r_sw2, r_sub = 0.0, 0.0
        if j >= 0:
            sk = int(sw2_idx_arr[j])
            if 0 <= sk < K2 and sk != unk_k:
                r_sw2 = float(sw2_rk[sk])
            sm = int(sub_mask_arr[j])
            if sm > 0:
                for s in range(KS):
                    if (sm >> s) & 1:
                        v = float(sub_rk[s])
                        if v > r_sub:
                            r_sub = v
        best_rk = max(r_sw2, r_sub)
        br = str(r.get("branch") or r.get("strat") or "")
        is_pol = (br == "POL")
        a1c_flag = 1 if (is_pol or best_rk >= top_thr) else 0
        non_dead = int(r.get("non_dead", 1))
        tier = 2 * a1c_flag + non_dead
        r["best_comp_rk"] = round(best_rk, 6)
        r["a1c_flag"] = a1c_flag
        r["non_dead"] = non_dead
        r["tier"] = tier
        if isinstance(r.get("breakdown"), dict):
            r["breakdown"] = {**r["breakdown"], "best_comp_rk": r["best_comp_rk"], "a1c_flag": a1c_flag, "non_dead": non_dead, "tier": tier}

    out.sort(key=lambda x: (-int(x.get("tier", 0)), -float(x["score"]), -float(x.get("tie_ortho", 0.0)), str(x["code"])))
    n_code6_ties = 0
    for rk, r in enumerate(out, 1):
        r["rank"] = rk
        if r.get("passed") and rk < len(out) and out[rk].get("passed"):
            nxt = out[rk]
            if (
                int(r["tier"]) == int(nxt["tier"])
                and abs(float(r["score"]) - float(nxt["score"])) <= 1e-6
                and abs(float(r.get("tie_ortho", 0.0)) - float(nxt.get("tie_ortho", 0.0))) <= 1e-6
            ):
                n_code6_ties += 1
    return out, n_code6_ties


def _safe_float(v: Any) -> float:
    try:
        x = float(v)
        return x if x == x else 0.0
    except (TypeError, ValueError):
        return 0.0


def _parse_qmt_snapshot(path: Path, expected_ymd: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        raw = path.read_bytes().decode("utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
        if not raw:
            return None
        obj, _ = json.JSONDecoder().raw_decode(raw)
        if not isinstance(obj, dict):
            return None
        snap_dt = str(obj.get("as_of_date") or str(obj.get("captured_at") or "")[:10]).replace("-", "")
        if snap_dt and snap_dt != expected_ymd:
            return None
        return obj
    except Exception:
        return None


def _fetch_tencent_full_market(
    codes: list[str], is_st_list: list[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, Any]]]:
    n = len(codes)
    open_arr = np.zeros(n, dtype=np.float64)
    prev_arr = np.zeros(n, dtype=np.float64)
    valid_arr = np.zeros(n, dtype=bool)
    quotes: dict[str, dict[str, Any]] = {}
    c2j = {str(c).zfill(6): idx for idx, c in enumerate(codes)}
    clean_codes = [str(c).zfill(6) for c in codes if not str(c).zfill(6).startswith(("4", "8", "92"))]
    for i in range(0, len(clean_codes), 450):
        chunk = clean_codes[i : i + 450]
        q_str = ",".join(("sh" if c[0] in ("6", "9") else "sz") + c for c in chunk)
        try:
            raw = urllib.request.urlopen(f"http://qt.gtimg.cn/q={q_str}", timeout=8).read().decode("gbk", errors="ignore")
        except Exception:
            continue
        for line in raw.strip().split(";"):
            if "~" not in line:
                continue
            f = line.split("~")
            if len(f) < 10 or not f[2]:
                continue
            c = str(f[2]).strip().zfill(6)
            j = c2j.get(c, -1)
            if j < 0:
                continue
            nm = str(f[1] or "")
            st_flag = bool(is_st_list[j]) or ("ST" in nm.upper()) or ("退" in nm)
            px = _safe_float(f[3])
            prev_c = _safe_float(f[4])
            open_p = _safe_float(f[5])
            vol = _safe_float(f[6])
            amt_wan = _safe_float(f[37]) if len(f) > 37 else 0.0
            turn_pct = _safe_float(f[38]) if len(f) > 38 and f[38] else None
            vr = _safe_float(f[49]) if len(f) > 49 and f[49] else None
            if open_p > 0 and prev_c > 0 and vol > 0 and not st_flag:
                open_arr[j] = open_p
                prev_arr[j] = prev_c
                valid_arr[j] = True
            eff_open = open_p if open_p > 0 else px
            quotes[c] = {
                "code": c, "name": nm, "price": px or None, "prev_close": prev_c or None,
                "open": open_p or None,
                "open_gap_pct": round((eff_open / prev_c - 1.0) * 100.0, 2) if (eff_open > 0 and prev_c > 0) else None,
                "volume": vol or None, "turnover": round(amt_wan / 10000.0, 4) if amt_wan > 0 else None,
                "turnover_rate": turn_pct or None, "volume_ratio": vr or None, "source": "tencent_qt",
            }
    return open_arr, prev_arr, valid_arr, quotes


def load_full_market_0925_for_a1c(
    a1c_ctx: dict[str, Any], today_yyyymmdd: str, allow_tencent_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, dict[str, Any]], dict[str, Any]]:
    """Load 09:25 full-market snapshot (QMT 0925 -> QMT live -> Tencent 5200 batch; zero EM/yfinance)."""
    codes = [str(c).zfill(6) for c in a1c_ctx["codes"]]
    is_st_list = [int(x) for x in a1c_ctx["is_st"]]
    names_list = [str(x or c) for c, x in zip(codes, a1c_ctx.get("names") or codes)]
    n = len(codes)
    c2j = {c: idx for idx, c in enumerate(codes)}

    qmt_candidates = [
        ("qmt_0925", QMT_BRIDGE_DIR / f"full_market_0925_{today_yyyymmdd}.json"),
        ("qmt_live", QMT_BRIDGE_DIR / f"full_market_live_{today_yyyymmdd}.json"),
    ]
    for src_tag, qpath in qmt_candidates:
        obj = _parse_qmt_snapshot(qpath, today_yyyymmdd)
        if not obj:
            continue
        stocks = obj.get("stocks") or {}
        open_arr = np.zeros(n, dtype=np.float64)
        prev_arr = np.zeros(n, dtype=np.float64)
        valid_arr = np.zeros(n, dtype=bool)
        quotes: dict[str, dict[str, Any]] = {}
        for raw_k, item in stocks.items():
            if not isinstance(item, dict):
                continue
            c = str(raw_k).split(".")[0].strip().zfill(6)
            j = c2j.get(c, -1)
            if j < 0:
                continue
            nm = str(item.get("name") or names_list[j] or c)
            st_flag = bool(is_st_list[j]) or ("ST" in nm.upper()) or ("退" in nm)
            open_p = _safe_float(item.get("open"))
            prev_c = _safe_float(item.get("lastClose"))
            last_p = _safe_float(item.get("lastPrice"))
            vol = _safe_float(item.get("volume"))
            amt = _safe_float(item.get("amount"))
            if open_p > 0 and prev_c > 0 and vol > 0 and not st_flag:
                open_arr[j] = open_p
                prev_arr[j] = prev_c
                valid_arr[j] = True
            eff_open = open_p if open_p > 0 else last_p
            quotes[c] = {
                "code": c, "name": nm, "price": (last_p if last_p > 0 else (open_p or None)),
                "prev_close": prev_c or None, "open": open_p or None,
                "open_gap_pct": round((eff_open / prev_c - 1.0) * 100.0, 2) if (eff_open > 0 and prev_c > 0) else None,
                "volume": vol or None, "turnover": round(amt / 1e8, 4) if amt > 0 else None,
                "turnover_rate": None, "volume_ratio": None, "source": src_tag,
            }
        v_cnt = int(valid_arr.sum())
        if v_cnt >= 3500:
            return open_arr, prev_arr, valid_arr, quotes, {
                "source": src_tag, "path": str(qpath), "captured_at": obj.get("captured_at"),
                "valid_open": v_cnt, "total_raw": len(stocks),
            }

    if not allow_tencent_fallback:
        return np.zeros(n), np.zeros(n), np.zeros(n, dtype=bool), {}, {"source": "NONE", "valid_open": 0}
    open_arr, prev_arr, valid_arr, quotes = _fetch_tencent_full_market(codes, is_st_list)
    return open_arr, prev_arr, valid_arr, quotes, {
        "source": "tencent_qt_5200", "path": None, "captured_at": None,
        "valid_open": int(valid_arr.sum()), "total_raw": len(quotes),
    }
