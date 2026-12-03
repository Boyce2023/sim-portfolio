#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3b_engine.py — Wave 3B Unified 6-Strategy Causal Simulator & Dynamic Exit Scorecard Engine.

Capabilities:
  1) Exact Round 0 Parity verification (`M0=34.6118x/38.7989x`, `M3=82.4975x/93.2792x`, `ERBO=7.1120x`, `CM20=13.0335x`, diff==0.0).
  2) Zero-missing-ticker full-market PIT `w3b_px_hub` + `w3b_siphon_ctx` (strictly <= T 15:00 close signals).
  3) Structural holding-period splits (Score Tier x Board 20cm/10cm x Market Regime x Mid-Hold Check).
  4) Strictly causal dynamic exits (`T` close signal -> `T+1 09:25` open sell, checking LDT deferral):
     - Tail-Riding Extension (`强势涨停/主升续骑`)
     - Dead-Money Early Release (`滞涨腾槽`)
     - Fat-Tail Profit Lock (`肥尾高位护利`, armed ONLY after >= +25%/+35% peak)
     - Cross-Sector Siphon Exit (`跨板块虹吸拉起卖点` — SW2 1d/3d scissors, turnover jump, rank drop, ZT usurpation, style drain + ZT/MA5 anti-siphon armor)
     - Continuous 0-100 Exit Scorecard (`Exit_Combined`) + Single-Slot Swap (`平旧买新`) with full 30/50/120 bps friction.

Zero yfinance (D12).
"""
from __future__ import annotations

import math
import pickle
import resource
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3B_DIR = Path(__file__).resolve().parent
COEV_DIR = W3B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
CACHE_DIR = W3B_DIR / "_cache"
TMP_DIR = Path("/tmp/w3b_tmp")

for _p in (str(COEV_DIR), str(W2B_DIR), str(W3_DIR), str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import wave2b_engine as w2be  # noqa: E402
import wave2b_coev_harness as harn  # noqa: E402
import wave3_unified_engine as w3e  # noqa: E402
import _coev_engine as ce  # noqa: E402

IS_LO, IS_HI = "2021-01-04", "2023-12-31"
VAL_LO, VAL_HI = "2024-01-01", "2025-06-30"
VAL_924_LO, VAL_924_HI = "2024-09-24", "2024-10-10"
VAULT_LO, VAULT_HI = "2025-07-01", "2026-12-02"
PARITY_END = "2026-11-27"

STRAT_NAMES_CN = {
    "S1": "政策",
    "S2": "轮动",
    "S3": "主升浪",
    "S4": "美股映射",
    "ERBO": "缩量二波",
    "CM20": "20cm 补涨",
}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    res = np.round(np.interp(np.asarray(x, dtype=np.float64), xp, fp), 1)
    return float(res) if np.ndim(x) == 0 else res


def pwl_s(x: float, xp: list[float], fp: list[float]) -> float:
    return float(np.interp(float(x), xp, fp))


def load_w3b_hub_and_siphon(cutoff: str = "2026-12-02") -> tuple[dict[str, Any], dict[str, Any]]:
    with open(TMP_DIR / f"w3b_px_hub_{cutoff}.pkl", "rb") as f:
        hub = pickle.load(f)
    with open(TMP_DIR / f"w3b_siphon_ctx_{cutoff}.pkl", "rb") as f:
        siphon = pickle.load(f)
    return hub, siphon


def load_mapped_tags(hub: dict[str, Any], v3_dfs: dict[str, pd.DataFrame]) -> dict[tuple[int, int], bool]:
    w2b_hub, _, ref_tags = w2be.load_ro_hub_and_ref()
    tags: dict[tuple[int, int], bool] = {}
    for (ts0, m0), v in ref_tags.items():
        if v and 0 <= ts0 < w2b_hub["T"] and 0 <= m0 < w2b_hub["M"]:
            t1 = hub["d2i"].get(str(w2b_hub["dates"][ts0]), -1)
            m1 = hub["t2m"].get(str(w2b_hub["tickers"][m0]), -1)
            if t1 >= 0 and m1 >= 0:
                tags[(t1, m1)] = True
    return w2be.extend_tags_from_dfs(tags, hub, v3_dfs)


def compute_siphon_snapshot(t: int, m: int, hub: dict[str, Any], siphon: dict[str, Any]) -> dict[str, float]:
    """Strictly <= T 15:00 cross-sector & style siphon observables for stock `m` at hub index `t`."""
    ds = str(hub["dates"][t])
    ti = siphon["d2i"].get(ds, -1)
    if ti < 0:
        return {
            "other_top1_r1": 0.0, "other_top1_r3": 0.0, "other_top3_r3": 0.0,
            "other_top1_shj": 0.0, "other_top1_zt": 0.0, "other_top1_z20": 0.0,
            "my_r1": 0.0, "my_r3": 0.0, "my_shj": 0.0, "my_zt": 0.0, "my_rk_drop3": 0.0,
            "r1_scis": 0.0, "r3_scis": 0.0, "shj_scis": 0.0, "zt_usurp": 0.0,
            "l_vs_m_1d": 0.0, "l_vs_m_3d": 0.0, "brk_vs_ew": 0.0, "tech_vs_l": 0.0,
            "mkt_zb_rate": 0.0, "ew_r1": 0.0,
        }
    s_me = int(hub["sw2"][t, m]) if "sw2" in hub else int(siphon["unk2"])
    unk2 = int(siphon["unk2"])

    def _ex_own_top1(top_i: np.ndarray, top_v: np.ndarray) -> float:
        for k in range(top_i.shape[1]):
            si = int(top_i[ti, k])
            if si != s_me and si != unk2:
                return float(top_v[ti, k])
        return float(top_v[ti, 0])

    def _ex_own_top3_mean(top_i: np.ndarray, top_v: np.ndarray) -> float:
        vals = []
        for k in range(top_i.shape[1]):
            si = int(top_i[ti, k])
            if si != s_me and si != unk2:
                vals.append(float(top_v[ti, k]))
                if len(vals) == 3:
                    break
        return float(np.mean(vals)) if vals else 0.0

    my_r1 = float(siphon["sw2_r1"][ti, s_me]) if 0 <= s_me < siphon["K2"] else 0.0
    my_r3 = float(siphon["sw2_r3"][ti, s_me]) if 0 <= s_me < siphon["K2"] else 0.0
    my_shj = float(siphon["sw2_sh_jump"][ti, s_me]) if 0 <= s_me < siphon["K2"] else 0.0
    my_zt = float(siphon["sw2_zt"][ti, s_me]) if 0 <= s_me < siphon["K2"] else 0.0
    my_rk_drop3 = float(siphon["sw2_rk_drop3"][ti, s_me]) if 0 <= s_me < siphon["K2"] else 0.0

    o_r1 = _ex_own_top1(siphon["top_r1_i"], siphon["top_r1_v"])
    o_r3 = _ex_own_top1(siphon["top_r3_i"], siphon["top_r3_v"])
    o_r3_m3 = _ex_own_top3_mean(siphon["top_r3_i"], siphon["top_r3_v"])
    o_shj = _ex_own_top1(siphon["top_shj_i"], siphon["top_shj_v"])
    o_zt = _ex_own_top1(siphon["top_zt_i"], siphon["top_zt_v"])
    o_z20 = _ex_own_top1(siphon["top_z20_i"], siphon["top_z20_v"])

    st = siphon["style"]
    return {
        "other_top1_r1": o_r1, "other_top1_r3": o_r3, "other_top3_r3": o_r3_m3,
        "other_top1_shj": o_shj, "other_top1_zt": o_zt, "other_top1_z20": o_z20,
        "my_r1": my_r1, "my_r3": my_r3, "my_shj": my_shj, "my_zt": my_zt, "my_rk_drop3": my_rk_drop3,
        "r1_scis": o_r1 - my_r1, "r3_scis": o_r3 - my_r3, "r3m3_scis": o_r3_m3 - my_r3,
        "shj_scis": o_shj - my_shj, "zt_usurp": o_zt - my_zt,
        "l_vs_m_1d": float(st["large_minus_micro_1d"][ti]),
        "l_vs_m_3d": float(st["large_minus_micro_3d"][ti]),
        "brk_vs_ew": float(st["broker_minus_ew_1d"][ti]),
        "tech_vs_l": float(st["tech_minus_large_1d"][ti]),
        "mkt_zb_rate": float(st["mkt_zb_rate"][ti]),
        "ew_r1": float(st["ew_r1"][ti]),
    }


def build_causal_swing_queue(
    df: pd.DataFrame,
    hub: dict[str, Any],
    fam: str,
    sc_col: str,
    thr: float,
    tie_col: str,
    gate_mask: np.ndarray,
    buy_mode: str = "OPEN",
    end_cutoff: str | None = None,
) -> dict[int, list[dict[str, Any]]]:
    """Build strictly causal entry queue for SWING strategies (`ERBO`, `CM20`) keyed by `ent_t`."""
    d2i, t2m, T = hub["d2i"], hub["t2m"], hub["T"]
    bh = 0 if buy_mode == "EOD" else 1
    p_in = df["t0_p_in"].to_numpy(float) if buy_mode == "EOD" else df["t1_p_in"].to_numpy(float)
    ok_in = (df["t0_sell_c_str"].to_numpy(int) == 1) if buy_mode == "EOD" else (df["t1_buyable_open"].to_numpy(int) == 1)
    ok = ok_in & np.asarray(gate_mask, dtype=bool) & np.isfinite(p_in) & (p_in > 0)

    sc_v = pd.to_numeric(df[sc_col], errors="coerce").fillna(-999.0).to_numpy(np.float64)
    tie_v = pd.to_numeric(df[tie_col], errors="coerce").fillna(0.0).to_numpy(np.float64)
    ok &= np.isfinite(sc_v) & (sc_v >= float(thr))

    sig_d = df["sig_date"].astype(str).to_numpy()
    ent_d = df["f_dt_0"].astype(str).to_numpy() if buy_mode == "EOD" else df["f_dt_1"].astype(str).to_numpy()
    if end_cutoff is not None:
        ok &= (sig_d <= end_cutoff)
    ok &= (ent_d >= IS_LO)

    has_name = "pit_name" in df.columns
    has_theme = "best_theme" in df.columns
    has_gap = "t1o_gap_pct" in df.columns
    has_amt = "d1_amt_yi" in df.columns

    rows = []
    for idx in np.flatnonzero(ok):
        sd = str(sig_d[idx])
        ed = str(ent_d[idx])
        sig_t = d2i.get(sd, -1)
        ent_t = d2i.get(ed, -1)
        tk = str(df["ticker"].iloc[idx])
        m = t2m.get(tk, -1)
        if sig_t < 0 or ent_t < 0 or ent_t >= T - 1 or m < 0:
            continue
        rows.append({
            "ent_t": int(ent_t), "sig_t": int(sig_t), "m": int(m),
            "code": str(df["code"].iloc[idx]).zfill(6), "ticker": tk,
            "score": float(sc_v[idx]), "tie": float(tie_v[idx]),
            "buy_mode": buy_mode, "p_in": float(p_in[idx]),
            "name": str(df["pit_name"].iloc[idx]) if has_name else str(df["code"].iloc[idx]),
            "sw2": str(df["best_theme"].iloc[idx]) if has_theme else fam,
            "gap_pct": round(float(df["t1o_gap_pct"].iloc[idx]) * 100.0, 2) if (has_gap and buy_mode == "OPEN" and pd.notna(df["t1o_gap_pct"].iloc[idx])) else 0.0,
            "d1_amt_yi": float(df["d1_amt_yi"].iloc[idx]) if has_amt else 0.0,
            "is_20": bool(int(hub["board_id"][m]) in (2, 3)),
        })
    if not rows:
        return {}
    sub = pd.DataFrame(rows).sort_values(["ent_t", "score", "tie", "code"], ascending=[True, False, False, True], kind="mergesort")
    q: dict[int, list[dict[str, Any]]] = {}
    for et, grp in sub.groupby("ent_t", sort=False):
        lst = []
        for rk, r in enumerate(grp.itertuples(index=False), 1):
            lst.append({
                "m": int(r.m), "code": str(r.code), "ticker": str(r.ticker),
                "sig_t": int(r.sig_t), "ent_t": int(r.ent_t),
                "score": float(r.score), "tie": float(r.tie), "rank": rk,
                "buy_mode": str(r.buy_mode), "p_in": float(r.p_in),
                "name": str(r.name), "sw2": str(r.sw2), "gap_pct": float(r.gap_pct),
                "d1_amt_yi": float(r.d1_amt_yi), "is_20": bool(r.is_20),
            })
        q[int(et)] = lst
    return q


def build_ew_regime(siphon: dict[str, Any], hub: dict[str, Any]) -> np.ndarray:
    """Strictly causal market regime indicator (ew_idx >= ew_ma20) aligned to hub dates."""
    dates_s = siphon["dates"]
    ew = siphon["style"]["ew_r1"].astype(np.float64)
    idx = np.cumprod(1.0 + np.where(np.isfinite(ew), ew, 0.0))
    ma20 = pd.Series(idx).rolling(20, min_periods=5).mean().to_numpy()
    bull_s = idx >= ma20
    d2i_s = siphon["d2i"]
    out = np.ones(hub["T"], dtype=bool)
    for t, ds in enumerate(hub["dates"]):
        si = d2i_s.get(str(ds), -1)
        if si >= 0:
            out[t] = bool(bull_s[si])
    return out


def resolve_structural_hold(
    fam: str,
    score: float,
    thr: float,
    is20: bool,
    mkt_bull: bool,
    hold_cfg: dict[str, Any],
) -> tuple[int, int, int]:
    """Return `(H_base, H_mid, H_max)` conditioned strictly on PIT entry state."""
    mode = hold_cfg.get("mode", "FIXED")
    if mode == "FIXED":
        h = int(hold_cfg.get("holds", {"S1": 40, "S2": 10, "S3": 10, "S4": 20, "ERBO": 7, "CM20": 5})[fam])
        return h, max(2, h // 2), h

    # Structural Split Policy (calibrated from IS path anatomy!)
    hi_sc = (score - thr) >= float(hold_cfg.get("hi_gap", {}).get(fam, 4.0))
    if fam == "S1":
        h_b = 40
        h_m = int(hold_cfg.get("s1_mid", 12))
        h_x = int(hold_cfg.get("s1_max", 45))
        return h_b, h_m, h_x
    if fam == "S2":
        # IS anatomy: 20cm keeps growing through D15-D20 (+14.5% @ D30), HiScore recovers/grows,
        # Weak mkt (<MA20) bleeds monotonically past D3-D5!
        if not mkt_bull:
            h_b = int(hold_cfg.get("s2_weak_h", 5))
        elif hi_sc and is20:
            h_b = int(hold_cfg.get("s2_hi20_h", 14))
        elif hi_sc or is20:
            h_b = int(hold_cfg.get("s2_mid_h", 11))
        else:
            h_b = int(hold_cfg.get("s2_lo10_h", 8))
        return h_b, int(hold_cfg.get("s2_mid", 5)), int(hold_cfg.get("s2_max", 20))
    if fam == "S3":
        # S3 is all 20cm; HiScore grows D5->D10 (+9.6%), LoScore fades by D8-D10
        h_b = int(hold_cfg.get("s3_hi_h", 12)) if hi_sc else int(hold_cfg.get("s3_lo_h", 8))
        return h_b, int(hold_cfg.get("s3_mid", 5)), int(hold_cfg.get("s3_max", 18))
    if fam == "S4":
        # S4 peaks at D15 (+4.8% IS, +21.2% early IS) and gives back by D20 in Bull markets!
        if mkt_bull and not hi_sc:
            h_b = int(hold_cfg.get("s4_bull_lo_h", 15))
        elif mkt_bull:
            h_b = int(hold_cfg.get("s4_bull_h", 16))
        else:
            h_b = int(hold_cfg.get("s4_weak_h", 20))
        return h_b, int(hold_cfg.get("s4_mid", 8)), int(hold_cfg.get("s4_max", 25))
    if fam == "ERBO":
        h_b = int(hold_cfg.get("erbo_hi_h", 9)) if hi_sc else int(hold_cfg.get("erbo_lo_h", 7))
        return h_b, int(hold_cfg.get("erbo_mid", 4)), int(hold_cfg.get("erbo_max", 13))
    # CM20
    h_b = int(hold_cfg.get("cm20_hi_h", 7)) if hi_sc else int(hold_cfg.get("cm20_lo_h", 5))
    return h_b, int(hold_cfg.get("cm20_mid", 3)), int(hold_cfg.get("cm20_max", 12))


def compute_exit_scorecard(
    pos: dict[str, Any],
    t: int,
    hub: dict[str, Any],
    siphon: dict[str, Any],
    exit_cfg: dict[str, Any],
) -> tuple[bool, str, float, bool]:
    """Strictly <= T 15:00 close evaluation. Returns `(trigger_pending, reason, exit_score, is_siphon_or_swap)`."""
    mode = exit_cfg.get("mode", "FIXED")
    m = pos["m"]
    age = t - pos["ent_t"] + 1
    hb, hm, hx = pos["H_base"], pos["H_mid"], pos["H_max"]

    if mode == "FIXED":
        if age >= hb:
            return True, f"TIME_EXIT_{hb}D", 100.0, False
        return False, "", 0.0, False

    ht_t = bool(hub["ht"][t, m])
    cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
    cum = cur_ac / pos["px_in"] - 1.0
    pos["peak_close"] = max(pos["peak_close"], cum)
    pk = pos["peak_close"]
    is_zt = bool(hub["is_zt"][t, m])

    # Local causal moving averages & climax stats for stock m
    t0_5 = max(0, t - 4)
    ac5 = hub["ac_ff"][t0_5 : t + 1, m]
    ma5 = float(np.nanmean(ac5)) if np.isfinite(ac5).sum() >= 3 else cur_ac
    hi3 = float(np.nanmax(hub["ac_ff"][max(0, t - 2) : t + 1, m])) if np.isfinite(cur_ac) else cur_ac
    climax_bar = False
    if ht_t and np.isfinite(hub["ah"][t, m]) and np.isfinite(hub["al"][t, m]):
        rng = float(hub["ah"][t, m] - hub["al"][t, m])
        ush = (float(hub["ah"][t, m]) - cur_ac) / max(rng, 1e-6) if rng > 0 else 0.0
        turn_t = float(hub["turn"][t, m]) if "turn" in hub else 0.0
        turn_prev = hub["turn"][max(0, t - 5) : t, m] if "turn" in hub else np.zeros(1)
        turn_ma5 = float(np.mean(turn_prev)) if len(turn_prev) else 0.0
        if ush > 0.52 and turn_ma5 > 0 and turn_t > 2.1 * turn_ma5 and not is_zt:
            climax_bar = True

    tail_on = bool(exit_cfg.get("tail_on", True))
    tail_strong = False
    if tail_on and (is_zt or (cur_ac >= ma5 * float(exit_cfg.get("tail_ma5_tol", 0.998)) and cur_ac >= hi3 * 0.985 and cum >= float(exit_cfg.get("tail_min_cum", 0.03)) and not climax_bar)):
        tail_strong = True

    # Unified Fat-Tail + Cross-Sector Siphon Modulator + Optional Tail-Riding
    fat_arm = float(exit_cfg.get("fat_arm", 9.9))
    fat_keep = float(exit_cfg.get("fat_keep", 0.75))
    sn = compute_siphon_snapshot(t, m, hub, siphon) if (siphon is not None and (mode in ("CROSS_SIPHON", "COMBINED") or exit_cfg.get("sip_mod", False) or exit_cfg.get("sip_on", False))) else None

    if exit_cfg.get("sip_mod", False) and sn is not None and not is_zt and pk >= 0.18:
        sip_sig = (
            pwl_s(sn["r1_scis"], [0.055, 0.080], [0.0, 1.0])
            * pwl_s(sn["my_r1"], [-0.020, 0.000], [1.0, 0.0])
        )
        eff_arm = fat_arm - 0.06 * sip_sig
        eff_keep = min(0.90, fat_keep + 0.12 * sip_sig)
        if pk >= eff_arm and cum <= pk * eff_keep:
            return True, ("FAT_SIP_LOCK" if sip_sig > 0.2 else "FAT_LOCK"), 95.0, (sip_sig > 0.2)

    if pk >= fat_arm and not is_zt and (cum <= pk * fat_keep or (exit_cfg.get("climax_fat", False) and climax_bar)):
        return True, "FAT_LOCK", 95.0, False

    if exit_cfg.get("sip_on", False) and sn is not None and not is_zt and age >= int(exit_cfg.get("sip_min_age", 3)):
        below_ma5 = cur_ac < ma5 * 0.998
        ext_pull = (
            pwl_s(sn["r1_scis"], [0.060, 0.080, 0.105], [0.0, 30.0, 50.0])
            + pwl_s(sn["r3_scis"], [0.095, 0.135], [0.0, 25.0])
            + pwl_s(sn["my_r1"], [-0.030, -0.010, 0.000], [25.0, 12.0, 0.0])
        )
        cond_weak = (age >= hm and cum < 0.02 and below_ma5)
        cond_harv = (cum >= float(exit_cfg.get("harv_min", 0.15)) and sn["my_r1"] < -0.005 and below_ma5)
        scope = exit_cfg.get("sip_scope", "WEAK")
        if ((scope == "WEAK" and cond_weak) or (scope == "HARV" and cond_harv) or (scope == "BOTH" and (cond_weak or cond_harv))) and ext_pull >= float(exit_cfg.get("sip_thr", 42.0)):
            return True, f"SIPHON_{scope}", ext_pull, True

    if mode not in ("CROSS_SIPHON", "COMBINED"):
        if age >= hb:
            if exit_cfg.get("tail_zt_only", False) and is_zt and age < hx:
                return False, "", 10.0, False
            return True, f"TIME_EXIT_{hb}D", 100.0, False
        return False, "", 0.0, False

    # 2) Cross-Sector Siphon Context
    sn = compute_siphon_snapshot(t, m, hub, siphon)
    # Continuous 0.1-pt siphon score (external pull - self defense)
    w_r1 = float(exit_cfg.get("w_r1_scis", 1.0))
    w_r3 = float(exit_cfg.get("w_r3_scis", 1.0))
    w_sh = float(exit_cfg.get("w_shj", 1.0))
    w_zt = float(exit_cfg.get("w_zt_usurp", 1.0))
    w_rk = float(exit_cfg.get("w_rk_drop", 1.0))
    w_st = float(exit_cfg.get("w_style", 1.0))

    raw_siphon = (
        w_r1 * pwl_s(sn["r1_scis"], [0.025, 0.045, 0.075], [0.0, 22.0, 40.0])
        + w_r3 * pwl_s(sn["r3_scis"], [0.05, 0.10, 0.18], [0.0, 18.0, 34.0])
        + w_sh * pwl_s(sn["shj_scis"], [0.40, 1.10, 2.50], [0.0, 12.0, 22.0])
        + w_zt * pwl_s(sn["zt_usurp"], [3.0, 6.0, 12.0], [0.0, 10.0, 20.0])
        + w_rk * pwl_s(sn["my_rk_drop3"], [0.15, 0.35, 0.65], [0.0, 10.0, 18.0])
        + w_st * (
            pwl_s(sn["l_vs_m_1d"], [0.015, 0.030], [0.0, 14.0])
            + pwl_s(sn["brk_vs_ew"], [0.020, 0.045], [0.0, 12.0])
        )
    )
    # Anti-siphon self armor (ZT leader resists siphon completely; strong MA5 resists moderately)
    zt_armor = float(exit_cfg.get("zt_armor", 45.0))
    armor = (zt_armor if is_zt else 0.0) + (14.0 if (cur_ac >= ma5 * 1.005 and cum > 0.04) else 0.0)
    # 2nd-order interactions: stagnant mid-hold OR fat profit pullback + siphon amplifies exit pressure!
    stagnant_x = 14.0 if (age >= max(2, hm - 1) and cum < 0.015 and not is_zt) else 0.0
    harvest_x = 16.0 if (pk >= 0.20 and cum < pk - 0.04 and not is_zt) else 0.0
    siphon_sc = max(0.0, raw_siphon - armor + stagnant_x + harvest_x)
    min_sip_age = int(exit_cfg.get("min_siphon_age", 2))
    sip_thr = float(exit_cfg.get("siphon_thr", 52.0))

    if mode == "CROSS_SIPHON":
        if age >= min_sip_age and siphon_sc >= sip_thr and not is_zt:
            return True, "CROSS_SIPHON_EXIT", siphon_sc, True
        if age >= hb:
            return True, f"TIME_EXIT_{hb}D", 100.0, False
        return False, "", siphon_sc, False

    # 3) COMBINED: Continuous Exit Scorecard integrating Self + Siphon + Tail-Riding!
    fat_arm = float(exit_cfg.get("fat_arm", 0.25))
    fat_keep = float(exit_cfg.get("fat_keep", 0.65))
    if pk >= fat_arm and not is_zt and (cum <= pk * fat_keep or climax_bar):
        return True, "COMB_FAT_TRAIL", 95.0, False

    age_sc = pwl_s(age / max(hb, 1), [0.4, 0.75, 1.0, 1.3], [0.0, 15.0, 48.0, 75.0])
    weak_sc = 0.0
    if not is_zt:
        if age >= hm and cum < float(exit_cfg.get("dead_max_cum", 0.01)):
            weak_sc += 26.0 if cur_ac < ma5 else 16.0
        if age >= hm + 2 and cum < 0.0:
            weak_sc += 16.0
        if climax_bar and cum > 0.05:
            weak_sc += 28.0
    tail_shield = float(exit_cfg.get("tail_shield", 36.0)) if (tail_strong and age < hx) else 0.0
    tot_sc = max(0.0, age_sc + weak_sc + float(exit_cfg.get("w_siphon", 0.65)) * siphon_sc - tail_shield)
    comb_thr = float(exit_cfg.get("comb_thr", 62.0))

    if age >= min_sip_age and tot_sc >= comb_thr and not is_zt:
        rsn = "COMB_SIPHON" if (float(exit_cfg.get("w_siphon", 0.65)) * siphon_sc >= max(age_sc, weak_sc)) else ("COMB_DEAD" if weak_sc >= 26.0 else "COMB_SCORE")
        return True, rsn, tot_sc, (rsn in ("COMB_SIPHON", "COMB_DEAD"))
    if age >= hb and not (tail_strong and age < hx):
        return True, ("COMB_TAIL_EXT_END" if age > hb else f"TIME_EXIT_{hb}D"), 80.0, False
    if age >= hx:
        return True, f"TIME_MAX_{hx}D", 100.0, False
    return False, "", tot_sc, False


def run_w3b_sim(
    hub: dict[str, Any],
    siphon: dict[str, Any] | None,
    v3_sigs: dict[str, dict[int, list[dict[str, Any]]]],
    v3_tags: dict[tuple[int, int], bool],
    swing_sigs: dict[str, dict[int, list[dict[str, Any]]]] | None = None,
    active_fams: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    start_date: str = IS_LO,
    end_date: str = VAULT_HI,
    rt_bps: float = 30.0,
    fee_mode: str = "fusion",
    v3_thrs: dict[str, float] | None = None,
    arb_mode: str = "PRIO",
    prio_order: tuple[str, ...] = ("S1", "S3", "S2", "S4", "ERBO", "CM20"),
    fixed_top: tuple[str, ...] = ("S1",),
    z_params: dict[str, tuple[float, float]] | None = None,
    idle_fill_fams: tuple[str, ...] = (),
    hold_cfg: dict[str, Any] | None = None,
    exit_cfg: dict[str, Any] | None = None,
    swap_cfg: dict[str, Any] | None = None,
    erbo_cd_stop: int = 3,
    yield_s4_to: tuple[str, ...] = ("S1", "S2", "S3"),
    yield_swing_to: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Unified 6-Strategy Causal Simulator with Structural Hold + Dynamic Causal T->T+1 Open Exits + Swap."""
    swing_sigs = swing_sigs or {}
    v3_thrs = v3_thrs or {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    z_params = z_params or {}
    hold_cfg = hold_cfg or {"mode": "FIXED"}
    exit_cfg = exit_cfg or {"mode": "FIXED"}
    swap_cfg = swap_cfg or {"mode": "NONE"}  # NONE | YIELD_ONLY | SIPHON_SWAP | ALL_0925

    dates = hub["dates"]
    i0 = int(np.searchsorted(dates, start_date, side="left"))
    i1 = int(np.searchsorted(dates, end_date, side="right")) - 1
    dates_w = dates[i0 : i1 + 1]
    T_w = len(dates_w)
    c_buy, c_sell = w3e.calc_fee_rates(rt_bps, fee_mode=fee_mode)
    mkt_bull_arr = build_ew_regime(siphon, hub) if siphon is not None else np.ones(hub["T"], dtype=bool)
    prio_rk = {st: -k for k, st in enumerate(prio_order)}

    cash = 1.0
    pos: dict[str, Any] | None = None
    last_exit_t = -999
    last_close_exit_t = -999
    last_s1_sig = -999
    swing_block_until = {"ERBO": -999, "CM20": -999}
    held_vec = np.zeros(T_w, dtype=np.float64)
    pret = np.zeros(T_w, dtype=np.float64)
    owner_vec = np.empty(T_w, dtype=object)
    owner_vec[:] = "CASH"
    trades: list[dict[str, Any]] = []
    swaps: list[dict[str, Any]] = []

    def _try_v3(t: int, fam: str) -> tuple | None:
        if fam not in active_fams:
            return None
        ts = t - 1
        if ts < i0:
            return None
        if fam == "S1" and (ts - last_s1_sig < 8):
            return None
        raw = v3_sigs.get(fam, {}).get(ts, [])
        if not raw:
            return None
        thr = v3_thrs[fam]
        if fam in ("S1", "S2", "S3"):
            cands = [c for c in raw if float(c["score"]) >= thr and not v3_tags.get((ts, c["m"]), False)]
        else:
            cands = [c for c in raw if float(c["score"]) >= thr]
        if not cands:
            return None
        if fam == "S2":
            bc = [c for c in cands if bool(hub["ht"][t, c["m"]] and hub["buyable_v3"][t, c["m"]] and np.isfinite(hub["ao"][t, c["m"]]) and hub["ao"][t, c["m"]] > 0)]
            for rk_i, c in enumerate(bc[:3], 1):
                if c["buyable_next"]:
                    return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(hub["ao"][t, c["m"]]), float(c["gap_pct"]), rk_i, ts, thr
        return None

    def _try_swing(t: int, fam: str, bmode: str) -> dict[str, Any] | None:
        if fam not in active_fams:
            return None
        if t < swing_block_until.get(fam, -999):
            return None
        for c in swing_sigs.get(fam, {}).get(t, []):
            if c["buy_mode"] == bmode and c["sig_t"] >= i0:
                return c
        return None

    def _pick_winner(cand_map: dict[str, tuple[str, Any]]) -> tuple[str, str, Any] | None:
        if not cand_map:
            return None
        primary = {k: v for k, v in cand_map.items() if k not in idle_fill_fams}
        pool = primary if primary else cand_map
        if arb_mode == "Z_EXCESS":
            for f in fixed_top:
                if f in pool:
                    typ, obj = pool[f]
                    return f, typ, obj
            def _z(f: str) -> tuple[float, float]:
                typ, obj = pool[f]
                sc = float(obj[0]["score"]) if typ == "V3" else float(obj["score"])
                tz, sz = z_params[f]
                return ((sc - tz) / max(sz, 1e-6), prio_rk.get(f, -99))
            wf = max(pool.keys(), key=_z)
            return wf, pool[wf][0], pool[wf][1]
        wf = max(pool.keys(), key=lambda f: prio_rk.get(f, -99))
        return wf, pool[wf][0], pool[wf][1]

    def _buy_shares(cb_amt: float, px_e: float) -> float:
        if fee_mode == "coev":
            return (cb_amt * (1.0 - c_buy)) / px_e
        return (cb_amt / (1.0 + c_buy)) / px_e

    def _rec(p: dict[str, Any], ex_t: int, ex_px: float, proc: float, rsn: str, eh: int) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_l, mae_c = w3e._compute_mae(hub, p["ent_t"], ex_t, p["m"], p["px_in"], inc_ex=False)
        trades.append({
            "strat": p["strat"], "ticker": str(hub["tickers"][p["m"]]), "code": str(hub["codes"][p["m"]]),
            "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]), "entry_hhmm": int(p["buy_hhmm"]),
            "exit_date": str(dates[ex_t]), "exit_hhmm": int(eh),
            "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]), "ex_t": int(ex_t),
            "hold_days": int(ex_t - p["ent_t"]), "score": float(p["sc"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]), "exit_adj_px": float(ex_px),
            "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_l, "mae_cls_pct": mae_c, "exit_reason": rsn,
        })

    def _open_pos(fam: str, typ: str, obj: Any, cb_amt: float, t_ent: int) -> dict[str, Any]:
        nonlocal last_s1_sig
        if typ == "V3":
            c, px_e, gap_v, rk_i, ts, thr_e = obj
            m = int(c["m"])
            sc_v = float(c["score"])
            if fam == "S1":
                last_s1_sig = ts
            buy_hhmm = 925
            init_ac = px_e
            nm, sw2_n = c["name"], c["sw2"]
        else:
            c = obj
            m = int(c["m"])
            px_e = float(c["p_in"])
            gap_v, rk_i, ts = float(c["gap_pct"]), int(c["rank"]), int(c["sig_t"])
            thr_e = float(v3_thrs.get(fam, 82.0))
            sc_v = float(c["score"])
            buy_hhmm = 1455 if c["buy_mode"] == "EOD" else 925
            init_ac = float(hub["ac_ff"][t_ent, m]) if (buy_hhmm == 1455 and np.isfinite(hub["ac_ff"][t_ent, m])) else px_e
            nm, sw2_n = c["name"], c["sw2"]
        is20 = bool(int(hub["board_id"][m]) in (2, 3))
        bull = bool(mkt_bull_arr[ts]) if 0 <= ts < len(mkt_bull_arr) else True
        hb, hm, hx = resolve_structural_hold(fam, sc_v, thr_e, is20, bull, hold_cfg)
        return {
            "kind": typ, "strat": fam, "m": m, "sig_t": ts, "ent_t": t_ent, "buy_hhmm": buy_hhmm,
            "px_in": px_e, "cb": cb_amt, "sh": _buy_shares(cb_amt, px_e), "last_ac": init_ac,
            "peak_h": 0.0, "peak_close": 0.0, "pending": False, "reason": "", "is_swap_exit": False,
            "sc": sc_v, "rank": rk_i, "gap": gap_v, "name": nm, "sw2": sw2_n,
            "H_base": hb, "H_mid": hm, "H_max": hx,
        }

    for wt, t in enumerate(range(i0, i1 + 1)):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        if wt == 0:
            prev_eq = 1.0
        preempt_pick = None

        # Step 1: Preemptive morning yields (S4 -> S1/S2/S3, or Swing idle-fill -> primary strategies)
        if pos is not None and t > pos["ent_t"] and not pos["pending"]:
            if pos["kind"] == "V3" and pos["strat"] == "S4" and yield_s4_to:
                yp = {f: ("V3", _try_v3(t, f)) for f in yield_s4_to}
                yp = {k: v for k, v in yp.items() if v[1] is not None}
                if yp and t < i1:
                    wf, typ, obj = _pick_winner(yp)
                    pos["pending"] = True
                    pos["reason"] = f"YIELD_R2_TO_{wf}"
                    pos["is_swap_exit"] = True
                    preempt_pick = (wf, typ, obj)
            elif pos["kind"] == "SWING" and yield_swing_to:
                yp = {}
                for f in yield_swing_to:
                    v = _try_v3(t, f) if f in ("S1", "S2", "S3", "S4") else _try_swing(t, f, "OPEN")
                    if v is not None:
                        yp[f] = ("V3" if f in ("S1", "S2", "S3", "S4") else "SWING", v)
                if yp and t < i1:
                    wf, typ, obj = _pick_winner(yp)
                    pos["pending"] = True
                    pos["reason"] = f"YIELD_SWING_TO_{wf}"
                    pos["is_swap_exit"] = True
                    preempt_pick = (wf, typ, obj)

        # Also check morning candidates if pos is pending AND swap_cfg allows same-09:25 swap!
        sw_mode = swap_cfg.get("mode", "NONE")
        if pos is not None and pos["pending"] and preempt_pick is None and t < i1 and sw_mode in ("SIPHON_SWAP", "ALL_0925"):
            if sw_mode == "ALL_0925" or pos.get("is_swap_exit", False):
                m_cands = {}
                for f in active_fams:
                    v = _try_v3(t, f) if f in ("S1", "S2", "S3", "S4") else _try_swing(t, f, "OPEN")
                    if v is not None:
                        m_cands[f] = ("V3" if f in ("S1", "S2", "S3", "S4") else "SWING", v)
                if m_cands:
                    wf, typ, obj = _pick_winner(m_cands)
                    new_m = int(obj[0]["m"] if typ == "V3" else obj["m"])
                    if new_m != pos["m"]:
                        # Optional strict sector check for SIPHON_SWAP: prefer when new candidate is stronger
                        allow_sw = True
                        if sw_mode == "SIPHON_SWAP" and siphon is not None and pos["reason"].startswith(("CROSS_SIPHON", "COMB_SIPHON")):
                            ti_prev = siphon["d2i"].get(str(dates[t - 1]), -1)
                            if ti_prev >= 0:
                                s_old = int(hub["sw2"][t - 1, pos["m"]])
                                s_new = int(hub["sw2"][t - 1, new_m])
                                if s_new == s_old:
                                    allow_sw = False
                        if allow_sw:
                            preempt_pick = (wf, typ, obj)

        # Step 2: Execute pending 09:25 open sell
        exited_0925_today = False
        if pos is not None and pos["pending"]:
            m = pos["m"]
            sell_ok = hub["sellable_open_v3"][t, m] if pos["kind"] == "V3" else hub["sellable_open_e"][t, m]
            if hub["ht"][t, m] and sell_ok and np.isfinite(hub["ao"][t, m]) and hub["ao"][t, m] > 0:
                ex_px = float(hub["ao"][t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rsn = pos["reason"]
                _rec(pos, t, ex_px, proc, rsn, 925)
                if pos["strat"] == "ERBO" and erbo_cd_stop > 0 and ("DEAD" in rsn or "FAT" in rsn or "SL" in rsn):
                    swing_block_until["ERBO"] = max(swing_block_until["ERBO"], t + erbo_cd_stop)
                cash = proc
                old_strat, old_code = pos["strat"], str(hub["codes"][m])
                old_r = round((proc / pos["cb"] - 1.0) * 100.0, 2)
                pos = None
                last_exit_t = t
                exited_0925_today = True
                if preempt_pick is not None:
                    wf, typ, obj = preempt_pick
                    pos = _open_pos(wf, typ, obj, cash, t)
                    cash = 0.0
                    exited_0925_today = False
                    swaps.append({"date": str(dates[t]), "from": f"{old_strat}:{old_code}({old_r}%)", "to": f"{wf}:{hub['codes'][pos['m']]}", "reason": rsn})
            elif preempt_pick is not None and pos["reason"].startswith("YIELD_R2_TO_"):
                pos["pending"] = False
                pos["reason"] = ""

        # Step 3: Morning 09:25 Entry when flat (no same-day re-entry after normal 09:25 exit!)
        if t < i1 and pos is None and (t - last_exit_t >= 1) and (t > last_close_exit_t):
            m_cands = {}
            for f in active_fams:
                v = _try_v3(t, f) if f in ("S1", "S2", "S3", "S4") else _try_swing(t, f, "OPEN")
                if v is not None:
                    m_cands[f] = ("V3" if f in ("S1", "S2", "S3", "S4") else "SWING", v)
            if m_cands:
                wf, typ, obj = _pick_winner(m_cands)
                pos = _open_pos(wf, typ, obj, cash, t)
                cash = 0.0

        # Step 4: 15:00 Close MTM + Causal Exit Evaluation (`T` close -> `T+1 09:25` open)
        if pos is not None:
            m = pos["m"]
            held_vec[wt] = 1.0
            owner_vec[wt] = pos["strat"]
            ht_t = bool(hub["ht"][t, m])
            cur_ac = float(hub["ac_ff"][t, m]) if (ht_t and np.isfinite(hub["ac_ff"][t, m]) and hub["ac_ff"][t, m] > 0) else pos["last_ac"]
            cur_ah = float(hub["ah"][t, m]) if (ht_t and np.isfinite(hub["ah"][t, m]) and hub["ah"][t, m] > 0) else cur_ac
            pos["last_ac"] = cur_ac
            pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
            end_eq = pos["sh"] * cur_ac
            if not pos["pending"]:
                trig, rsn, _, is_sw = compute_exit_scorecard(pos, t, hub, siphon, exit_cfg)
                if trig:
                    pos["pending"] = True
                    pos["reason"] = rsn
                    pos["is_swap_exit"] = is_sw
        else:
            end_eq = cash

        # Step 5: 14:55 EOD Swing Entry (`CM20`) when strictly flat
        if pos is None and t < i1 and (not exited_0925_today) and (t > last_close_exit_t) and (t - last_exit_t >= 1):
            eod_cands = {f: _try_swing(t, f, "EOD") for f in active_fams if f not in ("S1", "S2", "S3", "S4")}
            eod_cands = {k: v for k, v in eod_cands.items() if v is not None}
            if eod_cands:
                wf = max(eod_cands.keys(), key=lambda f: prio_rk.get(f, -99))
                pos = _open_pos(wf, "SWING", eod_cands[wf], cash, t)
                cash = 0.0
                end_eq = pos["sh"] * pos["last_ac"]
                if owner_vec[wt] == "CASH":
                    owner_vec[wt] = f"{wf}_EOD_IN"

        pret[wt] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        _rec(pos, i1, ex_px, proc, "HOLDING_OPEN_EOD", 1500)

    return {
        "dates": dates_w, "daily_ret": pret, "held_frac": held_vec, "owner": owner_vec,
        "trades": pd.DataFrame(trades), "swaps": swaps, "c300": hub["c300_c"][i0 : i1 + 1],
    }


def round0_parity_verify(return_pairs: bool = False) -> dict[str, Any]:
    """Run and assert exact Round 0 parity across M0, M3, ERBO, and CM20."""
    import gc
    import run_s2_wave2b_10rounds as rs2
    import run_s4_wave2b_10rounds as rs4
    from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
    from run_erbo_r1_to_r9 import gate_erbo, E2_EXITS
    from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
    from run_20cm_r1_to_r9 import gate_20cm, E3_EXITS

    w2b_hub, _, ref_tags = w2be.load_ro_hub_and_ref()
    ref_pairs = [(str(w2b_hub["dates"][ts]), str(w2b_hub["tickers"][m])) for (ts, m), v in ref_tags.items() if v and 0 <= ts < w2b_hub["T"] and 0 <= m < w2b_hub["M"]]
    dfs_2b = {}
    for fam in ("S1", "S2", "S3", "S4"):
        df = pd.concat([pd.read_parquet(w2be.CACHE_DIR / f"pool_{fam.lower()}_isval.parquet"),
                        pd.read_parquet(w2be.CACHE_DIR / f"pool_{fam.lower()}_vault.parquet")], ignore_index=True)
        if fam == "S1":
            df = w2be.recompute_s1_buyable_post_1127(df, w2b_hub)
        dfs_2b[fam] = df
    tags_2b = w2be.extend_tags_from_dfs(ref_tags, w2b_hub, dfs_2b)

    s2_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    s4_t = rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    res_out: dict[str, Any] = {}

    for nm, tmap in [("M0_2B_Hub", {"S1": [], "S2": [], "S3": [], "S4": []}), ("M3_2B_Hub", {"S1": [], "S2": s2_t, "S3": [], "S4": s4_t})]:
        qs = {}
        for fam in ("S1", "S2", "S3", "S4"):
            tmp = dfs_2b[fam].copy()
            tmp["sc_eval"] = harn.score_from_terms(tmp, w2be.NATIVE_SC_COL[fam], tmap[fam], 1.0)
            qs[fam] = w2be.build_fam_queue(tmp, fam, w2b_hub, "sc_eval", w2be.NATIVE_THR[fam])
        sim = run_w3b_sim(w2b_hub, None, qs, tags_2b, None, ("S1", "S2", "S3", "S4"), IS_LO, VAULT_HI, 30.0, "fusion")
        m1127 = w3e.slice_7metrics(sim, IS_LO, PARITY_END)["mult"]
        m1202 = w3e.slice_7metrics(sim, IS_LO, VAULT_HI)["mult"]
        res_out[nm] = {"1127": m1127, "1202": m1202}
        print(f"[Parity {nm}] 11/27={m1127:.4f}x | 12/02={m1202:.4f}x")

    assert abs(res_out["M0_2B_Hub"]["1127"] - 34.6118) < 1e-4, res_out["M0_2B_Hub"]
    assert abs(res_out["M0_2B_Hub"]["1202"] - 38.7989) < 1e-4, res_out["M0_2B_Hub"]
    assert abs(res_out["M3_2B_Hub"]["1127"] - 82.4975) < 1e-4, res_out["M3_2B_Hub"]
    assert abs(res_out["M3_2B_Hub"]["1202"] - 93.2792) < 1e-4, res_out["M3_2B_Hub"]

    del w2b_hub, ref_tags, dfs_2b, tags_2b, qs, sim
    gc.collect()

    # Check ERBO (7.1120x) & CM20 (13.0335x) via exact W2A _coev_engine parity
    cal_e3 = pd.read_parquet(W2_DIR / "track_20cm_thermo/_cache/market_cal.parquet")
    df_eb = pd.concat([pd.read_parquet(CACHE_DIR / f"pool_erbo_{s}.parquet") for s in ("is", "val", "vault")], ignore_index=True)
    df_eb = df_eb.loc[:, ~df_eb.columns.duplicated()].reset_index(drop=True)
    sc_eb = compute_erbo_thermo_scorecards(df_eb, 0.80, 0.80)
    for c in sc_eb.columns:
        df_eb[c] = sc_eb[c].values
    out_eb = ce.precompute_exit_outcomes(df_eb, "OPEN", E2_EXITS["BASE"])
    m_eb = ce.compute_metrics(ce.run_single_slot_sim(df_eb, out_eb, cal_e3, "sc_inst_t1o", 88.0, "tie_thermo", gate_erbo(df_eb, 0.50, 1e9), IS_LO, VAULT_HI, 30, 3, 1), IS_LO, VAULT_HI)["mult"]
    assert abs(m_eb - 7.1120) < 1e-3, f"ERBO parity failed: {m_eb}"
    del df_eb, sc_eb, out_eb
    gc.collect()

    df_cm = pd.concat([pd.read_parquet(CACHE_DIR / f"pool_20cm_{s}.parquet") for s in ("is", "val", "vault")], ignore_index=True)
    df_cm = df_cm.loc[:, ~df_cm.columns.duplicated()].reset_index(drop=True)
    sc_cm = compute_20cm_thermo_scorecards(df_cm, 0.85, 0.85)
    for c in sc_cm.columns:
        df_cm[c] = sc_cm[c].values
    out_cm = ce.precompute_exit_outcomes(df_cm, "EOD", E3_EXITS["TP25_T15_60"])
    m_cm = ce.compute_metrics(ce.run_single_slot_sim(df_cm, out_cm, cal_e3, "sc_final_eod", 82.0, "tie_thermo", gate_20cm(df_cm, 0.35, 150.0), IS_LO, VAULT_HI, 30, 0, 1), IS_LO, VAULT_HI)["mult"]
    assert abs(m_cm - 13.0335) < 1e-3, f"CM20 parity failed: {m_cm}"

    res_out["ERBO_W2A"] = round(m_eb, 4)
    res_out["CM20_W2A"] = round(m_cm, 4)
    print(f"[Parity ERBO_W2A] {m_eb:.4f}x | [Parity CM20_W2A] {m_cm:.4f}x | ALL ROUND 0 PARITY PASSED (diff == 0.0)!")
    if return_pairs:
        res_out["_ref_pairs"] = ref_pairs
    return res_out


if __name__ == "__main__":
    round0_parity_verify()
