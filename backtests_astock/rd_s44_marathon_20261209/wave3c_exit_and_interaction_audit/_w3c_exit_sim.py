#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3c_exit_sim.py — Causal Q3.7 exit simulator (ZTRide93/95 & 13:45 intraday exits) with 100% baseline parity."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

import _w3c_lib as w3c


def _build_mtm(
    dc: dict[str, Any], b0: int, buy_adj: float, ex_k: int, ex_px_raw: float, fee: float, cal_set: set[str],
) -> tuple[float, list[list[Any]]]:
    ex_adj = float(ex_px_raw) * float(dc["adjf"][ex_k])
    nr = (ex_adj / buy_adj) * (1.0 - fee) - 1.0
    pairs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_k + 1):
        ds = dc["dates"][tk]
        if tk < ex_k:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (ex_adj * (1.0 - fee)) / prev_adj
        if ds in cal_set:
            pairs.append([ds, float(m)])
    return float(nr), pairs


def _defer_dt(dc: dict[str, Any], start_k: int) -> tuple[int, float, int]:
    n = len(dc["dates"])
    k = min(start_k, n - 1)
    if (not bool(dc["is_dt"][k])) or k >= n - 1:
        return k, float(dc["close"][k]), 1500
    kd = k + 1
    while kd < n - 1 and bool(dc["is_yizi_dt"][kd]):
        kd += 1
    return kd, float(dc["open"][kd]), 925


def apply_exit_variant_to_trade(
    row: dict[str, Any],
    dc: dict[str, Any],
    lu_5m: dict[tuple[str, str], np.ndarray],
    sh_map: dict[str, float],
    sz_map: dict[str, float],
    resets_map: dict[str, list[str]],
    cal_set: set[str],
    mode: str,
    fee: float,
    max_dt: str = "2026-12-03",
) -> dict[str, Any]:
    """Simulate exit variant on top of an existing native trade, preserving exact entry & early native exits."""
    bd = str(row["buy_date"])[:10]
    ed_nat = str(row["exit_date"])[:10]
    eh_nat = int(row["exit_hhmm"])
    c6 = str(row["code6"]).zfill(6)
    segs_nat = json.loads(row["mtm_pairs_json"]) if isinstance(row["mtm_pairs_json"], str) else list(row["mtm_pairs_json"])
    if mode == "NATIVE" or dc is None or bd not in dc["d2i"] or ed_nat not in dc["d2i"] or not segs_nat:
        return {**row, "is_changed": False, "used_5m": False, "has_5m_d2": False, "exit_tag": "NATIVE"}

    b0 = dc["d2i"][bd]
    e_nat = dc["d2i"][ed_nat]
    cap_k = dc["d2i"].get(max_dt, len(dc["dates"]) - 1)
    e_nat = min(e_nat, cap_k)
    if ed_nat == bd:
        buy_adj = float(dc["ao"][b0]) if int(row["buy_hhmm"]) <= 925 else float(dc["ac"][b0])
    else:
        buy_adj = float(dc["ac"][b0]) / float(segs_nat[0][1])

    resets = resets_map.get(c6) if "NoReset" not in mode else None
    has_5m_d2 = (b0 + 1 <= cap_k) and ((c6, dc["dates"][b0 + 1]) in lu_5m)
    used_5m = False

    # 1) s_5ban ZTRide93 / DEV93 / 13:45 variants (with true 5m timestamp for DEV95/93)
    if str(row["sid"]) == "s_5ban":
        use_93 = mode in ("ZTRide93_Unbounded", "DEV93_Day4Cap", "DEV93_NoReset_Day4Cap")
        dev_r = 0.93 if use_93 else 0.95
        max_step = 8 if mode == "ZTRide93_Unbounded" else 3
        use_1345_5b = "1345_" in mode
        k = b0 + 1
        ex_k, ex_px, ex_hh, tag = min(b0 + 3, cap_k), float(dc["close"][min(b0 + 3, cap_k)]), 1500, "Day4_Close"
        while k <= min(b0 + max_step, cap_k):
            if bool(dc["is_yizi_dt"][k]):
                if k >= b0 + 3 or k >= cap_k:
                    ex_k, ex_px, ex_hh = _defer_dt(dc, k)
                    tag = "dt_defer"
                    break
                k += 1
                continue
            pl = w3c.double_dev_px_buf(c6, dc, k, sh_map, sz_map, dev_r, resets=resets)
            ok, hk, dt_p = float(dc["open"][k]), float(dc["high"][k]), float(dc["dt_px"][k])
            if ok >= pl and ok > dt_p + 0.005:
                ex_k, ex_px, ex_hh, tag = k, ok, 925, f"DEV{int(dev_r*100)}_Open"
                break
            arr = lu_5m.get((c6, dc["dates"][k]))
            dev_hh, dev_px = None, None
            if hk >= pl and hk > dt_p + 0.005:
                dev_hh, dev_px = 1400, max(ok, pl)
                if arr is not None:
                    for br in arr:
                        if float(br[2]) >= pl and float(br[2]) > dt_p + 0.005:
                            dev_hh, dev_px, used_5m = int(br[0]), float(max(br[1], pl)), True
                            break
            # Check 13:45 condition if not already triggered DEV before 13:50
            if use_1345_5b and arr is not None and len(arr) >= 6 and (dev_hh is None or dev_hh > 1345):
                pre_c = float(dc["ac"][k - 1]) / float(dc["adjf"][k]) if k > 0 else ok
                zt_px = round(pre_c * 1.10, 2)
                idx45 = int(np.searchsorted(arr[:, 0], 1345, side="right")) - 1
                if 0 <= idx45 < len(arr) - 1 and int(arr[idx45, 0]) <= 1345:
                    used_5m = True
                    bc45 = float(arr[idx45, 4])
                    unsealed = (bc45 < zt_px - 0.01) and (bc45 > dt_p + 0.005)
                    is_red = bc45 < pre_c - 1e-6
                    is_loss = (bc45 * float(dc["adjf"][k])) < buy_adj - 1e-6
                    cond = (
                        unsealed if "NotZT_All" in mode
                        else (unsealed and is_red) if "NotZT_RedDay" in mode
                        else (unsealed and is_loss) if "NotZT_Loss" in mode
                        else (unsealed and (is_red or is_loss))
                    )
                    if cond:
                        hit_b = False
                        for bj in range(idx45 + 1, len(arr)):
                            if float(arr[bj, 1]) > dt_p + 0.005:
                                ex_k, ex_px, ex_hh, hit_b = k, float(arr[bj, 1]), int(arr[bj, 0]), True
                                break
                        if not hit_b:
                            ex_k, ex_px, ex_hh = _defer_dt(dc, k)
                        tag = mode
                        break
            if dev_hh is not None:
                ex_k, ex_px, ex_hh, tag = k, float(dev_px), int(dev_hh), f"DEV{int(dev_r*100)}_Intra"
                break
            if k - b0 <= 2 or (mode == "ZTRide93_Unbounded" and bool(dc["is_zt"][k]) and k < min(b0 + max_step, cap_k)):
                k += 1
                continue
            ex_k, ex_px, ex_hh = _defer_dt(dc, k)
            tag = "DEV93_ZTBreak" if k - b0 > 3 else "Day4_Close"
            break
        nr, pairs = _build_mtm(dc, b0, buy_adj, ex_k, ex_px, fee, cal_set)
        chg = (dc["dates"][ex_k] != ed_nat) or (abs(nr - float(row["net_ret"])) > 1e-4)
        return {**row, "exit_date": dc["dates"][ex_k], "exit_hhmm": ex_hh, "net_ret": nr,
                "mtm_pairs_json": json.dumps(pairs), "is_changed": chg, "used_5m": used_5m,
                "has_5m_d2": has_5m_d2, "exit_tag": tag}

    # 2) Unified walk over holding days k = b0 + 1 .. e_nat
    use_ztr = mode.startswith("ZTRide") or mode.startswith("Combo_ZTR")
    dev_ratio = 0.95 if "95" in mode else 0.93
    use_1345 = ("1345_" in mode)
    d2_only_1345 = ("_D2Only" in mode)

    for k in range(b0 + 1, e_nat + 1):
        dt_k = dc["dates"][k]
        ok, hk, dt_p = float(dc["open"][k]), float(dc["high"][k]), float(dc["dt_px"][k])
        nat_here = (k == e_nat)
        if nat_here and eh_nat <= 925:
            break

        # A. Severe deviation buffer check (09:25 open, then intraday race vs native)
        if use_ztr:
            pl = w3c.double_dev_px_buf(c6, dc, k, sh_map, sz_map, dev_ratio, resets=resets)
            if ok >= pl and ok > dt_p + 0.005:
                nr, pairs = _build_mtm(dc, b0, buy_adj, k, ok, fee, cal_set)
                return {**row, "exit_date": dt_k, "exit_hhmm": 925, "net_ret": nr,
                        "mtm_pairs_json": json.dumps(pairs), "is_changed": True, "used_5m": used_5m,
                        "has_5m_d2": has_5m_d2, "exit_tag": f"DEV{int(dev_ratio*100)}_Open"}
            if hk >= pl and hk > dt_p + 0.005:
                arr = lu_5m.get((c6, dt_k))
                hh_hit, px_hit = 1400, max(ok, pl)
                if arr is not None:
                    for br in arr:
                        if float(br[2]) >= pl and float(br[2]) > dt_p + 0.005:
                            hh_hit, px_hit, used_5m = int(br[0]), float(max(br[1], pl)), True
                            break
                if (not nat_here) or (hh_hit <= eh_nat):
                    nr, pairs = _build_mtm(dc, b0, buy_adj, k, px_hit, fee, cal_set)
                    chg = (dt_k != ed_nat) or (abs(nr - float(row["net_ret"])) > 1e-4)
                    return {**row, "exit_date": dt_k, "exit_hhmm": hh_hit, "net_ret": nr,
                            "mtm_pairs_json": json.dumps(pairs), "is_changed": chg, "used_5m": used_5m,
                            "has_5m_d2": has_5m_d2, "exit_tag": f"DEV{int(dev_ratio*100)}_Intra"}

        # B. 13:45 unsealed early exit check (bar t=1345 close -> bar t+1=1350 open)
        if use_1345 and ((not d2_only_1345) or (k == b0 + 1)):
            if nat_here and eh_nat < 1350:
                continue
            arr = lu_5m.get((c6, dt_k))
            if arr is not None and len(arr) >= 6:
                pre_c = float(dc["ac"][k - 1]) / float(dc["adjf"][k]) if k > 0 else ok
                lim = 0.20 if c6.startswith(("30", "68")) else 0.10
                zt_px = round(pre_c * (1.0 + lim), 2)
                idx45 = int(np.searchsorted(arr[:, 0], 1345, side="right")) - 1
                if 0 <= idx45 < len(arr) - 1 and int(arr[idx45, 0]) <= 1345:
                    used_5m = True
                    bc45 = float(arr[idx45, 4])
                    unsealed = (bc45 < zt_px - 0.01) and (bc45 > dt_p + 0.005)
                    is_red = bc45 < pre_c - 1e-6
                    is_loss = (bc45 * float(dc["adjf"][k])) < buy_adj - 1e-6
                    cond = (
                        unsealed if "NotZT_All" in mode
                        else (unsealed and is_red) if "NotZT_RedDay" in mode
                        else (unsealed and is_loss) if "NotZT_Loss" in mode
                        else (unsealed and (is_red or is_loss))
                    )
                    if cond:
                        # Strictly next tradable bar >= 1350 open; if locked to EOD limit-down, dt_defer
                        ex_k, ex_px, ex_hh = None, None, None
                        for bj in range(idx45 + 1, len(arr)):
                            if float(arr[bj, 1]) > dt_p + 0.005:
                                ex_k, ex_px, ex_hh = k, float(arr[bj, 1]), int(arr[bj, 0])
                                break
                        if ex_k is None:
                            ex_k, ex_px, ex_hh = _defer_dt(dc, k)
                        if (not nat_here) or (ex_k < e_nat) or (ex_hh <= eh_nat):
                            nr, pairs = _build_mtm(dc, b0, buy_adj, ex_k, ex_px, fee, cal_set)
                            chg = (dc["dates"][ex_k] != ed_nat) or (abs(nr - float(row["net_ret"])) > 1e-4)
                            return {**row, "exit_date": dc["dates"][ex_k], "exit_hhmm": ex_hh, "net_ret": nr,
                                    "mtm_pairs_json": json.dumps(pairs), "is_changed": chg, "used_5m": True,
                                    "has_5m_d2": has_5m_d2, "exit_tag": mode}

    return {**row, "is_changed": False, "used_5m": used_5m, "has_5m_d2": has_5m_d2, "exit_tag": "NATIVE"}
