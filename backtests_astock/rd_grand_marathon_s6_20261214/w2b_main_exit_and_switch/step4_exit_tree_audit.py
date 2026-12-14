#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_exit_tree_audit.py — 10-strategy exit-tree cross-era audit with strict 5m PIT matched-sample control."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
W3_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"
S5_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214"
MARATHON = SIM / "backtests_astock/rd_s44_marathon_20261209"
WAVE3C = MARATHON / "wave3c_exit_and_interaction_audit"
WAVE5B = MARATHON / "wave5b_forward_mirror_audit"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
LINE23 = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"

for _p in (W3_DIR, S5_DIR / "tier3", S5_DIR / "regime_prio", S5_DIR / "gate5_s5", WAVE3C, WAVE5B, JW_DIR, LINE23):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w3_joint_eval as w3j  # noqa: E402
import _w3c_lib as w3c  # noqa: E402
import _w3c_exit_sim as wes  # noqa: E402
import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402
import _jw_eval as jwe  # noqa: E402
from _atomic_common import calc_120bps_daily_nav  # noqa: E402


def load_strict_5m_pit(need_codes: set[str]) -> dict[tuple[str, str], np.ndarray]:
    """Load ONLY sim-portfolio/data/all_strategies_5m_complete_pit.parquet for matched-sample control."""
    fp = SIM / "data/all_strategies_5m_complete_pit.parquet"
    dset = ds.dataset(str(fp), format="parquet")
    cols = ["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]
    tbl = dset.to_table(columns=cols, filter=ds.field("c6").isin(sorted(need_codes)))
    pdf = tbl.to_pandas()
    lu: dict[tuple[str, str], np.ndarray] = {}
    if pdf.empty:
        return lu
    pdf["_c6"] = pdf["c6"].astype(str).str.zfill(6)
    pdf["_dt"] = pdf["date"].astype(str).str[:10]
    pdf["_hh"] = pdf["hhmm_int"].astype(int)
    pdf = pdf.sort_values(["_c6", "_dt", "_hh"], kind="mergesort")
    for (c6z, dt), grp in pdf.groupby(["_c6", "_dt"], sort=False):
        lu[(c6z, dt)] = grp[["_hh", "open", "high", "low", "close", "volume", "amount"]].to_numpy(dtype=np.float64)
    return lu


def _build_mtm(dc: dict[str, Any], b0: int, buy_adj: float, ex_k: int, ex_px_raw: float, fee: float, cal_set: set[str]) -> tuple[float, list[list[Any]]]:
    ex_adj = float(ex_px_raw) * float(dc["adjf"][ex_k])
    nr = (ex_adj / buy_adj) * (1.0 - fee) - 1.0
    pairs: list[list[Any]] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_k + 1):
        ds_s = dc["dates"][tk]
        if tk < ex_k:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            m = ac_t / prev_adj
            prev_adj = ac_t
        else:
            m = (ex_adj * (1.0 - fee)) / prev_adj
        if ds_s in cal_set:
            pairs.append([ds_s, float(m)])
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


def _pre_c(dc: dict[str, Any], k: int) -> float:
    if k <= 0:
        return float(dc["open"][0])
    return float(dc["ac"][k - 1]) / float(dc["adjf"][k])


def _has_full_5m(lu_5m: dict[tuple[str, str], np.ndarray], dc: dict[str, Any], c6: str, b0: int, e_nat: int) -> bool:
    if dc is None or e_nat <= b0:
        return False
    for k in range(b0 + 1, e_nat + 1):
        if (c6, dc["dates"][k]) not in lu_5m:
            return False
    return True


def sim_exit_variant_row(
    row: dict[str, Any], dc: dict[str, Any] | None, lu_5m: dict[tuple[str, str], np.ndarray],
    lu_5m_pit: dict[tuple[str, str], np.ndarray], sh_map: dict[str, float], sz_map: dict[str, float],
    resets_map: dict[str, list[str]], cal_set: set[str], mode: str, fee: float = 0.0080,
) -> dict[str, Any]:
    bd, ed_nat, eh_nat = str(row["buy_date"])[:10], str(row["exit_date"])[:10], int(row["exit_hhmm"])
    c6, sid = str(row["code6"]).zfill(6), str(row["sid"])
    segs_nat = json.loads(row["mtm_pairs_json"]) if isinstance(row["mtm_pairs_json"], str) else list(row["mtm_pairs_json"])
    if dc is None or bd not in dc["d2i"] or ed_nat not in dc["d2i"] or not segs_nat:
        return {**row, "is_changed": False, "has_5m_pit": False, "has_5m_uni": False, "exit_tag": "SKIP"}

    b0, e_nat = dc["d2i"][bd], dc["d2i"][ed_nat]
    has_5m_pit = _has_full_5m(lu_5m_pit, dc, c6, b0, e_nat)
    has_5m_uni = _has_full_5m(lu_5m, dc, c6, b0, e_nat)
    if mode == "NATIVE":
        return {**row, "is_changed": False, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni, "exit_tag": "NATIVE"}

    if ed_nat == bd:
        buy_adj = float(dc["ao"][b0]) if int(row["buy_hhmm"]) <= 925 else float(dc["ac"][b0])
    else:
        buy_adj = float(dc["ac"][b0]) / float(segs_nat[0][1])

    def _ret_row(ex_k: int, ex_px: float, ex_hh: int, tag: str) -> dict[str, Any]:
        nr, pairs = _build_mtm(dc, b0, buy_adj, ex_k, ex_px, fee, cal_set)
        chg = (dc["dates"][ex_k] != ed_nat) or (abs(nr - float(row["net_ret"])) > 1e-4)
        return {
            **row, "exit_date": dc["dates"][ex_k], "exit_hhmm": ex_hh, "net_ret": nr,
            "mtm_pairs_json": json.dumps(pairs), "is_changed": chg,
            "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni, "exit_tag": tag,
        }

    # s_5ban delegates to _w3c_exit_sim variants + Day3Cap / Unseal0925
    if sid == "s_5ban":
        if mode in ("DEV93_Day4Cap", "ZTRide93_Unbounded", "1345_NotZT_RedDay"):
            res = wes.apply_exit_variant_to_trade(row, dc, lu_5m, sh_map, sz_map, resets_map, cal_set, mode, fee)
            return {**res, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni}
        if mode == "DEV90_Day4Cap":
            for k in range(b0 + 1, min(b0 + 4, len(dc["dates"]))):
                if bool(dc["is_yizi_dt"][k]):
                    continue
                pl = w3c.double_dev_px_buf(c6, dc, k, sh_map, sz_map, 0.90, resets=resets_map.get(c6))
                ok, hk, dt_p = float(dc["open"][k]), float(dc["high"][k]), float(dc["dt_px"][k])
                if ok >= pl and ok > dt_p + 0.005:
                    return _ret_row(k, ok, 925, "DEV90_Open")
                if hk >= pl and hk > dt_p + 0.005:
                    arr = lu_5m.get((c6, dc["dates"][k]))
                    hh_h, px_h = 1400, max(ok, pl)
                    if arr is not None:
                        for br in arr:
                            if float(br[2]) >= pl and float(br[2]) > dt_p + 0.005:
                                hh_h, px_h = int(br[0]), float(max(br[1], pl))
                                break
                    return _ret_row(k, px_h, hh_h, "DEV90_Intra")
            return {**row, "is_changed": False, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni, "exit_tag": "NATIVE"}
        if mode == "DEV95_Day3Cap" and e_nat > b0 + 2:
            k = b0 + 2
            ex_k, ex_px, ex_hh = _defer_dt(dc, k)
            if ex_k < e_nat or (ex_k == e_nat and ex_hh <= eh_nat):
                return _ret_row(ex_k, ex_px, ex_hh, "Day3_Cap")
        if mode == "UNSEAL_0925_CUT_NEG" and (not bool(dc["is_zt"][b0])) and b0 + 1 <= e_nat:
            k1 = b0 + 1
            pc1, o1, dt1 = _pre_c(dc, k1), float(dc["open"][k1]), float(dc["dt_px"][k1])
            if pc1 > 0 and (o1 / pc1 - 1.0) < 0.0 and o1 > dt1 + 0.005:
                return _ret_row(k1, o1, 925, "Unseal_0925_Neg")
        return {**row, "is_changed": False, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni, "exit_tag": "NATIVE"}


    # 20cm (L4/L2/L1) exits
    if sid.startswith("s_20cm_"):
        if mode == "E1_T1_0925" and b0 + 1 < len(dc["dates"]):
            k1 = b0 + 1
            while k1 < len(dc["dates"]) - 1 and bool(dc["is_yizi_dt"][k1]):
                k1 += 1
            if k1 < e_nat or (k1 == e_nat and 925 <= eh_nat):
                return _ret_row(k1, float(dc["open"][k1]), 925, "E1_T1_0925")
        elif mode == "E2_T1_1455" and b0 + 1 < len(dc["dates"]):
            ex_k, ex_px, ex_hh = _defer_dt(dc, b0 + 1)
            return _ret_row(ex_k, ex_px, ex_hh, "E2_T1_1455")
        elif mode in ("T1_WEAK_OPEN_M3", "T1_WEAK_OPEN_0") and (not bool(dc["is_zt"][b0])) and b0 + 1 <= e_nat:
            k1 = b0 + 1
            pc1, o1, dt1 = _pre_c(dc, k1), float(dc["open"][k1]), float(dc["dt_px"][k1])
            thr = -0.03 if mode == "T1_WEAK_OPEN_M3" else 0.0
            if pc1 > 0 and (o1 / pc1 - 1.0) < thr and o1 > dt1 + 0.005:
                return _ret_row(k1, o1, 925, mode)
        elif mode == "ZTRide93" and bool(dc["is_zt"][b0]):
            res = wes.apply_exit_variant_to_trade(row, dc, lu_5m, sh_map, sz_map, resets_map, cal_set, "ZTRide93", fee)
            return {**res, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni}
        return {**row, "is_changed": False, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni, "exit_tag": "NATIVE"}

    # s_high DEV95 / DEV90 / DEV_OFF full re-walk (for relaxation & tightening)
    if sid == "s_high" and mode in ("DEV95", "DEV90", "DEV_OFF"):
        drat = 0.95 if mode == "DEV95" else (0.90 if mode == "DEV90" else 999.0)
        imm_used = False
        for k in range(b0 + 1, min(b0 + 9, len(dc["dates"]))):
            if bool(dc["is_yizi_dt"][k]):
                continue
            ok, hk, ck, dt_p = float(dc["open"][k]), float(dc["high"][k]), float(dc["close"][k]), float(dc["dt_px"][k])
            if drat < 10.0:
                pl = w3c.double_dev_px_buf(c6, dc, k, sh_map, sz_map, drat, resets=resets_map.get(c6))
                if ok >= pl and ok > dt_p + 0.005:
                    return _ret_row(k, ok, 925, f"{mode}_Open")
                if hk >= pl and hk > dt_p + 0.005:
                    arr = lu_5m.get((c6, dc["dates"][k]))
                    hh_h, px_h = 1400, max(ok, pl)
                    if arr is not None:
                        for br in arr:
                            if float(br[2]) >= pl and float(br[2]) > dt_p + 0.005:
                                hh_h, px_h = int(br[0]), float(max(br[1], pl))
                                break
                    return _ret_row(k, px_h, hh_h, f"{mode}_Intra")
            if bool(dc["is_zt"][k]):
                continue
            if (not imm_used) and (ck > ok):
                imm_used = True
                continue
            ex_k, ex_px, ex_hh = _defer_dt(dc, k)
            return _ret_row(ex_k, ex_px, ex_hh, f"{mode}_Break")
        ex_k, ex_px, ex_hh = _defer_dt(dc, min(b0 + 8, len(dc["dates"]) - 1))
        return _ret_row(ex_k, ex_px, ex_hh, f"{mode}_Max")


    if mode in ("ZTRide93", "1345_NotZT_RedDay", "1345_NotZT_Loss"):
        res = wes.apply_exit_variant_to_trade(row, dc, lu_5m, sh_map, sz_map, resets_map, cal_set, mode, fee)
        return {**res, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni}

    if mode == "STRIP_FIRST_YANG" and bool(dc["is_zt"][b0]):
        boards = 2 if sid in ("s_1to2", "s_2to3") else (3 if sid == "s_3to4" else 4)
        for k in range(b0 + 1, e_nat):
            if bool(dc["is_zt"][k]):
                boards += 1
                continue
            ok, ck, pck = float(dc["open"][k]), float(dc["close"][k]), _pre_c(dc, k)
            is_imm = ((boards >= 3) and (ck >= pck * 1.02)) if sid == "s_1to2" else (ck > ok and (sid == "s_high" or ck >= pck))
            if is_imm:
                ex_k, ex_px, ex_hh = _defer_dt(dc, k)
                return _ret_row(ex_k, ex_px, ex_hh, "Strip_First_Yang")

    if mode in ("UNSEAL_0925_CUT_05", "UNSEAL_0925_CUT_NEG") and (not bool(dc["is_zt"][b0])) and b0 + 1 <= e_nat:
        k1 = b0 + 1
        pc1, o1, dt1 = _pre_c(dc, k1), float(dc["open"][k1]), float(dc["dt_px"][k1])
        thr = 0.005 if mode == "UNSEAL_0925_CUT_05" else 0.0
        if pc1 > 0 and (o1 / pc1 - 1.0) < thr and o1 > dt1 + 0.005:
            if k1 < e_nat or 925 <= eh_nat:
                return _ret_row(k1, o1, 925, mode)

    if mode in ("T1_1030_VWAP", "T1_1030_UNSEAL", "T1_0935_WEAK", "1345_GUARD_TIGHT_75"):
        for k in range(b0 + 1, e_nat + 1):
            nat_here = (k == e_nat)
            if nat_here and eh_nat <= 925:
                break
            dt_k = dc["dates"][k]
            arr = lu_5m.get((c6, dt_k))
            if arr is None or len(arr) < 4:
                continue
            ok, dt_p = float(dc["open"][k]), float(dc["dt_px"][k])
            pc_k = _pre_c(dc, k)
            zt_k = round(pc_k * 1.10, 2)
            pk, cv, ca = ok, 0.0, 0.0
            for bi in range(len(arr) - 1):
                hh = int(arr[bi, 0])
                bh, bc = float(arr[bi, 2]), float(arr[bi, 4])
                cv += float(arr[bi, 5]); ca += float(arr[bi, 6])
                vw = (ca / cv) if cv > 0 else bc
                if bh > pk:
                    pk = bh
                if bh <= dt_p + 0.005:
                    continue
                sealed = bc >= zt_k - 0.01
                trig = False
                if mode == "T1_0935_WEAK" and k == b0 + 1 and hh == 935 and not sealed:
                    trig = (bc < ok) or (pc_k > 0 and (bc / pc_k - 1.0) < 0.05)
                elif mode == "T1_1030_VWAP" and hh == 1030 and not sealed and bc < vw:
                    trig = True
                elif mode == "T1_1030_UNSEAL" and k == b0 + 1 and hh == 1030 and not sealed:
                    trig = True
                elif mode == "1345_GUARD_TIGHT_75" and hh >= 1345 and not sealed and pc_k > 0:
                    trig = (pk >= pc_k * 1.085) and (bc <= pc_k * 1.075)
                if trig:
                    for bj in range(bi + 1, len(arr)):
                        if float(arr[bj, 1]) > dt_p + 0.005:
                            ex_k, ex_px, ex_hh = k, float(arr[bj, 1]), int(arr[bj, 0])
                            if (not nat_here) or (ex_hh <= eh_nat):
                                return _ret_row(ex_k, ex_px, ex_hh, mode)
                            break
                    break
    return {**row, "is_changed": False, "has_5m_pit": has_5m_pit, "has_5m_uni": has_5m_uni, "exit_tag": "NATIVE"}


def sim_fangong_variant_row(
    row: dict[str, Any], px_map: dict[str, dict[str, Any]], mode: str, fee: float = 0.0080,
) -> dict[str, Any]:
    if mode == "NATIVE":
        return {**row, "is_changed": False, "has_5m_pit": False, "has_5m_uni": False, "exit_tag": "NATIVE"}
    bd = str(row["buy_date"])[:10]
    legs = json.loads(row["legs_json"]) if isinstance(row.get("legs_json"), str) and row.get("legs_json") else []
    if not legs:
        return {**row, "is_changed": False, "has_5m_pit": False, "has_5m_uni": False, "exit_tag": "SKIP"}
    tgt_off = 1 if mode == "FG_D2_CLOSE" else (2 if mode == "FG_D3_CLOSE" else 0)
    leg_rets, ed_max = [], bd
    for lg in legs:
        c6 = str(lg["code6"]).zfill(6)
        dc = px_map.get(c6)
        if dc is None or bd not in dc["d2i"]:
            leg_rets.append(float(lg["net_ret"]))
            continue
        b0 = dc["d2i"][bd]
        b_adj = float(dc["ao"][b0])
        ex_k, ex_px, _ = _defer_dt(dc, min(b0 + tgt_off, len(dc["dates"]) - 1))
        ex_adj = float(ex_px) * float(dc["adjf"][ex_k])
        leg_rets.append((ex_adj / b_adj) * (1.0 - fee) - 1.0)
        if dc["dates"][ex_k] > ed_max:
            ed_max = dc["dates"][ex_k]
    nr = float(np.mean(leg_rets))
    return {
        **row, "exit_date": ed_max, "exit_hhmm": 1500, "net_ret": nr,
        "mtm_pairs_json": json.dumps([[bd, 1.0 + nr]]),
        "is_changed": abs(nr - float(row["net_ret"])) > 1e-4,
        "has_5m_pit": False, "has_5m_uni": False, "exit_tag": mode,
    }


def _eval_exit_df(
    sid: str, mode: str, base_df: pd.DataFrame, var_df: pd.DataFrame,
    cal_idx: dict[str, int], c3_arr: np.ndarray, sample_scope: str,
) -> list[dict[str, Any]]:
    if sample_scope == "pit5m_matched":
        m_sub = var_df["has_5m_pit"].fillna(False).to_numpy(bool)
        b_sub = base_df.loc[m_sub].reset_index(drop=True)
        v_sub = var_df.loc[m_sub].reset_index(drop=True)
    else:
        b_sub = base_df.reset_index(drop=True)
        v_sub = var_df.reset_index(drop=True)

    rows = []
    periods = [("ALL_5Y", "2021-11-16", "2026-12-03"), ("IS_21_24", "2021-11-16", "2024-12-31"),
               ("Y2025", "2025-02-13", "2025-12-31"), ("Y2026_OOS", "2026-01-01", "2026-12-03"),
               ("P25_26", "2025-02-13", "2026-12-03")]
    for pnm, lo, hi in periods:
        mb = (b_sub["buy_date"] >= lo) & (b_sub["buy_date"] <= hi)
        pb, pv = b_sub.loc[mb], v_sub.loc[mb]
        if pv.empty:
            continue
        rb = pb["net_ret"].to_numpy(float)
        rv = pv["net_ret"].to_numpy(float)
        rv120 = (1.0 + rv) / 0.992 * 0.988 - 1.0
        chg = pv["is_changed"].fillna(False).to_numpy(bool)
        c3_m = []
        for bd, ed in zip(pv["buy_date"].astype(str).str[:10], pv["exit_date"].astype(str).str[:10]):
            i0, i1 = cal_idx.get(bd), cal_idx.get(ed)
            c3_m.append(float(np.prod(1.0 + c3_arr[i0 : i1 + 1]) - 1.0) if (i0 is not None and i1 is not None and i1 >= i0) else 0.0)
        c3_a = np.asarray(c3_m, float)
        dew_v = float(pv.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
        dew_b = float(pb.groupby("buy_date")["net_ret"].mean().mean() * 100.0)
        rows.append({
            "sid": sid, "mode": mode, "sample_scope": sample_scope, "period": pnm,
            "n": int(len(rv)), "chg_n": int(chg.sum()),
            "wr80%": round(float((rv > 0).mean() * 100.0), 1),
            "base_avg80%": round(float(rb.mean() * 100.0), 2),
            "avg80%": round(float(rv.mean() * 100.0), 2),
            "delta_avg_pp": round(float((rv.mean() - rb.mean()) * 100.0), 2),
            "delta_dew_pp": round(dew_v - dew_b, 2),
            "avg120%": round(float(rv120.mean() * 100.0), 2),
            "med80%": round(float(np.median(rv) * 100.0), 2),
            "bl7%": round(float((rv < -0.07).mean() * 100.0), 1),
            "ex300_avg80_pp": round(float((rv.mean() - c3_a.mean()) * 100.0), 2),
            "chain_nav80x": round(float(np.prod(1.0 + rv)), 3),
            "base_chain80x": round(float(np.prod(1.0 + rb)), 3),
            "chg_imp_n": int(np.sum(rv[chg] > rb[chg] + 1e-6)) if chg.any() else 0,
            "chg_delta_pp": round(float((rv[chg] - rb[chg]).mean() * 100.0), 2) if chg.any() else 0.0,
        })
    return rows


STRAT_MODES = {
    "s_1to2": ["NATIVE", "STRIP_FIRST_YANG", "T1_1030_VWAP", "T1_1030_UNSEAL", "T1_0935_WEAK", "1345_GUARD_TIGHT_75", "1345_NotZT_RedDay", "1345_NotZT_Loss", "ZTRide93"],
    "s_2to3": ["NATIVE", "STRIP_FIRST_YANG", "UNSEAL_0925_CUT_05", "UNSEAL_0925_CUT_NEG", "T1_1030_VWAP", "T1_1030_UNSEAL", "T1_0935_WEAK", "1345_GUARD_TIGHT_75", "1345_NotZT_RedDay", "1345_NotZT_Loss", "ZTRide93"],
    "s_3to4": ["NATIVE", "STRIP_FIRST_YANG", "T1_1030_VWAP", "T1_1030_UNSEAL", "T1_0935_WEAK", "1345_GUARD_TIGHT_75", "1345_NotZT_RedDay", "1345_NotZT_Loss", "ZTRide93"],
    "s_4to5": ["NATIVE", "STRIP_FIRST_YANG", "T1_1030_VWAP", "T1_1030_UNSEAL", "T1_0935_WEAK", "1345_GUARD_TIGHT_75", "1345_NotZT_RedDay", "1345_NotZT_Loss", "ZTRide93"],
    "s_high": ["NATIVE", "STRIP_FIRST_YANG", "DEV95", "DEV90", "DEV_OFF", "UNSEAL_0925_CUT_05", "UNSEAL_0925_CUT_NEG", "T1_1030_VWAP", "T1_0935_WEAK", "1345_NotZT_RedDay"],
    "s_5ban": ["NATIVE", "DEV93_Day4Cap", "DEV90_Day4Cap", "ZTRide93_Unbounded", "DEV95_Day3Cap", "UNSEAL_0925_CUT_NEG", "1345_NotZT_RedDay"],
    "s_20cm_l4_v11": ["NATIVE", "E1_T1_0925", "E2_T1_1455", "T1_WEAK_OPEN_M3", "T1_WEAK_OPEN_0", "ZTRide93"],
    "s_20cm_l2_inst": ["NATIVE", "E1_T1_0925", "E2_T1_1455", "T1_WEAK_OPEN_M3", "T1_WEAK_OPEN_0", "ZTRide93"],
    "s_20cm_l1_lowopen": ["NATIVE", "E1_T1_0925", "E2_T1_1455", "T1_WEAK_OPEN_M3", "T1_WEAK_OPEN_0", "ZTRide93"],
    "s_fangong": ["NATIVE", "FG_D2_CLOSE", "FG_D3_CLOSE"],
}


def run_exit_audit() -> tuple[pd.DataFrame, dict[tuple[str, str], pd.DataFrame]]:
    t0 = time.time()
    ctx = w3j.load_track1_fast_ctx()
    cache, base = ctx["cache"], ctx["base"]
    px_b = pickle.load(open(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    px_map = w3c.build_unified_px_map(base["assets"], px_b)
    sh_map, sz_map = px_b["sh_map"], px_b["sz_map"]
    resets_map = w3c.load_severe_resets_map()

    cal = np.concatenate([np.asarray(cache["cal_h"], dtype="<U10"), np.asarray(cache["cal_l"], dtype="<U10")])
    c3_arr = np.concatenate([np.asarray(cache["r2_p13"]["c300"], float), np.asarray(cache["r3_clean"]["c300"], float)])
    cal_idx = {str(d): i for i, d in enumerate(cal)}
    cal_set = set(px_map.get("000001", {}).get("dates", [])) | set(cal)

    pool_all = pd.concat([cache["v2_p13"], cache["v3_clean"]], ignore_index=True)
    pool_all["buy_date"] = pool_all["buy_date"].astype(str).str[:10]
    pool_all["exit_date"] = pool_all["exit_date"].astype(str).str[:10]
    pool_all["code6"] = pool_all["code6"].astype(str).str.zfill(6)
    pool_exec = pool_all[(~pool_all["is_untrig"].fillna(False)) & (pool_all["buy_date"].isin(cal_idx))].copy()

    need_codes = set(pool_exec["code6"])
    lu_5m_uni = w3c.load_unified_5m_bars(base["assets"], need_codes)
    lu_5m_pit = load_strict_5m_pit(need_codes)
    print(f"[STEP4] Loaded px_map={len(px_map)}, lu_5m_uni={len(lu_5m_uni)}, lu_5m_pit={len(lu_5m_pit)} in {time.time()-t0:.1f}s")

    out_rows = []
    var_store: dict[tuple[str, str], pd.DataFrame] = {}
    for sid, modes in STRAT_MODES.items():
        sub = pool_exec[pool_exec["sid"] == sid].copy().reset_index(drop=True)
        for md in modes:
            if sid == "s_fangong":
                v_recs = [sim_fangong_variant_row(r, px_map, md) for r in sub.to_dict("records")]
            else:
                v_recs = [
                    sim_exit_variant_row(r, px_map.get(str(r["code6"]).zfill(6)), lu_5m_uni, lu_5m_pit, sh_map, sz_map, resets_map, cal_set, md)
                    for r in sub.to_dict("records")
                ]
            vdf = pd.DataFrame(v_recs)
            var_store[(sid, md)] = vdf
            out_rows.extend(_eval_exit_df(sid, md, sub, vdf, cal_idx, c3_arr, "full_pool"))
            if vdf["has_5m_pit"].sum() > 0:
                out_rows.extend(_eval_exit_df(sid, md, sub, vdf, cal_idx, c3_arr, "pit5m_matched"))

    res_df = pd.DataFrame(out_rows)
    res_df.to_csv(OUT_DIR / "main_exit_audit_matrix.csv", index=False)
    print(f"[STEP4 PART1 DONE in {time.time()-t0:.1f}s] rows={len(res_df)}")
    return res_df, var_store


if __name__ == "__main__":
    res_df, var_store = run_exit_audit()
    with open(CACHE_DIR / "exit_var_store.pkl", "wb") as f:
        pickle.dump(var_store, f, protocol=pickle.HIGHEST_PROTOCOL)
    # Print promising exit variants: full_pool where delta_avg_pp > 0 in BOTH IS_21_24 and P25_26 (or s_5ban P25_26 > 0)
    fp = res_df[res_df["sample_scope"] == "full_pool"]
    piv = fp.pivot(index=["sid", "mode"], columns="period", values=["chg_n", "delta_avg_pp", "chain_nav80x", "base_chain80x"])
    print("\n=== FULL POOL DUAL-PERIOD POSITIVE OR NOTABLE EXIT VARIANTS ===")
    for (sid, md), row in piv.iterrows():
        if md == "NATIVE":
            continue
        d_is = row.get(("delta_avg_pp", "IS_21_24"), np.nan)
        d_25 = row.get(("delta_avg_pp", "P25_26"), np.nan)
        cn_25 = row.get(("chg_n", "P25_26"), 0)
        cn_is = row.get(("chg_n", "IS_21_24"), 0)
        if (pd.notna(d_is) and pd.notna(d_25) and (d_is >= 0 and d_25 >= 0) and (cn_is + cn_25 > 0)) or (sid == "s_5ban" and pd.notna(d_25) and d_25 > 0) or (pd.notna(d_25) and d_25 >= 0.3):
            print(f"  {sid:18s} {md:22s} | chg(IS/25)={int(cn_is or 0)}/{int(cn_25 or 0)} | d_avg(IS/25/26)={d_is:+.2f}/{d_25:+.2f}/{row.get(('delta_avg_pp','Y2026_OOS'), np.nan):+.2f} | nav(IS:{row.get(('base_chain80x','IS_21_24'),1):.2f}->{row.get(('chain_nav80x','IS_21_24'),1):.2f}, 25-26:{row.get(('base_chain80x','P25_26'),1):.2f}->{row.get(('chain_nav80x','P25_26'),1):.2f})")
