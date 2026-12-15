#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_extract_waves.py — Single-pass low-memory extractor for waves, ladder nodes & near-abn events."""
from __future__ import annotations

import gc
import os
import sys
import time
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = os.path.dirname(os.path.abspath(__file__))
if CUR not in sys.path:
    sys.path.insert(0, CUR)
sys.path.insert(0, "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts")

import lib_abn_fast as lib
import s44_rules_engine as eng


def classify_prewave(
    s: int, is_zt: np.ndarray, is_st: np.ndarray, stk: np.ndarray,
    ac: np.ndarray, ret: np.ndarray, amt: np.ndarray, mi: np.ndarray,
) -> dict[str, Any]:
    """Strictly causal lookback [s-12 .. s-2] before main-wave start index s."""
    lo = max(0, s - 12)
    zt_idx = [b for b in range(lo, s - 1) if bool(is_zt[b]) and (not bool(is_st[b]))]
    if not zt_idx:
        return {
            "wave_class": "Clean_FlatBase", "pw_sub": "Clean_FlatBase",
            "pre_stk": 0, "pre_zt_cnt": 0, "gap_days": -1, "pre_start": -1, "last_zt": -1,
            "wash_pullback_close": False, "wash_has_down": False,
            "wash_ret_net": np.nan, "prewave_gain_net": np.nan, "wash_vol_ratio": np.nan,
            "cal_gap_pre12": int(mi[s] - mi[lo]), "any_st_pre12": bool(is_st[lo:s].any()),
        }
    last_zt = zt_idx[-1]
    gap_days = (s - 1) - last_zt
    pre_stk = int(stk[last_zt])
    pre_start = max(0, last_zt - pre_stk + 1)
    if 1 <= gap_days <= 8:
        wcls = "PreWave_1_8d"
        pw_sub = "PW_1B" if pre_stk == 1 else ("PW_2B" if pre_stk == 2 else "PW_3pB")
    else:
        wcls = "Far_Washout_9_11d"
        pw_sub = "Far_Washout"
    w_ac = ac[last_zt + 1 : s]
    w_ret = ret[last_zt + 1 : s]
    w_amt = amt[last_zt + 1 : s]
    wash_pb = bool(len(w_ac) > 0 and float(ac[s - 1]) < float(ac[last_zt]))
    wash_dn = bool(len(w_ret) > 0 and np.min(w_ret) < 0.0)
    wash_rn = float(ac[s - 1] / ac[last_zt] - 1.0) if ac[last_zt] > 0 else np.nan
    pw_gn = float(ac[s - 1] / ac[pre_start - 1] - 1.0) if (pre_start >= 1 and ac[pre_start - 1] > 0) else np.nan
    w_vr = float(np.mean(w_amt) / amt[last_zt]) if (len(w_amt) > 0 and amt[last_zt] > 0) else np.nan
    return {
        "wave_class": wcls, "pw_sub": pw_sub, "pre_stk": pre_stk, "pre_zt_cnt": len(zt_idx),
        "gap_days": int(gap_days), "pre_start": int(pre_start), "last_zt": int(last_zt),
        "wash_pullback_close": wash_pb, "wash_has_down": wash_dn,
        "wash_ret_net": wash_rn, "prewave_gain_net": pw_gn, "wash_vol_ratio": w_vr,
        "cal_gap_pre12": int(mi[s] - mi[lo]), "any_st_pre12": bool(is_st[lo:s].any()),
    }


def extract_near_abn_row(
    t: int, n: int, c6: str, name: str, mkt: str, dts: list[str],
    ac: np.ndarray, ao: np.ndarray, alow: np.ndarray, ret: np.ndarray,
    open_ret: np.ndarray, amt: np.ndarray, turn: np.ndarray,
    is_zt: np.ndarray, is_yz: np.ndarray, is_dt: np.ndarray, is_st: np.ndarray,
    stk: np.ndarray, sp10: np.ndarray, sp30: np.ndarray, t10: np.ndarray,
    bind10: np.ndarray, sp10_f3d: np.ndarray,
    zdjk: np.ndarray, rlet: np.ndarray, rrisk: np.ndarray,
    wave_info: dict[str, Any], is_first_near: bool,
) -> dict[str, Any]:
    """Build near-abnormal observation row at t with causal slide-out & T+1..T+10 paths."""
    at = float(ac[t])
    row: dict[str, Any] = {
        "sig_date": dts[t], "code6": c6, "name": name, "mkt": mkt,
        "is_10cm": mkt in ("SH10", "SZ10"), "is_zt": bool(is_zt[t]),
        "streak": int(stk[t]), "t1_amt_yi": float(amt[t]), "turn_pct": float(turn[t]),
        "sp10": round(float(sp10[t]), 3), "sp30": round(float(sp30[t]), 3),
        "trig10": bool(t10[t]), "zdjk": bool(zdjk[t]),
        "reg_letter": int(rlet[t]), "reg_risk": int(rrisk[t]),
        "bind_lag": int(t - bind10[t]),
        "bind_slide_days": int(bind10[t] - (t - 10)),
        "sp10_flat3d": round(float(sp10_f3d[t]), 3),
        "win_release_3d": round(float(sp10_f3d[t] - sp10[t]), 3),
        "is_first_near": bool(is_first_near),
        **wave_info,
    }
    for k in (1, 2, 3, 5, 10):
        row[f"fwd_c_{k}d"] = float(ac[t + k] / at - 1.0) if (t + k < n and at > 0) else np.nan
    row["t1_zt"] = bool(is_zt[t + 1]) if t + 1 < n else np.nan
    row["t1_yizi_zt"] = bool(is_zt[t + 1] and is_yz[t + 1]) if t + 1 < n else np.nan
    row["t1_dt"] = bool(is_dt[t + 1]) if t + 1 < n else np.nan
    row["t1_open_ret"] = float(open_ret[t + 1]) if t + 1 < n else np.nan
    row["t1_ret"] = float(ret[t + 1]) if t + 1 < n else np.nan

    if t + 5 < n and at > 0:
        w_ac = ac[t : t + 6]
        row["dd5_from_t_c"] = float(np.min(ac[t + 1 : t + 6]) / at - 1.0)
        pk = np.maximum.accumulate(w_ac)
        row["dd5_p2t_c"] = float(np.min(w_ac[1:] / pk[1:] - 1.0))
        row["dd5_p2t_low"] = float(np.min(alow[t + 1 : t + 6] / pk[:-1] - 1.0))
    else:
        row["dd5_from_t_c"] = row["dd5_p2t_c"] = row["dd5_p2t_low"] = np.nan

    hi_end = min(n, t + 11)
    if t + 2 < n:
        row["reignite_2_10"] = bool(is_zt[t + 2 : hi_end].any())
        row["new_high_2_10"] = bool(np.max(ac[t + 2 : hi_end]) > at)
        row["pause_t1_then_rezt"] = bool((not bool(is_zt[t + 1])) and is_zt[t + 2 : hi_end].any())
    else:
        row["reignite_2_10"] = row["new_high_2_10"] = row["pause_t1_then_rezt"] = np.nan

    # C1: T+1 pause & shrink tail buy (close of t+1)
    c1_ok = (t + 2 < n) and (not bool(is_st[t + 1])) and (not bool(is_zt[t + 1])) and (not bool(is_dt[t + 1])) and (amt[t + 1] > 0) and (amt[t + 1] < amt[t]) and (ret[t + 1] > -0.07)
    row["c1_ok"] = bool(c1_ok)
    if c1_ok:
        row["c1_buy_date"] = dts[t + 1]
        for md, tag in (("simple2", "s2"), ("hold2", "h2"), ("hold3", "h3")):
            ex = lib.exit_after_entry(is_zt, is_yz, is_dt, ac, ao, dts, t + 1, True, md)
            row[f"c1_{tag}_ok"] = bool(ex["resolved"])
            row[f"c1_{tag}_r80"] = ex.get("net_ret_80", np.nan)
            row[f"c1_{tag}_ed"] = ex.get("exit_date", "")
            row[f"c1_{tag}_eo"] = bool(ex.get("exit_open", False))
    else:
        row["c1_buy_date"] = ""

    # C2: T+1 pause & shrink -> buy T+2 open (any buyable open, and [-4%, +2%] flag)
    c2_ok = (t + 2 < n) and (not bool(is_st[t + 1])) and (not bool(is_st[t + 2])) and (not bool(is_zt[t + 1])) and (amt[t + 1] < amt[t]) and (ret[t + 1] > -0.07) and (not (bool(is_yz[t + 2]) and bool(is_zt[t + 2]))) and (open_ret[t + 2] < (0.195 if mkt == "20cm" else 0.095))
    row["c2_ok"] = bool(c2_ok)
    row["c2_lowopen"] = bool(c2_ok and (-0.04 <= open_ret[t + 2] <= 0.02))
    if c2_ok:
        row["c2_buy_date"] = dts[t + 2]
        for md, tag in (("simple2", "s2"), ("hold2", "h2"), ("hold3", "h3")):
            ex = lib.exit_after_entry(is_zt, is_yz, is_dt, ac, ao, dts, t + 2, False, md)
            row[f"c2_{tag}_ok"] = bool(ex["resolved"])
            row[f"c2_{tag}_r80"] = ex.get("net_ret_80", np.nan)
            row[f"c2_{tag}_ed"] = ex.get("exit_date", "")
            row[f"c2_{tag}_eo"] = bool(ex.get("exit_open", False))
    else:
        row["c2_buy_date"] = ""

    # C3: D1..D3 first non-ZT shrink pause followed by [-4%, +2%] open on b in [t+2, t+3, t+4]
    c3_b = -1
    for off in (1, 2, 3):
        b = t + 1 + off
        if b >= n:
            break
        if any(bool(is_zt[u]) or bool(is_st[u]) for u in range(t + 1, b)):
            break
        if (amt[b - 1] < amt[b - 2]) and (ret[b - 1] > -0.07) and (not bool(is_st[b])) and (not (bool(is_yz[b]) and bool(is_zt[b]))) and (-0.04 <= open_ret[b] <= 0.02):
            c3_b = b
            break
    row["c3_ok"] = (c3_b > 0)
    if c3_b > 0:
        row["c3_buy_date"] = dts[c3_b]
        for md, tag in (("simple2", "s2"), ("hold2", "h2"), ("hold3", "h3")):
            ex = lib.exit_after_entry(is_zt, is_yz, is_dt, ac, ao, dts, c3_b, False, md)
            row[f"c3_{tag}_ok"] = bool(ex["resolved"])
            row[f"c3_{tag}_r80"] = ex.get("net_ret_80", np.nan)
            row[f"c3_{tag}_ed"] = ex.get("exit_date", "")
            row[f"c3_{tag}_eo"] = bool(ex.get("exit_open", False))
    else:
        row["c3_buy_date"] = ""
    return row


def main() -> None:
    t0 = time.time()
    lib.OUT_DIR.mkdir(parents=True, exist_ok=True)
    cal = eng.get_sfc_calendar()
    d2i = {d: i for i, d in enumerate(cal)}
    bms, _, _ = lib.load_indices()
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00", "30", "68")}

    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "low", "close",
        "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "turn_pct",
        "is_zt", "is_yizi", "is_dt", "streak", "reg_risk_10d", "reg_letter_10d", "zdjk_active",
    ]
    df = pq.read_table(lib.SFC_PQ, columns=cols).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["mkt"].isin(["SH10", "SZ10", "20cm"])].drop_duplicates(["code6", "date"])
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    print(f"[step1] Loaded {len(df):,} rows in {time.time()-t0:.1f}s")

    wave_rows, lad_rows, abn_rows = [], [], []
    verify_cands: list[tuple[str, str, float, float, bool]] = []

    for c6, grp in df.groupby("code6", sort=False):
        n = len(grp)
        if n < 15:
            continue
        dts = grp["date"].tolist()
        mkt_arr = grp["mkt"].tolist()
        names = grp["name"].tolist()
        is_st = grp["is_st"].fillna(False).to_numpy(bool)
        ld = grp["listed_days"].fillna(0).to_numpy(np.float64)
        op = grp["open"].to_numpy(np.float64)
        lo = grp["low"].to_numpy(np.float64)
        cl = grp["close"].to_numpy(np.float64)
        ac = grp["adj_close"].to_numpy(np.float64)
        qfs = grp["qfq_factor"].to_numpy(np.float64)
        ao = ac * (op / np.maximum(cl, 1e-9))
        alow = ac * (lo / np.maximum(cl, 1e-9))
        ret = grp["ret"].fillna(0.0).to_numpy(np.float64)
        op_r = grp["open_ret"].fillna(0.0).to_numpy(np.float64)
        amt = grp["amt_yi"].fillna(0.0).to_numpy(np.float64)
        turn = grp["turn_pct"].fillna(0.0).to_numpy(np.float64)
        is_zt = grp["is_zt"].fillna(False).to_numpy(bool)
        is_yz = grp["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = grp["is_dt"].fillna(False).to_numpy(bool)
        stk = grp["streak"].fillna(0).to_numpy(np.int32)
        zdjk = grp["zdjk_active"].fillna(False).to_numpy(bool)
        rlet = grp["reg_letter_10d"].fillna(0).to_numpy(np.int16)
        rrisk = grp["reg_risk_10d"].fillna(0).to_numpy(np.int16)
        mi = np.array([d2i[d] for d in dts], dtype=np.int32)

        need = np.zeros(n, dtype=bool)
        zt_pos = np.where(stk >= 1)[0]
        for zi in zt_pos:
            need[zi : min(n, zi + 15)] = True
        p2 = str(c6)[:2]
        sp10, sp30, t10, t30, f10_arr, bind10, sp10_f3d = lib.compute_abn_series_fast(
            dts, ac, cl, qfs, ld, mi, imaps[p2], need
        )

        # 1) Contiguous ZT waves
        i = 0
        stock_waves: list[tuple[int, int, dict[str, Any]]] = []
        while i < n:
            if not is_zt[i]:
                i += 1
                continue
            s = i
            while i + 1 < n and is_zt[i + 1]:
                i += 1
            e = i
            i += 1
            L = e - s + 1
            if s < 12 or dts[s] < "2021-01-20" or is_st[s:e + 1].any() or ld[s] <= 20 or stk[s] != 1:
                continue
            is_10 = mkt_arr[s] in ("SH10", "SZ10")
            if L < (3 if is_10 else 2):
                continue
            pw = classify_prewave(s, is_zt, is_st, stk, ac, ret, amt, mi)
            stock_waves.append((s, e, pw))
            wrec: dict[str, Any] = {
                "code6": c6, "name": names[e], "mkt": mkt_arr[s], "is_10cm": is_10,
                "start_date": dts[s], "peak_date": dts[e], "len": int(L),
                "has_wave_gap": bool(any(mi[k] - mi[k - 1] > 1 for k in range(s + 1, e + 1))),
                "first_yizi": bool(is_yz[s]), "peak_sp10": round(float(sp10[e]), 3),
                "min_sp10_wave": round(float(np.min(sp10[s:e + 1])), 3),
                "any_trig10_wave": bool(t10[s:e + 1].any()),
                "any_trig10_incl_pre": bool(t10[max(0, pw["pre_start"]) if pw["pre_start"] >= 0 else s : e + 1].any()),
                "start_amt_yi": float(amt[s]), "peak_amt_yi": float(amt[e]),
                **pw,
            }
            for k in (3, 4, 5, 6):
                if L >= k:
                    tk = s + k - 1
                    wrec[f"sp10_b{k}"] = round(float(sp10[tk]), 3)
                    wrec[f"trig10_b{k}"] = bool(t10[tk])
                    wrec[f"cum_trig10_b{k}"] = bool(t10[s:tk + 1].any())
                    ps = pw["pre_start"] if pw["pre_start"] >= 0 else s
                    wrec[f"cum_trig10_pre_b{k}"] = bool(t10[ps:tk + 1].any())
                else:
                    wrec[f"sp10_b{k}"] = np.nan
                    wrec[f"trig10_b{k}"] = wrec[f"cum_trig10_b{k}"] = wrec[f"cum_trig10_pre_b{k}"] = False
            if len(verify_cands) < 12 and (t10[s:e + 1].any() or sp10[e] <= 10.0) and dts[e] >= "2021-03-01":
                verify_cands.append((c6, dts[e], float(sp10[e]), float(sp30[e]), bool(t10[e])))
            wave_rows.append(wrec)

        # 2) Ladder nodes (10cm k>=3: 3to4, 4to5, 5+)
        for sig_i in range(12, n - 1):
            if dts[sig_i] < "2021-01-20" or is_st[sig_i] or ld[sig_i] <= 20:
                continue
            if mkt_arr[sig_i] not in ("SH10", "SZ10") or stk[sig_i] < 3:
                continue
            k = int(stk[sig_i])
            s = sig_i - k + 1
            if s < 12 or is_st[s:sig_i + 1].any() or stk[s] != 1:
                continue
            pw = classify_prewave(s, is_zt, is_st, stk, ac, ret, amt, mi)
            bi = sig_i + 1
            buy_ok = (
                (not is_st[bi]) and op[bi] > 0 and cl[bi] > 0 and amt[bi] > 0
                and (not (is_yz[bi] and is_zt[bi])) and op_r[bi] < 0.095
            )
            ex = lib.simple2_exit(is_zt, is_yz, is_dt, ac, ao, dts, bi) if buy_ok else {"resolved": False}
            dd5_buy = float(np.min(alow[bi:min(n, bi + 5)]) / ao[bi] - 1.0) if (buy_ok and bi + 4 < n and ao[bi] > 0) else np.nan
            lad_rows.append({
                "sig_date": dts[sig_i], "buy_date": dts[bi], "code6": c6, "name": names[sig_i],
                "k": k, "node": "3to4" if k == 3 else ("4to5" if k == 4 else "5plus"),
                "next_zt": bool(is_zt[bi]), "next_yizi_zt": bool(is_zt[bi] and is_yz[bi]),
                "buy_ok": bool(buy_ok), "open_ret": float(op_r[bi]), "t1_amt_yi": float(amt[sig_i]),
                "sp10_sig": round(float(sp10[sig_i]), 3), "sp30_sig": round(float(sp30[sig_i]), 3),
                "trig10_sig": bool(t10[sig_i]), "zdjk_sig": bool(zdjk[sig_i]),
                "reg_letter_sig": int(rlet[sig_i]),
                "resolved": bool(ex["resolved"]), "exit_date": ex.get("exit_date", ""),
                "exit_open": bool(ex.get("exit_open", False)),
                "net_ret_80": ex.get("net_ret_80", np.nan), "net_ret_30": ex.get("net_ret_30", np.nan),
                "dd5_low_buy": dd5_buy,
                **pw,
            })

        # 3) Near-abnormal events (sp10 <= 15% or trig10==True)
        in_near_run = False
        for t in range(12, n):
            if dts[t] < "2021-01-20" or is_st[t] or ld[t] <= 20:
                in_near_run = False
                continue
            cur_near12 = (0.0 < sp10[t] <= 12.0)
            if sp10[t] > 20.0 and (not t10[t]):
                in_near_run = False
            if sp10[t] <= 15.0 or t10[t]:
                is_first = cur_near12 and (not in_near_run)
                if cur_near12:
                    in_near_run = True
                # Match enclosing or most recent >=3B wave (or >=2B for 20cm) ending within [t-5..t]
                matched = None
                for sw_s, sw_e, sw_pw in reversed(stock_waves):
                    if sw_s <= t <= sw_e + 5:
                        matched = (sw_s, sw_e, sw_pw)
                        break
                if matched is not None:
                    sw_s, sw_e, sw_pw = matched
                    ps = sw_pw["pre_start"]
                    winfo = {
                        "has_recent_wave": True, "wave_len": int(sw_e - sw_s + 1),
                        "wave_start_dt": dts[sw_s], "wave_peak_dt": dts[sw_e],
                        "is_wave_peak": bool(t == sw_e),
                        "pre_base_slide_days": int((ps - 1) - (t - 10)) if ps >= 1 else -99,
                        "last_zt_slide_days": int(sw_pw["last_zt"] - (t - 10)) if sw_pw["last_zt"] >= 0 else -99,
                        "wave_class": sw_pw["wave_class"], "pw_sub": sw_pw["pw_sub"],
                        "pre_stk": sw_pw["pre_stk"], "gap_days": sw_pw["gap_days"],
                        "wash_pullback_close": sw_pw["wash_pullback_close"],
                        "prewave_gain_net": sw_pw["prewave_gain_net"],
                    }
                else:
                    winfo = {
                        "has_recent_wave": False, "wave_len": 0,
                        "wave_start_dt": "", "wave_peak_dt": "",
                        "is_wave_peak": False, "pre_base_slide_days": -99, "last_zt_slide_days": -99,
                        "wave_class": "No_3B_Wave", "pw_sub": "No_3B_Wave",
                        "pre_stk": 0, "gap_days": -1, "wash_pullback_close": False,
                        "prewave_gain_net": np.nan,
                    }
                abn_rows.append(extract_near_abn_row(
                    t, n, c6, names[t], mkt_arr[t], dts, ac, ao, alow, ret, op_r, amt, turn,
                    is_zt, is_yz, is_dt, is_st, stk, sp10, sp30, t10, bind10, sp10_f3d,
                    zdjk, rlet, rrisk, winfo, is_first,
                ))

    del df
    gc.collect()
    wdf = pd.DataFrame(wave_rows)
    ldf = pd.DataFrame(lad_rows)
    adf = pd.DataFrame(abn_rows)
    wdf.to_parquet(lib.OUT_DIR / "waves_events.parquet", index=False)
    ldf.to_parquet(lib.OUT_DIR / "ladder_nodes.parquet", index=False)
    adf.to_parquet(lib.OUT_DIR / "near_abn_events.parquet", index=False)
    print(f"[step1] Done in {time.time()-t0:.1f}s | waves={len(wdf):,} | ladder={len(ldf):,} | near_abn={len(adf):,}")

    max_err = 0.0
    for c6, dt_s, sp10_v, sp30_v, t10_v in verify_cands[:10]:
        ref = eng.compute_abn_spaces_with_reset(c6, dt_s)
        d10 = abs(round(sp10_v, 2) - ref["space_10d100"])
        d30 = abs(round(sp30_v, 2) - ref["space_30d200"])
        max_err = max(max_err, d10, d30)
        assert d10 <= 1e-6 and d30 <= 1e-6 and (t10_v == ref["trig10_on_sig"]), f"Parity fail {c6} {dt_s}: {d10}, {d30}"
    print(f"[step1] Parity check 10 trig/near cases PASSED! max_err={max_err}")


if __name__ == "__main__":
    main()
