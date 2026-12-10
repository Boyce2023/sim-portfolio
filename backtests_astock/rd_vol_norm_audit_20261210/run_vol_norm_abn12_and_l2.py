#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_vol_norm_abn12_and_l2.py — Exact 5Y Market-Turnover-Normalized Volume Backtest for s_abn12 & 20cm L2."""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_vol_norm_audit_20261210"
OUT.mkdir(parents=True, exist_ok=True)
for p in (SIM / "scripts", SIM / "backtests_astock/rd_high_dragon_playbooks_20261209",
          SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
          SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import s44_rules_engine as eng
import _hd_common as hdc

SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
FEE_RT = 0.0080


def d15_stats(df: pd.DataFrame, ret_col: str, c300_px: dict[str, float], d2prev: dict[str, str], label: str) -> dict:
    if df.empty:
        return {"label": label, "n": 0, "days": 0}
    # Date-equal-weight & single-slot (pick highest score/amt per day)
    g_day = df.groupby("buy_date")[ret_col].mean()
    # Single-slot compound (non-overlapping using exit_date)
    top1 = df.sort_values(["buy_date", "rank_val"], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
    taken = []
    cur_ed = ""
    for r in top1.itertuples(index=False):
        if not cur_ed or r.buy_date > cur_ed:
            taken.append(r)
            cur_ed = str(r.exit_date)[:10]
    tdf = pd.DataFrame(taken)
    r_all = tdf[ret_col].to_numpy(float) * 100.0
    nav = float(np.prod(1.0 + r_all / 100.0))
    # CSI300 over span
    lo_d, hi_d = str(tdf["buy_date"].min()), str(tdf["exit_date"].max())
    c300_dts = sorted(d for d in c300_px if lo_d <= d <= hi_d)
    c300_x = (c300_px[c300_dts[-1]] / c300_px[d2prev.get(c300_dts[0], c300_dts[0])]) if len(c300_dts) >= 2 and d2prev.get(c300_dts[0], c300_dts[0]) in c300_px else 1.0
    w, l = r_all[r_all > 0], r_all[r_all <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) else (99.0 if len(w) else 0.0)
    # Drawdown on trade sequence
    eq = np.cumprod(1.0 + r_all / 100.0)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    mdd = float(np.min(eq / pk - 1.0) * 100.0)
    return {
        "label": label, "n": len(tdf), "raw_n": len(df), "days": len(g_day),
        "dew_avg%": round(float(g_day.mean() * 100.0), 2),
        "slot_wr%": round(float((r_all > 0).mean() * 100.0), 1),
        "slot_avg%": round(float(r_all.mean()), 2),
        "slot_plr": round(plr, 2),
        "bl7%": round(float((r_all <= -7.0).mean() * 100.0), 1),
        "nav80x": round(nav, 2), "mdd%": round(mdd, 2),
        "c300x": round(c300_x, 3), "ex300x": round(nav / max(c300_x, 1e-6), 2),
    }


def _causal_min_abn_space(c6: str, dts: list[str], ac: np.ndarray, idx_maps: dict[str, dict[str, float]], end_idx: int) -> float:
    """Fast causal 10d100% / 30d200% min space at index end_idx with historical trigger reset."""
    imap = idx_maps["60" if c6.startswith("60") else "00"]
    # Build causal reset floors over trailing 80 trading days up to end_idx
    lo_scan = max(1, end_idx - 80)
    f10, f30 = 0, 0
    for t in range(lo_scan, end_idx + 1):
        at = ac[t]
        it = imap.get(dts[t], 0.0)
        if at <= 0 or it <= 0:
            continue
        is_end = (t == end_idx)
        # 10d
        b_lo10 = max(f10, t - 10)
        v10 = -999.0
        for b in range(b_lo10, t):
            ib = imap.get(dts[b], 0.0)
            if ib > 0 and ac[b] > 0:
                dv = (at / ac[b] - it / ib) * 100.0
                if dv > v10: v10 = dv
        if v10 >= 100.0 and not is_end:
            f10 = t
        # 30d
        b_lo30 = max(f30, t - 30)
        v30 = -999.0
        for b in range(b_lo30, t):
            ib = imap.get(dts[b], 0.0)
            if ib > 0 and ac[b] > 0:
                dv = (at / ac[b] - it / ib) * 100.0
                if dv > v30: v30 = dv
        if v30 >= 200.0 and not is_end:
            f30 = t
        if is_end:
            # Remaining price % space to hit 100% / 200%
            sp10, sp30 = 100.0, 200.0
            for b in range(max(f10, end_idx - 9), end_idx + 1):
                ib = imap.get(dts[b], 0.0)
                if ib > 0 and ac[b] > 0:
                    req = ac[b] * (2.0 + (it / ib - 1.0))
                    sp = (req / at - 1.0) * 100.0
                    if sp < sp10: sp10 = sp
            for b in range(max(f30, end_idx - 29), end_idx + 1):
                ib = imap.get(dts[b], 0.0)
                if ib > 0 and ac[b] > 0:
                    req = ac[b] * (3.0 + (it / ib - 1.0))
                    sp = (req / at - 1.0) * 100.0
                    if sp < sp30: sp30 = sp
            return min(sp10, sp30)
    return 100.0


def run_abn12_study(sfc: pd.DataFrame, mkt_t: dict[str, float], c300_px: dict[str, float], d2prev: dict[str, str]):
    print("\n[1/2] Building unbiased 5Y s_abn12 universe from raw SFC (t1_amt_yi >= 2.0)...", flush=True)
    idx_maps = eng.load_four_indices_pit("2026-12-03")
    px_b = pickle.load(open(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/hd_px_dict.pkl", "rb"))
    px_dict, sh_map, sz_map = px_b["px_dict"], px_b["sh_map"], px_b["sz_map"]

    # Pre-filter 10cm non-ST with recent >=4B within 20d, real_turn > 35%, reg_letter==0, zdjk==False
    s10 = sfc[(sfc["mkt"].isin(["SH10", "SZ10"])) & (~sfc["is_st"].fillna(False))].sort_values(["code6", "date"], kind="mergesort").copy()
    cal_all = sorted(s10["date"].unique())
    cal_set = set(cal_all)
    # Build t1 features grouped by code6
    recs = []
    for c6, g in s10.groupby("code6", sort=False):
        stks = g["streak"].fillna(0).to_numpy(int)
        if stks.max() < 3:
            continue
        dts = g["date"].tolist()
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        amts = g["amt_yi"].fillna(0.0).to_numpy(float)
        rfm = g["real_free_mcap_yi"].fillna(0.0).to_numpy(float)
        rto = np.where(rfm > 0, amts / rfm * 100.0, g["turn_pct"].fillna(0.0).to_numpy(float))
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        rr10 = g["reg_risk_10d"].fillna(0).to_numpy(int)
        rl10 = g["reg_letter_10d"].fillna(0).to_numpy(int)
        zdjk = g["zdjk_active"].fillna(False).to_numpy(bool)
        ac = g["adj_close"].fillna(0.0).to_numpy(float)
        dc = px_dict.get(c6)
        if dc is None:
            continue
        last_zt_i = -999
        for i in range(1, len(dts) - 1):
            if is_zt[i - 1]:
                last_zt_i = i - 1
            ds_zt = (i - 1) - last_zt_i if last_zt_i >= 0 else 999
            if not (1 <= ds_zt <= 5):
                continue
            lo20 = max(0, i - 20)
            if stks[lo20:i].max() < 3 or ldays[i - 1] <= 20:
                continue
            if amts[i - 1] < 2.0 or rto[i - 1] <= 35.0 or rr10[i - 1] <= 0 or rl10[i - 1] > 0 or zdjk[i - 1]:
                continue
            if is_yz[i] or not (-0.03 <= op_r[i] <= 0.03):
                continue
            bd = dts[i]
            if bd < "2021-02-01" or bd > "2026-12-03" or bd not in dc["d2i"]:
                continue
            # Check abn space on T-1 (exact causal reset via s44_rules_engine!)
            t1_d = dts[i - 1]
            mn_sp = _causal_min_abn_space(c6, dts, ac, idx_maps, i - 1)
            if not (0.0 < mn_sp <= 12.0):
                continue
            mt = mkt_t.get(t1_d, 1.0)
            ex = hdc.sim_causal_exit(dc, dc["d2i"][bd], "zt_ride_93", fee_rt=FEE_RT, sh_map=sh_map, sz_map=sz_map, cal_set=cal_set)
            if not ex["ok"]:
                continue
            recs.append({
                "buy_date": bd, "exit_date": str(ex["exit_date"])[:10], "code6": c6, "ds_zt": ds_zt,
                "t1_amt_yi": float(amts[i - 1]), "mkt_t1": float(mt),
                "amt_per_1T": float(amts[i - 1] / max(mt, 0.3)),  # 亿元 per 1T market (== bps of market!)
                "rank_val": float(amts[i - 1]), "net_ret": float(ex["net_ret"]),
            })
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "abn12_unbiased_universe.csv", index=False)
    print(f"  s_abn12 unbiased candidates (amt>=2亿): S3={len(df)}, S4={(df['ds_zt']<=2).sum()}", flush=True)

    rows = []
    for sub_lbl, sub_df in [("S4_ds1to2", df[df["ds_zt"] <= 2]), ("S3_ds1to5", df)]:
        for ep_lbl, ep_m in [("21-24(<1T主)", sub_df["buy_date"] < "2025-01-01"), ("25-26(高量)", sub_df["buy_date"] >= "2025-01-01"), ("5Y全期", sub_df["buy_date"] >= "2021-01-01")]:
            s = sub_df[ep_m]
            schemes = [
                ("FIXED_>=8亿(现行)", s["t1_amt_yi"] >= 8.0),
                ("NORM_>=5亿/万亿(底3亿)", (s["amt_per_1T"] >= 5.0) & (s["t1_amt_yi"] >= 3.0)),
                ("NORM_>=6亿/万亿(底3亿)", (s["amt_per_1T"] >= 6.0) & (s["t1_amt_yi"] >= 3.0)),
                ("NORM_>=7亿/万亿(底3亿)", (s["amt_per_1T"] >= 7.0) & (s["t1_amt_yi"] >= 3.0)),
                ("NORM_>=8亿/万亿(底3亿)", (s["amt_per_1T"] >= 8.0) & (s["t1_amt_yi"] >= 3.0)),
                ("MARGINAL_新增(3~8亿且>=5/T)", (s["t1_amt_yi"] < 8.0) & (s["t1_amt_yi"] >= 3.0) & (s["amt_per_1T"] >= 5.0)),
                ("MARGINAL_新增(3~8亿且>=6/T)", (s["t1_amt_yi"] < 8.0) & (s["t1_amt_yi"] >= 3.0) & (s["amt_per_1T"] >= 6.0)),
                ("MARGINAL_砍掉(>=8亿但<6/T)", (s["t1_amt_yi"] >= 8.0) & (s["amt_per_1T"] < 6.0)),
            ]
            for sn, sm in schemes:
                st = d15_stats(s[sm], "net_ret", c300_px, d2prev, f"{sub_lbl}|{ep_lbl}|{sn}")
                rows.append(st)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "vol_norm_abn12_results.csv", index=False)
    print("\n=== [TEST 1] s_abn12 绝对8亿 vs 总量比例(亿/万亿) ===")
    print(res[["label", "n", "dew_avg%", "slot_wr%", "slot_avg%", "slot_plr", "bl7%", "nav80x", "mdd%", "ex300x"]].to_string(index=False))


def run_l2_study(sfc: pd.DataFrame, mkt_t: dict[str, float], c300_px: dict[str, float], d2prev: dict[str, str]):
    print("\n[2/2] Building unbiased 5Y 20cm L2 universe from raw SFC (prev_lhb_inst_net_yi >= 0.25)...", flush=True)
    s20 = sfc[(sfc["board_type"] == "20cm") & (~sfc["is_st"].fillna(False))].sort_values(["code6", "date"], kind="mergesort").copy()
    recs = []
    for c6, g in s20.groupby("code6", sort=False):
        inst = g["lhb_inst_net_yi"].fillna(0.0).to_numpy(float)
        if inst.max() < 0.25:
            continue
        dts = g["date"].tolist()
        op = g["open"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        rl10 = g["reg_letter_10d"].fillna(0).to_numpy(int)
        h10 = g["halt_10d"].fillna(0).to_numpy(int)
        t90 = g["tox_90d"].fillna(0).to_numpy(int)
        zdjk = g["zdjk_active"].fillna(False).to_numpy(bool)
        fcnt = g["fund_cnt_strict_pit"].fillna(0).to_numpy(int)
        n = len(dts)
        for i in range(1, n - 1):
            # Exact L2 gate: T-1 MUST be 20cm ZT, listed>20, no reg_letter/halt/tox/zdjk
            if (not is_zt[i - 1]) or inst[i - 1] < 0.25 or ldays[i - 1] <= 20 or rl10[i - 1] > 0 or h10[i - 1] > 0 or t90[i - 1] > 0 or zdjk[i - 1]:
                continue
            bd, t1_d = dts[i], dts[i - 1]
            if bd < "2021-02-01" or bd > "2026-12-03":
                continue
            if op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0 or (is_yz[i] and is_zt[i]) or op_r[i] >= 0.195:
                continue
            # Simple2 exit (buy D0 open; if D0 ZT ride until first non-ZT close, else D1 close; defer yizi DT)
            ao = ac[i] * (op[i] / cl[i])
            if ao <= 0:
                continue
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            while ex_i < n - 1 and (is_yz[ex_i] and is_dt[ex_i]):
                ex_i += 1
            nr = (ac[ex_i] / ao) * (1.0 - FEE_RT) - 1.0
            mt = mkt_t.get(t1_d, 1.0)
            recs.append({
                "buy_date": bd, "exit_date": dts[ex_i], "code6": c6,
                "inst_yi": float(inst[i - 1]), "mkt_t1": float(mt),
                "inst_per_1T": float(inst[i - 1] / max(mt, 0.3)),
                "fund_cnt": int(fcnt[i - 1]), "rank_val": float(inst[i - 1]), "net_ret": float(nr),
            })
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "l2_unbiased_universe.csv", index=False)
    print(f"  20cm L2 unbiased raw candidates (inst>=0.25亿): {len(df)}", flush=True)

    rows = []
    # Also test WITH fund_cnt>=5 proxy (closer to L2 true-fund filter) AND full raw 20cm inst pool
    for pool_lbl, pdf in [("All20cm_Inst", df), ("TrueFund_fcnt>=5", df[df["fund_cnt"] >= 5])]:
        for ep_lbl, ep_m in [("21-24(低量)", pdf["buy_date"] < "2025-01-01"), ("25-26(高量)", pdf["buy_date"] >= "2025-01-01"), ("5Y全期", pdf["buy_date"] >= "2021-01-01")]:
            s = pdf[ep_m]
            schemes = [
                ("FIXED_>=0.80亿(现行)", s["inst_yi"] >= 0.80),
                ("NORM_>=0.40亿/T(底0.3)", (s["inst_per_1T"] >= 0.40) & (s["inst_yi"] >= 0.30)),
                ("NORM_>=0.50亿/T(底0.3)", (s["inst_per_1T"] >= 0.50) & (s["inst_yi"] >= 0.30)),
                ("NORM_>=0.60亿/T(底0.3)", (s["inst_per_1T"] >= 0.60) & (s["inst_yi"] >= 0.30)),
                ("NORM_>=0.80亿/T(底0.3)", (s["inst_per_1T"] >= 0.80) & (s["inst_yi"] >= 0.30)),
                ("MARGINAL_新增(0.3~0.8且>=0.5/T)", (s["inst_yi"] < 0.80) & (s["inst_yi"] >= 0.30) & (s["inst_per_1T"] >= 0.50)),
                ("MARGINAL_砍掉(>=0.8但<0.5/T)", (s["inst_yi"] >= 0.80) & (s["inst_per_1T"] < 0.50)),
            ]
            for sn, sm in schemes:
                rows.append(d15_stats(s[sm], "net_ret", c300_px, d2prev, f"{pool_lbl}|{ep_lbl}|{sn}"))
    # Also evaluate exact live-scored L2 >= 70 pool from _cache_w2b.pkl for high-vol tightening check
    d2b = pickle.load(open(SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl", "rb"))
    l2s = d2b["l2"].copy()
    l2s["buy_date"] = l2s["dt"].astype(str).str[:10]
    l2s["exit_date"] = l2s["t1_exit_date"].astype(str).str[:10]
    l2s["inst_yi"] = l2s["prev_lhb_inst_net_yi"].fillna(0.0).astype(float)
    l2s["mkt_t1"] = (l2s["prev_mkt_amt_yi"].fillna(10000.0).astype(float) / 10000.0).clip(lower=0.3)
    l2s["inst_per_1T"] = l2s["inst_yi"] / l2s["mkt_t1"]
    l2s["rank_val"] = l2s["new_score_uni_full"].fillna(0.0).astype(float)
    l2s["net_ret"] = l2s["t1_ret_080"].astype(float)
    l2_pass = l2s[(l2s["rank_val"] >= 70.0) & l2s["net_ret"].notna() & (l2s["buy_date"] >= "2021-02-01") & (l2s["buy_date"] <= "2026-12-03")].copy()
    for ep_lbl, ep_m in [("21-24(低量)", l2_pass["buy_date"] < "2025-01-01"), ("25-26(高量)", l2_pass["buy_date"] >= "2025-01-01"), ("5Y全期", l2_pass["buy_date"] >= "2021-01-01")]:
        s = l2_pass[ep_m]
        for sn, sm in [
            ("FIXED_>=0.80亿(现行L2>=70)", s["inst_yi"] >= 0.80),
            ("TIGHT_>=0.50亿/T", s["inst_per_1T"] >= 0.50),
            ("TIGHT_>=0.60亿/T", s["inst_per_1T"] >= 0.60),
            ("TIGHT_>=0.80亿/T", s["inst_per_1T"] >= 0.80),
            ("CUT_掉(<0.50亿/T)", s["inst_per_1T"] < 0.50),
            ("CUT_掉(<0.60亿/T)", s["inst_per_1T"] < 0.60),
        ]:
            rows.append(d15_stats(s[sm], "net_ret", c300_px, d2prev, f"ScoredL2>=70|{ep_lbl}|{sn}"))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "vol_norm_l2_results.csv", index=False)
    print("\n=== [TEST 2] 20cm L2 机构净买 绝对0.8亿 vs 总量比例(亿/万亿) ===")
    print(res[["label", "n", "dew_avg%", "slot_wr%", "slot_avg%", "slot_plr", "bl7%", "nav80x", "mdd%", "ex300x"]].to_string(index=False))


def main():
    t0 = time.time()
    idx_raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))["sh000300"]
    c300_px = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw.items()}
    dts_idx = sorted(c300_px.keys())
    d2prev = {dts_idx[i]: dts_idx[i - 1] for i in range(1, len(dts_idx))}
    cols = ["date", "code6", "mkt", "board_type", "is_st", "listed_days", "open", "close", "adj_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_yizi", "is_dt", "streak", "lhb_inst_net_yi", "reg_risk_10d", "reg_letter_10d", "halt_10d", "tox_90d", "zdjk_active", "fund_cnt_strict_pit"]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    mkt_t = (sfc[sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].groupby("date")["amt_yi"].sum() / 10000.0).to_dict()
    run_abn12_study(sfc, mkt_t, c300_px, d2prev)
    run_l2_study(sfc, mkt_t, c300_px, d2prev)
    print(f"\nDONE abn12 + L2 in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
