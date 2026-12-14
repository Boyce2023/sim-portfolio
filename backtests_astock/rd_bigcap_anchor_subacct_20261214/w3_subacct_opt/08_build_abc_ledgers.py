#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""08_build_abc_ledgers.py — Build clean audit-grade ledgers for Subaccounts A, B, C, and R_C1 with exact buy_px/sell_px & overlaps."""
from __future__ import annotations

import json, os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"
sys.path.insert(0, str(OUT_DIR))

import _opt_lib as ol  # noqa: E402
import _common_26h2 as c26  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402
import _jw_assembler as jwa  # noqa: E402


def attach_px_and_slots(df: pd.DataFrame, stk_px: dict[str, dict]) -> pd.DataFrame:
    d = ol.norm_ledger(df)
    bpx, spx = [], []
    for r in d.itertuples(index=False):
        s = stk_px.get(r.code6)
        if not s:
            bpx.append(np.nan); spx.append(np.nan); continue
        bi = s["d2i"].get(r.buy_date)
        ei = s["d2i"].get(r.exit_date)
        bh = int(r.buy_hhmm)
        eh = int(r.exit_hhmm)
        bp = s["close"][bi] if (bi is not None and bh >= 1450) else (s["open"][bi] if bi is not None else np.nan)
        sp = s["open"][ei] if (ei is not None and eh <= 930) else (s["close"][ei] if ei is not None else np.nan)
        bpx.append(float(bp) if np.isfinite(bp) else np.nan)
        spx.append(float(sp) if np.isfinite(sp) else np.nan)
    d["buy_px"] = bpx
    d["sell_px"] = spx
    if "exit_reason" not in d.columns:
        d["exit_reason"] = "BASE_EXIT"
    if "lhb_anchor_date" not in d.columns:
        d["lhb_anchor_date"] = ""
    # Compute 1-slot & 2-slot FIFO picked flags (over full ledger chronological order)
    p1 = w3s.pick_nslot_fifo(d, n_slots=1, lock_same_stock=True)
    p2 = w3s.pick_nslot_fifo(d, n_slots=2, lock_same_stock=True)
    k1 = set(zip(p1["buy_date"], p1["code6"])) if not p1.empty else set()
    k2 = set(zip(p2["buy_date"], p2["code6"])) if not p2.empty else set()
    d["picked_1slot"] = [(bd, c6) in k1 for bd, c6 in zip(d["buy_date"], d["code6"])]
    d["picked_2slot"] = [(bd, c6) in k2 for bd, c6 in zip(d["buy_date"], d["code6"])]
    return d


def build_duli20_variant(b20_ge17: pd.DataFrame, stk20: dict[str, dict], mode: str) -> pd.DataFrame:
    d = b20_ge17.copy()
    if mode == "BASE":
        return ol.norm_ledger(d)
    if "CAP2" in mode:
        d = d.sort_values(["buy_date", "sc_6pt", "rank_score", "amt_yi"], ascending=[True, False, False, False])
        d = d.groupby("buy_date", sort=False).head(2).copy()
    if "AMT12" in mode:
        d = d[d["amt_yi"] >= 12.0].copy()
    rows = []
    for r in d.itertuples(index=False):
        s = stk20[r.code6]
        ei = s["d2i"][r.buy_date]
        n = len(s["dates"])
        q0 = s["qfs"][ei] if s["qfs"][ei] > 0 else 1.0
        e_adj = s["open"][ei] / q0
        if s["adj_c"][ei] / e_adj - 1.0 <= -0.04:
            kd = ei + 1
            while kd < n - 1 and s["is_dt"][kd] and s["is_yz"][kd]:
                kd += 1
            qk = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
            xk, xpx, xhh, xrs = kd, s["open"][kd] / qk, 925, "D1Weak_D2Open"
        else:
            pk = max(0.0, (s["high"][ei] / q0) / e_adj - 1.0)
            xk = None
            for k in range(ei + 1, min(n, ei + 8)):
                qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
                pk = max(pk, (s["high"][k] / qk) / e_adj - 1.0)
                rk = s["adj_c"][k] / e_adj - 1.0
                if k < ei + 2:
                    if pk >= 0.08 and rk <= pk - 0.06 and not s["is_zt"][k]:
                        if s["is_dt"][k]:
                            kd = k + 1
                            while kd < n - 1 and s["is_dt"][kd] and s["is_yz"][kd]:
                                kd += 1
                            qkd = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                            xk, xpx, xhh, xrs = kd, s["open"][kd] / qkd, 925, "dt_defer_open"
                        else:
                            xk, xpx, xhh, xrs = k, s["adj_c"][k], 1500, "D2_TrailLock"
                        break
                    continue
                if s["is_zt"][k] and k < ei + 7:
                    continue
                if s["is_dt"][k]:
                    kd = k + 1
                    while kd < n - 1 and s["is_dt"][kd] and s["is_yz"][kd]:
                        kd += 1
                    qkd = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    xk, xpx, xhh, xrs = kd, s["open"][kd] / qkd, 925, "dt_defer_open"
                else:
                    xk, xpx, xhh, xrs = k, s["adj_c"][k], 1500, f"D{k-ei+1}_Close"
                break
            if xk is None:
                xk, xpx, xhh, xrs = n - 1, s["adj_c"][-1], 1500, "Pending"
        gr = xpx / e_adj - 1.0
        nr80 = (xpx / e_adj) * 0.992 - 1.0
        segs = c26.build_daily_mtm_segs(s["dates"], s["adj_c"], ei, xk, e_adj, xpx, 0.0080)
        row = r._asdict()
        row.update({"exit_date": s["dates"][xk], "exit_hhmm": xhh, "exit_reason": xrs, "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs)})
        rows.append(row)
    return ol.norm_ledger(pd.DataFrame(rows))


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    base = jwa.load_joint_base()
    zdjk_fn = base["zdjk_fn"]
    mb = pd.read_parquet(c26.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]

    # 1. Subaccount A (A1_S4Pure_b35, A2_C3_A14, A_Combo_b35_C3A14)
    abn_raw = ol.norm_ledger(pd.read_parquet(ol.TRANS_DIR / "abn12_purify_trades.parquet"))
    abn_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in abn_raw.itertuples(index=False)]
    a1 = ol.norm_ledger(abn_raw[abn_raw["ds_zt"].between(1, 2) & abn_raw["open_ret"].between(-0.035 - 1e-9, 0.035 + 1e-9) & (~abn_raw["zdjk_ext"])].copy())

    cand = pd.read_parquet(ol.RD1_W3 / "final_candidates_ledger.parquet")
    c3_raw = ol.norm_ledger(cand[cand["pattern_id"] == "C3_FamC_AbnCtrl_Wave2_T3C"].copy())
    c3_raw["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c3_raw.itertuples(index=False)]
    a2 = ol.norm_ledger(c3_raw[c3_raw["a14_pass"] & (~c3_raw["zdjk_ext"])].copy())
    a2["exit_reason"] = "T3_Close"
    a_combo = pd.concat([a1.assign(engine="A1_S4Pure_b35"), a2.assign(engine="A2_C3_A14")], ignore_index=True)

    # 2. Subaccount B (s_duli_20cm >=1.7T)
    t0_all = pd.read_parquet(ol.RP_DIR / "tier0_full_25_26_pit.parquet")
    b20_t0 = ol.norm_ledger(t0_all[t0_all["strategy"] == "s_duli_20cm"].copy())
    d20_full = ol.norm_ledger(pd.read_parquet(ol.TRANS_DIR / "duli20cm_trades.parquet"))
    jcols = [c for c in d20_full.columns if c not in b20_t0.columns and c not in ("net_ret", "mtm_pairs_080_json")]
    b20 = b20_t0.merge(d20_full[["buy_date", "code6"] + jcols], on=["buy_date", "code6"], how="left")
    b20_ge17 = b20[b20["amt_t1_T"] >= 1.7].copy()

    # 3. Subaccount C (s_duli_4b)
    c4b = ol.norm_ledger(pd.read_parquet(ol.TRANS_DIR / "duli4b_trades.parquet"))
    d4b_25 = pd.read_csv(ol.RP_DIR / "step4_duli4b_25_26_trades.csv")
    d4b_25["buy_date"] = d4b_25["buy_date"].astype(str).str[:10]
    d4b_25["code6"] = d4b_25["code6"].astype(str).str.zfill(6)
    c4b = c4b.merge(d4b_25[["buy_date", "code6", "amt_T", "a14_ok"]], on=["buy_date", "code6"], how="left")
    c4b["zdjk_ext"] = [zdjk_fn(r.sig_date, r.buy_date, r.code6) for r in c4b.itertuples(index=False)]
    sfc_m = pq.read_table(c26.SFC_PQ, columns=["date", "amt_yi"], filters=[("date", ">=", "2021-01-01")]).to_pandas()
    sfc_m["date"] = sfc_m["date"].astype(str).str[:10]
    mkt_reg = sfc_m.groupby("date")["amt_yi"].sum().div(10000.0).shift(1).rename("t1_mkt_amt_T").reset_index()
    c4_e = c4b[~c4b["zdjk_ext"]].merge(mkt_reg, left_on="buy_date", right_on="date", how="left").merge(mb, left_on="buy_date", right_on="date", how="left", suffixes=("", "_mb"))
    c4_e["t1_amt"] = c4_e["t1_mkt_amt_T"].fillna(c4_e["t1_mkt_t"])
    c4_base = ol.norm_ledger(c4_e.copy())
    c4_base["exit_reason"] = "T1_Close_Or_ZTRide"
    c4_opt = ol.norm_ledger(c4_e[c4_e["t1_amt"].between(1.30, 1.85) & (c4_e["t1_mkt_amt_ratio_20d"].fillna(1.0) <= 1.15)].copy())
    c4_opt["exit_reason"] = "T1_Close_Or_ZTRide"

    # 4. Reference C1_DeepDip_2slot_GE13T
    c1_raw = ol.norm_ledger(cand[(cand["pattern_id"] == "C1_FamA_20cm_DeepDip_ZT93") & (cand["t1_mkt_t"] >= 1.3)].copy())
    c1_raw["exit_reason"] = "ZT93"

    # Load daily OHLC for buy_px / sell_px & duli20cm exit tree
    all_codes = sorted(set(a_combo["code6"]) | set(b20_ge17["code6"]) | set(c4_base["code6"]) | set(c1_raw["code6"]))
    sfc_px = pq.read_table(
        c26.SFC_PQ,
        columns=["date", "code6", "open", "high", "close", "adj_close", "qfq_factor", "is_zt", "is_dt", "is_yizi"],
        filters=[("code6", "in", all_codes), ("date", ">=", "2021-01-01")],
    ).to_pandas()
    sfc_px["date"] = sfc_px["date"].astype(str).str[:10]
    sfc_px["code6"] = sfc_px["code6"].astype(str).str.zfill(6)
    sfc_px = sfc_px.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    stk_px = {
        c: {
            "dates": g["date"].tolist(), "d2i": {d: i for i, d in enumerate(g["date"])},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "close": g["close"].to_numpy(float), "adj_c": g["adj_close"].to_numpy(float),
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }
        for c, g in sfc_px.groupby("code6", sort=False)
    }

    b20_base = build_duli20_variant(b20_ge17, stk_px, "BASE")
    b20_tr8 = build_duli20_variant(b20_ge17, stk_px, "TR8_D3C")
    b20_cap2_tr8 = build_duli20_variant(b20_ge17, stk_px, "CAP2_TR8_D3C")
    b20_amt12_cap2 = build_duli20_variant(b20_ge17, stk_px, "AMT12_CAP2_TR8_D3C")

    ledgers = {
        "A1_S4Pure_b35": attach_px_and_slots(a1, stk_px),
        "A2_C3_AbnCtrl_A14": attach_px_and_slots(a2, stk_px),
        "A_Combo_b35_C3A14": attach_px_and_slots(a_combo, stk_px),
        "B_duli20cm_Base": attach_px_and_slots(b20_base, stk_px),
        "B_duli20cm_TR8D3C": attach_px_and_slots(b20_tr8, stk_px),
        "B_duli20cm_Cap2_TR8D3C": attach_px_and_slots(b20_cap2_tr8, stk_px),
        "B_duli20cm_Amt12Cap2_TR8D3C": attach_px_and_slots(b20_amt12_cap2, stk_px),
        "C_duli4b_Base": attach_px_and_slots(c4_base, stk_px),
        "C_duli4b_Opt_13_185_R115": attach_px_and_slots(c4_opt, stk_px),
        "R_C1_DeepDip_GE13T": attach_px_and_slots(c1_raw, stk_px),
    }

    keep_cols = [
        "subacct_id", "code6", "name", "sig_date", "buy_date", "exit_date", "buy_hhmm", "exit_hhmm",
        "buy_px", "sell_px", "exit_reason", "lhb_anchor_date", "score",
        "gross_ret", "net_ret_080", "net_ret_120", "net_ret_150", "net_ret_200",
        "hs_hold_ret", "mtm_pairs_json", "picked_1slot", "picked_2slot",
    ]
    out_frames = []
    for sid, ldf in ledgers.items():
        ldf["subacct_id"] = sid
        out_frames.append(ldf[keep_cols])
    abc_df = pd.concat(out_frames, ignore_index=True)
    abc_df.to_parquet(OUT_DIR / "_cache_abc_ledgers.parquet", index=False)
    print(f"[08_build_abc_ledgers DONE in {time.time()-t0:.1f}s] rows={len(abc_df)}, subaccts={abc_df['subacct_id'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
