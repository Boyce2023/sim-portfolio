#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_stratify_all10.py — Stratify all 10 attack strategies (+ fangong) by T-1 mkt_ice_3d_max & test ice threshold perturbations."""
from __future__ import annotations
import os, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR, OUT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _ice_lib as il  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402


def calc_stats(sub: pd.DataFrame, col_r80: str = "ret_80", col_r30: str = "ret_30") -> dict:
    if len(sub) == 0:
        return {"n": 0, "days": 0}
    r80 = sub[col_r80].to_numpy(float)
    r30 = sub[col_r30].to_numpy(float)
    ex = r80 - sub["c300_ret"].to_numpy(float)
    day = sub.assign(_r80=r80, _ex=ex).groupby("buy_date", as_index=False).agg(ew80=("_r80", "mean"), ewex=("_ex", "mean"))
    w, l = r80[r80 > 0], r80[r80 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else np.nan
    s80 = np.sort(r80)[::-1]
    ex3 = float(s80[3:].mean() * 100) if len(s80) > 4 else np.nan
    return {
        "days": int(sub["buy_date"].nunique()), "n": int(len(sub)),
        "mean80%": round(float(r80.mean() * 100), 2),
        "mean30%": round(float(r30.mean() * 100), 2),
        "ew80%": round(float(day["ew80"].mean() * 100), 2),
        "ex300_80%": round(float(ex.mean() * 100), 2),
        "ew_ex300%": round(float(day["ewex"].mean() * 100), 2),
        "wr80%": round(float((r80 > 0).mean() * 100), 1),
        "bl7%": round(float((r80 < -0.07).mean() * 100), 1),
        "plr80": round(plr, 2) if pd.notna(plr) else np.nan,
        "exTop3%": round(ex3, 2) if pd.notna(ex3) else np.nan,
    }


def load_all_strats_df(dm: pd.DataFrame, c300: dict[str, float]) -> pd.DataFrame:
    cal = sorted(dm["date"].astype(str).tolist())
    prev_m = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d30_raw = bundle["df30_9"].copy()
    d80_raw = bundle["df80_9"].copy()
    d30_c2 = s5.apply_live_c2(s5.attach_live_helper_daybyday(d30_raw, prev_m), 8.0)
    d80_c2 = s5.apply_live_c2(s5.attach_live_helper_daybyday(d80_raw, prev_m), 8.0)

    for d in (d30_c2, d80_c2):
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["exit_date"] = d["exit_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
    r30_m = d30_c2[~d30_c2["is_untrig"].fillna(False)].drop_duplicates(["sid", "buy_date", "code6"]).set_index(["sid", "buy_date", "code6"])["net_ret"].to_dict()

    b9 = d80_c2[~d80_c2["is_untrig"].fillna(False)].copy()
    b9["ret_80"] = b9["net_ret"].astype(float)
    b9["ret_30"] = [r30_m.get((s, bd, c), float(r) + 0.005) for s, bd, c, r in zip(b9["sid"], b9["buy_date"], b9["code6"], b9["ret_80"])]
    b9["sig_date"] = b9["buy_date"].map(prev_m)
    rows = [b9[["sid", "buy_date", "sig_date", "exit_date", "code6", "name", "score", "ret_30", "ret_80", "buy_hhmm", "tie_amt_bps"]].copy()]

    d5 = bundle["df_5b"].copy()
    d5 = d5[(d5["mkt"] == "SZ") & (d5["yizi_cnt_5b"].fillna(0) < 3)].copy()
    d5["buy_date"] = d5["buy_date"].astype(str).str[:10]
    d5["sig_date"] = d5["signal_date"].astype(str).str[:10]
    d5["exit_date"] = d5["exit_date"].astype(str).str[:10]
    d5["code6"] = d5["code6"].astype(str).str.zfill(6)
    d5["sid"] = np.where(d5["buy_date"] >= "2026-07-01", "s_5ban", "s_5ban_pre07")
    d5_all = d5.assign(sid="s_5ban_all26", score=d5["sig_streak"].astype(float), ret_30=d5["net_ret"].astype(float),
                       ret_80=d5["net_ret_080"].astype(float), buy_hhmm=925, tie_amt_bps=d5["amt_yi_sig"].astype(float))
    d5_live = d5[d5["buy_date"] >= "2026-07-01"].assign(sid="s_5ban", score=d5.loc[d5["buy_date"] >= "2026-07-01", "sig_streak"].astype(float),
                       ret_30=d5.loc[d5["buy_date"] >= "2026-07-01", "net_ret"].astype(float),
                       ret_80=d5.loc[d5["buy_date"] >= "2026-07-01", "net_ret_080"].astype(float), buy_hhmm=925,
                       tie_amt_bps=d5.loc[d5["buy_date"] >= "2026-07-01", "amt_yi_sig"].astype(float))
    rows.extend([d5_all[["sid", "buy_date", "sig_date", "exit_date", "code6", "name", "score", "ret_30", "ret_80", "buy_hhmm", "tie_amt_bps"]],
                 d5_live[["sid", "buy_date", "sig_date", "exit_date", "code6", "name", "score", "ret_30", "ret_80", "buy_hhmm", "tie_amt_bps"]]])
    d20 = bundle["df_d20"].copy()
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["sig_date"] = d20["signal_date"].astype(str).str[:10]
    d20["exit_date"] = d20["exit_date"].astype(str).str[:10]
    d20["code6"] = d20["code6"].astype(str).str.zfill(6)
    d20_all = d20.assign(sid="s_duli_20cm_all26", score=d20["rank_score"].astype(float), ret_30=d20["net_ret"].astype(float),
                         ret_80=d20["net_ret_080"].astype(float), buy_hhmm=925, tie_amt_bps=d20["amt_yi"].astype(float))
    d20_live = d20[d20["buy_date"] >= "2026-07-01"].assign(sid="s_duli_20cm", score=d20.loc[d20["buy_date"] >= "2026-07-01", "rank_score"].astype(float),
                           ret_30=d20.loc[d20["buy_date"] >= "2026-07-01", "net_ret"].astype(float),
                           ret_80=d20.loc[d20["buy_date"] >= "2026-07-01", "net_ret_080"].astype(float), buy_hhmm=925,
                           tie_amt_bps=d20.loc[d20["buy_date"] >= "2026-07-01", "amt_yi"].astype(float))
    rows.extend([d20_all[["sid", "buy_date", "sig_date", "exit_date", "code6", "name", "score", "ret_30", "ret_80", "buy_hhmm", "tie_amt_bps"]],
                 d20_live[["sid", "buy_date", "sig_date", "exit_date", "code6", "name", "score", "ret_30", "ret_80", "buy_hhmm", "tie_amt_bps"]]])

    full = pd.concat(rows, ignore_index=True)
    assert (full["sig_date"] < full["buy_date"]).all(), "PIT VIOLATION in sig_date!"
    full["c300_ret"] = [c300.get(ed, np.nan) / c300.get(sd, np.nan) - 1.0 if (ed in c300 and sd in c300 and c300[sd] > 0) else 0.0
                        for sd, ed in zip(full["sig_date"], full["exit_date"])]
    ice_cols = ["date", "mkt_ice_streak", "mkt_ice_3d_max", "mkt_up_ratio", "mkt_dt", "mkt_zt", "mkt_prev_zt_promote"] + [
        c for c in dm.columns if c.startswith(("ice_3d_", "ice_st_"))
    ]
    full = full.merge(dm[ice_cols], left_on="sig_date", right_on="date", how="left").drop(columns=["date"])
    return full


def main() -> None:
    dm = il.build_or_load_ice_table()
    c300 = il.load_c300_map()
    print("=== MKT ICE DISTRIBUTION (2021-01..2026-12 & 2025-01..2026-12) ===")
    for tag, sub in [("ALL_21_26", dm), ("2025_2026", dm[dm["date"] >= "2025-01-01"])]:
        vc = sub["mkt_ice_3d_max"].clip(upper=3).value_counts().sort_index().to_dict()
        print(f"  {tag:10s} total={len(sub)}d | 3d_max 0/1/2/>=3: {vc} | >=2:{(sub['mkt_ice_3d_max']>=2).sum()} >=4:{(sub['mkt_ice_3d_max']>=4).sum()} | cur>=3:{(sub['mkt_ice_streak']>=3).sum()}")

    full = load_all_strats_df(dm, c300)
    sids = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban", "s_5ban_all26",
            "s_duli_20cm", "s_duli_20cm_all26", "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_fangong"]
    buckets = [("ALL", lambda d: pd.Series(True, index=d.index)),
               ("ice=0", lambda d: d["mkt_ice_3d_max"] == 0), ("ice=1", lambda d: d["mkt_ice_3d_max"] == 1),
               ("ice=2", lambda d: d["mkt_ice_3d_max"] == 2), ("ice>=3", lambda d: d["mkt_ice_3d_max"] >= 3),
               ("ice>=2", lambda d: d["mkt_ice_3d_max"] >= 2), ("ice>=4", lambda d: d["mkt_ice_3d_max"] >= 4)]
    wins = [("5Y_21_26", "2021-01-01", "2026-12-31"), ("21_24", "2021-01-01", "2024-12-31"), ("25_26", "2025-01-01", "2026-12-31")]
    rows = []
    for st in sids:
        ds = full[full["sid"] == st].copy()
        for wnm, lo, hi in wins:
            dw = ds[(ds["buy_date"] >= lo) & (ds["buy_date"] <= hi)]
            if len(dw) == 0: continue
            for bnm, bfn in buckets:
                sub = dw[bfn(dw)]
                st_all = calc_stats(sub)
                top1 = sub.sort_values(["buy_date", "score", "tie_amt_bps"], ascending=[True, False, False]).drop_duplicates("buy_date")
                st_t1 = calc_stats(top1)
                rows.append({"sid": st, "window": wnm, "ice_bucket": bnm, **st_all,
                             "t1_n": st_t1["n"], "t1_mean80%": st_t1.get("mean80%", np.nan), "t1_wr80%": st_t1.get("wr80%", np.nan)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "part1_all10_ice_stratification.csv", index=False)

    print("\n=== PART 1: ALL 10 ATTACK (+ FANGONG) BY mkt_ice_3d_max (80bps) ===")
    for wnm in ("5Y_21_26", "25_26"):
        print(f"\n--- Window: {wnm} ---")
        subw = res[(res["window"] == wnm) & (res["ice_bucket"].isin(["ALL", "ice=0", "ice=1", "ice=2", "ice>=3"]))]
        for st in sids:
            g = subw[subw["sid"] == st]
            if g.empty: continue
            pts = []
            for b in ("ALL", "ice=0", "ice=1", "ice=2", "ice>=3"):
                r = g[g["ice_bucket"] == b]
                if not r.empty and r.iloc[0]["n"] > 0:
                    rr = r.iloc[0]
                    pts.append(f"{b}(n={int(rr['n'])},{rr['mean80%']:+.2f}%,w{rr['wr80%']:.0f}%,bl{rr['bl7%']:.0f}%,ex{rr['ex300_80%']:+.2f}%)")
                else:
                    pts.append(f"{b}(n=0)")
            print(f"  {st:18s} | " + " | ".join(pts))

    # Perturbation check on 10cm continuous-board relays (s_1to2 + s_2to3 + s_3to4 + s_4to5)
    lb = full[full["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5"])].copy()
    p_rows = []
    for col, th in [("mkt_ice_3d_max", 2), ("mkt_ice_3d_max", 3), ("mkt_ice_3d_max", 4), ("mkt_ice_streak", 3),
                    ("ice_3d_tight", 3), ("ice_3d_loose", 3), ("ice_3d_prom15", 3), ("ice_3d_prom20_dt20", 3), ("ice_3d_dt15", 3)]:
        for wnm, lo in [("5Y", "2021-01-01"), ("25_26", "2025-01-01")]:
            dw = lb[lb["buy_date"] >= lo]
            m_i = dw[col] >= th
            si, sn = calc_stats(dw[m_i]), calc_stats(dw[~m_i])
            p_rows.append({"def": f"{col}>={th}", "win": wnm, "ice_n": si["n"], "ice_m80": si.get("mean80%", np.nan), "ice_wr": si.get("wr80%", np.nan),
                           "ice_bl7": si.get("bl7%", np.nan), "ice_ex300": si.get("ex300_80%", np.nan), "non_n": sn["n"], "non_m80": sn.get("mean80%", np.nan)})
    pdf = pd.DataFrame(p_rows)
    pdf.to_csv(OUT_DIR / "part1_ice_perturbation_10cm.csv", index=False)
    print("\n=== PART 1B: 10cm RELAYS (1to2..4to5) ICE THRESHOLD PERTURBATION ===")
    print(pdf.to_string(index=False))


if __name__ == "__main__":
    main()
