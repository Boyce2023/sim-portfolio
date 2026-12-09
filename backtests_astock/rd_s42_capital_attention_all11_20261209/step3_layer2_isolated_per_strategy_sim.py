#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_layer2_isolated_per_strategy_sim.py — Isolated single-strategy backtests (Clamped Rank C vs Surgical Veto V) for all 11 astock strategies."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT_DIR))
from step2_layer1_signal_matrix_all11 import build_signal_flags  # noqa: E402


def sim_isolated_strategy(df_s: pd.DataFrame, sc_mod: np.ndarray, veto_m: np.ndarray, top_k: int = 1) -> pd.DataFrame:
    """Exact isolated single-strategy simulator with real multi-day exit_date holding (or daily top_k basket for s_fangong)."""
    sub = df_s[df_s["is_pass"].values & (~veto_m)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["buy_date", "exit_date", "code6", "name", "ret_30", "ret_80", "c300_ret"])
    sub["_sc"] = sc_mod[sub.index]
    sub = sub.sort_values(["buy_date", "_sc", "tie_val"], ascending=[True, False, False])
    if top_k > 1:
        # s_fangong equal-weight Top-3 basket per wave
        rows = []
        for bd, g in sub.groupby("buy_date", sort=True):
            tk = g.head(top_k)
            rows.append({
                "buy_date": bd, "exit_date": str(tk["exit_date"].iloc[0]),
                "code6": "|".join(tk["code6"].tolist()), "name": "|".join(tk["name"].tolist()),
                "ret_30": float(tk["ret_30"].mean()), "ret_80": float(tk["ret_80"].mean()),
                "c300_ret": float(tk["c300_ret"].mean()),
            })
        return pd.DataFrame(rows)
    # Single-pick per day, then enforce non-overlapping multi-day slot (buy_date >= prev exit_date)
    daily = sub.drop_duplicates("buy_date", keep="first").sort_values("buy_date")
    taken, last_ex = [], ""
    for r in daily.itertuples(index=False):
        if last_ex and r.buy_date < last_ex:
            continue
        taken.append((r.buy_date, r.exit_date, r.code6, r.name, float(r.ret_30), float(r.ret_80), float(r.c300_ret)))
        last_ex = r.exit_date
    return pd.DataFrame(taken, columns=["buy_date", "exit_date", "code6", "name", "ret_30", "ret_80", "c300_ret"])


def sim_daily_ew(df_s: pd.DataFrame, sc_mod: np.ndarray, veto_m: np.ndarray, top_k: int = 1) -> pd.DataFrame:
    """Daily Top-1 (or Top-k) equal-weight picks WITHOUT multi-day slot lock (D15 anti-luck check)."""
    sub = df_s[df_s["is_pass"].values & (~veto_m)].copy()
    if sub.empty:
        return pd.DataFrame(columns=["buy_date", "code6", "name", "ret_30", "ret_80", "c300_ret"])
    sub["_sc"] = sc_mod[sub.index]
    sub = sub.sort_values(["buy_date", "_sc", "tie_val"], ascending=[True, False, False])
    if top_k > 1:
        return sim_isolated_strategy(df_s, sc_mod, veto_m, top_k=top_k)
    return sub.drop_duplicates("buy_date", keep="first")[["buy_date", "code6", "name", "ret_30", "ret_80", "c300_ret"]].reset_index(drop=True)


def calc_metrics(tr: pd.DataFrame, lo: str = "2021-01-01", hi: str = "2026-12-31") -> dict:
    sub = tr[(tr["buy_date"] >= lo) & (tr["buy_date"] <= hi)]
    if sub.empty:
        return {"n": 0, "x30": 1.0, "x80": 1.0, "avg": 0.0, "wr": 0.0, "mdd": 0.0, "ex300": 0.0}
    r30 = sub["ret_30"].to_numpy(float)
    r80 = sub["ret_80"].to_numpy(float)
    nav = np.cumprod(1.0 + r30)
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    return {
        "n": int(len(r30)), "x30": round(float(nav[-1]), 3), "x80": round(float(np.prod(1.0 + r80)), 3),
        "avg": round(float(r30.mean() * 100.0), 2), "wr": round(float((r30 > 0).mean() * 100.0), 1),
        "mdd": round(mdd, 1), "ex300": round(float((r30 - sub["c300_ret"].to_numpy(float)).mean() * 100.0), 2),
    }


def swap_stats(base_ew: pd.DataFrame, mod_ew: pd.DataFrame, lo: str = "2021-01-01") -> tuple[int, int, float]:
    """Compare daily picks (same-day swaps + dropped days) against baseline."""
    b = base_ew[base_ew["buy_date"] >= lo].set_index("buy_date")
    m = mod_ew[mod_ew["buy_date"] >= lo].set_index("buy_date")
    all_d = sorted(set(b.index) | set(m.index))
    chg, wins, deltas = 0, 0, []
    for d in all_d:
        in_b, in_m = d in b.index, d in m.index
        if in_b and in_m:
            if b.at[d, "code6"] != m.at[d, "code6"]:
                dl = float(m.at[d, "ret_30"] - b.at[d, "ret_30"]) * 100.0
                chg += 1; deltas.append(dl)
                if dl > 0: wins += 1
        elif in_b and not in_m:
            # Dropped a trade -> win if dropped trade had negative return
            dl = -float(b.at[d, "ret_30"]) * 100.0
            chg += 1; deltas.append(dl)
            if dl > 0: wins += 1
    return chg, wins, round(float(np.mean(deltas)), 2) if deltas else 0.0


def get_delta_scale(st: str) -> float:
    return {"s_1to2": 12.0, "s_2to3": 5.0, "s_3to4": 5.0, "s_4to5": 5.0, "s_high": 5.0,
            "s_fangong": 4.0, "s_20cm_l4_v11": 5.0, "s_20cm_l2_inst": 5.0, "s_20cm_l1_lowopen": 5.0,
            "s_5ban": 5.0, "s_duli_20cm": 5.0}[st]


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(OUT_DIR / "unified_all11_attention_pit_full.parquet")
    flags = build_signal_flags(df)
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong",
              "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_5ban", "s_duli_20cm"]
    rows = []

    for st in strats:
        df_s = df[df["strategy"] == st].copy().reset_index(drop=True)
        orig_idx = df.index[df["strategy"] == st]
        top_k = 3 if st == "s_fangong" else 1
        d_sc = get_delta_scale(st)
        sc0 = df_s["base_score"].to_numpy(float)
        v0 = np.zeros(len(df_s), bool)
        b_ss = sim_isolated_strategy(df_s, sc0, v0, top_k=top_k)
        b_ew = sim_daily_ew(df_s, sc0, v0, top_k=top_k)
        is_t0 = st in ("s_5ban", "s_duli_20cm")
        dev_lo, dev_hi = ("2026-07-01", "2026-12-31") if is_t0 else ("2021-01-01", "2025-12-31")

        def rec(vid: str, mode: str, zonly: bool, tr_ss: pd.DataFrame, tr_ew: pd.DataFrame) -> dict:
            d_lo = "2025-05-15" if (zonly and not is_t0) else dev_lo
            m_dev = calc_metrics(tr_ss, d_lo, dev_hi)
            m_z16 = calc_metrics(tr_ss, "2025-05-15", "2026-12-31")
            m_26 = calc_metrics(tr_ss, "2026-07-01" if is_t0 else "2026-01-01", "2026-12-31")
            e_dev = calc_metrics(tr_ew, d_lo, dev_hi)
            e_26 = calc_metrics(tr_ew, "2026-07-01" if is_t0 else "2026-01-01", "2026-12-31")
            chg, sw_w, sw_d = swap_stats(b_ew, tr_ew, "2025-05-15" if zonly else "2021-01-01")
            return {
                "strategy": st, "vid": vid, "mode": mode, "zonly": zonly,
                "dev_n": m_dev["n"], "dev_x30": m_dev["x30"], "dev_x80": m_dev["x80"], "dev_wr": m_dev["wr"], "dev_avg": m_dev["avg"],
                "z16_n": m_z16["n"], "z16_x30": m_z16["x30"], "z16_wr": m_z16["wr"], "z16_avg": m_z16["avg"],
                "o26_n": m_26["n"], "o26_x30": m_26["x30"], "o26_x80": m_26["x80"], "o26_wr": m_26["wr"], "o26_avg": m_26["avg"],
                "ew_dev_x30": e_dev["x30"], "ew_dev_avg": e_dev["avg"], "ew_o26_x30": e_26["x30"], "ew_o26_avg": e_26["avg"],
                "mdd_all": calc_metrics(tr_ss)["mdd"], "ex300_all": calc_metrics(tr_ss)["ex300"],
                "chg": chg, "sw_w": sw_w, "sw_wr": round(sw_w / chg * 100, 1) if chg else 0.0, "sw_avg": sw_d,
            }

        b_row = rec("BASE", "BASE", False, b_ss, b_ew)
        rows.append(b_row)
        print(f"\n=== [{st}] BASE | DEV(n={b_row['dev_n']}): {b_row['dev_x30']:.2f}x avg={b_row['dev_avg']:+.2f}% WR={b_row['dev_wr']}% | Z16(n={b_row['z16_n']}): {b_row['z16_x30']:.2f}x avg={b_row['z16_avg']:+.2f}% | O26(n={b_row['o26_n']}): {b_row['o26_x30']:.2f}x avg={b_row['o26_avg']:+.2f}% WR={b_row['o26_wr']}% ===")

        st_hits = []
        for fid, (fser, zonly) in flags.items():
            fv = fser.loc[orig_idx].to_numpy(float)
            f_true = (fv == 1.0)
            # 3 modes: C_ADD (+delta rank), C_PEN (-delta rank), V_AVOID (hard veto f_true)
            for mode, sc_m, vm in [
                ("C_ADD", sc0 + np.where(f_true, d_sc, 0.0), v0),
                ("C_PEN", sc0 - np.where(f_true, d_sc, 0.0), v0),
                ("V_AVOID", sc0, f_true),
            ]:
                tr_ss = sim_isolated_strategy(df_s, sc_m, vm, top_k=top_k)
                tr_ew = sim_daily_ew(df_s, sc_m, vm, top_k=top_k)
                r = rec(f"{fid}__{mode}", mode, zonly, tr_ss, tr_ew)
                rows.append(r)
                if r["chg"] == 0:
                    continue
                # Check strict dual-period improvement (EW & SS in both DEV/Z16 and O26)
                b_d_ew = calc_metrics(b_ew, "2025-05-15" if (zonly and not is_t0) else dev_lo, dev_hi)
                b_o_ew = calc_metrics(b_ew, "2026-07-01" if is_t0 else "2026-01-01", "2026-12-31")
                b_d_ss = calc_metrics(b_ss, "2025-05-15" if (zonly and not is_t0) else dev_lo, dev_hi)
                b_o_ss = calc_metrics(b_ss, "2026-07-01" if is_t0 else "2026-01-01", "2026-12-31")
                if is_t0:
                    ok = (r["ew_o26_avg"] > b_o_ew["avg"] + 1.0) and (r["o26_x30"] >= b_o_ss["x30"]) and (r["sw_wr"] >= 60.0)
                else:
                    ok = (r["ew_dev_avg"] >= b_d_ew["avg"] + 0.15) and (r["ew_o26_avg"] >= b_o_ew["avg"] + 0.15) and (r["dev_x30"] >= b_d_ss["x30"] * 0.98) and (r["o26_x30"] >= b_o_ss["x30"] * 0.98) and (r["sw_wr"] >= 55.0)
                if ok:
                    st_hits.append((r["sw_avg"], r))
        st_hits.sort(key=lambda x: (x[1]["mode"] != "V_AVOID", x[0]), reverse=True)
        for _, r in st_hits[:8]:
            print(f"  PASS {r['vid']:28s} | chg={r['chg']:2d}({r['sw_w']}/{r['chg']}={r['sw_wr']:4.1f}% d={r['sw_avg']:+5.2f}pp) | DEV={r['dev_x30']:6.2f}x(ew={r['ew_dev_avg']:+5.2f}%) | Z16={r['z16_x30']:5.2f}x | O26={r['o26_x30']:5.2f}x(ew={r['ew_o26_avg']:+5.2f}% WR={r['o26_wr']}%)")

    out_csv = OUT_DIR / "layer2_isolated_all11_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv.name} ({len(rows)} rows) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
