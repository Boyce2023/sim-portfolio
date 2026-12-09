"""Run Block 2 Joint Audit: Green Wipeout + NT/Broad-Base Bottoms -> Beta / POL + Overlap + Trunc."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209"
sys.path.insert(0, str(OUT_DIR))

import build_joint_panel as bjp
import block2_lib as b2
import block2_signals as b2s
import block2_sim_lib as b2sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def precompute_asset_events(
    dates: list[str], pan: pd.DataFrame, tc_inst: dict, tc_pure: dict,
    sig_union: np.ndarray, end_ti: int, horizons: tuple[int, ...] = (1, 3, 5, 10, 20),
    pure_union: np.ndarray | None = None,
) -> dict[tuple[str, int, float], dict[int, tuple]]:
    """Precompute event outcomes once for all union signal days & horizons across 30/120 bps."""
    c3_o, c3_c = pan["csi300_open"].to_numpy(float), pan["csi300_close"].to_numpy(float)
    c1k_o, c1k_c = pan["csi1000_open"].to_numpy(float), pan["csi1000_close"].to_numpy(float)
    e3_o, e3_c = pan["etf300_open"].to_numpy(float), pan["etf300_close"].to_numpy(float)
    e1k_o, e1k_c = pan["etf1000_open"].to_numpy(float), pan["etf1000_close"].to_numpy(float)

    assets = {
        "TOP50_INST": lambda t, h, bps: b2.sim_top50_event(tc_inst, t, h, end_ti, bps),
        "TOP50_PURE": lambda t, h, bps: b2.sim_top50_event(tc_pure, t, h, end_ti, bps),
        "CSI300_IDX": lambda t, h, bps: b2.sim_asset_event(c3_o, c3_c, t, h, end_ti, bps),
        "CSI1000_IDX": lambda t, h, bps: b2.sim_asset_event(c1k_o, c1k_c, t, h, end_ti, bps),
        "ETF_510300": lambda t, h, bps: b2.sim_asset_event(e3_o, e3_c, t, h, end_ti, bps),
        "ETF_512100": lambda t, h, bps: b2.sim_asset_event(e1k_o, e1k_c, t, h, end_ti, bps),
    }
    cache: dict[tuple[str, int, float], dict[int, tuple]] = {}
    sig_tis = np.flatnonzero(sig_union[:end_ti])
    pure_tis = np.flatnonzero(pure_union[:end_ti]) if pure_union is not None else sig_tis
    for anm, fn in assets.items():
        use_tis = pure_tis if anm == "TOP50_PURE" else sig_tis
        for h in horizons:
            for bps in (30.0, 120.0):
                mp: dict[int, tuple] = {}
                for t in use_tis:
                    r = fn(int(t), h, bps)
                    if r is not None:
                        mp[int(t)] = r
                cache[(anm, h, bps)] = mp
    # Also 0bps CSI300 reference for same-window excess
    for h in horizons:
        mp0: dict[int, tuple] = {}
        for t in sig_tis:
            r = b2.sim_asset_event(c3_o, c3_c, int(t), h, end_ti, 0.0)
            if r is not None:
                mp0[int(t)] = r
        cache[("CSI300_0BPS", h, 0.0)] = mp0
    return cache


def compute_event_study(
    dates_arr: np.ndarray, sigs: dict[str, np.ndarray], cache: dict,
    horizons: tuple[int, ...] = (1, 3, 5, 10, 20),
) -> pd.DataFrame:
    periods = [
        ("DEV5Y", "2021-01-04", "2025-12-31"),
        ("ALL5Y", "2021-01-04", str(dates_arr[-1])),
        ("3Y", "2024-01-01", str(dates_arr[-1])),
        ("OOS26", "2026-01-01", str(dates_arr[-1])),
    ]
    rows = []
    for snm, smask in sigs.items():
        if snm == "BENCH_PF7B_GATE":
            continue
        tis_all = np.flatnonzero(smask)
        for anm in ("TOP50_INST", "TOP50_PURE", "CSI300_IDX", "CSI1000_IDX", "ETF_510300", "ETF_512100"):
            for h in horizons:
                mp30 = cache[(anm, h, 30.0)]
                mp120 = cache[(anm, h, 120.0)]
                mp_b = cache[("CSI300_0BPS", h, 0.0)]
                for pnm, lo, hi in periods:
                    rets30, rets120, ex300 = [], [], []
                    for t in tis_all:
                        ds = str(dates_arr[t])
                        if not (lo <= ds <= hi) or ("2024-09-24" <= ds <= "2024-10-10"):
                            continue
                        if t in mp30 and t in mp_b:
                            r30 = mp30[t][0]
                            rets30.append(r30)
                            rets120.append(mp120[t][0])
                            ex300.append(r30 - mp_b[t][0])
                    n = len(rets30)
                    if n == 0:
                        continue
                    a30 = np.array(rets30) * 100.0
                    a120 = np.array(rets120) * 100.0
                    ax = np.array(ex300) * 100.0
                    pos, neg = a30[a30 > 0], a30[a30 < 0]
                    pnlr = float(np.mean(pos) / abs(np.mean(neg))) if (len(pos) and len(neg)) else (9.99 if len(pos) else 0.0)
                    rows.append({
                        "signal": snm, "asset": anm, "horizon": h, "period": pnm, "n": n,
                        "mean_30_pct": round(float(np.mean(a30)), 2),
                        "mean_120_pct": round(float(np.mean(a120)), 2),
                        "wr_pct": round(float((a30 > 0).mean() * 100.0), 1),
                        "pnl_ratio": round(pnlr, 2),
                        "ex300_pct": round(float(np.mean(ax)), 2),
                    })
    return pd.DataFrame(rows)


def compute_portfolio_suite(
    dates_arr: np.ndarray, c300: np.ndarray, sigs: dict[str, np.ndarray], cache: dict,
    trunc_dates: np.ndarray, trunc_c300: np.ndarray, trunc_sigs: dict[str, np.ndarray], trunc_cache: dict,
) -> pd.DataFrame:
    end_ti = len(dates_arr) - 1
    tr_end_ti = len(trunc_dates) - 1
    hi_dt = str(dates_arr[-1])
    rows = []
    for snm, smask in sigs.items():
        if snm == "BENCH_PF7B_GATE":
            continue
        for anm in ("TOP50_INST", "CSI300_IDX", "CSI1000_IDX", "ETF_510300", "ETF_512100"):
            for h in (5, 10, 20):
                ev30 = lambda t, hd, bps, _a=anm, _h=h: cache[(_a, _h, 30.0)].get(t)
                ev120 = lambda t, hd, bps, _a=anm, _h=h: cache[(_a, _h, 120.0)].get(t)
                p30 = b2sim.eval_signal_asset_portfolio(dates_arr, c300, smask, ev30, h, end_ti, 30.0)
                p120 = b2sim.eval_signal_asset_portfolio(dates_arr, c300, smask, ev120, h, end_ti, 120.0)

                # Truncation 2024-12-31 exact parity check
                tr_ev = lambda t, hd, bps, _a=anm, _h=h: trunc_cache[(_a, _h, 30.0)].get(t)
                pt = b2sim.eval_signal_asset_portfolio(trunc_dates, trunc_c300, trunc_sigs[snm], tr_ev, h, tr_end_ti, 30.0)
                f_ss = p30["tr_ss"]
                f24 = f_ss[f_ss["entry_date"] <= "2024-12-31"].reset_index(drop=True) if not f_ss.empty else f_ss
                t24 = pt["tr_ss"].reset_index(drop=True)
                trunc_ok = (len(f24) == len(t24)) and all(
                    a.entry_date == b.entry_date and (
                        (a.exit_date <= "2024-12-31" and a.exit_date == b.exit_date and abs(a.ret - b.ret) < 1e-12)
                        or (a.exit_date > "2024-12-31" and b.open_eod)
                    ) for a, b in zip(f24.itertuples(index=False), t24.itertuples(index=False))
                )

                rec = {"signal": snm, "asset": anm, "hold": h, "trunc_ok": bool(trunc_ok)}
                for pnm, lo, hi in [("DEV5Y", "2021-01-04", "2025-12-31"), ("3Y", "2024-01-01", hi_dt), ("OOS26", "2026-01-01", hi_dt), ("FULL", "2021-01-04", hi_dt)]:
                    ew30 = b2sim.compute_d15_curve(dates_arr, p30["pret_ew"], p30["held_ew"], c300, p30["tr_all"], lo, hi)
                    ew120 = b2sim.compute_d15_curve(dates_arr, p120["pret_ew"], p120["held_ew"], c300, p120["tr_all"], lo, hi)
                    ss30 = b2sim.compute_d15_curve(dates_arr, p30["pret_ss"], p30["held_ss"], c300, p30["tr_ss"], lo, hi)
                    ss120 = b2sim.compute_d15_curve(dates_arr, p120["pret_ss"], p120["held_ss"], c300, p120["tr_ss"], lo, hi)
                    rec.update({
                        f"EW_{pnm}_30x": ew30["mult"], f"EW_{pnm}_120x": ew120["mult"], f"EW_{pnm}_ex3x": p30["ew_ex3_fn"](lo, hi),
                        f"EW_{pnm}_mdd": ew30["mdd"], f"EW_{pnm}_cal": ew30["cal"], f"EW_{pnm}_n": ew30["n"],
                        f"EW_{pnm}_wr": ew30["wr"], f"EW_{pnm}_ex300": ew30["ex300"],
                        f"SS_{pnm}_30x": ss30["mult"], f"SS_{pnm}_120x": ss120["mult"], f"SS_{pnm}_ex3x": ss30["ex3_tr"],
                        f"SS_{pnm}_mdd": ss30["mdd"], f"SS_{pnm}_cal": ss30["cal"], f"SS_{pnm}_n": ss30["n"],
                        f"SS_{pnm}_wr": ss30["wr"], f"SS_{pnm}_pnlr": ss30["pnlr"], f"SS_{pnm}_ex300": ss30["ex300"],
                        f"SS_{pnm}_util": ss30["util"],
                    })
                rows.append(rec)
    return pd.DataFrame(rows)


def compute_pol_overlap(pan: pd.DataFrame, sigs: dict[str, np.ndarray], cache: dict) -> pd.DataFrame:
    dates = list(pan.index)
    d2i = {d: i for i, d in enumerate(dates)}

    def _win5(base_dates: set[str]) -> np.ndarray:
        arr = np.zeros(len(dates), dtype=bool)
        for d in base_dates:
            if d in d2i:
                i = d2i[d]
                arr[max(0, i - 5) : min(len(dates), i + 6)] = True
        return arr

    # Existing POL signals/trades
    pv3 = pd.read_csv(ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy/trades_5y_policy_v3.csv")
    pv3_d = set(pv3["signal_date"].astype(str).str[:10])
    rd = pd.read_csv(ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/rd029_trades_ledger.csv")
    rd_s1_d = set(rd.loc[rd["strategy"] == "S1_EOD_ge60", "signal_date"].astype(str).str[:10])
    rd_s2_d = set(rd.loc[rd["strategy"] == "S2_4Gate_H60", "signal_date"].astype(str).str[:10])
    l47_p = OUT_DIR / "block1_f5a_base_trades.csv"
    l47_pol_d = set()
    if l47_p.exists():
        btr = pd.read_csv(l47_p)
        l47_pol_d = set(btr.loc[btr["strat"] == "POL", "signal_date"].astype(str).str[:10])

    pf7b = sigs["BENCH_PF7B_GATE"]
    v3_60 = sigs["BENCH_V3_60"]
    w5_pv3, w5_s1, w5_s2, w5_l47pol = _win5(pv3_d), _win5(rd_s1_d), _win5(rd_s2_d), _win5(l47_pol_d)

    rows = []
    for snm, sm in sigs.items():
        if snm.startswith("BENCH_"):
            continue
        n = int(sm.sum())
        if n == 0:
            continue
        tis = np.flatnonzero(sm)
        nov_pf = tis[~pf7b[tis]]
        nov_v3 = tis[~v3_60[tis]]
        def _mean_h(idx_arr, anm, h):
            vals = [cache[(anm, h, 30.0)][int(t)][0] * 100.0 for t in idx_arr if int(t) in cache[(anm, h, 30.0)]]
            return round(float(np.mean(vals)), 2) if vals else np.nan
        rows.append({
            "signal": snm, "n": n,
            "ov_pf7b_same_pct": round(float(pf7b[tis].mean() * 100.0), 1),
            "ov_v3_60_same_pct": round(float(v3_60[tis].mean() * 100.0), 1),
            "ov_rd029_s1_5d_pct": round(float(w5_s1[tis].mean() * 100.0), 1),
            "ov_rd029_s2_5d_pct": round(float(w5_s2[tis].mean() * 100.0), 1),
            "ov_pol_v3_5d_pct": round(float(w5_pv3[tis].mean() * 100.0), 1),
            "ov_l47_pol_5d_pct": round(float(w5_l47pol[tis].mean() * 100.0), 1),
            "n_non_pf7b": len(nov_pf),
            "non_pf7b_t50_10d": _mean_h(nov_pf, "TOP50_INST", 10),
            "non_pf7b_c3_10d": _mean_h(nov_pf, "CSI300_IDX", 10),
            "n_non_v3_60": len(nov_v3),
            "non_v3_t50_10d": _mean_h(nov_v3, "TOP50_INST", 10),
            "non_v3_c3_10d": _mean_h(nov_v3, "CSI300_IDX", 10),
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    pan = pd.read_parquet(OUT_DIR / "joint_daily_panel.parquet")
    dates = list(pan.index)
    dates_arr = np.array(dates, dtype="<U10")
    sigs = b2s.build_b2_signals(pan)

    # Also evaluate unconditional ALL_DAYS baseline for event study comparison
    sigs_ev = {"UNCOND_ALL": np.ones(len(dates), dtype=bool), **sigs}
    tc_inst = b2.build_top50_trade_cache(dates, dates[-1], "inst")
    tc_pure = b2.build_top50_trade_cache(dates, dates[-1], "pure")
    sig_union = np.ones(len(dates), dtype=bool)
    pure_union = np.zeros(len(dates), dtype=bool)
    for k, m in sigs.items():
        if not k.startswith("BENCH_"):
            pure_union |= m
    cache = precompute_asset_events(dates, pan, tc_inst, tc_pure, sig_union, len(dates) - 1, pure_union=pure_union)

    ev_df = compute_event_study(dates_arr, sigs_ev, cache)
    ev_df.to_csv(OUT_DIR / "block2_event_study.csv", index=False)
    print(f"[Block 2] Event study saved ({len(ev_df)} rows) in {time.time()-t0:.1f}s.")

    # Truncation 2024-12-31 strict rebuild
    pan_tr = bjp.build_panel("2024-12-31")
    tr_dates = list(pan_tr.index)
    tr_arr = np.array(tr_dates, dtype="<U10")
    tr_sigs = b2s.build_b2_signals(pan_tr)
    tc_tr_inst = b2.build_top50_trade_cache(tr_dates, "2024-12-31", "inst")
    tc_tr_pure = b2.build_top50_trade_cache(tr_dates, "2024-12-31", "pure")
    tr_union = np.zeros(len(tr_dates), dtype=bool)
    for m in tr_sigs.values():
        tr_union |= m
    tr_cache = precompute_asset_events(tr_dates, pan_tr, tc_tr_inst, tc_tr_pure, tr_union, len(tr_dates) - 1, (5, 10, 20))

    port_df = compute_portfolio_suite(
        dates_arr, pan["c3_close"].to_numpy(float), sigs, cache,
        tr_arr, pan_tr["c3_close"].to_numpy(float), tr_sigs, tr_cache,
    )
    port_df.to_csv(OUT_DIR / "block2_portfolio_results.csv", index=False)
    print(f"[Block 2] Portfolio suite saved ({len(port_df)} rows), trunc_all_ok={bool(port_df['trunc_ok'].all())}.")

    ov_df = compute_pol_overlap(pan, sigs, cache)
    ov_df.to_csv(OUT_DIR / "block2_pol_overlap.csv", index=False)
    print(f"[Block 2] POL overlap saved ({len(ov_df)} rows). Total elapsed: {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
