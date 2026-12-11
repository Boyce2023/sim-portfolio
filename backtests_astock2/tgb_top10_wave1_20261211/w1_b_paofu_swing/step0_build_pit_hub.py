#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_b_paofu_swing"
CACHE_DIR = OUT_DIR / "_cache"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
for _p in (str(OUT_DIR), str(L50_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from w1b_exec_lib import build_exec_px, calc_fee_rates  # noqa: E402
from w1b_pit_builder import build_clean_20cm_mother_pool  # noqa: E402
from w1b_eval_lib import slice_metrics  # noqa: E402
import l50_referee as ref  # noqa: E402
import stage4_l50_modules as s4a  # noqa: E402


def save_px_cache(px: dict[str, Any], tag: str = "20261210") -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        CACHE_DIR / f"w1b_px_{tag}.npz",
        dates=px["dates"], codes=px["codes"], tickers=px["tickers"], board_id=px["board_id"],
        ht=px["ht"], ao=px["ao"], ah=px["ah"], al=px["al"], ac_ff=px["ac_ff"], pac=px["pac"],
        amt_yi=px["amt_yi"], c300_c=px["c300_c"], is_st=px["is_st"],
        is_zt=px["is_zt"], is_yizi=px["is_yizi"], is_dt=px["is_dt"], is_locked_dt=px["is_locked_dt"],
        buyable_open=px["buyable_open"], sellable_open=px["sellable_open"], op_ret=px["op_ret"],
    )


def verify_px_parity_vs_l50(px: dict[str, Any]) -> dict[str, Any]:
    """Compare w1b px (a_daily+delisted) against l50_px_builder up to 2026-12-08."""
    px_l50 = ref._get_px("2026-12-08")
    assert list(px["dates"][: px_l50["T"]]) == list(px_l50["dates"]), "Calendar mismatch!"
    c_l50 = px_l50["codes"].tolist()
    j_w = np.array([px["c2m"].get(c, -1) for c in c_l50], dtype=np.int32)
    ok_c = j_w >= 0
    T0 = px_l50["T"]
    ao_w = px["ao"][:T0, j_w[ok_c]]
    ao_l = px_l50["ao"][:, ok_c]
    m_ao = np.isfinite(ao_w) & np.isfinite(ao_l) & (ao_l > 0)
    ao_diff = float(np.max(np.abs(ao_w[m_ao] - ao_l[m_ao])))
    ac_w = px["ac_ff"][:T0, j_w[ok_c]]
    ac_l = px_l50["ac_ff"][:, ok_c]
    m_ac = np.isfinite(ac_w) & np.isfinite(ac_l) & (ac_l > 0)
    ac_diff = float(np.max(np.abs(ac_w[m_ac] - ac_l[m_ac])))
    c3_diff = float(np.max(np.abs(px["c300_c"][:T0] - px_l50["c300_c"])))
    buy_agree = float((px["buyable_open"][:T0, j_w[ok_c]] == px_l50["buyable_open"][:, ok_c]).mean())
    ref._PX_CACHE.clear()
    del px_l50
    gc.collect()
    return {
        "n_codes_l50": len(c_l50), "n_codes_matched": int(ok_c.sum()),
        "max_ao_diff": ao_diff, "max_ac_diff": ac_diff,
        "max_c300_diff": c3_diff, "buyable_open_agree": round(buy_agree, 6),
    }


def build_and_verify_l51_baseline(px_w1b: dict[str, Any]) -> dict[str, Any]:
    """Build exact L51_CORE_CLEAN (L5_CORE_CLEAN + non-POL prev_avm<1.5 & avm>=1.8) up to 2026-12-02."""
    end_date = "2026-12-02"
    df = pd.read_parquet(L50_DIR / "l50_master_panel_2021_2026.parquet")
    px_l50 = ref._get_px("2026-12-09")
    m2 = s4a.build_m2_seesaw_pit(px_l50, "2026-12-09")
    m3 = s4a.build_m3_resid_pit(px_l50, "2026-12-09")
    bun = s4a.build_pit_bundle(df, px_l50, end_date, m2_daily=m2, m3_mat=m3)
    base = s4a.apply_spec(df, bun, "L5_CORE_CLEAN")

    ord_i = np.lexsort((df["date"].astype(str).to_numpy(), df["code6"].astype(str).to_numpy()))
    inv_i = np.empty_like(ord_i)
    inv_i[ord_i] = np.arange(len(df))
    cs = df["code6"].astype(str).to_numpy()[ord_i]
    avm = df["amt_vs_ma20"].fillna(0).to_numpy(np.float64)
    s = avm[ord_i]
    ok = np.concatenate((np.zeros(1, bool), cs[1:] == cs[:-1]))
    prev_avm = np.where(ok, np.roll(s, 1), np.nan)[inv_i]

    l5p = base["sc"] >= 95.0
    br = base["br"]
    c6_mask = (br != "POL") & (prev_avm < 1.5) & (avm >= 1.8)
    sc_l51 = np.where(l5p & c6_mask, -1e9, base["sc"])

    i1_cut = int(np.searchsorted(px_l50["dates"], end_date, side="right")) - 1
    top1_l50, *_ = ref._pick_and_sort_pool(
        df, sc_l51, base["hd"], None, None, -2.0, 4.5, 95.0,
        base["tr"], base["tie"], base["veto"], i1_cut,
    )

    # Trace on BOTH 30bps, 80bps, 120bps and map stock index j to w1b px
    traces_by_bps: dict[str, dict[int, tuple[int, np.ndarray, float, int, int, str, str]]] = {}
    metrics_check: dict[str, Any] = {}
    for bps in (30, 80, 120):
        cb, cs_f = calc_fee_rates(float(bps))
        tr_map: dict[int, tuple[int, np.ndarray, float, int, int, str, str]] = {}
        day_r: list[list[float]] = [[] for _ in range(i1_cut + 1)]
        ew_tr: list[dict[str, Any]] = []
        for et, r0 in sorted(top1_l50.items()):
            if ref.CUTOFF_924_LO <= str(px_l50["dates"][et]) <= ref.CUTOFF_924_HI:
                continue
            m_l50 = int(df["j"].iat[r0])
            c6_s = str(df["code6"].iat[r0]).zfill(6)
            nm_s = str(df["name"].iat[r0])
            m_w1b = px_w1b["c2m"][c6_s]
            px_in = float(px_l50["ao"][et, m_l50])
            ex_t, dr, net_r = ref._trace_trade_px(px_l50, m_l50, et, i1_cut, int(base["hd"][r0]), px_in, cb, cs_f)
            tr_map[et] = (ex_t, dr, net_r, int(df["sig_ti"].iat[r0]), m_w1b, c6_s, nm_s)
            for s_i, rv in enumerate(dr):
                if et + s_i <= i1_cut:
                    day_r[et + s_i].append(float(rv))
            ew_tr.append({"entry_date": str(px_l50["dates"][et]), "exit_date": str(px_l50["dates"][min(ex_t, i1_cut)]), "ret": float(net_r)})

        traces_by_bps[str(bps)] = tr_map
        p_dr = np.array([float(np.mean(x)) if x else 0.0 for x in day_r], dtype=np.float64)
        hf = np.array([1.0 if x else 0.0 for x in day_r], dtype=np.float64)
        ew_df = pd.DataFrame(ew_tr)
        # 1-slot replay
        dr1s = np.zeros(i1_cut + 1, dtype=np.float64)
        hf1s = np.zeros(i1_cut + 1, dtype=np.float64)
        t1s_list: list[dict[str, Any]] = []
        t = 0
        while t < i1_cut:
            tr = tr_map.get(t)
            if tr is None:
                t += 1
                continue
            ex_t, d_rets, net_r, sig_t, m_w, c6_s, nm_s = tr
            dur = min(len(d_rets), i1_cut - t + 1)
            dr1s[t : t + dur] = d_rets[:dur]
            hf1s[t : t + dur] = 1.0
            t1s_list.append({"entry_date": str(px_l50["dates"][t]), "exit_date": str(px_l50["dates"][min(ex_t, i1_cut)]), "ret": float(net_r)})
            t = ex_t + 1
        metrics_check[f"ew_{bps}"] = slice_metrics(px_l50["dates"][: i1_cut + 1], p_dr, hf, px_l50["c300_c"][: i1_cut + 1], ew_df, "2021-01-04", end_date)
        metrics_check[f"1s_{bps}"] = slice_metrics(px_l50["dates"][: i1_cut + 1], dr1s, hf1s, px_l50["c300_c"][: i1_cut + 1], pd.DataFrame(t1s_list), "2021-01-04", end_date)

    with open(CACHE_DIR / "l51_traces_20261202.pkl", "wb") as f:
        pickle.dump({"traces_by_bps": traces_by_bps, "i1_cut_1202": i1_cut, "metrics_check": metrics_check}, f)
    ref._PX_CACHE.clear()
    del df, px_l50, m2, m3, bun, base
    gc.collect()
    return metrics_check


def main() -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    px = build_exec_px("2026-12-10")
    save_px_cache(px, "20261210")
    parity = verify_px_parity_vs_l50(px)
    print(f"[1/3] Execution px built ({px['T']} days x {px['N']} stocks) | parity vs l50_px: {parity} ({time.time()-t0:.1f}s)", flush=True)

    df = build_clean_20cm_mother_pool(px, "2026-12-10")
    panel_p = CACHE_DIR / "w1b_panel_20261210.parquet"
    df.to_parquet(panel_p, index=False, compression="zstd")
    print(f"[2/3] Mother pool saved: {df.shape}, dates {df['date'].min()}..{df['date'].max()} ({time.time()-t0:.1f}s)", flush=True)

    l51_chk = build_and_verify_l51_baseline(px)
    print(f"[3/3] L5.1 baseline verified: EW_30={l51_chk['ew_30']['mult']:.2f}x, EW_120={l51_chk['ew_120']['mult']:.2f}x, 1S_30={l51_chk['1s_30']['mult']:.2f}x ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
