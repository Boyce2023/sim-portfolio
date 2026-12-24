#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD090 Part 2: 海外AI算力与光模块 De-Contaminated Catalysts + Washout Anatomy & Exit Lifeline Audit (2Y Strict PIT)."""
from __future__ import annotations
import json, re, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

assert "yfinance" not in sys.modules, "D12 VIOLATION"
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
RD086 = ROOT / "sim-portfolio/backtests_astock2/rd086_outlier_and_feed_audit"
RD088 = ROOT / "sim-portfolio/backtests_astock2/rd088_track_selection_leap"
OUT = Path(__file__).resolve().parent
for _p in (RD086, RD088):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rd086_p1_loader import COST_RT, POOLS_LIVE, SSOT_PQ, clustered_t, limit_up_thresh, load_csi300, load_daily_bars
from rd086_p3_final_e2e_eval import load_id_map

L1_NAME = "海外AI算力与光模块"
CAT_RX = {
    "NVDA_Rubin_GB": re.compile(r"英伟达|NVIDIA|NVDA|GB200|GB300|Rubin|Blackwell|NVLink", re.I),
    "ASIC_Google_Meta": re.compile(r"ASIC|谷歌|Google|TPU|Meta|AWS|亚马逊|微软|博通|Broadcom|Trainium", re.I),
    "Optical_16T_CPO": re.compile(r"1\.6T|800G|3\.2T|CPO|硅光|光引擎|光芯片|EML|CW光源|FAU|空芯光纤", re.I),
    "PriceHike_Shortage": re.compile(r"涨价|提价|紧缺|缺货|供不应求|产能紧张|满产|交期拉长|加单|上修", re.I),
    "Sample_Cert_Order": re.compile(r"送样|验证|通过认证|导入|切入|定点|中标|大单|订单|份额提升|独供|一供", re.I),
    "Overseas_Factory": re.compile(r"泰国|越南|马来西亚|墨西哥|海外建厂|海外产能|关税豁免", re.I),
    "Earnings_Beat": re.compile(r"业绩预告|业绩预增|净利润.*增|超预期|CapEx|资本开支", re.I),
    "Negative_Risk": re.compile(r"减持|砍单|延后|推迟|良率|澄清|尚未供货|未直接|占比极小|暂未形成收入", re.I),
}


def main() -> None:
    l3_map = load_id_map(POOLS_LIVE)
    oai = {k: v for k, v in l3_map.items() if v["l1"] == L1_NAME}
    all_codes = sorted({c for v in oai.values() for c in v["codes"]})

    # Load stock panel for V3 Top-3 waves restricted to OAI
    sp = pd.read_parquet(ROOT / "sim-portfolio/backtests_astock2/rd089_clean_3stage_upgrade/rd089_stock_panel_v3_enriched.parquet")
    sp = sp[sp["l1"] == L1_NAME].copy().reset_index(drop=True)
    bars, all_dts = load_daily_bars(all_codes, date_min="2024-11-15")
    dt_i = {d: i for i, d in enumerate(all_dts)}
    csi = load_csi300()
    c_arr = {}
    for c, g in bars.groupby("code", sort=False):
        g = g.sort_values("dt")
        op, cl = g["aopen"].to_numpy(float), g["aclose"].to_numpy(float)
        hi, lo = g["ahigh"].to_numpy(float) if "ahigh" in g.columns else cl, g["alow"].to_numpy(float) if "alow" in g.columns else cl
        s_cl = pd.Series(cl)
        c_arr[c] = (
            g["dt"].tolist(), op, cl,
            s_cl.rolling(5, min_periods=5).mean().to_numpy(),
            s_cl.rolling(10, min_periods=10).mean().to_numpy(),
            s_cl.rolling(20, min_periods=20).mean().to_numpy(),
            {d: k for k, d in enumerate(g["dt"])},
        )

    # 1) Simulate all exit lifelines + washout stats on OAI stock waves!
    exits = {k: np.full(len(sp), np.nan) for k in ("ma5_1d", "ma5_2d", "ma5_2d_ty", "ma10_1d", "ma10_2d", "ma10_2d_ty", "ma20_2d", "d15", "d20")}
    big_wash = []  # washout anatomy on >= +15% peak winners
    for i, r in enumerate(sp.itertuples(index=False)):
        arr = c_arr.get(r.code)
        if not arr: continue
        dts_c, op, cl, ma5, ma10, ma20, pm = arr
        k0 = pm.get(r.bdt)
        if k0 is None or op[k0] <= 0: continue
        bp = op[k0]; cb = csi.get(r.bdt, (0, 0))[0]

        def _ret(ek: int) -> float:
            ce = csi.get(dts_c[ek], (0, 0))[1]
            cr = (ce / cb - 1) * 100 if cb > 0 and ce > 0 else 0.0
            return (cl[ek] / bp - 1) * 100 - cr - COST_RT

        def _ma_exit(ma_arr, need_d: int, true_yang: bool = False) -> float:
            st, ty_used, ek = 0, False, min(k0 + 19, len(cl) - 1)
            for k in range(k0, min(k0 + 20, len(cl))):
                if np.isfinite(ma_arr[k]) and cl[k] < ma_arr[k]:
                    st += 1
                    if st >= need_d:
                        if true_yang and (not ty_used) and cl[k] > op[k] and (k > 0 and cl[k] >= cl[k - 1]):
                            ty_used = True; continue
                        ek = k; break
                else:
                    st = 0
            return _ret(ek)

        exits["ma5_1d"][i] = _ma_exit(ma5, 1)
        exits["ma5_2d"][i] = _ma_exit(ma5, 2)
        exits["ma5_2d_ty"][i] = _ma_exit(ma5, 2, True)
        exits["ma10_1d"][i] = _ma_exit(ma10, 1)
        exits["ma10_2d"][i] = _ma_exit(ma10, 2)
        exits["ma10_2d_ty"][i] = _ma_exit(ma10, 2, True)
        exits["ma20_2d"][i] = _ma_exit(ma20, 2)
        exits["d15"][i] = _ret(min(k0 + 14, len(cl) - 1))
        exits["d20"][i] = _ret(min(k0 + 19, len(cl) - 1))

        # Washout anatomy on >= +15% peak winners within 15d
        w_cl = cl[k0 : min(k0 + 15, len(cl))]
        w_ret = (w_cl / bp - 1) * 100
        pk_i = int(np.argmax(w_ret))
        if w_ret[pk_i] >= 15.0 and pk_i >= 2:
            pre = w_ret[:pk_i]
            d_chg = np.diff(w_cl[: pk_i + 1]) / w_cl[:pk_i] * 100
            ever_red = bool(np.any(pre < 0))
            hit_m3 = bool(np.any(d_chg <= -3.0))
            dip_ma5 = bool(np.any(cl[k0 : k0 + pk_i] < ma5[k0 : k0 + pk_i]))
            big_wash.append((ever_red, hit_m3, dip_ma5, pk_i + 1, float(w_ret[pk_i])))

    for k, v in exits.items(): sp[k] = v
    print(f"=== 1. 海外AI算力与光模块 EXIT LIFELINE AUDIT (rows={len(sp)}, waves={sp.groupby(['tdt','l3']).ngroups}, 120bps ex-CSI300) ===")
    for k in ("ma5_1d", "ma5_2d", "ma5_2d_ty", "ma10_1d", "ma10_2d", "ma10_2d_ty", "ma20_2d", "d5", "d10", "d15", "d20"):
        gd = sp.groupby(["tdt", "yr"], as_index=False)[k].mean().rename(columns={"tdt": "buy_date"})
        mu, t = clustered_t(gd, k)
        y25, y26 = gd[gd.yr == "2025"][k].mean(), gd[gd.yr == "2026"][k].mean()
        w = (gd[k] > 0).mean() * 100
        print(f"  {k:12s} | mean={mu:+6.2f}%(t={t:+5.2f}) | 25={y25:+6.2f}% 26={y26:+6.2f}% | win={w:4.1f}%")
    if big_wash:
        bw = pd.DataFrame(big_wash, columns=["red", "hit_m3", "dip_ma5", "pk_day", "pk_ret"])
        print(f"\n  Big Winner (>=+15%, n={len(bw)}) Washout Stats: ever_red={bw.red.mean()*100:.1f}%, hit_-3%={bw.hit_m3.mean()*100:.1f}%, dip_MA5={bw.dip_ma5.mean()*100:.1f}%, med_peak_day={bw.pk_day.median():.0f}d")

    # D1 <= -3% shock test (should you cut or hold?)
    d1_shock = sp[sp["d1"] <= -3.0].copy()
    d1_shock["d2_to_d15"] = d1_shock["d15"] - d1_shock["d1"]
    print(f"  D1<=-3% Shock (n={len(d1_shock)}): D2->D15 ex300={d1_shock.d2_to_d15.mean():+.2f}% (25:{d1_shock[d1_shock.yr=='2025'].d2_to_d15.mean():+.2f}% 26:{d1_shock[d1_shock.yr=='2026'].d2_to_d15.mean():+.2f}%)")

    # 2) De-Contaminated ZSXQ Fundamental Catalysts (30d rolling strictly PIT <= tdt!)
    print("\n=== 2. DE-CONTAMINATED FUNDAMENTAL CATALYSTS (30D STRICT PIT ZSXQ, EXCESS OVER SAME L3 POOL) ===")
    pool_mu = sp.groupby(["tdt", "l3"])[["d5", "d10", "ma10_2d"]].transform("mean")
    sp["ex5"], sp["ex10"], sp["ex_m10"] = sp["d5"] - pool_mu["d5"], sp["d10"] - pool_mu["d10"], sp["ma10_2d"] - pool_mu["ma10_2d"]
    cset = set(all_codes)
    zs = pl.scan_parquet(DATA / "zsxq_unified_ssot_pit.parquet").filter(
        (~pl.col("is_empty_or_ad")) & (~pl.col("is_recap")) & (pl.col("is_cluster_head"))
        & (pl.col("eod_trade_date") >= "2024-12-01") & (pl.col("n_pit_tickers") > 0) & (pl.col("n_pit_tickers") <= 8)
    ).select(["eod_trade_date", "pit_listed_tickers", "full_clean_text"]).collect(engine="streaming").to_pandas()
    # Map (code, cat) -> sorted list of dates
    cat_dts = {(c, k): [] for c in all_codes for k in CAT_RX}
    for r in zs.itertuples(index=False):
        tks = [x.strip()[:6] for x in str(r.pit_listed_tickers or "").split(",") if x.strip()[:6] in cset]
        if not tks: continue
        txt = str(r.full_clean_text or "")
        d = str(r.eod_trade_date)[:10]
        hits = [k for k, rx in CAT_RX.items() if rx.search(txt)]
        for c in set(tks):
            for k in hits:
                cat_dts[(c, k)].append(d)
    for k in cat_dts: cat_dts[k].sort()
    import bisect
    for cname in CAT_RX:
        flags = []
        for r in sp.itertuples(index=False):
            lst = cat_dts.get((r.code, cname), [])
            lo = (pd.Timestamp(r.tdt) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            i0, i1 = bisect.bisect_left(lst, lo), bisect.bisect_right(lst, r.tdt)
            flags.append(int(i1 > i0))
        sp[f"cat_{cname}"] = flags
        s1 = sp[sp[f"cat_{cname}"] == 1]
        if len(s1) < 20: continue
        gd = s1.groupby(["tdt", "yr"], as_index=False)[["ex5", "ex10", "ex_m10"]].mean().rename(columns={"tdt": "buy_date"})
        e10, t10 = clustered_t(gd, "ex10"); em, tm = clustered_t(gd, "ex_m10")
        print(f"  {cname:18s} | n={len(s1):4d} ({len(gd):3d}d) | D10超池={e10:+5.2f}%(t={t10:+4.2f}) | MA10超池={em:+5.2f}%(t={tm:+4.2f}, 25:{gd[gd.yr=='2025'].ex_m10.mean():+5.2f} 26:{gd[gd.yr=='2026'].ex_m10.mean():+5.2f})")
    sp.to_parquet(OUT / "rd090_oai_stock_panel_full.parquet", index=False)


if __name__ == "__main__":
    main()
