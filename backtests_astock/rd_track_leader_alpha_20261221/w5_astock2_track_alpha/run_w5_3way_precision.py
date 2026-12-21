#!/opt/homebrew/bin/python3.13
"""W5 Part C: 3-Way Precision Orthogonal Synthesis (W5 20cm/Auction x A1 C03 x Research Precision Events + 180d Zero-Broker).
Evaluates BOTH: (1) C1 263 buy days (2025-2026, 24m, 5-tranche portfolio + CSI300 excess + ExTop5 + Q8),
and (2) Full 6-Year 4,348 PIT wave starts (2021-2026, incl. 2022-2023 bear market!). Zero valuation ratios."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np, pandas as pd, polars as pl

t0 = time.time()
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
RD = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221"
OUT = RD / "w5_astock2_track_alpha"
PROD = ROOT / "sim-portfolio/backtests_astock2/l3_track_analyst_prod"

raw_p = json.loads((ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json").read_text())
seg_to_codes = {s["seg"]: [str(c)[:6] for c in s["codes"]] for segs in raw_p["l1_segments"].values() for s in segs}
pool_codes = sorted({c for cs in seg_to_codes.values() for c in cs})
csi = json.loads((OUT / "csi300_2y_cache.json").read_text())
csi_2y = (csi["2026-12-18"]["close"] / csi["2025-01-03"]["open"] - 1.0) * 100.0

# 1. Load QFQ-adjusted 6Y prices (2020-11-01..2026-12-18) for 221-pool (incl. delisted)
def load_px(p: Path) -> pl.DataFrame:
    return (
        pl.scan_parquet(p)
        .select(["ticker", "date", "open", "close", "qfq_factor"])
        .filter(pl.col("date").cast(pl.String).str.slice(0, 10) >= "2020-11-01")
        .with_columns([
            pl.col("date").cast(pl.String).str.slice(0, 10).alias("dt"),
            pl.col("ticker").cast(pl.String).str.slice(0, 6).alias("code"),
            pl.when(pl.col("qfq_factor").is_not_null() & (pl.col("qfq_factor") > 0))
              .then(pl.col("qfq_factor")).otherwise(1.0).alias("qfq"),
        ])
        .filter(pl.col("code").is_in(pool_codes))
        .with_columns([(pl.col("open") / pl.col("qfq")).alias("ao"), (pl.col("close") / pl.col("qfq")).alias("ac")])
        .select(["dt", "code", "ao", "ac", "qfq"])
        .collect(engine="streaming")
    )

ad = pl.concat([
    load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"),
    load_px(ROOT / "sim-portfolio/data/cn_hk_price_db/a_delisted_daily.parquet"),
], how="vertical").unique(subset=["dt", "code"], keep="first")

dts = sorted(ad["dt"].unique().to_list()); dt2i = {d: i for i, d in enumerate(dts)}
cds = sorted(ad["code"].unique().to_list()); cd2j = {c: j for j, c in enumerate(cds)}
T, N = len(dts), len(cds)
O = np.full((T, N), np.nan, np.float32); C = np.full((T, N), np.nan, np.float32); Q = np.full((T, N), np.nan, np.float32)
ri = np.array([dt2i[x] for x in ad["dt"].to_list()], np.int32)
ci = np.array([cd2j[x] for x in ad["code"].to_list()], np.int32)
O[ri, ci] = ad["ao"].to_numpy(); C[ri, ci] = ad["ac"].to_numpy(); Q[ri, ci] = ad["qfq"].to_numpy()
del ad

C_df = pd.DataFrame(C)
MA5 = C_df.rolling(5, min_periods=5).mean().to_numpy(dtype=np.float32)
PC = C_df.shift(1).to_numpy(dtype=np.float32)
lim_arr = np.array([0.195 if c.startswith(("30", "68")) else 0.095 for c in cds], dtype=np.float32)
unbuy = (~np.isfinite(O)) | (O <= 0) | (~np.isfinite(PC)) | (PC <= 0) | ((O / PC - 1.0) >= (lim_arr[None, :] - 0.003))
ogap = np.where((O > 0) & (PC > 0), (O / PC - 1.0) * 100.0, np.nan)
print(f"Loaded 6Y QFQ prices {O.shape} in {time.time()-t0:.2f}s")

# 2. Build exact PIT T x N matrices for Research Precision Events + 180d Zero-Broker Blindspot
POS_SUBS = {
    "E1c_STMT_DECL_INFLECT", "E1a_PREANN_TURN", "E1d_PREANN_DEDUCT_TURN", "E1d_STMT_DEDUCT_TURN",
    "E2f_DEDUCT_HIDDEN_BEAT", "E6b_INCENTIVE", "E4b_CONTRACT_IR_QA", "E8a_FIRST_COV_QUIET", "E9b_ESOP_CLEAR",
}
NEG_SUBS_90 = {"E_NEG_PREANN_MILD", "E2e_PARENT_FAKE_BEAT"}
NEG_SUBS_30 = {"E3a_CONTROL_CHANGE", "E3b_MA_ACQ", "E4a_CONTRACT_NOTICE", "E8b_COV_SURGE"}

ev1 = pl.read_parquet(RD / "research_event_archetypes_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"])
ev2 = pl.read_parquet(RD / "research_r1_addons_5y_pit.parquet", columns=["trade_date", "code6", "sub_type"])
ev_all = pl.concat([ev1, ev2], how="vertical").with_columns(
    pl.col("trade_date").cast(pl.String).str.slice(0, 10).alias("dt")
).filter(pl.col("code6").is_in(cds) & pl.col("dt").is_in(dts))

# Map events onto trading-day rolling windows (strictly backward: [i-W+1 .. i], ZERO lookahead!)
pos_imp = np.zeros((T, N), dtype=np.int16)
neg90_imp = np.zeros((T, N), dtype=np.int16)
neg30_imp = np.zeros((T, N), dtype=np.int16)

for dt_s, c_s, st_s in zip(ev_all["dt"].to_list(), ev_all["code6"].to_list(), ev_all["sub_type"].to_list()):
    i, j = dt2i[dt_s], cd2j[c_s]
    if st_s in POS_SUBS: pos_imp[i, j] += 1
    elif st_s in NEG_SUBS_90: neg90_imp[i, j] += 1
    elif st_s in NEG_SUBS_30: neg30_imp[i, j] += 1

def roll_any(mat: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(mat, axis=0)
    out = cs.copy()
    out[w:] -= cs[:-w]
    return (out > 0).astype(np.int8)

def roll_sum(mat: np.ndarray, w: int) -> np.ndarray:
    cs = np.cumsum(mat, axis=0)
    out = cs.copy()
    out[w:] -= cs[:-w]
    return out

POS_EV_60 = roll_sum(pos_imp, 60)  # count of precision positive events in trailing 60 trading days
NEG_EV = ((roll_any(neg90_imp, 65) + roll_any(neg30_imp, 22)) > 0).astype(np.int8)  # ~90cal / ~30cal days

# Exact PIT 180-calendar-day (~120 trading days) zero-broker blindspot
br = (
    pl.scan_parquet(ROOT / "sim-portfolio/data/a_broker_reports_5y_pit.parquet")
    .select(["publish_date", "code"])
    .filter(pl.col("code").is_in(cds))
    .with_columns(pl.col("publish_date").cast(pl.String).str.slice(0, 10).alias("dt"))
    .collect(engine="streaming")
)
# Align each publish_date to first trading day >= publish_date (searchsorted)
dts_arr = np.array(dts)
br_imp = np.zeros((T, N), dtype=np.int16)
br_idx = np.searchsorted(dts_arr, np.array(br["dt"].to_list()), side="left")
for idx_v, c_s in zip(br_idx, br["code"].to_list()):
    if 0 <= idx_v < T and c_s in cd2j:
        br_imp[idx_v, cd2j[c_s]] += 1
# Zero broker in strictly PRIOR 120 trading days (t-120..t-1; excludes day t so breakout day still counts!)
br_120 = roll_any(br_imp, 120)
ZERO_BR_180 = np.zeros((T, N), dtype=np.int8)
ZERO_BR_180[1:, :] = (br_120[:-1, :] == 0).astype(np.int8)
ZERO_BR_180[:120, :] = 0  # warm-up guard for early 2021

# 3. Load A1 tape identity into T x N dense matrices (2021..2026)
a1 = (
    pl.scan_parquet(RD / "a1_tape_identity_5y_pit.parquet")
    .select(["trade_date", "code6", "is_st", "is_20cm", "ret", "vr_5d", "wave_elo_score"])
    .filter(pl.col("code6").is_in(cds) & pl.col("trade_date").is_in(dts))
    .collect(engine="streaming")
)
RET = np.full((T, N), np.nan, np.float32)
VR5 = np.full((T, N), np.nan, np.float32)
ELO = np.full((T, N), np.nan, np.float32)
IS_ST = np.zeros((T, N), dtype=bool)
IS_20 = np.array([c.startswith(("30", "68")) for c in cds], dtype=bool)

ai = np.array([dt2i[x] for x in a1["trade_date"].to_list()], np.int32)
aj = np.array([cd2j[x] for x in a1["code6"].to_list()], np.int32)
RET[ai, aj] = a1["ret"].to_numpy()
VR5[ai, aj] = a1["vr_5d"].to_numpy()
ELO[ai, aj] = a1["wave_elo_score"].to_numpy()
IS_ST[ai, aj] = a1["is_st"].fill_null(False).to_numpy()
del a1, ev1, ev2, ev_all, br
print(f"Built all 6Y T x N matrices (Events + ZeroBroker180 + A1) in {time.time()-t0:.2f}s")

def pct_rank(arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr)
    return s.rank(pct=True).fillna(0.5).to_numpy(dtype=np.float64)

def eval_js(js: list[int], bi: int, horizon: int = 15, friction_bps: float = 80.0):
    if not js: return None
    o0 = O[bi, js]; end = min(T, bi + horizon); nd = end - bi
    ck = C[bi:end, js]
    rmat = np.where((ck > 0) & np.isfinite(ck), (ck / o0[None, :] - 1.0) * 100.0, np.nan)
    curve = np.nanmean(rmat, axis=1)
    if not np.isfinite(curve).any(): return None
    mx = float(np.nanmax(curve))
    # Safe D5 / D20 (if halted on exact day, take first resumed close)
    def safe_day(k_idx: int) -> float:
        vals = []
        kk0 = min(k_idx, nd - 1)
        for col_i in range(len(js)):
            v = rmat[kk0, col_i]
            if not np.isfinite(v):
                for kk in range(kk0, nd):
                    if np.isfinite(rmat[kk, col_i]): v = rmat[kk, col_i]; break
            if np.isfinite(v): vals.append(float(v))
        return float(np.mean(vals)) if vals else np.nan
    d5 = safe_day(4)
    d_end = safe_day(horizon - 1)
    ex_r, ex_d = [], []
    end15 = min(T, bi + 15); nd15 = end15 - bi
    for col_i, j in enumerate(js):
        ek = nd15 - 1
        for k in range(2, nd15):
            cc, mm, cp, mp = C[bi+k, j], MA5[bi+k, j], C[bi+k-1, j], MA5[bi+k-1, j]
            if np.isfinite(cc) and np.isfinite(mm) and np.isfinite(cp) and np.isfinite(mp) and (cc < mm) and (cp < mp):
                ek = k; break
        v = rmat[ek, col_i]
        if not np.isfinite(v):
            for kk in range(ek, nd):
                if np.isfinite(rmat[kk, col_i]): v = rmat[kk, col_i]; ek = kk; break
        if np.isfinite(v):
            ex_r.append(float(v) - friction_bps / 100.0); ex_d.append(ek + 1)
    if not ex_r: return None
    return mx, d5, d_end, float(np.mean(ex_r)), float(np.mean(ex_d)), d5 - friction_bps / 100.0

NAMES = [
    "00_原赛道等权",
    "W5_P1_20cm当日领涨Top1",
    "W5_P3_20cm竞价领涨Top1",
    "W5_P4_20cm竞价领涨Top2",
    "A1_C03_ELO_RET_VR5_Top1",
    "R_精准正事件(E1c/E1a/E1d/E2f/E6b/E4b/E8a/E9b)等权",
    "R_180日零研报盲区等权",
    "3WAY_A_P3剔精准雷(去E3/E8b/轻预减/假报喜)Top1",
    "3WAY_B_P3+精准正事件优先(剔雷回退P3)Top1",
    "3WAY_C_P3+180d零研报盲区优先Top1",
    "3WAY_D_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top1",
    "3WAY_E_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top2",
]

def pick_all(seg: str, ti: int, bi: int) -> dict[str, list[int]]:
    raw_js = [cd2j[c] for c in seg_to_codes.get(seg, []) if c in cd2j]
    js = [j for j in raw_js if (not unbuy[bi, j]) and (not IS_ST[ti, j])]
    if not js: return {}
    ja = np.array(js, dtype=np.int32)
    is20 = IS_20[ja]
    ret = RET[ti, ja]; vr5 = VR5[ti, ja]; elo = ELO[ti, ja]; auc = ogap[bi, ja]
    pos = POS_EV_60[ti, ja]; neg = NEG_EV[ti, ja]; zbr = ZERO_BR_180[ti, ja]

    c03 = 0.35 * pct_rank(elo) + 0.35 * pct_rank(ret) + 0.30 * pct_rank(vr5)
    rk_auc = pct_rank(auc)
    # Strictly low-DOF first-principles precision 3-way score (zero grid search!)
    s_3way = is20.astype(float) + c03 + rk_auc + 0.35 * (pos > 0).astype(float) + 0.25 * zbr.astype(float) - 0.50 * neg.astype(float)

    def topk(mask: np.ndarray, score: np.ndarray, k: int, fallback_mask: np.ndarray | None = None) -> list[int]:
        idx = np.where(mask & np.isfinite(score))[0]
        if len(idx) == 0 and fallback_mask is not None:
            idx = np.where(fallback_mask & np.isfinite(score))[0]
        if len(idx) == 0:
            idx = np.where(np.isfinite(score))[0]
        if len(idx) == 0: return []
        order = idx[np.argsort(-score[idx])[:k]]
        return [int(ja[q]) for q in order]

    m_all = np.ones(len(ja), dtype=bool)
    m20 = is20 if is20.any() else m_all
    m20_clean = (is20 & (neg == 0)) if (is20 & (neg == 0)).any() else (m_all & (neg == 0))
    m20_pos = is20 & (pos > 0) & (neg == 0)
    m20_zbr = is20 & (zbr > 0) & (neg == 0)

    return {
        "00_原赛道等权": js,
        "W5_P1_20cm当日领涨Top1": topk(m20, ret, 1, m_all),
        "W5_P3_20cm竞价领涨Top1": topk(m20, auc, 1, m_all),
        "W5_P4_20cm竞价领涨Top2": topk(m20, auc, 2, m_all),
        "A1_C03_ELO_RET_VR5_Top1": topk(m_all, c03, 1),
        "R_精准正事件(E1c/E1a/E1d/E2f/E6b/E4b/E8a/E9b)等权": [int(ja[q]) for q in np.where(pos > 0)[0]],
        "R_180日零研报盲区等权": [int(ja[q]) for q in np.where(zbr > 0)[0]],
        "3WAY_A_P3剔精准雷(去E3/E8b/轻预减/假报喜)Top1": topk(m20_clean, auc, 1, m20),
        "3WAY_B_P3+精准正事件优先(剔雷回退P3)Top1": topk(m20_pos, auc, 1, m20_clean),
        "3WAY_C_P3+180d零研报盲区优先Top1": topk(m20_zbr, auc, 1, m20_clean),
        "3WAY_D_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top1": topk(m_all, s_3way, 1),
        "3WAY_E_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top2": topk(m_all, s_3way, 2),
    }

# --- TEST 1: C1 263 BUY DAYS (2025-2026, 24 MONTHS) ---
ssot = pd.read_parquet(PROD / "c1_2y_signals_ssot.parquet")
c1 = ssot[ssot["c1_buy"] == True].copy().reset_index(drop=True)
rows1 = []
for _, sr in c1.iterrows():
    tdt, bdt, nm = sr["trade_date"], sr["buy_date"], sr["l3_name_1"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    pk = pick_all(nm, ti, bi)
    if not pk: continue
    b = eval_js(pk["00_原赛道等权"], bi, 15)
    if b is None: continue
    for n in NAMES:
        e = eval_js(pk[n], bi, 15)
        if e is None: continue
        rows1.append(dict(tdt=tdt, bdt=bdt, ym=tdt[:7], yr=tdt[:4], l3=nm, name=n,
                          mx15=e[0], d5=e[1], d15=e[2], ma5=e[3], hd=e[4], d5n=e[5],
                          ex15=e[0]-b[0], ex5=e[1]-b[1], exma=e[3]-b[3]))
df1 = pd.DataFrame(rows1)
df1.to_parquet(OUT / "w5_3way_precision_c1_263d.parquet", index=False)

def sim5(sub: pd.DataFrame, col: str, mode: str):
    def run(d_in):
        sf=[-1]*5; sn=[1.0]*5; eq=[1.0]
        for _, tr in d_in.dropna(subset=[col]).sort_values("bdt").iterrows():
            bi = dt2i[tr["bdt"]]; av = [s for s in range(5) if bi > sf[s]]
            if not av: continue
            s = av[0]; hd = int(round(tr["hd"])) if mode == "ma5" else 5
            sn[s] *= (1.0 + tr[col] / 100.0); sf[s] = bi + hd - 1; eq.append(float(np.mean(sn)))
        arr = np.array(eq); mdd = float(np.min((arr / np.maximum.accumulate(arr) - 1.0) * 100.0))
        return float(np.mean(sn)), mdd
    n2, dd = run(sub); n25, _ = run(sub[sub.yr == "2025"]); n26, _ = run(sub[sub.yr == "2026"])
    ex5 = sub.sort_values(col).iloc[:-5][col].mean()
    return n2, (n25 - 1) * 100, (n26 - 1) * 100, dd, ex5

print(f"\n=== TEST 1: 3-WAY PRECISION SYNTHESIS ON C1 263d (2025-2026, QFQ, 80bps, CSI300 2Y={csi_2y:+.2f}%) ===")
s1_out = []
for n in NAMES:
    s = df1[df1.name == n]
    s25, s26 = s[s.yr == "2025"], s[s.yr == "2026"]
    mp15 = sum(g.ex15.mean() > 0 for _, g in s.groupby("ym"))
    mp5 = sum(g.ex5.mean() > 0 for _, g in s.groupby("ym"))
    mpma = sum(g.exma.mean() > 0 for _, g in s.groupby("ym"))
    mc = s.ym.nunique()
    m2, m25, m26, mdd, mex5 = sim5(s, "ma5", "ma5")
    d2, d25, d26, ddd, dex5 = sim5(s, "d5n", "d5")
    s1_out.append(dict(name=n, n=len(s), mx15=round(s.mx15.mean(),2), ex15=round(s.ex15.mean(),2),
                       d5=round(s.d5.mean(),2), ex5=round(s.ex5.mean(),2), ma5=round(s.ma5.mean(),2),
                       exma=round(s.exma.mean(),2), exma25=round(s25.exma.mean(),2), exma26=round(s26.exma.mean(),2),
                       mex5=round(mex5,2), m15=mp15, m5=mp5, mma=mpma, mc=mc,
                       ma5_5s=round(m2,2), m25=round(m25,0), m26=round(m26,0), mdd=round(mdd,1),
                       d5_5s=round(d2,2), d25=round(d25,0), d26=round(d26,0), ddd=round(ddd,1)))
    print(f"  {n:46} n={len(s):3d} | 15d={s.mx15.mean():5.2f}%(超{s.ex15.mean():+5.2f}%) D5={s.d5.mean():+5.2f}%(超{s.ex5.mean():+5.2f}%) MA5={s.ma5.mean():+5.2f}%(Ex5:{mex5:+5.2f}%,超{s.exma.mean():+5.2f}% [{s25.exma.mean():+5.2f}/{s26.exma.mean():+5.2f}]) | 24月={mp15}/{mp5}/{mpma} | MA5-5仓={m2:5.2f}x({m25:+4.0f}%/{m26:+4.0f}%,DD{mdd:5.1f}%) D5-5仓={d2:5.2f}x({d25:+4.0f}%/{d26:+4.0f}%,DD{ddd:5.1f}%)")
pd.DataFrame(s1_out).to_csv(OUT / "w5_3way_precision_c1_summary.csv", index=False)

# --- TEST 2: FULL 6-YEAR STRESS TEST (4,348 PIT WAVE STARTS 2021-2026, INCL. 2022-2023 BEAR MARKET!) ---
ws = pd.read_parquet(RD / "a2_track_wave_starts_5y_pit.parquet")
ws_p = ws[ws["is_wave_start"] == True].copy()
STRESS_NAMES = [
    "00_原赛道等权",
    "W5_P1_20cm当日领涨Top1",
    "W5_P3_20cm竞价领涨Top1",
    "A1_C03_ELO_RET_VR5_Top1",
    "3WAY_A_P3剔精准雷(去E3/E8b/轻预减/假报喜)Top1",
    "3WAY_B_P3+精准正事件优先(剔雷回退P3)Top1",
    "3WAY_D_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top1",
    "3WAY_E_三席精准秩(20cm+C03+竞价+正事件+盲区-雷)Top2",
]
rows2 = []
for _, sr in ws_p.iterrows():
    tdt, bdt, nm = sr["trade_date"], sr["buy_date"], sr["l3_name"]
    if tdt not in dt2i or bdt not in dt2i: continue
    ti, bi = dt2i[tdt], dt2i[bdt]
    pk = pick_all(nm, ti, bi)
    if not pk: continue
    b = eval_js(pk["00_原赛道等权"], bi, 20)
    if b is None: continue
    for n in STRESS_NAMES:
        e = eval_js(pk[n], bi, 20)
        if e is None: continue
        rows2.append(dict(yr=tdt[:4], name=n, mx20=e[0], d5=e[1], d20=e[2], ma5=e[3],
                          ex20=e[0]-b[0], ex5=e[1]-b[1], ex_d20=e[2]-b[2], exma=e[3]-b[3]))
df2 = pd.DataFrame(rows2)
df2.to_parquet(OUT / "w5_3way_precision_6y_4348ws.parquet", index=False)

print(f"\n=== TEST 2: FULL 6-YEAR BEAR+BULL STRESS TEST (4,348 PIT WAVE STARTS 2021-2026, QFQ, 80bps) ===")
for n in STRESS_NAMES:
    s = df2[df2.name == n]
    yr_str = " ".join(f"{yr}:{g.exma.mean():+4.2f}" for yr, g in s.groupby("yr"))
    yr_d20 = " ".join(f"{yr}:{g.ex_d20.mean():+4.2f}" for yr, g in s.groupby("yr"))
    print(f"  {n:46} n={len(s):4d} | max20={s.mx20.mean():5.2f}%(超{s.ex20.mean():+5.2f}%) D5={s.d5.mean():+5.2f}%(超{s.ex5.mean():+5.2f}%) D20={s.d20.mean():+5.2f}%(超{s.ex_d20.mean():+5.2f}%) MA5净={s.ma5.mean():+5.2f}%(超{s.exma.mean():+5.2f}%)")
    print(f"      逐年超赛道 MA5净: [{yr_str}] | D20: [{yr_d20}]")
print(f"ALL DONE in {time.time()-t0:.2f}s")
