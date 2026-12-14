import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

THIS = Path(__file__).resolve().parent
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA = ROOT / "sim-portfolio/data"
sys.path.insert(0, str(THIS))
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"))

import l51_lab_core as core  # noqa: E402
import l50_referee as ref  # noqa: E402
import l50_referee_ext as rext  # noqa: E402
import pit_returns_lib as prl  # noqa: E402
import l52_tgb_bridge as brg  # noqa: E402

# 1. Load L5.2 panel & verify exact L52_BASELINE_PARITY
df = pd.read_parquet(core.L50_DIR / "l50_master_panel_2021_2026.parquet")
px = core.ref._get_px(core.FULL_END)
base = brg.build_exact_l52_base(df, px, core.FULL_END)

def eval_l52_metrics(sc_vec: np.ndarray) -> dict:
    r = rext.evaluate_strategy_ext(
        df, sc_vec, base["hd"], sweet_lo=-2.0, sweet_hi=4.5, thr=95.0,
        tier_vec=base["tr"], tie_vec=base["tie"], veto_mask=base["veto"], px=px, end_date=core.FULL_END,
    )
    ex = core.eval_80bps_and_ex(df, sc_vec, base["hd"], base["tr"], base["tie"], base["veto"], px, core.FULL_END)
    ew, s2, p5f, p5o = r["EW_Top1"], r["TwoSlot"]["30bps"], r["MC50_Perturb5"]["FULL"], r["MC50_Perturb5"]["OOS26"]
    return {
        "n_sig_days": int(ew["n_signal_days"]),
        "ew_30": float(ew["FULL_30"]["mult"]), "ew_80": float(ex["EW80_FU"]), "ew_120": float(ew["FULL_120"]["mult"]),
        "ew80_26": float(ex["EW80_26"]), "ew80_vl": float(ex["EW80_VL"]),
        "s2_30": float(s2["FULL"]["mult"]), "s2_80": float(ex["2S80_FU"]), "s2_26_80": float(ex["2S80_26"]),
        "s1_30": float(p5f["Actual_Start0"]), "s1_80": float(ex["Act1S80_FU"]), "s1_120": float(ex["Act1S120_FU"]),
        "s1_ex3": float(p5f["Actual_Start0_Ex3"]),
        "oos26_1s_30": float(p5o["Actual_Start0"]), "oos26_wr": float(p5o["Actual_Start0_WR"]),
        "oos26_ex300": float(p5o["Actual_Start0_Ex300"]),
        "mc50_med": float(p5f["Perturb5_Med"]), "mc50_p10": float(p5f["Perturb5_P10"]),
    }

r0 = eval_l52_metrics(base["sc_l52"])
print(f"L5.2 PARITY: nDays={r0['n_sig_days']} EW30={r0['ew_30']:.2f}x EW80={r0['ew_80']:.2f}x EW120={r0['ew_120']:.2f}x 2S={r0['s2_30']:.2f}x 1S={r0['s1_30']:.2f}x Ex3={r0['s1_ex3']:.2f}x OOS26_1S={r0['oos26_1s_30']:.2f}x EW80_26={r0['ew80_26']:.2f}x MC50={r0['mc50_med']:.2f}x/{r0['mc50_p10']:.2f}x")
assert r0["n_sig_days"] == 254 and abs(r0["ew_30"] - 121.99) < 0.02 and abs(r0["ew_80"] - 80.28) < 0.02 and abs(r0["s1_30"] - 552.88) < 0.05, f"L5.2 parity mismatch: {r0}"

scores = pd.read_parquet(THIS / "tgb_pit_theme_scores.parquet")
mkt = pd.read_parquet(THIS / "mkt_daily_pit.parquet")
cal = mkt["date"].astype(str).tolist()
tgb = brg.attach_tgb_theme_signals(df, scores, cal)

# 2. Extract exact buyable/sweet-spot L5.2 candidates & exact L5.2 exit returns (30bps & 80bps)
from l50_px_builder import calc_fee_rates  # noqa: E402
cb30, cs30 = calc_fee_rates(30.0)
cb80, cs80 = calc_fee_rates(80.0)
dates_px = px["dates"]
i1_cut = int(np.searchsorted(dates_px, core.FULL_END, side="right")) - 1

sc_v = base["sc_l52"]
br_v = base["br"]
gap_v = df["t1_open_gap_pct"].to_numpy(np.float64)
buy_v = df["buyable_t1o"].to_numpy(np.int8) == 1
no_veto = np.ones(len(df), dtype=bool) if base["veto"] is None else (~np.asarray(base["veto"], dtype=bool))
t_ok = (sc_v >= 95.0) & buy_v & (gap_v >= -2.0) & (gap_v <= 4.5) & no_veto & (df["date"].astype(str) >= "2025-04-25")
sub_idx = np.flatnonzero(t_ok)
cands = df.iloc[sub_idx][["date", "code6", "name", "sw1", "sw2", "sig_ti", "j"]].copy()
cands["branch"] = br_v[sub_idx]
cands["score"] = sc_v[sub_idx]
cands["tier"] = base["tr"][sub_idx]
cands["tie"] = base["tie"][sub_idx]
cands["hd"] = base["hd"][sub_idx]
for c in tgb.columns:
    cands[c] = tgb[c].iloc[sub_idx].values

r30_l, r80_l = [], []
for r in cands.itertuples(index=False):
    et, m = int(r.sig_ti) + 1, int(r.j)
    if et <= i1_cut and float(px["ao"][et, m]) > 0:
        px_in = float(px["ao"][et, m])
        _, _, n30 = ref._trace_trade_px(px, m, et, i1_cut, int(r.hd), px_in, cb30, cs30)
        _, _, n80 = ref._trace_trade_px(px, m, et, i1_cut, int(r.hd), px_in, cb80, cs80)
        r30_l.append(n30 * 100.0); r80_l.append(n80 * 100.0)
    else:
        r30_l.append(np.nan); r80_l.append(np.nan)
cands["ret30_pct"] = r30_l; cands["ret80_pct"] = r80_l
cands = cands.sort_values(["date", "tier", "score", "tie", "code6"], ascending=[True, False, False, False, True])
cands["rank_in_day"] = cands.groupby("date").cumcount() + 1
rk1 = cands[cands["rank_in_day"] == 1].copy()
cands.to_parquet(THIS / "step3_l52_cands_with_tgb.parquet", index=False)

print("\n=== L5.2 OVERLAP & STRATIFIED PERFORMANCE BY TGB KOL THEME GRADE ===")
for w_lbl, min_k in [("1Y>=3人 (2025-12..2026-12-02)", 3), ("2M>=10人 (2026-10-19..2026-12-02)", 10)]:
    print(f"\n[{w_lbl}]")
    for pool_lbl, pdf in [("Rank#1实买池", rk1), ("全部过线池", cands)]:
        pw = pdf[pdf["day_n_kol"] >= min_k]
        print(f"  -- {pool_lbl} (n={len(pw)}, days={pw['date'].nunique()}) --")
        for s_lbl, gc in [("RAW", "tgb_g_raw"), ("REG_PIT", "tgb_g_reg"), ("TH_HIT", "tgb_g_th")]:
            vc = pw[gc].value_counts()
            ov_att = vc.get("主攻", 0) / max(len(pw), 1) * 100.0
            ov_any = (len(pw) - vc.get("未提", 0)) / max(len(pw), 1) * 100.0
            parts = []
            for gr in ("主攻", "轮动观察", "分歧", "退潮避坑", "未提"):
                sg = pw[pw[gc] == gr]
                if len(sg):
                    m80 = sg["ret80_pct"].mean()
                    wr = (sg["ret80_pct"] > 0).mean() * 100.0
                    parts.append(f"{gr}(n={len(sg)}):{m80:+.2f}%({wr:.0f}%)")
            print(f"    {s_lbl:7s} [主攻重合={ov_att:.1f}%,任意提及={ov_any:.1f}%] | " + " | ".join(parts))

# 3. L5.2 LEAD/LAG WITH KOL 主攻 (for each L5.2 Rank#1 trade's sub_themes, when did KOLs call 主攻 at k=-5..+5?)
c2s = prl.build_stock_subtheme_map()
c2i = {d: i for i, d in enumerate(cal)}
att_raw_set = set(zip(scores[scores["g_raw"] == "主攻"]["buy_date"], scores[scores["g_raw"] == "主攻"]["sub_theme"]))
att_th_set = set(zip(scores[scores["g_th_pit"] == "主攻"]["buy_date"], scores[scores["g_th_pit"] == "主攻"]["sub_theme"]))
rk1_1y = rk1[rk1["day_n_kol"] >= 3]
print(f"\n=== L5.2 Rank#1 vs KOL 主攻 LEAD/LAG (n={len(rk1_1y)} trades in 1Y>=3人) ===")
for lbl, aset in [("RAW主攻", att_raw_set), ("TH_HIT主攻", att_th_set)]:
    ks = {}
    for k in (-5, -3, -2, -1, 0, 1, 2, 3, 5):
        hit = 0
        for r in rk1_1y.itertuples(index=False):
            di = c2i.get(r.buy_date)
            subs = c2s.get(str(r.code6).zfill(6)) or set()
            if di is not None and 0 <= di + k < len(cal):
                kd = cal[di + k]
                if any((kd, st) in aset for st in subs):
                    hit += 1
        ks[k] = round(hit / max(len(rk1_1y), 1) * 100.0, 1)
    print(f"  {lbl:9s}: " + " ".join(f"k={k:+d}:{v:.1f}%" for k, v in ks.items()))

# 4. TRACK 1 L5.2 BIDIRECTIONAL LADDER INJECTION (on exact L5.2 base, FULL & 2026 OOS, 80/120bps, add_n/drop_n)
print("\n=== TRACK 1: L5.2 BIDIRECTIONAL INJECTION (2026 OOS & FULL, 30/80/120bps) ===")
t1_rows = []
base_pass = (base["sc_l52"] >= 95.0) & (df["date"].astype(str) >= "2025-12-17")
base_sig_days = set(df.loc[base_pass, "date"].astype(str))
configs = [
    ("RAW_主攻", (tgb["tgb_any_att_raw"].to_numpy() == 1) & (tgb["day_n_kol"].to_numpy() >= 3)),
    ("RAW_退潮", (tgb["tgb_any_fade_raw"].to_numpy() == 1) & (tgb["day_n_kol"].to_numpy() >= 3)),
    ("TH_主攻", (tgb["tgb_any_att_th"].to_numpy() == 1) & (tgb["day_n_kol"].to_numpy() >= 3)),
    ("TH_退潮", (tgb["tgb_any_fade_th"].to_numpy() == 1) & (tgb["day_n_kol"].to_numpy() >= 3)),
    ("REG_退潮", (tgb["tgb_any_fade_reg"].to_numpy() == 1) & (tgb["day_n_kol"].to_numpy() >= 3)),
    ("TH_分歧", (tgb["tgb_any_div_th"].to_numpy() == 1) & (tgb["day_n_kol"].to_numpy() >= 3)),
    ("REG_分歧", (tgb["tgb_any_div_reg"].to_numpy() == 1) & (tgb["day_n_kol"].to_numpy() >= 3)),
]
base_top1, _, _, _, _, _, _ = ref._pick_and_sort_pool(
    df, base["sc_l52"], base["hd"], None, None, -2.0, 4.5, 95.0, base["tr"], base["tie"], base["veto"], i1_cut
)
for cname, mask in configs:
    for br_t in ("ALL", "POL", "US", "SG", "PB"):
        for step_v in (-8.0, -6.0, -4.0, -2.0, 2.0, 4.0, 6.0, 8.0, -999.0):
            if step_v == -999.0:
                sc_new = brg.inject_l52_time_b(base, delta=None, veto_mask=mask, branch_target=br_t)
                lbl_s = "VETO"
            else:
                dvec = np.where(mask, step_v, 0.0)
                sc_new = brg.inject_l52_time_b(base, delta=dvec, veto_mask=None, branch_target=br_t)
                lbl_s = f"{step_v:+.0f}"
            new_top1, _, _, _, _, _, _ = ref._pick_and_sort_pool(
                df, sc_new, base["hd"], None, None, -2.0, 4.5, 95.0, base["tr"], base["tie"], base["veto"], i1_cut
            )
            add_days = [et for et in new_top1 if et not in base_top1]
            drop_days = [et for et in base_top1 if et not in new_top1]
            rerank_days = [et for et in new_top1 if et in base_top1 and new_top1[et] != base_top1[et]]
            if not add_days and not drop_days and not rerank_days:
                continue
            r_new = eval_l52_metrics(sc_new)
            t1_rows.append({
                "cfg": cname, "branch": br_t, "step": lbl_s,
                "add_n": len(add_days), "drop_n": len(drop_days), "rerank_n": len(rerank_days),
                "ew30": round(r_new["ew_30"], 2), "ew80": round(r_new["ew_80"], 2), "ew120": round(r_new["ew_120"], 2),
                "ew80_26": round(r_new["ew80_26"], 2), "s2_30": round(r_new["s2_30"], 2), "s2_80": round(r_new["s2_80"], 2),
                "s1_30": round(r_new["s1_30"], 2), "s1_80": round(r_new["s1_80"], 2), "s1_ex3": round(r_new["s1_ex3"], 2),
                "oos26_1s": round(r_new["oos26_1s_30"], 2), "oos26_ex300": round(r_new["oos26_ex300"], 1),
                "mc50_med": round(r_new["mc50_med"], 2), "mc50_p10": round(r_new["mc50_p10"], 2),
                "d_ew80": round(r_new["ew_80"] - r0["ew_80"], 2),
                "d_ew80_26": round(r_new["ew80_26"] - r0["ew80_26"], 3),
                "d_oos26": round(r_new["oos26_1s_30"] - r0["oos26_1s_30"], 3),
            })
t1_df = pd.DataFrame(t1_rows)
t1_df.to_csv(THIS / "step3_l52_track1_ladder.csv", index=False)
print(f"Total non-trivial Track 1 variants tested: {len(t1_df)}")
if len(t1_df):
    for cfg_k, grp in t1_df[t1_df["branch"] == "ALL"].groupby("cfg"):
        print(f"  [ALL | {cfg_k}] base EW80={r0['ew_80']:.2f}x EW80_26={r0['ew80_26']:.2f}x OOS26={r0['oos26_1s_30']:.2f}x MC50={r0['mc50_med']:.2f}/{r0['mc50_p10']:.2f}")
        for r in grp.itertuples(index=False):
            print(f"    step={r.step:5s} add={r.add_n:2d} drop={r.drop_n:2d} rk={r.rerank_n:2d} | EW80={r.ew80:6.2f}x(d={r.d_ew80:+.2f}) EW80_26={r.ew80_26:.2f}x(d={r.d_ew80_26:+.2f}) 2S80={r.s2_80:5.2f}x 1S={r.s1_30:6.2f}x OOS26={r.oos26_1s:.2f}x MC50={r.mc50_med:.1f}/{r.mc50_p10:.1f}")
    top_br = t1_df[t1_df["branch"] != "ALL"].sort_values("d_ew80", ascending=False).head(10)
    print("\n  [TOP BRANCH-SPECIFIC VARIANTS BY d_ew80]")
    for r in top_br.itertuples(index=False):
        print(f"    {r.cfg:8s} {r.branch:3s} step={r.step:5s} add={r.add_n:2d} drop={r.drop_n:2d} rk={r.rerank_n:2d} | EW80={r.ew80:6.2f}x(d={r.d_ew80:+.2f}) EW80_26={r.ew80_26:.2f}x(d={r.d_ew80_26:+.2f}) 2S80={r.s2_80:5.2f}x OOS26={r.oos26_1s:.2f}x MC50={r.mc50_med:.1f}/{r.mc50_p10:.1f}")

# 5. RAW a_daily SPOT-CHECK on Top 5 extreme subtheme_fwd_returns (5d)
sr = pd.read_parquet(THIS / "subtheme_fwd_returns.parquet")
sr_v = sr[sr["ret_5d"].notna() & (sr["date"] >= "2025-12-01")].copy()
top5 = sr_v.reindex(sr_v["ret_5d"].abs().sort_values(ascending=False).index).head(5)
raw_d = pd.concat([
    pq.read_table(DATA / "cn_hk_price_db" / fn, columns=["date", "ticker", "open", "close", "adj_close", "amount"],
                  filters=[("date", ">=", pd.Timestamp("2025-11-01"))]).to_pandas()
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet")
], ignore_index=True)
raw_d = raw_d[~raw_d["ticker"].astype(str).str.endswith(".BJ")].copy()
raw_d["date"] = pd.to_datetime(raw_d["date"]).dt.strftime("%Y-%m-%d")
raw_d["code6"] = raw_d["ticker"].astype(str).str[:6]
raw_d = raw_d.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
raw_d["open_adj"] = np.where(raw_d["close"] > 0, raw_d["open"] * (raw_d["adj_close"] / raw_d["close"]), np.nan)
rcal = sorted(raw_d["date"].unique().tolist()); rci = {d: i for i, d in enumerate(rcal)}
raw_d["_di"] = raw_d["date"].map(rci)
gg = raw_d.groupby("ticker", sort=False)
raw_d["prev_c"] = gg["adj_close"].shift(1)
raw_d["ex_c5"] = gg["adj_close"].shift(-4); raw_d["ex_di5"] = gg["_di"].shift(-4)
is20 = raw_d["code6"].str.startswith(("300", "301", "688", "689"))
lim = np.where(is20, 0.195, 0.095)
raw_d["ok"] = (raw_d["open_adj"] > 0) & (raw_d["amount"] > 0) & ((raw_d["open_adj"] / raw_d["prev_c"] - 1.0) < lim) & (raw_d["ex_c5"] > 0) & ((raw_d["ex_di5"] - raw_d["_di"]) >= 4) & ((raw_d["ex_di5"] - raw_d["_di"]) <= 6)
raw_d["r5_chk"] = np.where(raw_d["ok"], raw_d["ex_c5"] / raw_d["open_adj"] - 1.0, np.nan)

max_err = 0.0
for r in top5.itertuples(index=False):
    cset = {c for c, subs in c2s.items() if r.sub_theme in subs}
    chk = raw_d[(raw_d["date"] == r.date) & raw_d["code6"].isin(cset)]["r5_chk"].mean()
    err = abs(float(chk) - float(r.ret_5d))
    max_err = max(max_err, err)
print(f"\nRAW_ADAILY_SPOTCHECK (top5 extreme 5d subtheme returns): max_err={max_err:.2e}")
assert max_err < 1e-6, f"Spotcheck err too large: {max_err}"
