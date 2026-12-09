#!/opt/homebrew/bin/python3.13
"""step2c_s43_nearmiss_merged_sim.py — Inject TGB-rescued near-misses into exact S4.3 live single-slot merged sim."""
import ast, json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = Path(__file__).resolve().parent
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (SIM / "scripts", C_DIR, YF_DIR, ATT_DIR, OUT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _yf_data_lib as ydl, step2b_9strat_swap_sim as s2b
import step4_layer3_merged_s42_and_stress as s4, step5_forward_mirror_daybyday_c2 as s5
from step2a_s43_ranking_bonus import load_tgb_maps, attach_tgb, make_tgb_rank_key

def main():
    assets = ydl.load_all_assets()
    bundle = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_m = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}
    d30 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df30_9"], prev_m), 8.0)
    d80 = s5.apply_live_c2(s5.attach_live_helper_daybyday(bundle["df80_9"], prev_m), 8.0)
    nm = pd.read_csv(OUT / "s43_nearmiss_tgb_audit.csv", dtype={"code6": str})
    nm["code6"] = nm["code6"].str.zfill(6)
    # Show the 4 aud4 hits & check s_5ban / s_duli_20cm near-misses too
    print("=== AUD4 STRICT_FWD NEAR-MISS HITS (gap<=15) ===")
    a4h = nm[nm["n_aud4"] >= 1].sort_values("buy_date")
    for r in a4h.itertuples(index=False):
        print(f"  {r.buy_date} {r.sid:17s} {r.code6} {r.name:6s} | sc={r.score:5.1f}/{r.thr:5.1f} (差{r.gap_to_thr:4.1f}) | ret80={r.ret_80*100:+6.2f}%")

    maps = load_tgb_maps()
    # Union ex5 + aud4 (so missed strict-forward posts in Q4 aren't dropped!)
    u_mp = dict(maps["ex5"])
    for k, v in maps["aud4"].items():
        u_mp[k] = max(u_mp.get(k, 0), v)
    nm["n_union"] = [u_mp.get((d, c), 0) for d, c in zip(nm["buy_date"], nm["code6"])]
    # Remove any rows already in d80
    exist_keys = set(zip(d80["buy_date"].astype(str), d80["sid"].astype(str), d80["code6"].astype(str).str.zfill(6)))
    nm = nm[~nm.apply(lambda r: (r["buy_date"], r["sid"], r["code6"]) in exist_keys, axis=1)].copy()

    def build_add_df(sub_nm, use_80: bool, boost_pts: float):
        if len(sub_nm) == 0:
            return d80.iloc[0:0].copy()
        rows = []
        for r in sub_nm.itertuples(index=False):
            nr = float(r.ret_80 if use_80 else r.ret_30)
            raw_m = r.mtm_pairs_json if isinstance(r.mtm_pairs_json, str) else ""
            try:
                pairs = ast.literal_eval(raw_m) if raw_m and raw_m != "[]" else []
                if pairs:
                    pairs = [[str(d)[:10], float(v)] for d, v in pairs]
                    # Convert daily_ret to multiplier if needed (s42 pools may store mult ~1.0 or ret ~0.0)
                    if all(abs(v) < 0.6 for _, v in pairs):
                        pairs = [[d, 1.0 + v] for d, v in pairs]
                    cur_prod = float(np.prod([v for _, v in pairs]))
                    pairs[-1][1] = pairs[-1][1] * (1.0 + nr) / max(1e-9, cur_prod)
                    mtm_s = json.dumps(pairs)
                else:
                    mtm_s = json.dumps([[str(r.exit_date)[:10], 1.0 + nr]])
            except Exception:
                mtm_s = json.dumps([[str(r.exit_date)[:10], 1.0 + nr]])
            rows.append({
                "buy_date": r.buy_date, "buy_hhmm": int(r.buy_hhmm), "exit_date": str(r.exit_date)[:10],
                "exit_hhmm": int(r.exit_hhmm), "code6": r.code6, "name": str(r.name),
                "strategy": r.sid, "tier": r.sid + "_tgb", "score": float(r.score) + boost_pts,
                "net_ret": nr, "is_untrig": False,
                "mtm_pairs_json": mtm_s,
                "prio": s4.S42_PRIO[r.sid], "t0_date": prev_m.get(r.buy_date, r.buy_date),
                "legs_json": "[]", "sid": r.sid, "tie_amt_bps": 0.0,
            })
        add = pd.DataFrame(rows)
        # Apply live C2 to rescued s_2to3 & s_20cm_l2_inst too!
        add = s5.apply_live_c2(s5.attach_live_helper_daybyday(add, prev_m), 8.0)
        return add

    base_fn = s2b.make_custom_rank_key(s4.S42_PRIO, "s4_default", None)
    def run_case(label, mask_nm, boost_pts, empty_only=False, rank_mode=None):
        sub = nm[mask_nm].copy()
        if empty_only:
            pass_days = set(d80["buy_date"].astype(str))
            sub = sub[~sub["buy_date"].isin(pass_days)]
        x30 = pd.concat([d30, build_add_df(sub, False, boost_pts)], ignore_index=True)
        x80 = pd.concat([d80, build_add_df(sub, True, boost_pts)], ignore_index=True)
        x30, x80 = attach_tgb(x30, u_mp), attach_tgb(x80, u_mp)
        fn = base_fn if rank_mode is None else make_tgb_rank_key(base_fn, rank_mode, 10.0, 20.0)
        a, b = s2b.run_9strat_slot_sim(assets, x30, x80, fn, lo_dt="2025-01-02", hi_dt="2026-12-03")
        s25 = s4.summarize_sim(b, b, "2025-01-02", "2025-12-31")
        s26 = s4.summarize_sim(b, b, "2026-01-01", "2026-12-03")
        q3 = s4.summarize_sim(b, b, "2026-07-01", "2026-09-30")
        q4 = s4.summarize_sim(b, b, "2026-10-01", "2026-12-03")
        sf = s4.summarize_sim(b, b, "2025-01-02", "2026-12-03")
        print(f"  {label:32s} (cand+{len(sub):2d}) | 25({s25['n']:2d}):{s25['x80']:5.2f}x | 26({s26['n']:2d}):{s26['x80']:5.2f}x(ex3={s26['ex3']:4.2f}x mdd={s26['mdd']:4.1f}% wr={s26['wr']:4.1f}%) | Q3:{q3['x80']:4.2f}x Q4:{q4['x80']:4.2f}x | 2Y_80={sf['x80']:7.1f}x ex3={sf['ex3']:5.1f}x cal={sf['cal']:4.1f}")
        return b

    print("\n=== EFFECT B2: 表外加分救回临界票并入 S4.3 纯单仓实测 (2025-01-02..2026-12-03 | 80bps) ===")
    b0 = run_case("BASE_S43_LIVE", nm["n_union"] < 0, 0.0)
    m_all5 = (nm["n_union"] >= 1) & (np.where(nm["sid"]=="s_1to2", nm["gap_to_thr"]<=15, nm["gap_to_thr"]<=5))
    m_all10 = (nm["n_union"] >= 1) & (np.where(nm["sid"]=="s_1to2", nm["gap_to_thr"]<=30, nm["gap_to_thr"]<=10))
    m_all15 = (nm["n_union"] >= 1) & (np.where(nm["sid"]=="s_1to2", nm["gap_to_thr"]<=45, nm["gap_to_thr"]<=15))
    m_45_5 = (nm["n_union"] >= 1) & (nm["sid"]=="s_4to5") & (nm["gap_to_thr"]<=5)
    m_45_10 = (nm["n_union"] >= 1) & (nm["sid"]=="s_4to5") & (nm["gap_to_thr"]<=10)
    m_no23_5 = m_all5 & (nm["sid"] != "s_2to3")
    m_no23_10 = m_all10 & (nm["sid"] != "s_2to3")
    b_a5 = run_case("ALL_gap<=5 (+5pt Compete)", m_all5, 5.0, False)
    b_a5e = run_case("ALL_gap<=5 (+5pt EmptyOnly)", m_all5, 5.0, True)
    b_a10 = run_case("ALL_gap<=10 (+10pt Compete)", m_all10, 10.0, False)
    b_a10e = run_case("ALL_gap<=10 (+10pt EmptyOnly)", m_all10, 10.0, True)
    b_a15 = run_case("ALL_gap<=15 (+15pt Compete)", m_all15, 15.0, False)
    b_45_5 = run_case("4to5Only_gap<=5 (+5pt)", m_45_5, 5.0, False)
    b_45_10 = run_case("4to5Only_gap<=10 (+10pt)", m_45_10, 10.0, False)
    b_n23_10 = run_case("Ex2to3_gap<=10 (+10pt)", m_no23_10, 10.0, False)
    b_combo = run_case("COMBO: Rank+10 + Ex2to3<=10", m_no23_10, 10.0, False, "score_only")

    bk = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in b0["tdf"].itertuples(index=False)}
    for lbl, res in [("ALL_gap<=5", b_a5), ("ALL_gap<=10", b_a10), ("4to5Only_gap<=10", b_45_10), ("Ex2to3_gap<=10", b_n23_10)]:
        ck = {(r.buy_date, r.sid, r.code6): (r.name, round(r.net_ret * 100, 2)) for r in res["tdf"].itertuples(index=False)}
        dr, ad = sorted(set(bk) - set(ck)), sorted(set(ck) - set(bk))
        print(f"\n--- [{lbl} vs BASE] DROP={len(dr)} ({np.mean([bk[k][1] for k in dr]) if dr else 0:+.2f}%) | ADD={len(ad)} ({np.mean([ck[k][1] for k in ad]) if ad else 0:+.2f}%) ---")
        for k in dr: print(f"  DROP {k[0]} {k[1]:16s} {k[2]}{bk[k][0]} ({bk[k][1]:+.2f}%)")
        for k in ad: print(f"  ADD  {k[0]} {k[1]:16s} {k[2]}{ck[k][0]} ({ck[k][1]:+.2f}%)")

if __name__ == "__main__":
    main()
