#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""rd_master_trading_data_sync.py — V25.0 七大现役策略全套零延迟数据同步、缓存重算与 SLA 硬门禁总控"""
import os, sys, json, time, fcntl, sqlite3, datetime, subprocess, urllib.request, argparse, threading, uuid
from concurrent.futures import ThreadPoolExecutor
import tempfile
import pandas as pd
import pyarrow.dataset as ds

os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM_DIR = f"{ROOT}/sim-portfolio"
DATA_DIR = f"{SIM_DIR}/data"
SCRIPTS_DIR = f"{SIM_DIR}/scripts"
ND_DIR = f"{ROOT}/news-dashboard"
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

from rd_incremental_sources import sync_index_klines_cache, sync_lhb_parquets, sync_ths_kpl_and_micro_tape
from cn_trading_calendar import is_cn_trading_day


def _atomic_write_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp): os.unlink(tmp)
        raise

def _probe_tencent_sh_date() -> str:
    try:
        import urllib.request
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(urllib.request.Request("http://qt.gtimg.cn/q=sh000001", headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"}), timeout=3) as resp:
            raw = resp.read().decode("gbk", "ignore")
        p = raw.split('="', 1)[1].split("~")
        ts = str(p[30])[:8]
        return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if len(ts) == 8 and ts.isdigit() else ""
    except Exception:
        return ""

def _verify_cross_script_zero_drift() -> list[str]:
    errs = []
    try:
        bt2 = f"{SIM_DIR}/backtests_astock2"
        for p in (SCRIPTS_DIR, bt2, f"{bt2}/assets"):
            if p not in sys.path:
                sys.path.insert(0, p)
        from fast_1to2_today import evaluate_1to2_v19_df
        from live_daily_question_builder import score_auction_candidates
        from live_3to4_v40_engine import score_single_3to4_v40_row
        from score_3to4_v31_card import score_single_3to4_row

        with open(f"{DATA_DIR}/1to2_premarket_cache.json", encoding="utf-8") as f:
            c1 = json.load(f)
        mock_q = {}
        for i, x in enumerate(c1.get("candidates", [])):
            pre = float(x["pre_c"])
            op = round(pre * (1.0 + 0.032 + (i % 5) * 0.008), 2)
            mock_q[x["c6"]] = {"name": x.get("name",""), "pre": pre, "open": op, "low": op, "high": op, "cur": op, "q_dt": c1.get("next_dt", "2099-01-01")}
        df_ssot, _ = evaluate_1to2_v19_df(c1, mock_q)
        sc_quiz, _ = score_auction_candidates(c1, mock_q)
        if not df_ssot.empty:
            m1 = {r["c6"]: (round(float(r["tot"]), 2), bool(r["ok"])) for _, r in df_ssot.iterrows()}
            m2 = {r["c6"]: (round(float(r["tot"]), 2), bool(r["ok"])) for r in sc_quiz}
            if m1 != m2:
                errs.append("drift_1to2_ssot_vs_quiz")

        with open(f"{DATA_DIR}/3to4_premarket_cache.json", encoding="utf-8") as f:
            c3 = json.load(f)
        for r in c3.get("candidates", []):
            row = dict(r, **c3.get("env", {}), open_pct=0.055, buyable_open=True, is_top1_3b_open=True, plate_fb_ho_cnt=2, plate_fb_yz_cnt=0, plate_peers_open_avg=0.02)
            r_a = score_single_3to4_v40_row(row)
            r_b = score_single_3to4_row(row)
            if int(r_a["score"]) != int(r_b["score"]) or bool(r_a["passed_skeleton"]) != bool(r_b["passed_skeleton"]):
                errs.append(f"drift_3to4_v40_vs_card({r['code']})")
    except Exception as e:
        errs.append(f"drift_check_exception({e})")
    return errs

def _get_trade_dates() -> list[str]:
    tbl = ds.dataset(f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet", format="parquet").scanner(
        columns=["date"], filter=(ds.field("date") >= ds.scalar(datetime.date(2026, 9, 1))) if hasattr(ds, "scalar") else None
    ).to_table()
    s = sorted(set(d.strftime("%Y-%m-%d") for d in tbl.column("date").to_pylist() if d))
    return s[-40:]

def _sync_ir_qa_recent():
    pit_db = f"{DATA_DIR}/cninfo_notices_5y_pit.db"
    ir_db = f"{SIM_DIR}/backtests_astock2/data_5y/cninfo_ir_qa_5y_pit.db"
    data_ir_db = f"{DATA_DIR}/cninfo_ir_qa_5y_pit.db"
    if not (os.path.exists(pit_db) and os.path.exists(ir_db)): return ""
    cut = (datetime.date.today() - datetime.timedelta(days=15)).isoformat()
    c_src = sqlite3.connect(f"file:{pit_db}?mode=ro", uri=True)
    rows = c_src.execute(
        "SELECT ann_id, sec_code, sec_name, pub_datetime_cst, trade_date_avail, title FROM notices "
        "WHERE pub_datetime_cst >= ? AND (title LIKE '%活动记录%' OR title LIKE '%投资者关系%')", (cut,)
    ).fetchall()
    c_src.close()
    c_dst = sqlite3.connect(ir_db, timeout=30.0)
    if rows:
        now_s = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        c_dst.executemany(
            "INSERT OR IGNORE INTO ir_qa (announcement_id, sec_code, sec_name, pub_datetime_cst, trade_date_avail, title, fetched_at, fetch_status) VALUES (?,?,?,?,?,?,?,'META_SYNC')",
            [(r[0], r[1], r[2], r[3], r[4], r[5], now_s) for r in rows]
        )
        c_dst.commit()
    mx = c_dst.execute("SELECT max(pub_datetime_cst) FROM ir_qa").fetchone()[0] or ""
    c_dst.close()
    # 原子热备同步到 data/cninfo_ir_qa_5y_pit.db，消灭双库分叉（WAL安全）
    tmp_ir = f"{data_ir_db}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
    try:
        b_src = sqlite3.connect(f"file:{ir_db}?mode=ro", uri=True)
        try:
            b_dst = sqlite3.connect(tmp_ir)
            try:
                b_src.backup(b_dst)
            finally:
                b_dst.close()
        finally:
            b_src.close()
        os.replace(tmp_ir, data_ir_db)
    except Exception as e:
        if os.path.exists(tmp_ir):
            try:
                os.remove(tmp_ir)
            except OSError as rm_err:
                print(f"[WARN] cleanup {tmp_ir} failed: {rm_err}", file=sys.stderr)
        print(f"[WARN] atomic copy ir_qa to data/ failed: {e}", file=sys.stderr)
    return mx[:10]

def _sync_st_universe_union(latest_dt: str) -> dict:
    """拉取腾讯实时00/60活跃股票中名称含ST或退的代码，只增不减并集回写 st_universe.json"""
    st_path = f"{DATA_DIR}/st_universe.json"
    if os.path.exists(st_path):
        with open(st_path, "r", encoding="utf-8") as f:
            old_js = json.load(f)
    else:
        old_js = {"_meta": {}, "codes": []}
    old_codes = {str(x)[:6].zfill(6) for x in old_js.get("codes", [])}
    try:
        tbl = ds.dataset(f"{DATA_DIR}/cn_hk_price_db/a_daily.parquet", format="parquet").scanner(
            columns=["date", "ticker"], filter=(ds.field("date") >= ds.scalar(datetime.date.fromisoformat(latest_dt) - datetime.timedelta(days=10))) if hasattr(ds, "scalar") else None
        ).to_table().to_pandas()
        tbl["c6"] = tbl["ticker"].astype(str).str[:6]
        tbl["dt"] = tbl["date"].dt.strftime("%Y-%m-%d")
        use_dt = latest_dt if (tbl["dt"] == latest_dt).any() else tbl["dt"].max()
        active_0060 = sorted(tbl[(tbl["dt"] == use_dt) & (tbl["c6"].str.startswith(("00", "60")))]["c6"].unique().tolist())
        def _fetch_chunk(ch):
            ql = [f"{'sh' if c.startswith('6') else 'sz'}{c}" for c in ch]
            op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            ua = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/136.0.0.0 Safari/537.36"
            with op.open(urllib.request.Request("http://qt.gtimg.cn/q=" + ",".join(ql), headers={"User-Agent": ua}), timeout=6) as r:
                raw = r.read().decode("gbk", "ignore")
            out = {}
            for ln in raw.splitlines():
                if "~" not in ln: continue
                p = ln.split("~")
                if len(p) > 4:
                    out[p[2].strip()] = p[1].strip()
            return out
        chunks = [active_0060[i:i+80] for i in range(0, len(active_0060), 80)]
        qmap = {}
        with ThreadPoolExecutor(max_workers=4) as ex:  # capped <=4 per qt.gtimg.cn policy
            for r in ex.map(_fetch_chunk, chunks):
                qmap.update(r)
        if len(qmap) < 2000:
            return {"ok": False, "count": len(old_codes), "added": []}
        live_st = {c for c, nm in qmap.items() if ("ST" in nm.upper() or "退" in nm)}
        added = sorted(live_st - old_codes)
        if added or old_js.get("_meta", {}).get("asof", "") < latest_dt:
            union_codes = sorted(old_codes | live_st)
            new_js = {
                "_meta": {
                    **old_js.get("_meta", {}),
                    "asof": latest_dt,
                    "n": len(union_codes),
                    "source": "只增不减并集: 历史退市/ST底表 ∪ 腾讯实时00/60名称含ST或退",
                    "last_added": [(c, qmap[c]) for c in added] if added else old_js.get("_meta", {}).get("last_added", []),
                },
                "codes": union_codes,
            }
            from crawler_guard_lib import atomic_write_json
            atomic_write_json(st_path, new_js, indent=1)
            return {"ok": True, "count": len(union_codes), "added": added}
        return {"ok": True, "count": len(old_codes), "added": []}
    except Exception as e:
        print(f"[WARN] _sync_st_universe_union failed: {e}", file=sys.stderr)
        return {"ok": False, "count": len(old_codes), "added": []}

def _run_cmd_safe(cmd, timeout=120, cwd=None, quiet=False):
    kw = {"check": False, "timeout": timeout}
    if cwd:
        kw["cwd"] = cwd
    if quiet:
        kw["stdout"] = subprocess.DEVNULL
        kw["stderr"] = subprocess.DEVNULL
    try:
        return subprocess.run(cmd, **kw).returncode, None
    except subprocess.TimeoutExpired:
        return -9, f"timeout({timeout}s)"
    except Exception as e:
        return -1, str(e)


def _run_main_locked(force: bool = False):
    t0 = time.time()
    now = datetime.datetime.now()
    today_s = now.strftime("%Y-%m-%d")
    hm = now.hour * 100 + now.minute
    is_cn_td = is_cn_trading_day(now.date())
    errors = []

    # Stage 0: 若 A 股交易日 >=15:15 且日线未到今日，先跑并发日线入库（~15秒）
    t_dates = _get_trade_dates()
    if is_cn_td and hm >= 1515 and (not t_dates or t_dates[-1] < today_s):
        rc0, ex0 = _run_cmd_safe([sys.executable, f"{SCRIPTS_DIR}/cn_price_db_update.py"], timeout=240)
        if rc0 != 0 or str(ex0 or "").startswith("timeout"):
            errors.append(f"stage0_cn_price_db_update_failed(rc={rc0},ex={ex0})")
        t_dates = _get_trade_dates()
    a_daily_max = t_dates[-1] if t_dates else ""
    if is_cn_td and hm >= 1515:
        sh_dt = _probe_tencent_sh_date()
        if sh_dt and (not t_dates or sh_dt > t_dates[-1]):
            t_dates.append(sh_dt)
    latest_dt = t_dates[-1]
    prev_dt = t_dates[-2] if len(t_dates) >= 2 else latest_dt

    f_4to5 = f"{SCRIPTS_DIR}/fast_4to5_today.py" if os.path.exists(f"{SCRIPTS_DIR}/fast_4to5_today.py") else f"{SIM_DIR}/backtests_astock2/fast_4to5_today.py"
    cache_builders = [
        ("s5_1to2",        [sys.executable, f"{SCRIPTS_DIR}/fast_1to2_today.py", "--build-cache"],        f"{DATA_DIR}/1to2_premarket_cache.json"),
        ("s1_high_dragon", [sys.executable, f"{SCRIPTS_DIR}/fast_high_dragon_today.py", "--build-cache"], f"{DATA_DIR}/high_dragon_premarket_cache.json"),
        ("s2_3to4",        [sys.executable, f"{SCRIPTS_DIR}/fast_3to4_today.py", "--build-cache"],        f"{DATA_DIR}/3to4_premarket_cache.json"),
        ("s3_4to5",        [sys.executable, f"{f_4to5}", "--build-cache"],                                f"{DATA_DIR}/4to5_premarket_cache.json"),
        ("s6_2to3",        [sys.executable, f"{SCRIPTS_DIR}/fast_2to3_today.py", "--build-cache"],        f"{DATA_DIR}/2to3_premarket_cache.json"),
    ]

    if not is_cn_td and not force:
        all_fresh = bool(latest_dt)
        stale_items = []
        for key, _, cpath in cache_builders:
            if not os.path.exists(cpath):
                all_fresh = False
                stale_items.append(f"{key}:missing")
                continue
            try:
                with open(cpath, "r", encoding="utf-8") as cf:
                    cjs = json.load(cf)
                c_dt = str(cjs.get("as_of_d1") or cjs.get("sig_date") or cjs.get("d3_date") or cjs.get("d1_date") or "")[:10]
                if c_dt < latest_dt:
                    all_fresh = False
                    stale_items.append(f"{key}:{c_dt}<{latest_dt}")
            except Exception as ce:
                all_fresh = False
                stale_items.append(f"{key}:err({ce})")
        if all_fresh:
            print(f"[RD_MASTER_SYNC] HOLIDAY_NOOP_SKIP: today={today_s} is CN non-trading day and all {len(cache_builders)} premarket caches already match latest_dt={latest_dt} (use --force to rebuild)", flush=True)
            return
        print(f"[RD_MASTER_SYNC] holiday detected (today={today_s}), rebuilding because caches stale/missing: {stale_items}", flush=True)

    # Wave 1 (DAG 并发数据入库): 所有互不冲突的数据源同时并发拉取
    def _w1_kpl_chain():
        loc_err = []
        if hm >= 1515 and is_cn_td:
            with ThreadPoolExecutor(max_workers=2) as kex:
                f_v = kex.submit(_run_cmd_safe, [sys.executable, f"{ND_DIR}/astock_concept_vocab.py", "--today"], 90)
                f_z = kex.submit(_run_cmd_safe, [sys.executable, f"{SCRIPTS_DIR}/kpl_archive.py", "zdjk"], 45, SIM_DIR)
                rc_v, ex_v = f_v.result()
                rc_z, ex_z = f_z.result()
                if str(ex_v or "").startswith("timeout"):
                    loc_err.append("kpl_vocab_timeout")
                elif rc_v != 0:
                    loc_err.append(f"kpl_vocab_rc({rc_v},{ex_v})")
                if str(ex_z or "").startswith("timeout"):
                    loc_err.append("kpl_zdjk_timeout")
                elif rc_z != 0:
                    loc_err.append(f"kpl_zdjk_rc({rc_z},{ex_z})")
        kt_max = sync_ths_kpl_and_micro_tape(t_dates)
        return kt_max, loc_err

    def _w1_cninfo_ir_chain():
        # E5 dedup: single Eastmoney fetch writes both cninfo_notices_5y_pit.db and notices.db (<=2 workers, zero duplicate hits)
        rc2, ex2 = _run_cmd_safe([sys.executable, f"{SCRIPTS_DIR}/backfill_cninfo_5y_pit.py", "--recent", "--also-sync-notices-db"], 180)
        loc_err = []
        if rc2 != 0:
            loc_err.append(f"backfill_cninfo_5y_pit rc={rc2}" + (f"({ex2})" if ex2 else ""))
        ir_m = _sync_ir_qa_recent()
        return ir_m, loc_err

    def _w1_concepts_dry():
        rc_d, ex = _run_cmd_safe([sys.executable, f"{ND_DIR}/astock_concepts.py", "--skip-extract", "--dry"], 35)
        if str(ex or "").startswith("timeout"):
            print("[WARN] astock_concepts --dry timed out after 35s, continuing core sync", flush=True)
        elif rc_d != 0:
            print(f"[WARN] astock_concepts --dry rc={rc_d} ({ex}), continuing core sync", flush=True)

    def _w1_community():
        rc_c, ex_c = _run_cmd_safe([sys.executable, f"{SCRIPTS_DIR}/sync_community_live_to_pit.py"], 45)
        if rc_c != 0:
            print(f"[WARN] sync_community_live_to_pit rc={rc_c} ({ex_c})", file=sys.stderr)

    t_w1 = time.time()
    with ThreadPoolExecutor(max_workers=7) as ex1:
        fut_kpl = ex1.submit(_w1_kpl_chain)
        fut_cninfo = ex1.submit(_w1_cninfo_ir_chain)
        fut_idx = ex1.submit(sync_index_klines_cache, latest_dt)
        fut_lhb = ex1.submit(sync_lhb_parquets, latest_dt)
        fut_st = ex1.submit(_sync_st_universe_union, latest_dt)
        fut_comm = ex1.submit(_w1_community)
        fut_dry = ex1.submit(_w1_concepts_dry)

        kpl_tape_max, kpl_errs = fut_kpl.result()
        ir_max, cninfo_errs = fut_cninfo.result()
        errors.extend(kpl_errs)
        errors.extend(cninfo_errs)
        idx_max = fut_idx.result()
        try:
            lhb_max = fut_lhb.result()
        except Exception as e:
            print(f"[WARN] sync_lhb_parquets failed after retries: {e}", file=sys.stderr, flush=True)
            lhb_max = {}
            for sd in ("buy", "sell"):
                pq_p = f"{SIM_DIR}/backtest/2026-10-20-lhasa/lhb_{sd}.parquet"
                if os.path.exists(pq_p):
                    try:
                        lhb_max[sd] = str(pd.read_parquet(pq_p, columns=["TRADE_DATE"])["TRADE_DATE"].max())[:10]
                    except Exception as le:
                        print(f"[WARN] fallback read lhb_{sd} max date failed: {le}", file=sys.stderr, flush=True)
        st_sync = fut_st.result()
        fut_comm.result()
        fut_dry.result()
    w1_sec = round(time.time() - t_w1, 2)

    # Wave 2 (DAG 并发策略缓存重算 + 独立监控刷新): 5路策略缓存(s_pry与s_20cm_deepopen已退役) + 国队监控 + 晨间新闻并行执行

    def _build_one(item):
        key, cmd, cpath = item
        rc, ex = _run_cmd_safe(cmd, timeout=240)
        if rc == -9 or (ex and "timeout" in str(ex)):
            print(f"[RETRY] {key} hit {rc}({ex}), retrying once serially...", flush=True)
            rc, ex = _run_cmd_safe(cmd, timeout=300)
        return key, cpath, rc, ex

    t_w2 = time.time()
    cache_status = {}
    # 分阶段限流 max_workers=2，防止 6 路重 parquet 并发争抢 32GB 内存与 CPU 导致超时 rc=-9
    with ThreadPoolExecutor(max_workers=2) as ex2:
        cb_futs = [ex2.submit(_build_one, it) for it in cache_builders]

        for f in cb_futs:
            key, cpath, rc, ex = f.result()
            if rc != 0 or not os.path.exists(cpath):
                err_tag = f"{key}_build_failed(rc={rc}" + (f",{ex}" if ex else "") + ")"
                errors.append(err_tag)
                cache_status[key] = {"ok": False, "rc": rc, "ex": ex}
                continue
            with open(cpath, "r", encoding="utf-8") as cf:
                js = json.load(cf)
            c_dt = js.get("as_of_d1") or js.get("sig_date") or js.get("d3_date") or js.get("d1_date") or ""
            cands_arr = js.get("candidates") or []
            n_cands = len(cands_arr)
            ok = (c_dt >= latest_dt)
            if key == "s5_1to2" and js.get("used_ths_plate_fallback", False):
                ok = False
                errors.append("s5_1to2_used_ths_fallback_not_kpl")
            if key == "s2_3to4" and n_cands > 0:
                if any(("pos20_d0" not in x or "xq_cnt_2d" not in x) for x in cands_arr):
                    ok = False
                    errors.append("s2_3to4_missing_v40_fields")
            if not ok:
                errors.append(f"{key}_stale({c_dt}<{latest_dt})")
            cache_status[key] = {"ok": ok, "signal_date": c_dt, "candidates": n_cands, "mtime": datetime.datetime.fromtimestamp(os.path.getmtime(cpath)).strftime("%Y-%m-%d %H:%M:%S")}

        # Wave 2b: 轻探针 + 每日考题(non-blocking) + 反攻探针 + 零漂移校验（限流 max_workers=2）
        warnings = []
        fut_nt = ex2.submit(_run_cmd_safe, [sys.executable, f"{SIM_DIR}/backtests_astock2/csrc_policy_model/csrc_national_team_monitor.py", "--today"], 60, None, True)
        fut_news = ex2.submit(_run_cmd_safe, [sys.executable, f"{SCRIPTS_DIR}/news_layer.py"], 60, None, True)
        fut_lq = ex2.submit(_run_cmd_safe, [sys.executable, f"{SIM_DIR}/backtests_astock2/live_daily_question_builder.py", "--premarket"], 180)
        fut_fg = ex2.submit(_run_cmd_safe, [sys.executable, f"{SCRIPTS_DIR}/fast_fangong_today.py", "--premarket", "--json"], 90, None, True)
        fut_drift = ex2.submit(_verify_cross_script_zero_drift)

        rc_lq, ex_lq = fut_lq.result()
        if ex_lq and "timeout" in str(ex_lq):
            warnings.append("live_daily_premarket_timeout")
            print("[WARN] live_daily_question_builder --premarket timeout (non-blocking)", flush=True)
        elif rc_lq != 0:
            warnings.append(f"live_daily_premarket_rc({rc_lq})")
            print(f"[WARN] live_daily_question_builder --premarket rc={rc_lq} (non-blocking)", flush=True)

        rc_fg, ex_fg = fut_fg.result()
        fg_ok = (rc_fg == 0 and not (ex_fg and "timeout" in str(ex_fg)))
        if not fg_ok:
            errors.append(f"s8_fangong_probe_failed(rc={rc_fg},ex={ex_fg})")
        cache_status["s8_fangong"] = {
            "ok": fg_ok,
            "mode": "live_direct_parquet",
            "signal_date": latest_dt if fg_ok else "",
            "rc": rc_fg,
            "checked_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        errors.extend(fut_drift.result())
        fut_nt.result()
        rc_nw, ex_nw = fut_news.result()
        if rc_nw != 0:
            print(f"[WARN] news_layer.py rc={rc_nw} ({ex_nw}) (non-blocking)", flush=True)
    w2_sec = round(time.time() - t_w2, 2)

    # Wave 2c: 共享只读双基础数据表增量刷新 (Table 1 stock_flow_chip_pit.parquet, 紧跟上游日线/龙虎榜/公告完成后执行)
    t_fs = time.time()
    fs_script = f"{SCRIPTS_DIR}/build_shared_feature_store.py"
    if os.path.exists(fs_script):
        rc_fs, ex_fs = _run_cmd_safe([sys.executable, fs_script, "--mode", "incremental"], 120)
        fs_ok = (rc_fs == 0 and not str(ex_fs or "").startswith("timeout"))
        if not fs_ok:
            err_fs = f"shared_feature_store_t1_fail(rc={rc_fs},ex={ex_fs})"
            errors.append(err_fs)
            print(f"[ERROR] build_shared_feature_store.py --mode incremental rc={rc_fs} ({ex_fs})", flush=True)
        cache_status["shared_feature_store_t1"] = {
            "ok": fs_ok,
            "mode": "incremental",
            "rc": rc_fs,
            "elapsed_sec": round(time.time() - t_fs, 2),
            "checked_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    t_fs2 = time.time()
    fs2_script = f"{SCRIPTS_DIR}/update_mainline_reflexivity_table2.py"
    if os.path.exists(fs2_script):
        rc_fs2, ex_fs2 = _run_cmd_safe([sys.executable, fs2_script, "--mode", "incremental"], 120)
        fs2_ok = (rc_fs2 == 0 and not str(ex_fs2 or "").startswith("timeout"))
        if not fs2_ok:
            err_fs2 = f"shared_feature_store_t2_fail(rc={rc_fs2},ex={ex_fs2})"
            errors.append(err_fs2)
            print(f"[ERROR] update_mainline_reflexivity_table2.py --mode incremental rc={rc_fs2} ({ex_fs2})", flush=True)
        cache_status["shared_feature_store_t2"] = {
            "ok": fs2_ok,
            "mode": "incremental",
            "rc": rc_fs2,
            "elapsed_sec": round(time.time() - t_fs2, 2),
            "checked_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    # Step 5: 严格零延迟 SLA 门禁校验 (任何滞后立即吼叫报警，绝不静默降级)
    if a_daily_max < latest_dt:
        errors.append(f"a_daily_lag({a_daily_max}<{latest_dt})")
    lhb_req_dt = prev_dt if (is_cn_td and 1500 <= hm < 1730 and latest_dt == today_s) else latest_dt
    for k in ("sh000002", "sz399107", "sh000300"):
        if idx_max.get(k, "") < latest_dt: errors.append(f"index_{k}_lag({idx_max.get(k)}<{latest_dt})")
    for sd in ("buy", "sell"):
        if lhb_max.get(sd, "") < lhb_req_dt: errors.append(f"lhb_{sd}_lag({lhb_max.get(sd)}<{lhb_req_dt})")
    if kpl_tape_max.get("kpl_merged_max", "") < latest_dt: errors.append(f"kpl_merged_lag({kpl_tape_max.get('kpl_merged_max')}<{latest_dt})")
    if kpl_tape_max.get("zt_micro_tape_max", "") < latest_dt: errors.append(f"zt_micro_tape_lag({kpl_tape_max.get('zt_micro_tape_max')}<{latest_dt})")

    c_pit = sqlite3.connect(f"file:{DATA_DIR}/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    pit_max = (c_pit.execute("SELECT max(pub_datetime_cst) FROM notices").fetchone()[0] or "")[:19]
    c_pit.close()
    if pit_max[:10] < latest_dt: errors.append(f"cninfo_pit_lag({pit_max[:10]}<{latest_dt})")

    report = {
        "checked_at": now.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 2),
        "wave1_sec": w1_sec,
        "wave2_sec": w2_sec,
        "status": "GREEN_ZERO_LAG" if not errors else "CRITICAL_LAG_ALERT",
        "latest_trade_date": latest_dt,
        "sources": {"a_daily": a_daily_max, "index_klines": idx_max, "lhb": lhb_max, **kpl_tape_max, "cninfo_pit_max": pit_max, "ir_qa_max": ir_max, "st_universe": st_sync},
        "caches": cache_status,
        "errors": errors,
        "warnings": warnings,
    }
    os.makedirs(f"{SIM_DIR}/signals/pending", exist_ok=True)
    _atomic_write_json(f"{DATA_DIR}/rd_data_health_status.json", report)
    _atomic_write_json(f"{SIM_DIR}/signals/pending/rd_premarket_ready.json", report)
    print(f"[RD_MASTER_SYNC] status={report['status']} | latest_dt={latest_dt} | elapsed={report['elapsed_sec']}s (W1={w1_sec}s, W2={w2_sec}s) | errors={errors}", flush=True)
    urgent_p = f"{SIM_DIR}/signals/pending/URGENT_RD_DATA_ALERT.json"
    if errors:
        _atomic_write_json(urgent_p, report)
        sys.exit(2)
    elif os.path.exists(urgent_p):
        os.remove(urgent_p)

def main():
    ap = argparse.ArgumentParser(description="V25.1 / S6.0 master trading data sync & premarket cache builder")
    ap.add_argument("--force", action="store_true", help="Force full sync and cache rebuild even on CN non-trading days")
    args = ap.parse_args()
    lock_p = f"{DATA_DIR}/.locks/rd_master_trading_data_sync.lock"
    os.makedirs(os.path.dirname(lock_p), exist_ok=True)
    with open(lock_p, "a+", encoding="utf-8") as lfh:
        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
        try:
            _run_main_locked(force=args.force)
        finally:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


if __name__ == "__main__":
    main()
