#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Full-A 2-year (2025-01-01..today) 5-minute OHLCVA warehouse downloader (resumable, atomic, core-221-first)."""
from __future__ import annotations

import argparse, datetime as dt, fcntl, json, multiprocessing as mp, os, socket, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ.pop("http_proxy", None); os.environ.pop("https_proxy", None)
assert "yfinance" not in sys.modules, "D12 VIOLATION"

import baostock as bs
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
A_DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
L3_POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
OUT_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse"
SHARD_DIR = OUT_DIR / "shards"
PROG_JSON = OUT_DIR / "progress.json"
ABORT_FLAG = OUT_DIR / ".abort_stop.flag"
LOCK_FILE = ROOT / "sim-portfolio/data/.locks/full_a_5m_2y_warehouse.lock"


def _patch_baostock_recv() -> None:
    import baostock.util.socketutil as S
    cons, context = S.cons, S.context
    def send_msg(msg):
        s = getattr(context, "default_socket", None)
        if s is None:
            raise ConnectionError("baostock socket is None")
        s.settimeout(120.0)
        s.send(bytes(msg + "\n", encoding="utf-8"))
        buf = b""
        while buf[-13:] != b"<![CDATA[]]>\n":
            r = s.recv(32768)
            if not r:
                raise ConnectionError("baostock EOF")
            buf += r
        h = bytes.decode(buf[:cons.MESSAGE_HEADER_LENGTH])
        ha = h.split(cons.MESSAGE_SPLIT)
        if ha[1] in cons.COMPRESSED_MESSAGE_TYPE_TUPLE:
            n = int(ha[2])
            return h + bytes.decode(S.zlib.decompress(buf[cons.MESSAGE_HEADER_LENGTH:cons.MESSAGE_HEADER_LENGTH + n]))
        return bytes.decode(buf)
    S.send_msg = send_msg


def _write_abort(msg: str) -> None:
    try:
        if not ABORT_FLAG.exists():
            ABORT_FLAG.write_text(f"{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {msg}\n", encoding="utf-8")
    except Exception:
        pass


def _worker_run(wid: int, items: list[tuple[str, str]], start_dt: str, end_dt: str) -> None:
    time.sleep(2.0 * wid)  # stagger logins strictly; zero simultaneous burst
    if ABORT_FLAG.exists():
        sys.exit(2)
    socket.setdefaulttimeout(120.0)
    bs.common.contants.BAOSTOCK_SERVER_IP = "114.94.20.42"
    _patch_baostock_recv()
    lg = bs.login()
    if lg.error_code != "0":
        msg = f"W{wid} login_fail code={lg.error_code} msg={lg.error_msg}"
        print(f"[FAIL_FAST] {msg}", flush=True)
        _write_abort(msg)
        sys.exit(2)
    print(f"[W{wid}] login ok (single-session zero-relogin), assigned={len(items)}", flush=True)
    ok = empty = 0
    try:
        for c6, exp_min_end in items:
            if ABORT_FLAG.exists():
                sys.exit(2)
            dst = SHARD_DIR / f"{c6}.parquet"
            if dst.exists() and dst.stat().st_size > 200:
                ok += 1; continue
            bc = f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"
            try:
                rs = bs.query_history_k_data_plus(
                    bc, "date,time,open,high,low,close,volume,amount",
                    start_date=start_dt, end_date=end_dt, frequency="5", adjustflag="3",
                )
                if rs.error_code != "0":
                    raise RuntimeError(f"qerr code={rs.error_code} msg={rs.error_msg}")
                tmp_r = []
                while rs.next():
                    tmp_r.append(rs.get_row_data())
                if rs.error_code != "0":
                    raise RuntimeError(f"page_err code={rs.error_code} msg={rs.error_msg}")
                if tmp_r and (len(tmp_r) % 10000 == 0):
                    raise RuntimeError(f"truncated_page_multiple rows={len(tmp_r)}")
                if tmp_r and exp_min_end and tmp_r[-1][0] < exp_min_end:
                    raise RuntimeError(f"incomplete_end {tmp_r[-1][0]} < {exp_min_end}")
                rows = tmp_r
            except Exception as e:
                msg = f"W{wid} stock={c6} err={type(e).__name__}: {e}"
                print(f"[FAIL_FAST] {msg}", flush=True)
                _write_abort(msg)
                sys.exit(2)
            if not rows:
                empty += 1; continue
            df = pd.DataFrame(rows, columns=["date", "time", "open", "high", "low", "close", "volume", "amount"])
            df["c6"] = c6
            df["hhmm_int"] = df["time"].str.slice(8, 12).astype("int16")
            for col in ("open", "high", "low", "close"):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
            for col in ("volume", "amount"):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            df = df[["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]]
            tmp_p = SHARD_DIR / f".{c6}.{os.getpid()}.tmp"
            df.to_parquet(tmp_p, index=False, compression="zstd")
            os.replace(tmp_p, dst)
            ok += 1
            if ok == 1 or ok % 10 == 0:
                print(f"[W{wid}] ok={ok}/{len(items)} last={c6} rows={len(df)} end={df['date'].iloc[-1]}", flush=True)
            time.sleep(0.5)
    finally:
        try: bs.logout()
        except Exception: pass
    print(f"[W{wid}] DONE ok={ok} empty={empty}", flush=True)


def _load_ordered_universe() -> tuple[list[str], set[str], dict[str, str]]:
    adf = pd.read_parquet(A_DAILY_PQ, columns=["ticker", "date"])
    adf["date"] = pd.to_datetime(adf["date"])
    sub = adf[adf["date"] >= "2025-01-01"].copy()
    sub["c6"] = sub["ticker"].astype(str).str[:6]
    sub = sub[sub["c6"].str.startswith(("00", "30", "60", "68"))]
    all_dates = sorted(sub["date"].dt.strftime("%Y-%m-%d").unique())
    prev_td = all_dates[-2] if len(all_dates) >= 2 else all_dates[-1]
    max_by_c6 = sub.groupby("c6")["date"].max().dt.strftime("%Y-%m-%d").to_dict()
    exp_min_end = {c: min(d, prev_td) for c, d in max_by_c6.items()}
    all_c = sorted(max_by_c6.keys())
    raw = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    core = {str(c)[:6] for segs in raw["l1_segments"].values() for s in segs for c in s["codes"]} & set(all_c)
    ordered = sorted(core) + [c for c in all_c if c not in core]
    return ordered, core, exp_min_end


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default=dt.date.today().strftime("%Y-%m-%d"))
    ap.add_argument("--batch", type=int, default=12)
    args = ap.parse_args()
    args.workers = max(1, min(4, int(args.workers)))  # hard cap <=4 (6 & 8 triggered 10001011 ban)

    OUT_DIR.mkdir(parents=True, exist_ok=True); SHARD_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_FILE, "a+")
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[SKIP] Another full_a_5m_2y_warehouse download is already running.", flush=True)
        return 0

    ordered, core, exp_min_end = _load_ordered_universe()
    done_init = {p.stem for p in SHARD_DIR.glob("*.parquet") if p.stat().st_size > 200}
    todo = [(c, exp_min_end.get(c, "")) for c in ordered if c not in done_init]
    t0 = time.time()
    print(f"[START] total={len(ordered)} core221={len(core)} already_done={len(done_init)} todo={len(todo)} workers={args.workers}", flush=True)

    if ABORT_FLAG.exists():
        ABORT_FLAG.unlink(missing_ok=True)
    # Round-robin into exactly N persistent worker slices (1 login/worker, ZERO relogin, ZERO retry!)
    slices = [todo[w::args.workers] for w in range(args.workers)]
    slices = [sl for sl in slices if sl]
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker_run, args=(w, sl, args.start, args.end)) for w, sl in enumerate(slices)]
    for p in procs:
        p.start()

    def _save_prog(status: str, abort_reason: str = "") -> dict:
        done_now = {p.stem for p in SHARD_DIR.glob("*.parquet") if p.stat().st_size > 200}
        ses_ok = max(0, len(done_now) - len(done_init))
        el_m = max((time.time() - t0) / 60.0, 0.01)
        spd = ses_ok / el_m
        rem = max(0, len(ordered) - len(done_now))
        core_done = len(done_now & core)
        prog = {
            "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": status, "abort_reason": abort_reason,
            "done_all": len(done_now), "total_all": len(ordered),
            "done_core221": core_done, "total_core221": len(core),
            "session_ok": ses_ok, "workers": len(slices),
            "stocks_per_min": round(spd, 2),
            "eta_min_all": round(rem / spd, 1) if spd > 0 else None,
            "eta_min_core221": round(max(0, len(core) - core_done) / spd, 1) if spd > 0 else None,
        }
        tmp_j = PROG_JSON.with_suffix(".tmp")
        tmp_j.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_j, PROG_JSON)
        return prog

    last_hb = time.time()
    aborted = ""
    while True:
        if ABORT_FLAG.exists():
            aborted = ABORT_FLAG.read_text(encoding="utf-8", errors="ignore").strip()
            break
        failed = [p for p in procs if p.exitcode is not None and p.exitcode != 0]
        if failed:
            aborted = f"worker_exitcode={[p.exitcode for p in failed]}"
            break
        if all(not p.is_alive() for p in procs):
            break
        if time.time() - last_hb >= 15.0:
            pr = _save_prog("RUNNING")
            print(f"[PROG] all={pr['done_all']}/{pr['total_all']} core={pr['done_core221']}/{pr['total_core221']} ses_ok={pr['session_ok']} spd={pr['stocks_per_min']}/min", flush=True)
            last_hb = time.time()
        time.sleep(1.0)

    if aborted:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.kill()
        pr = _save_prog("ABORTED_FAIL_FAST", aborted)
        print(f"[ABORT_FAIL_FAST] reason={aborted} | done_all={pr['done_all']}/{pr['total_all']} ses_ok={pr['session_ok']}", flush=True)
        return 2

    for p in procs:
        p.join()
    pr = _save_prog("DONE")
    print(f"[DONE] finished in {(time.time()-t0)/60:.1f}m done_all={pr['done_all']}/{pr['total_all']} ses_ok={pr['session_ok']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
