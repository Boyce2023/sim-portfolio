#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Full-A 2-year (2025-01-01..today) 5-minute OHLCVA warehouse downloader (resumable, atomic, core-221-first)."""
from __future__ import annotations

import argparse, datetime as dt, fcntl, json, multiprocessing as mp, os, signal, socket, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ.pop("http_proxy", None); os.environ.pop("https_proxy", None)
assert "yfinance" not in sys.modules, "D12 VIOLATION"

import baostock as bs
import pandas as pd

EXIT_DONE = 0
EXIT_BLACKLIST = 10
EXIT_TIMEOUT_NET = 11
EXIT_OTHER_ERR = 12
EXIT_EXTERNAL_STOP = 13
EXIT_MAX_RUNTIME = 14

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
A_DAILY_PQ = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
L3_POOLS_JSON = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
OUT_DIR = ROOT / "sim-portfolio/data/cn_5m_2y_warehouse"
SHARD_DIR = OUT_DIR / "shards"
PROG_JSON = OUT_DIR / "progress.json"
EMPTY_SKIP_JSON = OUT_DIR / "empty_skipped.json"
EMPTY_SKIP_LOCK = OUT_DIR / ".empty_skipped.lock"
ABORT_FLAG = OUT_DIR / ".abort_stop.flag"
STOP_FLAG = OUT_DIR / ".supervisor_stop.flag"
MAX_RUNTIME_FLAG = OUT_DIR / ".max_runtime_stop.flag"
LOCK_FILE = ROOT / "sim-portfolio/data/.locks/full_a_5m_2y_warehouse.lock"

BAOSTOCK_SERVER_IP = "114.94.20.42"
_SOCK_TIMEOUT_BOX = [60.0]


def classify_error(msg: str) -> int:
    s = str(msg or "")
    sl = s.lower()
    if "10001011" in s or "黑名单" in s or "blacklist" in sl:
        return EXIT_BLACKLIST
    if any(tok in s for tok in (
        "TimeoutError", "socket.timeout", "10002007",
        "ConnectionError", "ConnectionResetError", "BrokenPipeError",
        "EOF", "stall_timeout", "baostock EOF", "baostock socket is None",
    )) or any(tok in sl for tok in (
        "timed out", "timeout", "eof", "connection reset", "broken pipe", "network recv",
    )):
        return EXIT_TIMEOUT_NET
    return EXIT_OTHER_ERR


def set_socket_timeout(timeout_sec: float) -> None:
    _SOCK_TIMEOUT_BOX[0] = float(timeout_sec)
    socket.setdefaulttimeout(float(timeout_sec))
    try:
        import baostock.util.socketutil as S
        s = getattr(S.context, "default_socket", None)
        if s is not None:
            s.settimeout(float(timeout_sec))
    except Exception:
        pass


def _patch_baostock_recv(timeout_sec: float | None = None) -> None:
    import baostock.util.socketutil as S
    if timeout_sec is not None:
        _SOCK_TIMEOUT_BOX[0] = float(timeout_sec)
    cons, context = S.cons, S.context

    def send_msg(msg):
        s = getattr(context, "default_socket", None)
        if s is None:
            raise ConnectionError("baostock socket is None")
        s.settimeout(float(_SOCK_TIMEOUT_BOX[0]))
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


def _write_abort(msg: str, exit_code: int | None = None) -> int:
    ec = int(exit_code) if exit_code is not None else classify_error(msg)
    try:
        if not ABORT_FLAG.exists():
            ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            tmp = ABORT_FLAG.with_suffix(".tmp")
            tmp.write_text(f"{ts} | code={ec} | {msg}\n", encoding="utf-8")
            os.replace(tmp, ABORT_FLAG)
    except Exception:
        pass
    return ec


def _parse_abort_flag(text: str) -> tuple[int, str]:
    s = (text or "").strip()
    if "| code=" in s:
        try:
            code_part = s.split("| code=", 1)[1].split("|", 1)[0].strip()
            ec = int(code_part)
            if ec in (EXIT_BLACKLIST, EXIT_TIMEOUT_NET, EXIT_OTHER_ERR, EXIT_EXTERNAL_STOP, EXIT_MAX_RUNTIME):
                return ec, s
        except Exception:
            pass
    return classify_error(s), s


def load_empty_skipped(path: Path = EMPTY_SKIP_JSON) -> set[str]:
    if not path.exists():
        return set()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {str(x)[:6] for x in raw if x}
        if isinstance(raw, dict):
            if "codes" in raw and isinstance(raw["codes"], list):
                return {str(x)[:6] for x in raw["codes"] if x}
            return {str(k)[:6] for k in raw.keys() if len(str(k)) >= 6 and str(k)[:6].isdigit()}
    except Exception:
        return set()
    return set()


def append_empty_skipped(c6: str, n_days: int, path: Path = EMPTY_SKIP_JSON, lock_path: Path = EMPTY_SKIP_LOCK) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            data: dict[str, dict] = {}
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        data = raw
                    elif isinstance(raw, list):
                        data = {str(x)[:6]: {"n_days": None} for x in raw if x}
                except Exception:
                    data = {}
            data[str(c6)[:6]] = {
                "n_days": int(n_days),
                "skipped_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "reason": "empty_rows_new_ipo",
            }
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(dict(sorted(data.items())), ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def baostock_code(c6: str) -> str:
    return f"sh.{c6}" if c6.startswith(("60", "68")) else f"sz.{c6}"


def write_shard_atomic(c6: str, rows: list[list[str]], shard_dir: Path = SHARD_DIR) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["date", "time", "open", "high", "low", "close", "volume", "amount"])
    df["c6"] = c6
    df["hhmm_int"] = df["time"].str.slice(8, 12).astype("int16")
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    for col in ("volume", "amount"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df = df[["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"]]
    dst = shard_dir / f"{c6}.parquet"
    tmp_p = shard_dir / f".{c6}.{os.getpid()}.tmp"
    df.to_parquet(tmp_p, index=False, compression="zstd")
    os.replace(tmp_p, dst)
    return df


def fetch_stock_rows(c6: str, start_dt: str, end_dt: str, exp_min_end: str) -> list[list[str]]:
    bc = baostock_code(c6)
    rs = bs.query_history_k_data_plus(
        bc, "date,time,open,high,low,close,volume,amount",
        start_date=start_dt, end_date=end_dt, frequency="5", adjustflag="3",
    )
    if rs.error_code != "0":
        raise RuntimeError(f"qerr code={rs.error_code} msg={rs.error_msg}")
    tmp_r: list[list[str]] = []
    while rs.next():
        tmp_r.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(f"page_err code={rs.error_code} msg={rs.error_msg}")
    if tmp_r and (len(tmp_r) % 10000 == 0):
        raise RuntimeError(f"truncated_page_multiple rows={len(tmp_r)}")
    if tmp_r and exp_min_end and tmp_r[-1][0] < exp_min_end:
        raise RuntimeError(f"incomplete_end {tmp_r[-1][0]} < {exp_min_end}")
    return tmp_r


def _worker_sleep_check(seconds: float) -> str:
    end = time.time() + max(0.0, float(seconds))
    while True:
        if ABORT_FLAG.exists():
            return "abort"
        if STOP_FLAG.exists():
            return "stop"
        if MAX_RUNTIME_FLAG.exists():
            return "max_runtime"
        rem = end - time.time()
        if rem <= 0:
            return ""
        time.sleep(min(0.25, rem))


def _worker_run(
    wid: int, items: list[tuple[str, str, int]], start_dt: str, end_dt: str, req_timeout: float = 60.0
) -> None:
    sig_reason = _worker_sleep_check(2.0 * wid)  # stagger logins strictly; zero simultaneous burst
    if sig_reason:
        sys.exit(EXIT_EXTERNAL_STOP if sig_reason == "stop" else EXIT_DONE)
    bs.common.contants.BAOSTOCK_SERVER_IP = BAOSTOCK_SERVER_IP
    _patch_baostock_recv(15.0)
    set_socket_timeout(15.0)
    try:
        lg = bs.login()
    except Exception as e:
        msg = f"W{wid} login_exc err={type(e).__name__}: {e}"
        print(f"[FAIL_FAST] {msg}", flush=True)
        ec = _write_abort(msg)
        sys.exit(ec)
    if lg.error_code != "0":
        msg = f"W{wid} login_fail code={lg.error_code} msg={lg.error_msg}"
        print(f"[FAIL_FAST] {msg}", flush=True)
        ec = _write_abort(msg)
        sys.exit(ec)
    set_socket_timeout(float(req_timeout))
    print(f"[W{wid}] login ok (single-session zero-relogin, timeout={req_timeout}s), assigned={len(items)}", flush=True)
    ok = empty = 0
    try:
        for c6, exp_min_end, n_days in items:
            if ABORT_FLAG.exists():
                break
            if STOP_FLAG.exists():
                sys.exit(EXIT_EXTERNAL_STOP)
            if MAX_RUNTIME_FLAG.exists():
                print(f"[W{wid}] clean max_runtime stop after ok={ok} empty={empty}", flush=True)
                break
            dst = SHARD_DIR / f"{c6}.parquet"
            if dst.exists() and dst.stat().st_size > 200:
                ok += 1; continue
            try:
                rows = fetch_stock_rows(c6, start_dt, end_dt, exp_min_end)
                if not rows:
                    if int(n_days) <= 5:
                        append_empty_skipped(c6, int(n_days))
                        empty += 1
                        print(f"[W{wid}] skip empty new IPO {c6} n_days={n_days}", flush=True)
                        time.sleep(0.5)
                        continue
                    raise RuntimeError(f"unexpected_empty_rows n_days={n_days}")
            except Exception as e:
                msg = f"W{wid} stock={c6} err={type(e).__name__}: {e}"
                print(f"[FAIL_FAST] {msg}", flush=True)
                ec = _write_abort(msg)
                sys.exit(ec)
            df = write_shard_atomic(c6, rows, SHARD_DIR)
            ok += 1
            if ok == 1 or ok % 10 == 0:
                print(f"[W{wid}] ok={ok}/{len(items)} last={c6} rows={len(df)} end={df['date'].iloc[-1]}", flush=True)
            time.sleep(0.5)
    finally:
        set_socket_timeout(3.0)
        try:
            bs.logout()
        except Exception:
            pass
    print(f"[W{wid}] DONE ok={ok} empty={empty}", flush=True)


def _load_ordered_universe(end_dt: str = "", priority_prefixes: tuple[str, ...] = ()) -> tuple[list[str], set[str], dict[str, str], dict[str, int]]:
    adf = pd.read_parquet(A_DAILY_PQ, columns=["ticker", "date"])
    adf["date"] = pd.to_datetime(adf["date"])
    sub = adf[adf["date"] >= "2025-01-01"].copy()
    sub["c6"] = sub["ticker"].astype(str).str[:6]
    sub = sub[sub["c6"].str.startswith(("00", "30", "60", "68"))]
    all_dates = sorted(sub["date"].dt.strftime("%Y-%m-%d").unique())
    prev_td = all_dates[-2] if len(all_dates) >= 2 else all_dates[-1]
    max_by_c6 = sub.groupby("c6")["date"].max().dt.strftime("%Y-%m-%d").to_dict()
    n_days_by_c6 = {str(k): int(v) for k, v in sub.groupby("c6")["date"].nunique().to_dict().items()}
    if end_dt:
        exp_min_end = {c: min(d, prev_td, end_dt) for c, d in max_by_c6.items()}
    else:
        exp_min_end = {c: min(d, prev_td) for c, d in max_by_c6.items()}
    all_c = sorted(max_by_c6.keys())
    raw = json.loads(L3_POOLS_JSON.read_text(encoding="utf-8"))
    core = {str(c)[:6] for segs in raw["l1_segments"].values() for s in segs for c in s["codes"]} & set(all_c)
    if priority_prefixes:
        core_pri = sorted(c for c in core if c.startswith(priority_prefixes))
        core_rest = sorted(c for c in core if not c.startswith(priority_prefixes))
        non_pri = [c for c in all_c if c not in core and c.startswith(priority_prefixes)]
        non_rest = [c for c in all_c if c not in core and not c.startswith(priority_prefixes)]
        ordered = core_pri + core_rest + non_pri + non_rest
    else:
        ordered = sorted(core) + [c for c in all_c if c not in core]
    return ordered, core, exp_min_end, n_days_by_c6


def _terminate_procs(procs: list[mp.Process], grace_sec: float = 3.0) -> None:
    for p in procs:
        if p.is_alive():
            p.terminate()
    deadline = time.time() + max(0.5, float(grace_sec))
    for p in procs:
        rem = max(0.1, deadline - time.time())
        if p.is_alive():
            p.join(timeout=rem)
        if p.is_alive():
            p.kill()
            p.join(timeout=2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-18")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--stall-timeout", type=float, default=180.0)
    ap.add_argument("--max-runtime", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--priority-prefixes", default="")
    args = ap.parse_args()
    args.workers = max(1, min(4, int(args.workers)))  # hard cap <=4 (6 & 8 triggered 10001011 ban)

    OUT_DIR.mkdir(parents=True, exist_ok=True); SHARD_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
    lf = open(LOCK_FILE, "a+")
    try:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("[SKIP] Another full_a_5m_2y_warehouse download is already running.", flush=True)
        return EXIT_OTHER_ERR

    stop_sig = {"flag": False}

    def _on_sig(signum, _frame):
        stop_sig["flag"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    pri_pfxs = tuple(p.strip() for p in str(args.priority_prefixes or "").split(",") if p.strip())
    ordered, core, exp_min_end, n_days_by_c6 = _load_ordered_universe(args.end, pri_pfxs)
    done_init = {p.stem for p in SHARD_DIR.glob("*.parquet") if p.stat().st_size > 200}
    empty_init = load_empty_skipped()
    todo = [
        (c, exp_min_end.get(c, ""), n_days_by_c6.get(c, 0))
        for c in ordered if c not in done_init and c not in empty_init
    ]
    t0 = time.time()

    def _save_prog(status: str, abort_reason: str = "", exit_code: int | None = None, n_workers: int = 0) -> dict:
        done_now = {p.stem for p in SHARD_DIR.glob("*.parquet") if p.stat().st_size > 200}
        empty_now = load_empty_skipped()
        ses_ok = max(0, len(done_now) - len(done_init))
        el_m = max((time.time() - t0) / 60.0, 0.01)
        spd = ses_ok / el_m
        rem = max(0, len(ordered) - len(done_now | empty_now))
        core_done = len(done_now & core)
        prog = {
            "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": status, "abort_reason": abort_reason,
            "exit_code": exit_code,
            "done_all": len(done_now), "empty_skipped": len(empty_now), "total_all": len(ordered),
            "done_core221": core_done, "total_core221": len(core),
            "session_ok": ses_ok, "workers": n_workers,
            "stocks_per_min": round(spd, 2),
            "eta_min_all": round(rem / spd, 1) if spd > 0 else None,
            "eta_min_core221": round(max(0, len(core) - core_done) / spd, 1) if spd > 0 else None,
        }
        tmp_j = PROG_JSON.with_suffix(".tmp")
        tmp_j.write_text(json.dumps(prog, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_j, PROG_JSON)
        return prog

    if STOP_FLAG.exists() or stop_sig["flag"]:
        pr = _save_prog("STOPPED_EXTERNAL", "stop_flag_before_start", EXIT_EXTERNAL_STOP, 0)
        print(f"[STOP_EXTERNAL] before start done_all={pr['done_all']}/{pr['total_all']}", flush=True)
        return EXIT_EXTERNAL_STOP

    if not todo:
        pr = _save_prog("DONE", "", EXIT_DONE, 0)
        print(f"[DONE] 0 todo remaining done_all={pr['done_all']}/{pr['total_all']} empty_skipped={pr['empty_skipped']}", flush=True)
        return EXIT_DONE

    print(
        f"[START] total={len(ordered)} core221={len(core)} already_done={len(done_init)} "
        f"empty_skipped={len(empty_init)} todo={len(todo)} workers={args.workers} "
        f"end={args.end} timeout={args.timeout} stall={args.stall_timeout} max_rt={args.max_runtime}",
        flush=True,
    )

    ABORT_FLAG.unlink(missing_ok=True)
    MAX_RUNTIME_FLAG.unlink(missing_ok=True)
    # Round-robin into exactly N persistent worker slices (1 login/worker, ZERO relogin, ZERO retry!)
    slices = [todo[w::args.workers] for w in range(args.workers)]
    slices = [sl for sl in slices if sl]
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_worker_run, args=(w, sl, args.start, args.end, float(args.timeout)))
        for w, sl in enumerate(slices)
    ]
    try:
        for p in procs:
            p.start()

        last_hb = time.time()
        last_prog_ts = time.time()
        last_prog_cnt = len(done_init | empty_init)
        max_rt_triggered = False
        max_rt_ts = 0.0
        aborted = ""
        exit_code = EXIT_DONE

        while True:
            if ABORT_FLAG.exists():
                raw_ab = ABORT_FLAG.read_text(encoding="utf-8", errors="ignore")
                exit_code, aborted = _parse_abort_flag(raw_ab)
                break
            failed = [p for p in procs if p.exitcode is not None and p.exitcode != 0]
            if failed:
                ecs = [int(p.exitcode) for p in failed]
                if EXIT_EXTERNAL_STOP in ecs and not any(c in (EXIT_BLACKLIST, EXIT_TIMEOUT_NET, EXIT_OTHER_ERR) for c in ecs):
                    exit_code = EXIT_EXTERNAL_STOP
                    aborted = f"external_stop_worker_exitcode={ecs}"
                else:
                    exit_code = next((c for c in ecs if c in (EXIT_BLACKLIST, EXIT_TIMEOUT_NET, EXIT_OTHER_ERR)), EXIT_OTHER_ERR)
                    aborted = f"worker_exitcode={ecs}"
                break
            if stop_sig["flag"] or STOP_FLAG.exists():
                exit_code = EXIT_EXTERNAL_STOP
                aborted = "external_stop_signal_or_flag"
                break
            if all(not p.is_alive() for p in procs):
                break

            now = time.time()
            done_now = {p.stem for p in SHARD_DIR.glob("*.parquet") if p.stat().st_size > 200}
            prog_cnt = len(done_now | load_empty_skipped())
            if prog_cnt > last_prog_cnt:
                last_prog_cnt = prog_cnt
                last_prog_ts = now

            if args.max_runtime > 0 and not max_rt_triggered and (now - t0) >= float(args.max_runtime):
                max_rt_triggered = True
                max_rt_ts = now
                tmp_m = MAX_RUNTIME_FLAG.with_suffix(".tmp")
                tmp_m.write_text(dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S") + "\n", encoding="utf-8")
                os.replace(tmp_m, MAX_RUNTIME_FLAG)
                print(f"[MAX_RUNTIME] reached {args.max_runtime}s; waiting for clean worker logout", flush=True)

            if max_rt_triggered and (now - max_rt_ts) >= (float(args.timeout) + 20.0):
                print("[MAX_RUNTIME] workers still alive past grace window; terminating", flush=True)
                _terminate_procs(procs, grace_sec=3.0)
                break

            if not max_rt_triggered and args.stall_timeout > 0 and (now - last_prog_ts) >= float(args.stall_timeout):
                exit_code = EXIT_TIMEOUT_NET
                aborted = f"stall_timeout no_progress_for={round(now - last_prog_ts, 1)}s"
                break

            if (now - last_hb) >= 15.0:
                pr = _save_prog("RUNNING", "", None, len(slices))
                print(f"[PROG] all={pr['done_all']}/{pr['total_all']} core={pr['done_core221']}/{pr['total_core221']} ses_ok={pr['session_ok']} spd={pr['stocks_per_min']}/min", flush=True)
                last_hb = now
            time.sleep(1.0)

        if aborted:
            _terminate_procs(procs, grace_sec=3.0)
            status = "STOPPED_EXTERNAL" if exit_code == EXIT_EXTERNAL_STOP else "ABORTED_FAIL_FAST"
            pr = _save_prog(status, aborted, exit_code, len(slices))
            print(f"[{status}] code={exit_code} reason={aborted} | done_all={pr['done_all']}/{pr['total_all']} ses_ok={pr['session_ok']}", flush=True)
            return exit_code

        for p in procs:
            p.join(timeout=5.0)
        if max_rt_triggered:
            done_after = {p.stem for p in SHARD_DIR.glob("*.parquet") if p.stat().st_size > 200}
            rem_after = len(set(ordered) - done_after - load_empty_skipped())
            if rem_after > 0:
                pr = _save_prog("MAX_RUNTIME_CLEAN", f"max_runtime={args.max_runtime}s", EXIT_MAX_RUNTIME, len(slices))
                print(f"[MAX_RUNTIME_CLEAN] elapsed={(time.time()-t0)/60:.1f}m done_all={pr['done_all']}/{pr['total_all']} ses_ok={pr['session_ok']}", flush=True)
                return EXIT_MAX_RUNTIME

        pr = _save_prog("DONE", "", EXIT_DONE, len(slices))
        print(f"[DONE] finished in {(time.time()-t0)/60:.1f}m done_all={pr['done_all']}/{pr['total_all']} ses_ok={pr['session_ok']}", flush=True)
        return EXIT_DONE
    finally:
        MAX_RUNTIME_FLAG.unlink(missing_ok=True)
        lf.close()


if __name__ == "__main__":
    raise SystemExit(main())
