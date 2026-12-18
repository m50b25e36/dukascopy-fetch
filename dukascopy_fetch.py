# -*- coding: utf-8 -*-
"""
Dukascopy 1m (BID+ASK) candle downloader -> temizlenmiş Snappy Parquet
GitHub Actions (Azure IP), Google Colab (CPU + Google Drive), Kaggle CPU veya lokal ortam için.

Kullanım örnekleri:
  python dukascopy_fetch.py --probe-only
  python dukascopy_fetch.py --test --out-dir ./out --work-dir ./ckpt
  python dukascopy_fetch.py --pairs GBPJPY --workers 12 --out-dir ./out --work-dir ./ckpt
  python dukascopy_fetch.py --pairs TIER1 --workers 12 --hf-repo kullanici/montana-dukascopy-1m
"""
import os, sys, io, re, gc, json, time, lzma, zipfile, random, argparse, threading, traceback
from datetime import date, datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter

# =====================================================================
# AYARLAR
# =====================================================================
TEST_MODE                    = False          # True: tek parite, 1 hafta, ayrı klasör
TEST_PAIR                    = "GBPJPY"
RUN_TIER                     = "ALL"          # "ALL", "TIER1", "TIER2" veya ["GBPJPY", ...] listesi
DROP_DEAD_WEEKEND            = False          # True: hafta sonu düz+0 hacimli barları da sil
KEEP_CHECKPOINTS             = False          # True: bittikten sonra yıllık checkpoint'leri silme
SKIP_SATURDAY                = True           # Cumartesi UTC günü Dukascopy'de her zaman boş -> istek atma
FORCE_REBUILD                = False          # True: mevcut final parquet'leri yok say
USE_COLAB_DRIVE              = True           # Colab'da Google Drive'ı bağla -> çıktı ve checkpoint'ler kalıcı olur
COLAB_DRIVE_DIR              = "/content/drive/MyDrive/montana_dukascopy_1m"
STARTUP_PROBE                = True           # Başlangıçta tek URL ile hızlı bağlantı/ölçek testi
ABORT_ON_PROBE_FAIL          = True           # Probe 3/3 başarısız olursa saatlerce bekletmeden anında dur
PROBE_TRIES                  = 3

N_WORKERS                    = 10             # Dengeli paralellik (15 VM x 10 = 150 bağlantı)
START_RPS                    = 12.0           # Başlangıç küresel istek/sn hızı
MIN_RPS                      = 3.0            # Throttle sonrası taban hız
MAX_RPS                      = 24.0           # Temiz seride çıkılabilecek tavan hız
CONNECT_TIMEOUT              = 12
READ_TIMEOUT                 = 30
MAX_RETRIES                  = 5              # Ağ/429/5xx için istek başına deneme
CORRUPT_RETRIES              = 2              # Bozuk LZMA/uzunluk için üst sınır (kalıcıysa atlanır)
BACKOFF_BASE                 = 0.8            # sn; üstel + jitter
BACKOFF_MAX                  = 15.0
ROUND_RETRIES                = 6              # Yıl sonunda FAIL kalanlar için ek soğuma+tekrar turu
MAX_ACCEPTABLE_FAIL_PER_YEAR = 10             # Yılda <=10 başarısız yarı-gün varsa logla & devam et; >10 -> hata

START_DATE                   = date(2003, 5, 4)
END_DATE_OVERRIDE            = None           # örn. date(2026, 5, 11) ile sabitle; None = dünün UTC günü
MIN_END_DATE                 = date(2026, 5, 11)

SPIKE_LOG_RET                = 0.15           # tek dakikada |log getiri| eşiği
MAX_SPREAD_FRAC              = 0.05           # spread / mid eşiği
SPIKE_PASSES                 = 3
MAX_GEOM_BAD_FRAC            = 0.02           # geometri ihlali bundan büyükse alan sırası hatası say -> hata

TIER1 = ["GBPJPY", "AUDJPY", "CADJPY", "CHFJPY", "EURCHF", "EURAUD", "EURCAD", "GBPAUD", "GBPCAD"]
TIER2 = ["GBPCHF", "EURNZD", "GBPNZD", "NZDJPY", "AUDCAD", "AUDCHF", "AUDNZD", "CADCHF", "NZDCAD", "NZDCHF"]
ALL_PAIRS = TIER1 + TIER2
assert len(ALL_PAIRS) == 19 and len(set(ALL_PAIRS)) == 19

JPY_PAIRS = {"GBPJPY", "AUDJPY", "CADJPY", "CHFJPY", "NZDJPY"}
SCALE = {p: (1000.0 if p in JPY_PAIRS else 100000.0) for p in ALL_PAIRS}


def _resolve_pairs(tier_spec=None):
    if tier_spec is None:
        tier_spec = RUN_TIER
    if isinstance(tier_spec, (list, tuple, set)):
        pairs = [str(p).strip().upper() for p in tier_spec if str(p).strip()]
    elif tier_spec == "ALL":
        pairs = list(ALL_PAIRS)
    elif tier_spec == "TIER1":
        pairs = list(TIER1)
    elif tier_spec == "TIER2":
        pairs = list(TIER2)
    else:
        raise ValueError(f"Geçersiz RUN_TIER={tier_spec!r} ('ALL', 'TIER1', 'TIER2' veya liste olmalı)")
    unknown = [p for p in pairs if p not in SCALE]
    if unknown:
        raise ValueError(f"Bilinmeyen parite(ler): {unknown}")
    return pairs


def _parse_pairs_arg(pairs_arg):
    if pairs_arg is None or not str(pairs_arg).strip():
        return _resolve_pairs()
    val = str(pairs_arg).strip().upper()
    if val in ("ALL", "TIER1", "TIER2"):
        return _resolve_pairs(val)
    raw_list = [p.strip().upper() for p in val.split(",") if p.strip()]
    return _resolve_pairs(raw_list)


def _detect_base_root(mount_drive=False):
    in_colab = ("google.colab" in sys.modules) or (os.path.isdir("/content") and not os.path.isdir("/kaggle/working"))
    if in_colab:
        if USE_COLAB_DRIVE:
            drive_root = "/content/drive/MyDrive"
            if mount_drive and not os.path.isdir(drive_root):
                try:
                    from google.colab import drive
                    drive.mount("/content/drive")
                except Exception as exc:
                    print(f"[UYARI] Google Drive bağlanamadı ({exc!r}); /content içine yazılacak.", flush=True)
                    return "/content/montana_dukascopy_1m", "Colab(local)"
            if os.path.isdir(drive_root):
                return COLAB_DRIVE_DIR, "Colab+Drive"
            return "/content/montana_dukascopy_1m", "Colab(local)"
        return "/content/montana_dukascopy_1m", "Colab(local)"
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working", "Kaggle"
    return os.path.abspath("./dukascopy_out"), "Local"


def _setup_paths(mount_drive=False, out_dir=None, work_dir=None):
    global ENV_NAME, OUT_DIR, WORK_DIR, REPORT_DIR
    if out_dir or work_dir:
        base_root = os.path.abspath("./dukascopy_out")
        ENV_NAME = "CustomCLI"
        if out_dir:
            OUT_DIR = os.path.abspath(out_dir)
        else:
            OUT_DIR = os.path.join(base_root, "dukascopy_1m_test" if TEST_MODE else "dukascopy_1m")
        if work_dir:
            WORK_DIR = os.path.abspath(work_dir)
        else:
            WORK_DIR = os.path.join(base_root, "_dukascopy_ckpt_test" if TEST_MODE else "_dukascopy_ckpt")
    else:
        base_root, ENV_NAME = _detect_base_root(mount_drive=mount_drive)
        if TEST_MODE:
            OUT_DIR = os.path.join(base_root, "dukascopy_1m_test")
            WORK_DIR = os.path.join(base_root, "_dukascopy_ckpt_test")
        else:
            OUT_DIR = os.path.join(base_root, "dukascopy_1m")
            WORK_DIR = os.path.join(base_root, "_dukascopy_ckpt")
    REPORT_DIR = os.path.join(WORK_DIR, "reports")
    return ENV_NAME, OUT_DIR, WORK_DIR, REPORT_DIR


def _refresh_date_and_pairs(pairs_arg=None, start_year=None, end_year=None):
    global PAIRS, START_DATE, END_DATE
    if TEST_MODE:
        PAIRS = [TEST_PAIR]
        START_DATE = date(2024, 1, 8)
        END_DATE = date(2024, 1, 14)
    else:
        PAIRS = _parse_pairs_arg(pairs_arg)
        base_start = date(2003, 5, 4)
        base_end = END_DATE_OVERRIDE or max(datetime.now(timezone.utc).date() - timedelta(days=1), MIN_END_DATE)
        if start_year is not None:
            base_start = max(base_start, date(int(start_year), 1, 1))
        if end_year is not None:
            base_end = min(base_end, date(int(end_year), 12, 31))
        if base_start > base_end:
            raise ValueError(f"Geçersiz tarih aralığı: {base_start} > {base_end}")
        START_DATE = base_start
        END_DATE = base_end


_refresh_date_and_pairs()
_setup_paths(mount_drive=False)

URL = "https://datafeed.dukascopy.com/datafeed/{pair}/{year}/{month0:02d}/{day:02d}/{side}_candles_min_1.bi5"

RAW_COLS = ["t", "b_o", "b_c", "b_l", "b_h", "b_v", "a_o", "a_c", "a_l", "a_h", "a_v"]
COLUMNS = ["datetime",
           "bid_open", "bid_high", "bid_low", "bid_close", "bid_volume",
           "ask_open", "ask_high", "ask_low", "ask_close", "ask_volume",
           "volume_total", "volume_imbalance"]
PRICE_COLS = ["bid_open", "bid_high", "bid_low", "bid_close",
              "ask_open", "ask_high", "ask_low", "ask_close"]

# .bi5 kaydı: big-endian, 24 byte = >5if ; alan sırası OCLH (OHLC DEĞİL!)
#   (sn_since_day_start, open_int, close_int, low_int, high_int, volume_float32)
BI5_DT = np.dtype([("t", ">i4"), ("o", ">i4"), ("c", ">i4"),
                   ("l", ">i4"), ("h", ">i4"), ("v", ">f4")])
assert BI5_DT.itemsize == 24

EPOCH = date(1970, 1, 1)


# =====================================================================
# ADAPTİF HIZ KONTROLÜ + KÜRESEL SOĞUMA (AIMD)
# =====================================================================
class RateController:
    """Thread'ler arası kilitlenmesiz AIMD hız sınırlayıcı + yumuşak küresel cooldown."""

    def __init__(self, start_rps=None, min_rps=None, max_rps=None):
        self._lock = threading.Lock()
        self.rps = float(START_RPS if start_rps is None else start_rps)
        self.min_rps = float(MIN_RPS if min_rps is None else min_rps)
        self.max_rps = float(MAX_RPS if max_rps is None else max_rps)
        self._next_slot = 0.0
        self._cooldown_until = 0.0
        self._clean_streak = 0
        self._throttle_streak = 0
        self._last_penalty_at = 0.0

    def acquire(self):
        while True:
            wait_cooldown = False
            with self._lock:
                now = time.monotonic()
                if now < self._cooldown_until:
                    sleep_for = self._cooldown_until - now
                    wait_cooldown = True
                else:
                    slot = max(now, self._next_slot)
                    self._next_slot = slot + (1.0 / max(self.rps, 0.1))
                    sleep_for = slot - now
            if sleep_for > 0:
                time.sleep(sleep_for)
            if wait_cooldown:
                continue
            with self._lock:
                if time.monotonic() < self._cooldown_until:
                    continue
            return

    def on_success(self):
        with self._lock:
            self._clean_streak += 1
            if self._clean_streak >= 60:
                self._clean_streak = 0
                self._throttle_streak = 0
                self.rps = min(self.max_rps, round(self.rps + 0.5, 2))

    def on_throttle(self, retry_after=None):
        with self._lock:
            now = time.monotonic()
            self._clean_streak = 0
            if (now - self._last_penalty_at) < 2.0 and retry_after is None:
                return
            self._last_penalty_at = now
            self._throttle_streak += 1
            self.rps = max(self.min_rps, round(self.rps * 0.65, 2))
            cd = min(6.0, 1.5 * (1.5 ** (self._throttle_streak - 1)))
            if retry_after is not None:
                cd = max(cd, min(float(retry_after), 20.0))
            cooldown_until = now + cd
            if cooldown_until > self._cooldown_until:
                self._cooldown_until = cooldown_until
            if cooldown_until > self._next_slot:
                self._next_slot = cooldown_until

    def on_soft_error(self):
        with self._lock:
            now = time.monotonic()
            self._clean_streak = 0
            if (now - self._last_penalty_at) < 2.0:
                return
            self._last_penalty_at = now
            self.rps = max(self.min_rps, round(self.rps * 0.85, 2))
            cooldown_until = now + 1.5
            if cooldown_until > self._cooldown_until:
                self._cooldown_until = cooldown_until
            if cooldown_until > self._next_slot:
                self._next_slot = cooldown_until


# =====================================================================
# İNDİRME
# =====================================================================
_tls = threading.local()


def _session():
    s = getattr(_tls, "s", None)
    if s is None:
        s = requests.Session()
        s.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0))
        s.headers.update({"User-Agent": "Mozilla/5.0"})
        _tls.s = s
    return s


def decode_bi5(blob):
    raw = lzma.decompress(blob)
    if not raw:
        return None
    if len(raw) % 24:
        raise ValueError(f"bi5 uzunluğu 24'ün katı değil: {len(raw)}")
    return np.frombuffer(raw, dtype=BI5_DT)


def _inc_stat(year_stats, stats_lock, key, delta=1):
    with stats_lock:
        year_stats[key] = year_stats.get(key, 0) + delta


def _parse_retry_after(val):
    if not val:
        return None
    try:
        num = float(str(val).strip())
        return num if num > 0 else None
    except ValueError:
        return None


def fetch_day(pair, d, side, rate_ctrl, year_stats, stats_lock):
    """Döndürür: (status_tag, payload) -> status_tag: OK | 404 | EMPTY | CORRUPT | FAIL."""
    url = URL.format(pair=pair, year=d.year, month0=d.month - 1, day=d.day, side=side)  # AY 0-TABANLI
    corrupt_tries = 0
    last_reason = "unknown"

    for attempt in range(MAX_RETRIES):
        if attempt > 0:
            _inc_stat(year_stats, stats_lock, "retries")
        rate_ctrl.acquire()
        throttled = False
        try:
            r = _session().get(url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
            sc = r.status_code
            if sc == 200:
                if not r.content:
                    _inc_stat(year_stats, stats_lock, "empty_200")
                    rate_ctrl.on_success()
                    return "EMPTY", None
                try:
                    arr = decode_bi5(r.content)
                    _inc_stat(year_stats, stats_lock, "ok_200")
                    rate_ctrl.on_success()
                    return ("OK", arr) if arr is not None else ("EMPTY", None)
                except (lzma.LZMAError, ValueError, EOFError):
                    _inc_stat(year_stats, stats_lock, "err_lzma")
                    corrupt_tries += 1
                    last_reason = "lzma_or_len"
                    if corrupt_tries >= CORRUPT_RETRIES:
                        return "CORRUPT", last_reason
            elif sc == 404:
                _inc_stat(year_stats, stats_lock, "empty_404")
                rate_ctrl.on_success()
                return "404", None
            elif sc == 429:
                _inc_stat(year_stats, stats_lock, "err_429")
                last_reason = "http_429"
                throttled = True
                rate_ctrl.on_throttle(_parse_retry_after(r.headers.get("Retry-After", "")))
            elif sc in (500, 502, 503, 504):
                _inc_stat(year_stats, stats_lock, "err_5xx")
                last_reason = f"http_{sc}"
                throttled = True
                rate_ctrl.on_throttle()
            elif sc == 403:
                _inc_stat(year_stats, stats_lock, "err_403")
                last_reason = "http_403"
                throttled = True
                rate_ctrl.on_throttle()
            else:
                _inc_stat(year_stats, stats_lock, "err_conn")
                last_reason = f"http_{sc}"
                rate_ctrl.on_soft_error()
        except requests.Timeout:
            _inc_stat(year_stats, stats_lock, "err_timeout")
            last_reason = "timeout"
            rate_ctrl.on_soft_error()
        except requests.RequestException as exc:
            _inc_stat(year_stats, stats_lock, "err_conn")
            last_reason = type(exc).__name__
            rate_ctrl.on_soft_error()

        if attempt + 1 < MAX_RETRIES:
            wait = min(BACKOFF_MAX, BACKOFF_BASE * (2 ** attempt)) * (0.5 + random.random())
            time.sleep(min(wait, 1.5) if throttled else wait)

    return "FAIL", last_reason


def startup_probe():
    """Tek URL ile hızlı ağ, gecikme ve .bi5 decode doğrulaması."""
    probe_url = URL.format(pair="GBPJPY", year=2024, month0=0, day=8, side="BID")
    last_err = "unknown"
    for k in range(1, PROBE_TRIES + 1):
        t0 = time.monotonic()
        try:
            r = _session().get(probe_url, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT))
            ms = (time.monotonic() - t0) * 1000.0
            if r.status_code == 200 and r.content:
                arr = decode_bi5(r.content)
                n = len(arr) if arr is not None else 0
                if n > 0:
                    med = float(np.median(arr["c"].astype(np.float64))) / SCALE["GBPJPY"]
                    print(f"[Probe OK] GBPJPY 2024-01-08 BID -> HTTP 200 | {ms:.0f} ms | "
                          f"{n} bar | medyan={med:.3f}", flush=True)
                    if ms > 3000:
                        print(f"[Probe UYARI] Gecikme yüksek ({ms:.0f} ms) — hız düşük olabilir.", flush=True)
                    return True
                last_err = f"empty_200 ({ms:.0f} ms)"
            else:
                last_err = f"HTTP {r.status_code} ({ms:.0f} ms)"
        except Exception as exc:
            ms = (time.monotonic() - t0) * 1000.0
            last_err = f"{type(exc).__name__} ({ms:.0f} ms)"
        print(f"[Probe deneme {k}/{PROBE_TRIES}] {last_err}", flush=True)
        if k < PROBE_TRIES:
            time.sleep(2.0)

    msg = (f"Startup probe {PROBE_TRIES}/{PROBE_TRIES} başarısız (son: {last_err}). "
           f"Bu IP Dukascopy tarafından yavaşlatılıyor/engelleniyor olabilir. "
           f"Yeni runtime/IP deneyin veya --no-abort-probe (ABORT_ON_PROBE_FAIL=False) kullanın.")
    if ABORT_ON_PROBE_FAIL:
        raise RuntimeError(msg)
    print(f"[Probe UYARI] {msg}", flush=True)
    return False


def run_probe_benchmark():
    """Startup probe + 5 günlük gerçek paralel hız testi (23 yıllık parite ETA ölçümü)."""
    startup_probe()
    bench_days = [date(2024, 1, 8) + timedelta(days=i) for i in range(5)]
    tasks = [(d, side) for d in bench_days for side in ("BID", "ASK")]
    year_stats = {
        "ok_200": 0, "empty_404": 0, "empty_200": 0,
        "err_429": 0, "err_5xx": 0, "err_403": 0,
        "err_timeout": 0, "err_conn": 0, "err_lzma": 0, "retries": 0,
    }
    stats_lock = threading.Lock()
    rate_ctrl = RateController()
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        out = list(ex.map(lambda t: fetch_day("GBPJPY", t[0], t[1], rate_ctrl, year_stats, stats_lock), tasks))
    el = max(time.monotonic() - t0, 1e-6)
    ok_cnt = sum(1 for tag, _ in out if tag == "OK")
    fail_cnt = sum(1 for tag, _ in out if tag == "FAIL")
    rate = len(bench_days) / el
    est_pair_min = (7400.0 / rate) / 60.0 if rate > 0 else float("inf")
    print(
        f"[Benchmark 5 gün | WORKERS={N_WORKERS}] ok={ok_cnt}/{len(tasks)} fail={fail_cnt} | "
        f"süre={el:.2f}s | {rate:.2f} gün/s | rps={rate_ctrl.rps:.1f} | "
        f"err({_format_err_counts(year_stats)}) | Tahmini 23-yıl parite süresi ~= {est_pair_min:.1f} dk",
        flush=True,
    )
    return dict(ok=ok_cnt, fail=fail_cnt, elapsed=el, rate=rate, est_pair_min=est_pair_min)


def _side_frame(parts, prefix):
    """parts: [(date, structured_array)] -> DataFrame(t, p_o, p_c, p_l, p_h, p_v)"""
    if not parts:
        return pd.DataFrame({"t": np.empty(0, np.int64),
                             **{f"{prefix}_{k}": np.empty(0, np.int32) for k in ("o", "c", "l", "h")},
                             f"{prefix}_v": np.empty(0, np.float32)})
    T, O, C, L, H, V = [], [], [], [], [], []
    for d, a in parts:
        m = (a["t"] >= 0) & (a["t"] < 86400)
        if not m.all():
            a = a[m]
        if len(a) == 0:
            continue
        T.append((d - EPOCH).days * 86400 + a["t"].astype(np.int64))
        O.append(a["o"].astype(np.int32)); C.append(a["c"].astype(np.int32))
        L.append(a["l"].astype(np.int32)); H.append(a["h"].astype(np.int32))
        V.append(a["v"].astype(np.float32))
    if not T:
        return pd.DataFrame({"t": np.empty(0, np.int64),
                             **{f"{prefix}_{k}": np.empty(0, np.int32) for k in ("o", "c", "l", "h")},
                             f"{prefix}_v": np.empty(0, np.float32)})
    df = pd.DataFrame({"t": np.concatenate(T),
                       f"{prefix}_o": np.concatenate(O), f"{prefix}_c": np.concatenate(C),
                       f"{prefix}_l": np.concatenate(L), f"{prefix}_h": np.concatenate(H),
                       f"{prefix}_v": np.concatenate(V)})
    return df.drop_duplicates("t", keep="last")


# =====================================================================
# CHECKPOINT + HUGGING FACE YÜKLEME
# =====================================================================
def _atomic_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def ck_base(pair, y, e):
    return os.path.join(WORK_DIR, f"{pair}_{y}_{e:%Y%m%d}")


def year_spans():
    for y in range(START_DATE.year, END_DATE.year + 1):
        yield y, max(START_DATE, date(y, 1, 1)), min(END_DATE, date(y, 12, 31))


def days_in(s, e):
    d = s
    while d <= e:
        if not (SKIP_SATURDAY and d.weekday() == 5):
            yield d
        d += timedelta(days=1)


def _format_err_counts(ec):
    return (f"429={ec['err_429']}, 5xx={ec['err_5xx']}, 403={ec['err_403']}, "
            f"to={ec['err_timeout']}, conn={ec['err_conn']}, lz={ec['err_lzma']}")


def _hf_file_exists(repo_id, path_in_repo):
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    try:
        return bool(api.file_exists(repo_id=repo_id, filename=path_in_repo, repo_type="dataset"))
    except Exception as exc:
        print(f"   [HF Kontrol UYARI] {repo_id}/{path_in_repo}: {exc!r}", flush=True)
        return False


def _hf_upload_with_retry(repo_id, local_path, path_in_repo, max_tries=6):
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN ortam değişkeni eksik.")
    api = HfApi(token=token)
    last_exc = None
    for attempt in range(max_tries):
        try:
            api.upload_file(
                path_or_fileobj=local_path,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Upload {path_in_repo}",
            )
            print(f"   [HF Yuklendi] {repo_id}/{path_in_repo}", flush=True)
            return
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max_tries:
                break
            wait = 3.0 * (2 ** attempt) + random.uniform(0.0, 3.0)
            print(f"   [HF Retry {attempt + 1}/{max_tries}] {path_in_repo}: {exc!r} -> {wait:.1f}s bekleniyor",
                  flush=True)
            time.sleep(wait)
    raise RuntimeError(f"HF yükleme başarısız ({repo_id}/{path_in_repo}): {last_exc!r}")


def process_year(ex, pair, y, s, e, ctx, rate_ctrl):
    days = list(days_in(s, e))
    tasks = [(d, side) for d in days for side in ("BID", "ASK")]
    year_stats = {
        "ok_200": 0, "empty_404": 0, "empty_200": 0,
        "err_429": 0, "err_5xx": 0, "err_403": 0,
        "err_timeout": 0, "err_conn": 0, "err_lzma": 0, "retries": 0,
    }
    stats_lock = threading.Lock()
    results, corrupt_requests, fail_reasons = {}, [], {}
    pending = tasks

    for rnd in range(1 + ROUND_RETRIES):
        out = list(ex.map(lambda t: fetch_day(pair, t[0], t[1], rate_ctrl, year_stats, stats_lock), pending))
        failed = []
        for task, (tag, payload) in zip(pending, out):
            d, side = task
            if tag == "FAIL":
                failed.append(task)
                fail_reasons[task] = str(payload)
            elif tag == "CORRUPT":
                corrupt_requests.append({"date": str(d), "side": side, "reason": str(payload)})
                results[task] = None
            else:
                results[task] = payload
        pending = failed
        if not pending:
            break
        if rnd < ROUND_RETRIES:
            wait_s = min(60, 15 + 10 * rnd)
            print(f"   ! {pair} {y}: {len(pending)} istek FAIL ({_format_err_counts(year_stats)} | "
                  f"rps={rate_ctrl.rps:.1f}), tur {rnd + 1}/{ROUND_RETRIES} için {wait_s}s bekleniyor", flush=True)
            time.sleep(wait_s)

    missing_requests = [{"date": str(d), "side": side, "reason": fail_reasons.get((d, side), "fail")}
                        for d, side in pending]
    if len(pending) > MAX_ACCEPTABLE_FAIL_PER_YEAR:
        sample = [(str(d), side, fail_reasons.get((d, side), "fail")) for d, side in pending[:5]]
        raise RuntimeError(
            f"{pair} {y}: {len(pending)} istek kalıcı başarısız (limit={MAX_ACCEPTABLE_FAIL_PER_YEAR}) | "
            f"{_format_err_counts(year_stats)} | örnek={sample}. Tekrar çalıştır; tamamlanan yıllar atlanır."
        )
    if pending:
        sample = [(r["date"], r["side"], r["reason"]) for r in missing_requests]
        print(f"   [UYARI] {pair} {y}: {len(pending)} istek kalıcı başarısız (atlandı ve loglandı): {sample}", flush=True)
        for task in pending:
            results[task] = None

    if corrupt_requests:
        sample_c = [(r["date"], r["side"], r["reason"]) for r in corrupt_requests[:5]]
        print(f"   [UYARI] {pair} {y}: {len(corrupt_requests)} bozuk .bi5 atlandı: {sample_c}", flush=True)

    bid_parts = [(d, results[(d, "BID")]) for d in days if results.get((d, "BID")) is not None]
    ask_parts = [(d, results[(d, "ASK")]) for d in days if results.get((d, "ASK")) is not None]
    b, a = _side_frame(bid_parts, "b"), _side_frame(ask_parts, "a")
    j = b.merge(a, on="t", how="inner").sort_values("t").reset_index(drop=True)   # inner join
    st = dict(
        year=y, days_requested=len(days), days_with_bid=len(bid_parts), days_with_ask=len(ask_parts),
        bid_rows=int(len(b)), ask_rows=int(len(a)), rows=int(len(j)),
        missing_count=len(missing_requests), corrupt_count=len(corrupt_requests),
        missing_requests=missing_requests, corrupt_requests=corrupt_requests,
        err_counts=dict(year_stats),
    )

    if len(j):   # erken ölçek kontrolü (yıl medyanı)
        med = float(np.median(j["b_c"].to_numpy(np.float64))) / SCALE[pair]
        lo, hi = (40, 300) if pair in JPY_PAIRS else (0.4, 3.5)
        if not lo <= med <= hi:
            raise RuntimeError(f"{pair} {y}: medyan fiyat {med:.5f} beklenen [{lo},{hi}] dışında -> ölçek hatası")
        base = ck_base(pair, y, e)
        j.to_parquet(base + ".parquet.tmp", engine="pyarrow", compression="snappy", index=False)
        os.replace(base + ".parquet.tmp", base + ".parquet")
    _atomic_json(ck_base(pair, y, e) + ".json", st)      # json = tamamlandı işareti
    ctx["done"] += len(days)
    return st


# =====================================================================
# TEMİZLİK
# =====================================================================
def _drop(df, bad, key, st):
    n = int(bad.sum())
    st[key] = n
    return df.loc[~bad].reset_index(drop=True) if n else df


def _geom_bad(o, h, l, c):
    return (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)


def clean_pair(pair, raw):
    scale = SCALE[pair]
    st = {"joined_rows": int(len(raw))}
    df = pd.DataFrame({"datetime": pd.to_datetime(raw["t"].to_numpy(np.int64) * 1_000_000_000, unit="ns", utc=True)})
    for side, p in (("bid", "b"), ("ask", "a")):
        df[f"{side}_open"] = raw[f"{p}_o"].to_numpy(np.float64) / scale
        df[f"{side}_high"] = raw[f"{p}_h"].to_numpy(np.float64) / scale
        df[f"{side}_low"] = raw[f"{p}_l"].to_numpy(np.float64) / scale
        df[f"{side}_close"] = raw[f"{p}_c"].to_numpy(np.float64) / scale
        df[f"{side}_volume"] = raw[f"{p}_v"].to_numpy(np.float64)

    # 2) tekrar + sıralama
    n0 = len(df)
    df = df.drop_duplicates(subset=["datetime"], keep="last").sort_values("datetime").reset_index(drop=True)
    st["duplicates_removed"] = n0 - len(df)

    # 3) NaN / Inf / <=0 fiyat
    bad = np.zeros(len(df), bool)
    for c in PRICE_COLS:
        v = df[c].to_numpy()
        bad |= ~np.isfinite(v) | (v <= 0)
    df = _drop(df, bad, "invalid_price", st)

    # 4) hacim: NaN/Inf sil, negatifi 0'a kırp
    bad = ~np.isfinite(df["bid_volume"].to_numpy()) | ~np.isfinite(df["ask_volume"].to_numpy())
    df = _drop(df, bad, "invalid_volume", st)
    neg = (df["bid_volume"].to_numpy() < 0) | (df["ask_volume"].to_numpy() < 0)
    st["negative_volume_clipped_rows"] = int(neg.sum())
    if neg.any():
        df["bid_volume"] = df["bid_volume"].clip(lower=0)
        df["ask_volume"] = df["ask_volume"].clip(lower=0)

    # 5) mum geometrisi (bid + ask)
    gbad = np.zeros(len(df), bool)
    for s in ("bid", "ask"):
        gbad |= _geom_bad(df[f"{s}_open"].to_numpy(), df[f"{s}_high"].to_numpy(),
                          df[f"{s}_low"].to_numpy(), df[f"{s}_close"].to_numpy())
    frac = float(gbad.mean()) if len(df) else 0.0
    if frac > MAX_GEOM_BAD_FRAC:
        raise RuntimeError(f"{pair}: geometri ihlali oranı %{frac * 100:.2f} -> OCLH alan eşlemesi/ölçek hatası olabilir")
    df = _drop(df, gbad, "geometry", st)

    # 6a) ters kotasyon
    inv = ((df["ask_close"].to_numpy() < df["bid_close"].to_numpy()) |
           (df["ask_open"].to_numpy() < df["bid_open"].to_numpy()) |
           (df["ask_high"].to_numpy() < df["bid_low"].to_numpy()))
    df = _drop(df, inv, "inverted_quotes", st)

    # 6b) bozuk spread
    mid = (df["bid_close"].to_numpy() + df["ask_close"].to_numpy()) / 2.0
    sp = (df["ask_close"].to_numpy() - df["bid_close"].to_numpy()) / mid
    df = _drop(df, sp > MAX_SPREAD_FRAC, "bad_spread", st)

    # 6c) izole tick spike: |log getiri| eşiği aşılıp ARDINDAN geri dönen (revert) tek/çift bar.
    #     Kalıcı seviye kaymaları (örn. 2015 CHF şoku) silinmez, sadece loglanır.
    thr = SPIKE_LOG_RET
    spike_total, spike_ex = 0, []
    for _ in range(SPIKE_PASSES):
        if len(df) < 3:
            break
        lm = np.log((df["bid_close"].to_numpy() + df["ask_close"].to_numpy()) / 2.0)
        bad = np.zeros(len(lm), bool)
        d_prev, d_next, d_skip = lm[1:-1] - lm[:-2], lm[2:] - lm[1:-1], lm[2:] - lm[:-2]
        bad[1:-1] = (np.abs(d_prev) > thr) & (np.abs(d_next) > thr) & (np.abs(d_skip) <= thr)
        if not bad.any():
            break
        spike_total += int(bad.sum())
        spike_ex += [str(x) for x in df.loc[bad, "datetime"].head(10)]
        df = df.loc[~bad].reset_index(drop=True)
    st["spike_removed"] = spike_total
    st["spike_examples"] = spike_ex[:20]
    if spike_total:
        print(f"   [{pair}] spike silindi: {spike_total} (ör. {spike_ex[:3]})", flush=True)
    if len(df) > 1:
        lm = np.log((df["bid_close"].to_numpy() + df["ask_close"].to_numpy()) / 2.0)
        step = np.diff(lm)
        idx = np.where(np.abs(step) > thr)[0] + 1
        st["big_jumps_kept"] = int(len(idx))
        st["big_jumps_kept_examples"] = [f"{df['datetime'].iloc[i]} ({step[i - 1] * 100:+.1f}%)" for i in idx[:20]]
        if len(idx):
            print(f"   [{pair}] gerçek olabilecek büyük sıçrama (silinmedi): {len(idx)} adet, ilk: "
                  f"{st['big_jumps_kept_examples'][:3]}", flush=True)

    # 7) hafta sonu ölü barlar (düz + 0 hacim); pencere DST için geniş tutuldu
    dow, hr = df["datetime"].dt.dayofweek.to_numpy(), df["datetime"].dt.hour.to_numpy()
    closed = (dow == 5) | ((dow == 4) & (hr >= 21)) | ((dow == 6) & (hr < 22))
    flat = np.ones(len(df), bool)
    for s in ("bid", "ask"):
        o = df[f"{s}_open"].to_numpy()
        flat &= (o == df[f"{s}_high"].to_numpy()) & (o == df[f"{s}_low"].to_numpy()) & (o == df[f"{s}_close"].to_numpy())
    zero_vol = (df["bid_volume"].to_numpy() + df["ask_volume"].to_numpy()) == 0
    dead = closed & flat & zero_vol
    st["weekend_dead_bars_found"] = int(dead.sum())
    if DROP_DEAD_WEEKEND:
        df = _drop(df, dead, "weekend_dead_dropped", st)
    else:
        st["weekend_dead_dropped"] = 0

    # hacim türevleri (temiz hacimlerden)
    df["volume_total"] = df["bid_volume"] + df["ask_volume"]
    df["volume_imbalance"] = df["bid_volume"] - df["ask_volume"]          # bid - ask

    if len(df) == 0:
        raise RuntimeError(f"{pair}: temizlik sonrası satır kalmadı")

    # istatistikler (float64 üzerinde)
    midc = (df["bid_close"].to_numpy() + df["ask_close"].to_numpy()) / 2.0
    spread = df["ask_close"].to_numpy() - df["bid_close"].to_numpy()
    pip = 0.01 if pair in JPY_PAIRS else 0.0001
    st["median_price"] = float(np.median(midc))
    st["median_spread_pips"] = float(np.median(spread) / pip)
    st["median_spread_bps"] = float(np.median(spread / midc) * 1e4)
    st["zero_volume_ratio"] = float((df["volume_total"].to_numpy() == 0).mean())

    lo, hi = (40, 300) if pair in JPY_PAIRS else (0.4, 3.5)
    if not lo <= st["median_price"] <= hi:
        raise RuntimeError(f"{pair}: medyan fiyat {st['median_price']:.5f} [{lo},{hi}] dışında -> ölçek hatası")

    # 8) şema
    df = df[COLUMNS]
    for c in COLUMNS[1:]:
        df[c] = df[c].astype(np.float32)
    df = df.reset_index(drop=True)
    assert str(df["datetime"].dtype) == "datetime64[ns, UTC]", df["datetime"].dtype
    assert list(df.columns) == COLUMNS
    assert all(df[c].dtype == np.float32 for c in COLUMNS[1:])
    arr = df[COLUMNS[1:]].to_numpy()
    st["nan_count"] = int(np.isnan(arr).sum())
    assert st["nan_count"] == 0 and np.isfinite(arr).all(), "NaN/Inf kaldı"
    assert df["datetime"].is_monotonic_increasing and df["datetime"].is_unique
    return df, st


def verify_parquet(path):
    sch = pq.read_schema(path)
    assert sch.names == COLUMNS, sch.names
    t0 = sch.field(0).type
    assert pa.types.is_timestamp(t0) and t0.unit == "ns" and str(t0.tz).upper() in ("UTC", "+00:00"), t0
    assert all(sch.field(i).type == pa.float32() for i in range(1, 13)), sch


# =====================================================================
# PARİTE AKIŞI
# =====================================================================
def run_pair(ex, pair, ctx, rate_ctrl, hf_repo=""):
    final = os.path.join(OUT_DIR, f"{pair}.parquet")
    rep_path = os.path.join(REPORT_DIR, f"{pair}.json")
    if not FORCE_REBUILD and hf_repo and _hf_file_exists(hf_repo, f"{pair}.parquet"):
        print(f"[{pair}] Hugging Face üzerinde zaten mevcut ({hf_repo}/{pair}.parquet), atlanıyor", flush=True)
        return None
    if not FORCE_REBUILD and os.path.exists(final) and os.path.exists(rep_path):
        with open(rep_path) as f:
            print(f"[{pair}] final dosya mevcut, atlanıyor", flush=True)
            rep = json.load(f)
        if hf_repo:
            _hf_upload_with_retry(hf_repo, final, f"{pair}.parquet")
            _hf_upload_with_retry(hf_repo, rep_path, f"reports/{pair}.json")
        return rep

    for y, s, e in year_spans():
        if os.path.exists(ck_base(pair, y, e) + ".json"):
            continue
        t1 = time.time()
        st = process_year(ex, pair, y, s, e, ctx, rate_ctrl)
        el = time.time() - ctx["t0"]
        rate = ctx["done"] / el if el > 0 else 0.0
        eta = (ctx["total"] - ctx["done"]) / rate if rate > 0 else float("nan")
        pct = 100.0 * ctx["done"] / ctx["total"] if ctx["total"] > 0 else 100.0
        ec = st.get("err_counts", {})
        print(
            f"[{pair}] {y}: {st['rows']:>7,} satır | gün bid/ask {st['days_with_bid']}/{st['days_with_ask']} | "
            f"eks={st.get('missing_count', 0)} crp={st.get('corrupt_count', 0)} | "
            f"{time.time() - t1:5.1f}s | rps={rate_ctrl.rps:.1f} | "
            f"err(429={ec.get('err_429', 0)},5xx={ec.get('err_5xx', 0)},"
            f"to={ec.get('err_timeout', 0)},lz={ec.get('err_lzma', 0)}) | "
            f"genel {ctx['done']}/{ctx['total']} ({pct:.1f}%), {rate:.1f} gün/s, ETA {eta / 60:.1f} dk",
            flush=True,
        )

    # checkpoint'leri birleştir
    parts, bid_rows, ask_rows = [], 0, 0
    missing_req, corrupt_req = 0, 0
    missing_list, corrupt_list = [], []
    for y, s, e in year_spans():
        base = ck_base(pair, y, e)
        with open(base + ".json") as f:
            ys = json.load(f)
        bid_rows += ys["bid_rows"]
        ask_rows += ys["ask_rows"]
        missing_req += ys.get("missing_count", 0)
        corrupt_req += ys.get("corrupt_count", 0)
        missing_list.extend(ys.get("missing_requests", []))
        corrupt_list.extend(ys.get("corrupt_requests", []))
        if ys["rows"] > 0:
            parts.append(pd.read_parquet(base + ".parquet"))
    if not parts:
        raise RuntimeError(f"{pair}: hiç veri yok")
    raw = pd.concat(parts, ignore_index=True)
    del parts

    df, st = clean_pair(pair, raw)
    del raw
    st["unmatched_bid_ask_dropped"] = int(bid_rows + ask_rows - 2 * st["joined_rows"])
    st["missing_req"] = int(missing_req)
    st["corrupt_req"] = int(corrupt_req)
    st["missing_requests_sample"] = missing_list[:50]
    st["corrupt_requests_sample"] = corrupt_list[:50]

    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = final + ".tmp"
    df.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
    os.replace(tmp, final)
    verify_parquet(final)

    removed = sum(st.get(k, 0) for k in ("invalid_price", "invalid_volume", "geometry", "inverted_quotes",
                                         "bad_spread", "spike_removed", "weekend_dead_dropped"))
    rep = dict(pair=pair, start_utc=str(df["datetime"].iloc[0]), end_utc=str(df["datetime"].iloc[-1]),
               rows=int(len(df)), file_mb=round(os.path.getsize(final) / 1e6, 1),
               removed_bad_rows=int(removed), **st)
    _atomic_json(rep_path, rep)
    del df
    gc.collect()

    if hf_repo:
        _hf_upload_with_retry(hf_repo, final, f"{pair}.parquet")
        _hf_upload_with_retry(hf_repo, rep_path, f"reports/{pair}.json")

    if not KEEP_CHECKPOINTS:
        for y, s, e in year_spans():
            for ext in (".parquet", ".json"):
                p = ck_base(pair, y, e) + ext
                if os.path.exists(p):
                    os.remove(p)
    print(f"[{pair}] TAMAM: {rep['rows']:,} satır, {rep['file_mb']} MB, eks={missing_req}, crp={corrupt_req}, "
          f"{rep['start_utc']} -> {rep['end_utc']}", flush=True)
    return rep


def _empty_raw_df():
    return pd.DataFrame({
        "t": np.empty(0, np.int64),
        **{f"{p}_{k}": np.empty(0, np.int32) for p in ("b", "a") for k in ("o", "c", "l", "h")},
        "b_v": np.empty(0, np.float32),
        "a_v": np.empty(0, np.float32),
    })[RAW_COLS]


def run_raw_shard(ex, pair, sy, ey, ctx, rate_ctrl):
    """Belirli [sy..ey] yıl aralığı için ham bid+ask inner-join dilimini indirir ve yazar."""
    tag = f"{pair}_{sy}_{ey}_raw"
    raw_pq = os.path.join(OUT_DIR, tag + ".parquet")
    raw_js = os.path.join(OUT_DIR, tag + ".json")

    for y, s, e in year_spans():
        if os.path.exists(ck_base(pair, y, e) + ".json"):
            continue
        t1 = time.time()
        st = process_year(ex, pair, y, s, e, ctx, rate_ctrl)
        el = time.time() - ctx["t0"]
        rate = ctx["done"] / el if el > 0 else 0.0
        eta = (ctx["total"] - ctx["done"]) / rate if rate > 0 else float("nan")
        pct = 100.0 * ctx["done"] / ctx["total"] if ctx["total"] > 0 else 100.0
        ec = st.get("err_counts", {})
        print(
            f"[{pair} {sy}-{ey}] {y}: {st['rows']:>7,} satır | gün bid/ask {st['days_with_bid']}/{st['days_with_ask']} | "
            f"eks={st.get('missing_count', 0)} crp={st.get('corrupt_count', 0)} | "
            f"{time.time() - t1:5.1f}s | rps={rate_ctrl.rps:.1f} | "
            f"err(429={ec.get('err_429', 0)},5xx={ec.get('err_5xx', 0)},"
            f"to={ec.get('err_timeout', 0)},lz={ec.get('err_lzma', 0)}) | "
            f"dilim {ctx['done']}/{ctx['total']} ({pct:.1f}%), {rate:.1f} gün/s, ETA {eta / 60:.1f} dk",
            flush=True,
        )

    parts, bid_rows, ask_rows = [], 0, 0
    missing_req, corrupt_req = 0, 0
    missing_list, corrupt_list = [], []
    for y, s, e in year_spans():
        base = ck_base(pair, y, e)
        with open(base + ".json") as f:
            ys = json.load(f)
        bid_rows += ys["bid_rows"]
        ask_rows += ys["ask_rows"]
        missing_req += ys.get("missing_count", 0)
        corrupt_req += ys.get("corrupt_count", 0)
        missing_list.extend(ys.get("missing_requests", []))
        corrupt_list.extend(ys.get("corrupt_requests", []))
        if ys["rows"] > 0:
            parts.append(pd.read_parquet(base + ".parquet"))

    raw_df = pd.concat(parts, ignore_index=True) if parts else _empty_raw_df()
    raw_df = raw_df[RAW_COLS]
    del parts

    os.makedirs(OUT_DIR, exist_ok=True)
    tmp_pq = raw_pq + ".tmp"
    raw_df.to_parquet(tmp_pq, engine="pyarrow", compression="snappy", index=False)
    os.replace(tmp_pq, raw_pq)

    meta = dict(
        pair=pair, start_year=int(sy), end_year=int(ey),
        rows=int(len(raw_df)), bid_rows=int(bid_rows), ask_rows=int(ask_rows),
        missing_count=int(missing_req), corrupt_count=int(corrupt_req),
        missing_requests=missing_list[:50], corrupt_requests=corrupt_list[:50],
    )
    _atomic_json(raw_js, meta)

    if not KEEP_CHECKPOINTS:
        for y, s, e in year_spans():
            for ext in (".parquet", ".json"):
                p = ck_base(pair, y, e) + ext
                if os.path.exists(p):
                    os.remove(p)

    print(f"[{pair} {sy}-{ey}] DİLİM TAMAM: {len(raw_df):,} ham satır | eks={missing_req} crp={corrupt_req}", flush=True)
    del raw_df
    gc.collect()
    return meta


def merge_pair_shards(pair, merge_dir, expected_shards=0, hf_repo=""):
    """Dilim parquet + json dosyalarını kronolojik birleştirir, tam temizlik ve şema doğrulaması yapar."""
    final = os.path.join(OUT_DIR, f"{pair}.parquet")
    rep_path = os.path.join(REPORT_DIR, f"{pair}.json")
    if not FORCE_REBUILD and hf_repo and _hf_file_exists(hf_repo, f"{pair}.parquet"):
        print(f"[{pair}] Hugging Face üzerinde zaten mevcut ({hf_repo}/{pair}.parquet), atlanıyor", flush=True)
        return None

    pat = re.compile(rf"^{re.escape(pair)}_(\d{{4}})_(\d{{4}})_raw\.json$")
    found = []
    for root, _, files in os.walk(merge_dir):
        for fn in files:
            m = pat.match(fn)
            if m:
                found.append((int(m.group(1)), int(m.group(2)), root, fn))
    found.sort(key=lambda x: (x[0], x[1]))

    if expected_shards > 0 and len(found) != expected_shards:
        tags = [(s, e) for s, e, _, _ in found]
        raise RuntimeError(f"{pair}: beklenen {expected_shards} dilim yerine {len(found)} bulundu: {tags}")
    if not found:
        raise RuntimeError(f"{pair}: {merge_dir} altında hiç dilim bulunamadı")

    parts, bid_rows, ask_rows = [], 0, 0
    missing_req, corrupt_req = 0, 0
    missing_list, corrupt_list = [], []
    for sy, ey, root, fn in found:
        js_path = os.path.join(root, fn)
        pq_path = js_path[:-5] + ".parquet"
        with open(js_path) as f:
            ms = json.load(f)
        bid_rows += ms.get("bid_rows", 0)
        ask_rows += ms.get("ask_rows", 0)
        missing_req += ms.get("missing_count", 0)
        corrupt_req += ms.get("corrupt_count", 0)
        missing_list.extend(ms.get("missing_requests", []))
        corrupt_list.extend(ms.get("corrupt_requests", []))
        if ms.get("rows", 0) > 0:
            if not os.path.exists(pq_path):
                raise RuntimeError(f"{pair}: dilim parquet eksik: {pq_path}")
            parts.append(pd.read_parquet(pq_path))

    if not parts:
        raise RuntimeError(f"{pair}: tüm dilimlerde toplam 0 satır var")
    raw = pd.concat(parts, ignore_index=True)
    del parts

    df, st = clean_pair(pair, raw)
    del raw
    st["unmatched_bid_ask_dropped"] = int(bid_rows + ask_rows - 2 * st["joined_rows"])
    st["missing_req"] = int(missing_req)
    st["corrupt_req"] = int(corrupt_req)
    st["shards_merged"] = len(found)
    st["missing_requests_sample"] = missing_list[:50]
    st["corrupt_requests_sample"] = corrupt_list[:50]

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    tmp = final + ".tmp"
    df.to_parquet(tmp, engine="pyarrow", compression="snappy", index=False)
    os.replace(tmp, final)
    verify_parquet(final)

    removed = sum(st.get(k, 0) for k in ("invalid_price", "invalid_volume", "geometry", "inverted_quotes",
                                         "bad_spread", "spike_removed", "weekend_dead_dropped"))
    rep = dict(pair=pair, start_utc=str(df["datetime"].iloc[0]), end_utc=str(df["datetime"].iloc[-1]),
               rows=int(len(df)), file_mb=round(os.path.getsize(final) / 1e6, 1),
               removed_bad_rows=int(removed), **st)
    _atomic_json(rep_path, rep)
    del df
    gc.collect()

    if hf_repo:
        _hf_upload_with_retry(hf_repo, final, f"{pair}.parquet")
        _hf_upload_with_retry(hf_repo, rep_path, f"reports/{pair}.json")

    print(f"[{pair}] MERGE TAMAM ({len(found)} dilim): {rep['rows']:,} satır, {rep['file_mb']} MB, "
          f"eks={missing_req}, crp={corrupt_req}, {rep['start_utc']} -> {rep['end_utc']}", flush=True)
    return rep


def download_gh_shards(repo, token, pair, dest_dir):
    """GitHub Actions artifacts API üzerinden önceki + mevcut koşuların aktif dilimlerini indirip açar."""
    api_headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    prefix = f"shard-{pair}-"
    picked = {}
    sess = requests.Session()
    try:
        page = 1
        while True:
            url = f"https://api.github.com/repos/{repo}/actions/artifacts?per_page=100&page={page}"
            r = sess.get(url, headers=api_headers, timeout=(15, 30))
            if r.status_code != 200:
                raise RuntimeError(f"GitHub artifacts listesi alınamadı (HTTP {r.status_code}): {r.text[:300]}")
            batch = r.json().get("artifacts", [])
            for a in batch:
                if a.get("expired") or int(a.get("size_in_bytes", 0)) <= 0:
                    continue
                name = str(a.get("name", ""))
                if not name.startswith(prefix):
                    continue
                prev = picked.get(name)
                if prev is None or str(a.get("created_at", "")) > str(prev.get("created_at", "")):
                    picked[name] = a
            if len(batch) < 100:
                break
            page += 1

        os.makedirs(dest_dir, exist_ok=True)
        for name in sorted(picked.keys()):
            art = picked[name]
            dl_url = art["archive_download_url"]
            last_err = None
            blob = None
            for attempt in range(3):
                try:
                    r1 = sess.get(dl_url, headers=api_headers, allow_redirects=False, timeout=(15, 60))
                    if r1.status_code in (301, 302, 303, 307, 308):
                        loc = r1.headers.get("Location")
                        if not loc:
                            raise RuntimeError(f"Redirect Location eksik ({r1.status_code})")
                        # Azure Blob SAS URL'sine Authorization başlığı gönderme
                        r2 = sess.get(loc, headers={}, timeout=(15, 180))
                        if r2.status_code != 200:
                            raise RuntimeError(f"Artifact blob HTTP {r2.status_code}")
                        blob = r2.content
                        break
                    elif r1.status_code == 200:
                        blob = r1.content
                        break
                    else:
                        raise RuntimeError(f"Artifact API HTTP {r1.status_code}")
                except Exception as exc:
                    last_err = exc
                    if attempt < 2:
                        time.sleep(2.0 * (attempt + 1))
            if blob is None:
                raise RuntimeError(f"{name} indirilemedi: {last_err!r}")
            target_dir = os.path.join(dest_dir, name)
            os.makedirs(target_dir, exist_ok=True)
            with zipfile.ZipFile(io.BytesIO(blob)) as zf:
                zf.extractall(target_dir)
    finally:
        sess.close()
    print(f"[GH Shards] {pair}: {len(picked)} dilim indirildi -> {dest_dir}", flush=True)
    return sorted(picked.keys())


def _build_arg_parser():
    ap = argparse.ArgumentParser(description="Dukascopy 1m (BID+ASK) -> Snappy Parquet indirici")
    ap.add_argument("--pairs", default=None, help="ALL, TIER1, TIER2 veya virgüllü liste (ör. GBPJPY,AUDJPY)")
    ap.add_argument("--probe-only", action="store_true", help="Startup probe + 5 günlük hız benchmark'ı yap ve çık")
    ap.add_argument("--test", action="store_true", help="TEST_MODE=True (1 haftalık GBPJPY doğrulama)")
    ap.add_argument("--workers", type=int, default=None, help="Paralel worker sayısı (varsayılan 10)")
    ap.add_argument("--out-dir", default=None, help="Parquet çıktı klasörü")
    ap.add_argument("--work-dir", default=None, help="Checkpoint + rapor klasörü")
    ap.add_argument("--no-abort-probe", action="store_true", help="Probe başarısız olsa da devam et")
    ap.add_argument("--hf-repo", default="", help="Opsiyonel Hugging Face dataset repo (HF_TOKEN gerekir)")
    ap.add_argument("--start-year", type=int, default=None, help="Başlangıç yılı (örn. 2003)")
    ap.add_argument("--end-year", type=int, default=None, help="Bitiş yılı (örn. 2006)")
    ap.add_argument("--raw-only", action="store_true", help="Dilim ham parquet+json üret (temizlik/merge yok)")
    ap.add_argument("--merge-dir", default=None, help="Dilimleri toplayıp global temizlik+merge yapacağı kök klasör")
    ap.add_argument("--expected-shards", type=int, default=0, help="Merge öncesi beklenen dilim sayısı (0=kontrol yok)")
    ap.add_argument("--gh-repo", default="", help="GitHub repo (owner/name) — önceki koşu dilimlerini API'den indirir")
    return ap


def main(argv=None):
    global TEST_MODE, N_WORKERS, ABORT_ON_PROBE_FAIL
    args, _ = _build_arg_parser().parse_known_args(argv)

    if args.test:
        TEST_MODE = True
    if args.workers is not None:
        if args.workers < 1:
            raise ValueError(f"--workers >= 1 olmalı (verilen: {args.workers})")
        N_WORKERS = int(args.workers)
    if args.no_abort_probe:
        ABORT_ON_PROBE_FAIL = False

    hf_repo = str(args.hf_repo or "").strip()
    if hf_repo and not os.environ.get("HF_TOKEN"):
        raise RuntimeError("--hf-repo kullanmak için HF_TOKEN ortam değişkeni (Secret) tanımlı olmalıdır.")

    gh_repo = str(args.gh_repo or "").strip()
    gh_token = os.environ.get("GITHUB_TOKEN", "")
    if gh_repo and args.merge_dir and not gh_token:
        raise RuntimeError("--gh-repo kullanmak için GITHUB_TOKEN ortam değişkeni tanımlı olmalıdır.")

    _refresh_date_and_pairs(args.pairs, start_year=args.start_year, end_year=args.end_year)
    _setup_paths(mount_drive=(not args.probe_only and not args.merge_dir and not args.out_dir and not args.work_dir),
                 out_dir=args.out_dir, work_dir=args.work_dir)

    if args.probe_only:
        print(f"[Probe Modu] WORKERS={N_WORKERS} RPS={START_RPS} [{MIN_RPS}..{MAX_RPS}]", flush=True)
        return run_probe_benchmark()

    if args.merge_dir:
        os.makedirs(OUT_DIR, exist_ok=True)
        os.makedirs(REPORT_DIR, exist_ok=True)
        t0 = time.time()
        print(f"[Merge Modu] {ENV_NAME} | MERGE_DIR={args.merge_dir} | OUT_DIR={OUT_DIR} | "
              f"expected_shards={args.expected_shards} | GH={gh_repo or 'OFF'} | HF={hf_repo or 'OFF'}", flush=True)
        reports, failures = [], {}
        for pair in PAIRS:
            try:
                if gh_repo:
                    download_gh_shards(gh_repo, gh_token, pair, args.merge_dir)
                rep = merge_pair_shards(pair, args.merge_dir, expected_shards=args.expected_shards, hf_repo=hf_repo)
                if rep is not None:
                    reports.append(rep)
            except Exception as exc:
                failures[pair] = repr(exc)
                print(f"[{pair}] MERGE HATA: {exc!r}", flush=True)
                traceback.print_exc()
            gc.collect()

        qr = dict(generated_utc=datetime.now(timezone.utc).isoformat(), mode="merge",
                  pairs=reports, failures=failures)
        with open(os.path.join(OUT_DIR, "quality_report.json"), "w") as f:
            json.dump(qr, f, indent=1)
        if reports:
            tab = pd.DataFrame([{
                "pair": r["pair"], "shards": r.get("shards_merged", 0),
                "start_utc": r["start_utc"][:16], "end_utc": r["end_utc"][:16], "rows": r["rows"],
                "MB": r["file_mb"], "miss_req": r.get("missing_req", 0), "crp_req": r.get("corrupt_req", 0),
                "removed": r["removed_bad_rows"], "inverted": r["inverted_quotes"],
                "spike": r["spike_removed"], "med_price": round(r["median_price"], 5),
                "spr_pip": round(r["median_spread_pips"], 2), "spr_bps": round(r["median_spread_bps"], 2),
                "zero_vol%": round(r["zero_volume_ratio"] * 100, 2), "wkend_dead": r["weekend_dead_bars_found"],
                "NaN": r["nan_count"]} for r in reports])
            print("\n" + tab.to_string(index=False))
        print(f"\nMerge süresi: {(time.time() - t0):.1f}s | rapor: {OUT_DIR}/quality_report.json")
        if failures:
            raise RuntimeError(f"Merge başarısız pariteler: {failures}")
        return reports

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    print(f"[Ortam] {ENV_NAME} | OUT_DIR={OUT_DIR} | WORK_DIR={WORK_DIR}", flush=True)
    print(
        f"Aralık: {START_DATE} -> {END_DATE} | {len(PAIRS)} parite ({PAIRS if len(PAIRS) <= 5 else f'N={len(PAIRS)}'}) | "
        f"WORKERS={N_WORKERS} RPS={START_RPS} [{MIN_RPS}..{MAX_RPS}] | "
        f"RAW_ONLY={args.raw_only} | TEST_MODE={TEST_MODE} | DROP_DEAD_WEEKEND={DROP_DEAD_WEEKEND} | HF={hf_repo or 'OFF'}",
        flush=True,
    )

    if STARTUP_PROBE:
        startup_probe()

    total = 0
    for pair in PAIRS:
        if (not args.raw_only) and (not FORCE_REBUILD) and os.path.exists(os.path.join(OUT_DIR, f"{pair}.parquet")) \
                and os.path.exists(os.path.join(REPORT_DIR, f"{pair}.json")):
            continue
        for y, s, e in year_spans():
            if not os.path.exists(ck_base(pair, y, e) + ".json"):
                total += sum(1 for _ in days_in(s, e))
    ctx = dict(done=0, total=max(total, 1), t0=time.time())
    rate_ctrl = RateController()

    if args.raw_only:
        sy = args.start_year if args.start_year is not None else START_DATE.year
        ey = args.end_year if args.end_year is not None else END_DATE.year
        shard_reports, failures = [], {}
        with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
            for pair in PAIRS:
                try:
                    shard_reports.append(run_raw_shard(ex, pair, sy, ey, ctx, rate_ctrl))
                except Exception as exc:
                    failures[pair] = repr(exc)
                    print(f"[{pair}] SHARD HATA: {exc!r}", flush=True)
                    traceback.print_exc()
                gc.collect()
        if failures:
            raise RuntimeError(f"Başarısız dilim pariteleri: {failures}")
        return shard_reports

    reports, failures = [], {}
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        for pair in PAIRS:
            try:
                rep = run_pair(ex, pair, ctx, rate_ctrl, hf_repo=hf_repo)
                if rep is not None:
                    reports.append(rep)
            except Exception as exc:
                failures[pair] = repr(exc)
                print(f"[{pair}] HATA: {exc!r}", flush=True)
                traceback.print_exc()
            gc.collect()

    qr = dict(generated_utc=datetime.now(timezone.utc).isoformat(), start=str(START_DATE), end=str(END_DATE),
              pairs=reports, failures=failures)
    with open(os.path.join(OUT_DIR, "quality_report.json"), "w") as f:
        json.dump(qr, f, indent=1)

    if reports:
        tab = pd.DataFrame([{
            "pair": r["pair"], "start_utc": r["start_utc"][:16], "end_utc": r["end_utc"][:16], "rows": r["rows"],
            "MB": r["file_mb"], "miss_req": r.get("missing_req", 0), "crp_req": r.get("corrupt_req", 0),
            "removed": r["removed_bad_rows"], "inverted": r["inverted_quotes"],
            "spike": r["spike_removed"], "med_price": round(r["median_price"], 5),
            "spr_pip": round(r["median_spread_pips"], 2), "spr_bps": round(r["median_spread_bps"], 2),
            "zero_vol%": round(r["zero_volume_ratio"] * 100, 2), "wkend_dead": r["weekend_dead_bars_found"],
            "NaN": r["nan_count"]} for r in reports])
        print("\n" + tab.to_string(index=False))
    print(f"\nToplam süre: {(time.time() - ctx['t0']) / 60:.1f} dk | rapor: {OUT_DIR}/quality_report.json")
    if failures:
        raise RuntimeError(f"Başarısız pariteler (tekrar çalıştır, resume eder): {failures}")
    return reports


if __name__ == "__main__":
    main()
