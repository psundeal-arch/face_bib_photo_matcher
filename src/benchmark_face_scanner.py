#!/usr/bin/env python3
"""Benchmark face scanning: per-image configs, or whole-pool throughput.

`--parallel-sweep` measures what a real scan does -- several worker threads,
each with its own models -- across worker counts and per-model thread counts.
The scan was parallel long before anyone measured it: 3 workers on an 8-core
box, with onnxruntime defaulting to one thread per core inside each model,
asked for 24 compute threads.
"""

from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from face_scanner import (
    DEFAULT_INSIGHTFACE_MODEL_NAME,
    DEFAULT_INSIGHTFACE_PROVIDER,
    create_insightface_app,
    set_intra_op_threads,
    is_cv2_available,
    is_insightface_available,
    is_rapidocr_available,
    process_image,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".heic", ".heif"}


@dataclass
class ScanConfig:
    label: str
    provider: str
    model_name: str
    det_size: int
    enable_bib_ocr: bool


@dataclass
class BenchmarkResult:
    label: str
    provider: str
    model_name: str
    det_size: int
    enable_bib_ocr: bool
    images: int
    repeats: int
    app_init_seconds: Optional[float]
    total_seconds_avg: Optional[float]
    total_seconds_min: Optional[float]
    total_seconds_max: Optional[float]
    per_image_ms_avg: Optional[float]
    faces_avg: Optional[float]
    errors_avg: Optional[float]
    status: str
    error: str


def parse_bool_text(value: str) -> bool:
    value = value.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def parse_config_item(text: str) -> ScanConfig:
    # Format: label|provider|model|det_size|bib_ocr
    parts = [p.strip() for p in text.split("|")]
    if len(parts) != 5:
        raise ValueError(
            "Config must have 5 pipe-separated fields: label|provider|model|det_size|bib_ocr"
        )
    label, provider, model_name, det_size_raw, bib_ocr_raw = parts
    det_size = int(det_size_raw)
    bib_ocr = parse_bool_text(bib_ocr_raw)
    return ScanConfig(
        label=label,
        provider=provider,
        model_name=model_name,
        det_size=det_size,
        enable_bib_ocr=bib_ocr,
    )


def discover_images(paths: Iterable[str], recursive: bool) -> List[Path]:
    out: List[Path] = []
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input path not found: {p}")
        if p.is_file():
            if p.suffix.lower() in IMAGE_SUFFIXES:
                out.append(p)
            continue
        walker = p.rglob("*") if recursive else p.glob("*")
        for child in walker:
            if child.is_file() and child.suffix.lower() in IMAGE_SUFFIXES:
                out.append(child.resolve())
    unique = sorted(set(out))
    if not unique:
        raise ValueError("No image files found from input paths.")
    return unique


def default_configs() -> List[ScanConfig]:
    return [
        ScanConfig(
            label="auto-l-640-noocr",
            provider=DEFAULT_INSIGHTFACE_PROVIDER,
            model_name=DEFAULT_INSIGHTFACE_MODEL_NAME,
            det_size=640,
            enable_bib_ocr=False,
        ),
        ScanConfig(
            label="cpu-s-320-noocr",
            provider="cpu",
            model_name="buffalo_s",
            det_size=320,
            enable_bib_ocr=False,
        ),
        ScanConfig(
            label="cpu-l-320-noocr",
            provider="cpu",
            model_name=DEFAULT_INSIGHTFACE_MODEL_NAME,
            det_size=320,
            enable_bib_ocr=False,
        ),
    ]


def benchmark_one(
    cfg: ScanConfig,
    images: List[Path],
    repeats: int,
    warmup: int,
) -> BenchmarkResult:
    try:
        t0 = time.perf_counter()
        app = create_insightface_app(
            det_size=cfg.det_size,
            model_name=cfg.model_name,
            provider_mode=cfg.provider,
        )
        app_init_seconds = time.perf_counter() - t0
    except Exception as exc:
        return BenchmarkResult(
            label=cfg.label,
            provider=cfg.provider,
            model_name=cfg.model_name,
            det_size=cfg.det_size,
            enable_bib_ocr=cfg.enable_bib_ocr,
            images=len(images),
            repeats=repeats,
            app_init_seconds=None,
            total_seconds_avg=None,
            total_seconds_min=None,
            total_seconds_max=None,
            per_image_ms_avg=None,
            faces_avg=None,
            errors_avg=None,
            status="init_error",
            error=str(exc),
        )

    # warmup passes (not measured)
    for _ in range(max(0, warmup)):
        for img in images:
            process_image(img, app, enable_bib_ocr=cfg.enable_bib_ocr)

    totals: List[float] = []
    faces: List[int] = []
    errors: List[int] = []

    for _ in range(max(1, repeats)):
        started = time.perf_counter()
        face_count_total = 0
        error_count = 0
        for img in images:
            result = process_image(img, app, enable_bib_ocr=cfg.enable_bib_ocr)
            if result.get("status") == "ok":
                face_count_total += int(result.get("face_count", 0))
            else:
                error_count += 1
        elapsed = time.perf_counter() - started
        totals.append(elapsed)
        faces.append(face_count_total)
        errors.append(error_count)

    total_avg = statistics.mean(totals)
    return BenchmarkResult(
        label=cfg.label,
        provider=cfg.provider,
        model_name=cfg.model_name,
        det_size=cfg.det_size,
        enable_bib_ocr=cfg.enable_bib_ocr,
        images=len(images),
        repeats=max(1, repeats),
        app_init_seconds=app_init_seconds,
        total_seconds_avg=total_avg,
        total_seconds_min=min(totals),
        total_seconds_max=max(totals),
        per_image_ms_avg=(total_avg / len(images)) * 1000.0 if images else None,
        faces_avg=statistics.mean(faces),
        errors_avg=statistics.mean(errors),
        status="ok",
        error="",
    )


def print_results(results: List[BenchmarkResult]) -> None:
    headers = [
        "label",
        "status",
        "provider",
        "model",
        "det",
        "ocr",
        "imgs",
        "repeats",
        "init_s",
        "avg_s",
        "avg_ms/img",
        "faces_avg",
        "errors_avg",
    ]
    print(" | ".join(headers))
    print("-" * 120)
    for r in results:
        def fnum(v: Optional[float], nd: int = 3) -> str:
            return "" if v is None else f"{v:.{nd}f}"

        row = [
            r.label,
            r.status,
            r.provider,
            r.model_name,
            str(r.det_size),
            str(r.enable_bib_ocr),
            str(r.images),
            str(r.repeats),
            fnum(r.app_init_seconds),
            fnum(r.total_seconds_avg),
            fnum(r.per_image_ms_avg),
            fnum(r.faces_avg, 2),
            fnum(r.errors_avg, 2),
        ]
        print(" | ".join(row))
        if r.error:
            print(f"  error: {r.error}")


def write_csv(path: Path, results: List[BenchmarkResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "label",
                "status",
                "provider",
                "model_name",
                "det_size",
                "enable_bib_ocr",
                "images",
                "repeats",
                "app_init_seconds",
                "total_seconds_avg",
                "total_seconds_min",
                "total_seconds_max",
                "per_image_ms_avg",
                "faces_avg",
                "errors_avg",
                "error",
            ],
        )
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "label": r.label,
                    "status": r.status,
                    "provider": r.provider,
                    "model_name": r.model_name,
                    "det_size": r.det_size,
                    "enable_bib_ocr": r.enable_bib_ocr,
                    "images": r.images,
                    "repeats": r.repeats,
                    "app_init_seconds": r.app_init_seconds,
                    "total_seconds_avg": r.total_seconds_avg,
                    "total_seconds_min": r.total_seconds_min,
                    "total_seconds_max": r.total_seconds_max,
                    "per_image_ms_avg": r.per_image_ms_avg,
                    "faces_avg": r.faces_avg,
                    "errors_avg": r.errors_avg,
                    "error": r.error,
                }
            )



# --------------------------------------------------------------------------
# parallel sweep


@dataclass
class SweepResult:
    workers: int
    threads: Optional[int]
    images: int
    seconds: float
    per_minute: float
    peak_rss_mb: Optional[float]
    faces: int
    errors: int
    load_after: Optional[float]


def _rss_mb() -> Optional[float]:
    """This process's resident memory, read where the OS exposes it."""
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 1e6
    except Exception:
        try:
            import resource

            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # Linux reports kilobytes, macOS bytes.
            return peak / 1e6 if sys.platform == "darwin" else peak / 1e3
        except Exception:
            return None


class _RssSampler:
    """Peak memory while one combination runs.

    ru_maxrss is a high-water mark for the whole process, so it cannot tell a
    later combination from an earlier, heavier one; sampling can.
    """

    def __init__(self, interval: float = 0.25) -> None:
        self.interval = interval
        self.peak: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def __enter__(self) -> "_RssSampler":
        def run() -> None:
            while not self._stop.wait(self.interval):
                value = _rss_mb()
                if value is not None and (self.peak is None or value > self.peak):
                    self.peak = value

        self.peak = _rss_mb()
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)


def run_parallel_once(
    config: ScanConfig, images: List[Path], workers: int, threads: Optional[int]
) -> SweepResult:
    set_intra_op_threads(threads)
    local = threading.local()

    def worker_app() -> object:
        app = getattr(local, "app", None)
        if app is None:
            app = create_insightface_app(
                config.det_size, model_name=config.model_name, provider_mode=config.provider
            )
            local.app = app
        return app

    def scan_one(path: Path) -> Dict[str, object]:
        return process_image(path, worker_app(), config.enable_bib_ocr)

    # Warm one model first: otherwise the first combination pays for the model
    # files entering the page cache and looks slower than it is.
    create_insightface_app(
        config.det_size, model_name=config.model_name, provider_mode=config.provider
    )

    faces = errors = 0
    with _RssSampler() as sampler:
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for result in pool.map(scan_one, images):
                if result.get("status") == "ok":
                    faces += int(result.get("face_count") or 0)
                else:
                    errors += 1
        seconds = time.perf_counter() - start

    try:
        load_after = os.getloadavg()[0]
    except Exception:
        load_after = None

    return SweepResult(
        workers=workers,
        threads=threads,
        images=len(images),
        seconds=seconds,
        per_minute=len(images) / seconds * 60 if seconds else 0.0,
        peak_rss_mb=sampler.peak,
        faces=faces,
        errors=errors,
        load_after=load_after,
    )


def parse_sweep_item(text: str) -> Tuple[int, Optional[int]]:
    """`workers[xthreads]`, e.g. 3x2 or 4 (4 workers, onnxruntime's default)."""
    part = text.strip().lower().replace("*", "x")
    if "x" in part:
        workers_raw, threads_raw = part.split("x", 1)
        return int(workers_raw), int(threads_raw)
    return int(part), None


def print_sweep(results: List[SweepResult], config: ScanConfig) -> None:
    print(
        f"\nparallel sweep: {config.label} "
        f"(provider={config.provider} model={config.model_name} "
        f"det={config.det_size} bib_ocr={'on' if config.enable_bib_ocr else 'off'})"
    )
    header = f"{'workers':>7} {'threads':>8} {'photos/min':>11} {'seconds':>8} {'peak RSS':>10} {'faces':>7} {'load':>6}"
    print(header)
    print("-" * len(header))
    best = max((r.per_minute for r in results), default=0.0)
    for r in results:
        threads = str(r.threads) if r.threads else "default"
        rss = f"{r.peak_rss_mb:.0f} MB" if r.peak_rss_mb is not None else "-"
        load = f"{r.load_after:.1f}" if r.load_after is not None else "-"
        mark = "  <-- best" if best and r.per_minute == best else ""
        print(f"{r.workers:>7} {threads:>8} {r.per_minute:>11.1f} {r.seconds:>8.1f} "
              f"{rss:>10} {r.faces:>7} {load:>6}{mark}")


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark face scanning duration across multiple InsightFace configs."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Image files or directories to benchmark (directories are scanned for images).",
    )
    parser.add_argument(
        "--parallel-sweep",
        default="",
        help=(
            "Measure pool throughput instead of per-image latency. Comma-separated "
            "workers[xthreads] combinations, e.g. 1x1,3x2,4x2,3 (bare number = "
            "onnxruntime's default of one thread per core)."
        ),
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan input directories for images.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=3,
        help="Measured repeats per config (default: 3).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup repeats per config before measurement (default: 1).",
    )
    parser.add_argument(
        "--config",
        action="append",
        default=[],
        help=(
            "Config entry: label|provider|model|det_size|bib_ocr . "
            "Can be passed multiple times. If omitted, built-in defaults are used."
        ),
    )
    parser.add_argument(
        "--csv-out",
        default="",
        help="Optional output CSV path for benchmark results.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)

    if not is_cv2_available():
        print("OpenCV unavailable. Install with: pip install opencv-python")
        return 2
    if not is_insightface_available():
        print("InsightFace unavailable. Install with: pip install insightface onnxruntime")
        return 2

    images = discover_images(args.inputs, recursive=args.recursive)
    configs = [parse_config_item(c) for c in args.config] if args.config else default_configs()

    needs_ocr = any(c.enable_bib_ocr for c in configs)
    if needs_ocr and not is_rapidocr_available():
        print("At least one config enables OCR but rapidocr-onnxruntime is unavailable.")
        print("Install with: pip install rapidocr-onnxruntime")
        return 2

    if args.parallel_sweep:
        combos = [parse_sweep_item(item) for item in args.parallel_sweep.split(",") if item.strip()]
        config = configs[0]
        print(f"Sweeping {len(combos)} combination(s) over {len(images)} image(s)")
        results = [run_parallel_once(config, images, workers, threads) for workers, threads in combos]
        print_sweep(results, config)
        return 0

    print(f"Benchmarking {len(images)} image(s) across {len(configs)} config(s)")
    results = [benchmark_one(c, images, repeats=args.repeat, warmup=args.warmup) for c in configs]
    print_results(results)

    if args.csv_out:
        out = Path(args.csv_out).expanduser().resolve()
        write_csv(out, results)
        print(f"Wrote CSV: {out}")

    if any(r.status != "ok" for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
