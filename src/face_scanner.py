"""Face scanning utilities for InsightFace + optional bib OCR.

Extracted from shared_album_downloader.py to keep scanning logic modular and testable.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import cv2
except Exception:  # pragma: no cover - runtime dependency guard
    cv2 = None

import numpy as np

import face_quality
from image_io import decode_image_bgr, heif_available, load_image_bgr  # noqa: F401

try:
    from rapidocr_onnxruntime import RapidOCR
except Exception:  # pragma: no cover - runtime dependency guard
    RapidOCR = None

try:
    from PIL import Image
except Exception:  # pragma: no cover - runtime dependency guard
    Image = None

try:
    import pillow_heif  # type: ignore
except Exception:  # pragma: no cover - runtime dependency guard
    pillow_heif = None

try:
    from insightface.app import FaceAnalysis
except Exception:  # pragma: no cover - runtime dependency guard
    FaceAnalysis = None

# An optional leading letter: relay bibs are team letter + runner number (A04,
# E02). Digits alone turned A02, B02 and E02 into the same "02".
BIB_RE = re.compile(r"\b[A-Za-z]?\d{2,5}\b")
DEFAULT_INSIGHTFACE_MODEL_NAME = "buffalo_l"
DEFAULT_INSIGHTFACE_PROVIDER = "auto"
DEFAULT_OCR_MIN_SCORE = 0.45
# Grayscale, NOT a binarization. Otsu splits dark clothing from the bright bib,
# which puts the bib's white background and its digits on the same side of the
# threshold — the number is flattened away and nothing is read. Measured over 148
# faces: gray alone found 25 bibs otsu missed, otsu found 1 gray missed.
DEFAULT_OCR_VARIANT_NAMES = ["gray"]
# Torso crop half-widths, as a multiple of face width on each side. The tight
# crop keeps a neighbour's bib out; the wider one recovers a number the tight
# crop clips (bib 224 read as "22" at score 1.00).
TORSO_WIDTH_SCALES = (0.5, 1.0)
_OCR_TLS = threading.local()
HEIC_SUFFIXES = {".heic", ".heif"}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    return value in {"1", "true", "yes", "y", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except Exception:
        return default


def _load_ocr_variant_names() -> List[str]:
    raw = os.environ.get("OCR_VARIANTS")
    if not raw:
        return list(DEFAULT_OCR_VARIANT_NAMES)
    names: List[str] = []
    for part in raw.split(","):
        part = part.strip().lower()
        if part:
            names.append(part)
    return names or list(DEFAULT_OCR_VARIANT_NAMES)


OCR_MIN_SCORE = _env_float("OCR_MIN_SCORE", DEFAULT_OCR_MIN_SCORE)
OCR_VARIANT_NAMES = _load_ocr_variant_names()
OCR_ENABLE_GLOBAL_PASS = _env_bool("OCR_ENABLE_GLOBAL_PASS", True)


def configure_ocr_runtime(
    *,
    min_score: Optional[float] = None,
    variant_names: Optional[Sequence[str]] = None,
    enable_global_pass: Optional[bool] = None,
) -> None:
    """Update OCR runtime settings for current process.

    This allows config-driven runtime behavior without relying on import-time env vars.
    """
    global OCR_MIN_SCORE, OCR_VARIANT_NAMES, OCR_ENABLE_GLOBAL_PASS
    if min_score is not None:
        OCR_MIN_SCORE = float(min_score)
    if variant_names is not None:
        cleaned = [str(v).strip().lower() for v in variant_names if str(v).strip()]
        OCR_VARIANT_NAMES = cleaned or list(DEFAULT_OCR_VARIANT_NAMES)
    if enable_global_pass is not None:
        OCR_ENABLE_GLOBAL_PASS = bool(enable_global_pass)


def get_ocr_runtime_config() -> Dict[str, object]:
    return {
        "ocr_backend": "rapidocr_onnxruntime",
        "ocr_min_score": OCR_MIN_SCORE,
        "ocr_variants": list(OCR_VARIANT_NAMES),
        "ocr_enable_global_pass": OCR_ENABLE_GLOBAL_PASS,
    }


def is_cv2_available() -> bool:
    return cv2 is not None


def is_rapidocr_available() -> bool:
    return RapidOCR is not None


def is_insightface_available() -> bool:
    return FaceAnalysis is not None


_INTRA_OP_THREADS: Optional[int] = None
_SESSION_PATCH_LOCK = threading.Lock()


def set_intra_op_threads(threads: Optional[int]) -> None:
    """How many threads each model may use inside one inference.

    onnxruntime defaults to one per core, and a scan runs several workers each
    with their own models: 3 workers on an 8-core box asked for 24 compute
    threads. Models and OCR engines built after this call use the new value.
    """
    global _INTRA_OP_THREADS
    _INTRA_OP_THREADS = int(threads) if threads and int(threads) > 0 else None


def get_intra_op_threads() -> Optional[int]:
    return _INTRA_OP_THREADS


@contextmanager
def _session_options(threads: Optional[int]):
    """Make onnxruntime sessions honour `threads` while this block runs.

    insightface builds its sessions itself and passes no session options
    through, so the option is injected where the session is constructed. The
    lock is because scan workers build their models concurrently, and the patch
    is global while it is installed.
    """
    if not threads:
        yield
        return
    try:
        import onnxruntime as ort
    except Exception:
        yield
        return

    with _SESSION_PATCH_LOCK:
        original = ort.InferenceSession.__init__

        def with_threads(self, path_or_bytes, sess_options=None, providers=None, **kwargs):
            if sess_options is None:
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = int(threads)
            return original(self, path_or_bytes, sess_options=sess_options,
                            providers=providers, **kwargs)

        ort.InferenceSession.__init__ = with_threads
        try:
            yield
        finally:
            ort.InferenceSession.__init__ = original


def _get_ocr_engine() -> Optional[Any]:
    if RapidOCR is None:
        return None
    engine = getattr(_OCR_TLS, "engine", None)
    if engine is not None:
        return engine
    options = {}
    if _INTRA_OP_THREADS:
        # RapidOCR takes this directly; its three models would otherwise each
        # open a thread pool the size of the machine.
        options = {"intra_op_num_threads": int(_INTRA_OP_THREADS)}
    _OCR_TLS.engine = RapidOCR(**options)
    return _OCR_TLS.engine


def _encoding_hash(encoding: np.ndarray) -> str:
    rounded = np.round(encoding.astype(np.float32), 4)
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def _torso_box(
    img_shape: Tuple[int, ...],
    bbox: Tuple[int, int, int, int],
    width_scale: float = 0.5,
    height_scale: float = 3.2,
) -> Optional[Tuple[int, int, int, int]]:
    """(x1, y1, x2, y2) of the torso crop below a face, or None if it is empty."""
    top, right, bottom, left = bbox
    h, w = img_shape[:2]
    face_w = max(1, right - left)
    face_h = max(1, bottom - top)

    x1 = max(0, int(left - face_w * width_scale))
    x2 = min(w, int(right + face_w * width_scale))
    y1 = min(h, bottom)
    y2 = min(h, bottom + int(face_h * height_scale))

    if y2 <= y1 or x2 <= x1:
        return None
    return x1, y1, x2, y2


def _crop_torso_region(
    img: np.ndarray,
    bbox: Tuple[int, int, int, int],
    width_scale: float = 0.5,
    height_scale: float = 3.2,
) -> Optional[np.ndarray]:
    box = _torso_box(img.shape, bbox, width_scale, height_scale)
    if box is None:
        return None
    x1, y1, x2, y2 = box
    return img[y1:y2, x1:x2]


def _drop_truncated_reads(reads: Dict[str, float]) -> Dict[str, float]:
    """Discard a number that is only the start of another number read here.

    A crop that clips the bib produces a confident wrong answer: bib 224 cut off
    at the crop edge reads "22" at score 1.00, and relay bib A04 missing its
    team letter reads "04". Reading a wider crop as well surfaces both, and the
    longer one is the real number.
    """
    out = dict(reads)
    for short in list(out):
        for long in reads:
            if long == short:
                continue
            clipped_end = long.startswith(short)
            # "04" read off bib A04 with the team letter cut off
            clipped_letter = long[0].isalpha() and long[1:] == short
            if clipped_end or clipped_letter:
                del out[short]
                break
    return out


def _load_image_bgr(image_path: Path) -> Optional[np.ndarray]:
    """Kept for callers that predate image_io; decoding happens there now."""
    return load_image_bgr(image_path)


def _extract_rapidocr_lines(raw_result: Any) -> List[Any]:
    if raw_result is None:
        return []
    if isinstance(raw_result, tuple):
        if not raw_result:
            return []
        candidate = raw_result[0]
    else:
        candidate = raw_result
    return candidate if isinstance(candidate, list) else []


def _extract_text_score(item: Any) -> Tuple[Optional[str], float]:
    if isinstance(item, dict):
        text = item.get("text")
        score = item.get("score", item.get("confidence", 1.0))
        if isinstance(text, str):
            try:
                return text, float(score)
            except Exception:
                return text, 1.0
        return None, 0.0

    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return None, 0.0

    second = item[1]
    if isinstance(second, (list, tuple)):
        if not second:
            return None, 0.0
        text = str(second[0])
        score_raw = second[1] if len(second) > 1 else 1.0
        try:
            return text, float(score_raw)
        except Exception:
            return text, 1.0

    if isinstance(second, str):
        text = second
        score_raw = item[2] if len(item) > 2 else 1.0
        try:
            return text, float(score_raw)
        except Exception:
            return text, 1.0
    return None, 0.0


_LABEL_CLEAN_RE = re.compile(r"[^A-Z0-9-]")


def _line_box(item: Any) -> Optional[Tuple[float, float, float, float]]:
    """(x0, y0, x1, y1) of a RapidOCR line, whose first element is its 4 corners."""
    if not isinstance(item, (list, tuple)) or not item or not isinstance(item[0], (list, tuple)):
        return None
    try:
        xs = [float(pt[0]) for pt in item[0]]
        ys = [float(pt[1]) for pt in item[0]]
    except Exception:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _label_below(
    box: Optional[Tuple[float, float, float, float]],
    lines: Sequence[Tuple[str, float, Optional[Tuple[float, float, float, float]]]],
) -> Optional[str]:
    """The text printed directly under a bib number, e.g. a relay's division.

    The 8hr Relay reuses team letters across divisions (a MASTER and an OPEN
    runner can both be B03), so the word under the number is part of who the
    runner is. Kept raw here; a race maps it to a division when indexing.
    """
    if box is None:
        return None
    x0, _y0, x1, y1 = box
    height = max(1.0, box[3] - box[1])
    centre = (x0 + x1) / 2
    best: Optional[Tuple[float, str]] = None
    for text, _score, other in lines:
        if other is None or other is box or BIB_RE.fullmatch(text.strip()):
            continue
        ox0, oy0, ox1, _oy1 = other
        if oy0 < y1 - height * 0.3 or oy0 > y1 + height * 1.6:
            continue
        if ox1 < centre - height * 2.5 or ox0 > centre + height * 2.5:
            continue
        gap = oy0 - y1
        if best is None or gap < best[0]:
            best = (gap, text)
    if best is None:
        return None
    return _LABEL_CLEAN_RE.sub("", best[1].upper()) or None


def _ocr_bib_candidates(image_bgr: np.ndarray, min_score: float = OCR_MIN_SCORE) -> Dict[str, float]:
    return {number: read["confidence"] for number, read in _ocr_bib_reads(image_bgr, min_score).items()}


def _ocr_bib_reads(image_bgr: np.ndarray, min_score: float = OCR_MIN_SCORE) -> Dict[str, Dict[str, Any]]:
    """Bib numbers in an image, each with its score, x centre and label below."""
    engine = _get_ocr_engine()
    if engine is None:
        return {}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    th1 = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 7
    )
    th2 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    variant_map = {
        "gray": gray,
        "adaptive": th1,
        "otsu": th2,
        "inv_adaptive": 255 - th1,
        "inv_otsu": 255 - th2,
    }
    variants = [variant_map[name] for name in OCR_VARIANT_NAMES if name in variant_map]
    if not variants:
        variants = [gray, th2]

    out: Dict[str, Dict[str, Any]] = {}
    for var in variants:
        lines = []
        for line in _extract_rapidocr_lines(engine(var)):
            text, score = _extract_text_score(line)
            if text:
                lines.append((text, score, _line_box(line)))
        for text, score, box in lines:
            if score < min_score:
                continue
            for match in BIB_RE.findall(text):
                match = match.upper()
                label = _label_below(box, lines)
                seen = out.get(match)
                if seen is not None and score <= seen["confidence"]:
                    if seen["label"] is None and label:
                        seen["label"] = label
                    continue
                out[match] = {
                    "confidence": score,
                    "label": label or (seen["label"] if seen else None),
                    "cx": (box[0] + box[2]) / 2 if box else None,
                }
    return out


def _assign_face_id(
    embedding: np.ndarray,
    known_embeddings: List[np.ndarray],
    threshold: float,
) -> Tuple[str, int]:
    if not known_embeddings:
        known_embeddings.append(embedding)
        return "face_0001", 0

    distances = np.linalg.norm(np.vstack(known_embeddings) - embedding, axis=1)
    best_idx = int(np.argmin(distances))
    best_dist = float(distances[best_idx])
    if best_dist <= threshold:
        return f"face_{best_idx + 1:04d}", best_idx

    known_embeddings.append(embedding)
    new_idx = len(known_embeddings) - 1
    return f"face_{new_idx + 1:04d}", new_idx


def create_insightface_app(
    det_size: int,
    model_name: str = DEFAULT_INSIGHTFACE_MODEL_NAME,
    provider_mode: str = DEFAULT_INSIGHTFACE_PROVIDER,
) -> object:
    if FaceAnalysis is None:
        raise RuntimeError(
            "InsightFace is not installed. Install with: pip install insightface onnxruntime"
        )

    provider_mode = (provider_mode or DEFAULT_INSIGHTFACE_PROVIDER).strip().lower()
    providers = None
    if provider_mode == "cpu":
        providers = ["CPUExecutionProvider"]
    elif provider_mode == "coreml":
        if sys.platform == "darwin":
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        else:
            print("coreml provider requested on non-macOS; falling back to CPUExecutionProvider")
            providers = ["CPUExecutionProvider"]
    elif provider_mode == "auto":
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"] if sys.platform == "darwin" else None
    else:
        raise ValueError(f"Unsupported insightface provider mode: {provider_mode}")

    with _session_options(_INTRA_OP_THREADS):
        # buffalo_l ships five models; we read boxes, scores and embeddings, so
        # the landmark and gender/age models are weight and startup time spent
        # on nothing. The recognition model is untouched, so embeddings -- and
        # the face hashes derived from them -- do not change.
        app = FaceAnalysis(
            name=model_name, providers=providers, allowed_modules=["detection", "recognition"]
        )
        if providers is None:
            try:
                app.prepare(ctx_id=0, det_size=(det_size, det_size))
            except Exception:
                app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        else:
            app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    return app


def _error_result(name: str, error: str) -> Dict[str, object]:
    return {
        "file": name,
        "status": "error",
        "error": error,
        "face_count": 0,
        "faces": [],
        "bib_numbers": [],
    }


def process_image(
    image_path: Path,
    face_app: object,
    enable_bib_ocr: bool,
    max_long_edge: Optional[int] = None,
) -> Dict[str, object]:
    """Scan one image file."""
    if cv2 is None:
        return _error_result(str(image_path), "OpenCV unavailable")

    bgr = load_image_bgr(image_path, max_long_edge)
    if bgr is None:
        err = "Failed to read image"
        if image_path.suffix.lower() in HEIC_SUFFIXES and not heif_available():
            err = "Failed to read HEIC/HEIF image (install pillow-heif)"
        return _error_result(str(image_path), err)

    return process_image_bgr(bgr, face_app, enable_bib_ocr, name=str(image_path))


def process_image_bgr(
    bgr: "np.ndarray",
    face_app: object,
    enable_bib_ocr: bool,
    name: str = "",
) -> Dict[str, object]:
    """Scan an image already in memory.

    Photos fetched from an API arrive as bytes, and writing them to a file
    only to read them back costs a round trip through the disk.
    """
    if cv2 is None:
        return _error_result(name, "OpenCV unavailable")
    if bgr is None:
        return _error_result(name, "Failed to read image")

    image_path = name
    detected_faces = face_app.get(bgr)
    faces: List[Dict[str, object]] = []
    bib_scores: Dict[str, float] = {}

    for detected in detected_faces:
        bbox_xyxy = np.asarray(detected.bbox, dtype=np.int32)
        if bbox_xyxy.shape[0] < 4:
            continue

        left, top, right, bottom = [int(v) for v in bbox_xyxy[:4]]
        embedding_raw = getattr(detected, "normed_embedding", None)
        if embedding_raw is None:
            embedding_raw = getattr(detected, "embedding", None)
        if embedding_raw is None:
            continue
        embedding = np.asarray(embedding_raw, dtype=np.float32)

        entry: Dict[str, object] = {
            "face_hash": _encoding_hash(embedding),
            "_embedding": embedding.tolist(),
            "det_score": float(getattr(detected, "det_score", 0.0)),
            # Kept so face-crop thumbnails can be derived later without
            # re-downloading and re-detecting the photo.
            "bbox": [left, top, right, bottom],
            # How much detail this face holds. Measured here, while the
            # decoded image is in hand -- afterwards it costs a download.
            "sharpness": face_quality.sharpness_of(bgr, (left, top, right, bottom)),
        }

        if enable_bib_ocr:
            # Two crops: the tight one keeps a neighbour's bib out, the wider one
            # catches a number the tight crop clips (see _drop_truncated_reads).
            face_w = max(1, right - left)
            face_cx = (left + right) / 2
            local: Dict[str, Dict[str, Any]] = {}
            for width_scale in TORSO_WIDTH_SCALES:
                crop_box = _torso_box(bgr.shape, (top, right, bottom, left), width_scale=width_scale)
                if crop_box is None:
                    continue
                x1, y1, x2, y2 = crop_box
                for num, read in _ocr_bib_reads(bgr[y1:y2, x1:x2]).items():
                    seen = local.get(num)
                    label = read["label"] or (seen or {}).get("label")
                    if seen is None or read["confidence"] > seen["confidence"]:
                        # Where the bib sits across the body, in face widths from the
                        # face centre: a neighbour's bib reads well off to one side.
                        dx = None if read["cx"] is None else round((x1 + read["cx"] - face_cx) / face_w, 2)
                        local[num] = {"confidence": read["confidence"], "label": label, "dx": dx}
                    elif label:
                        seen["label"] = label
            kept = _drop_truncated_reads({num: r["confidence"] for num, r in local.items()})

            face_bibs: List[Dict[str, object]] = []
            if kept:
                for num, conf in kept.items():
                    if conf > bib_scores.get(num, -1.0):
                        bib_scores[num] = conf
                    item: Dict[str, object] = {"number": num, "confidence": round(conf, 2)}
                    if local[num]["label"]:
                        item["label"] = local[num]["label"]
                    if local[num]["dx"] is not None:
                        item["dx"] = local[num]["dx"]
                    face_bibs.append(item)
            entry["bib_numbers_near_face"] = sorted(
                face_bibs,
                key=lambda x: (-float(x["confidence"]), str(x["number"])),
            )

        faces.append(entry)

    if enable_bib_ocr and OCR_ENABLE_GLOBAL_PASS:
        global_scores = _ocr_bib_candidates(bgr)
        for num, conf in global_scores.items():
            if conf > bib_scores.get(num, -1.0):
                bib_scores[num] = conf

    bib_numbers = [
        {"number": n, "confidence": round(c, 2)}
        for n, c in sorted(bib_scores.items(), key=lambda item: (-item[1], item[0]))
    ]

    return {
        "file": image_path,
        "status": "ok",
        "face_count": len(faces),
        "faces": faces,
        "bib_numbers": bib_numbers,
        # Face bboxes above are in this image's pixel space.
        "width": int(bgr.shape[1]),
        "height": int(bgr.shape[0]),
    }


def assign_face_ids_in_place(image_results: Sequence[Dict[str, object]], face_threshold: float) -> None:
    known_embeddings: List[np.ndarray] = []

    for image in image_results:
        if image.get("status") != "ok":
            continue
        faces = image.get("faces", [])
        if not isinstance(faces, list):
            continue

        for face in faces:
            if not isinstance(face, dict):
                continue
            embedding_raw = face.pop("_embedding", None)
            if embedding_raw is None:
                continue
            embedding = np.asarray(embedding_raw, dtype=np.float32)
            face_id, _ = _assign_face_id(embedding, known_embeddings, threshold=face_threshold)
            face["face_id"] = face_id
            face["embedding"] = [round(float(v), 6) for v in embedding]


def build_face_index(images: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    index: Dict[str, Dict[str, object]] = {}
    for image in images:
        if image.get("status") != "ok":
            continue
        for face in image.get("faces", []):
            if not isinstance(face, dict):
                continue
            face_id = face.get("face_id")
            face_hash = face.get("face_hash")
            if not isinstance(face_id, str) or not isinstance(face_hash, str):
                continue

            info = index.setdefault(face_id, {"samples": 0, "face_hashes": {}})
            info["samples"] += 1
            hashes = info["face_hashes"]
            hashes[face_hash] = int(hashes.get(face_hash, 0)) + 1

    return index
