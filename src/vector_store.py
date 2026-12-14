#!/usr/bin/env python3
"""Append-only float32 store for face embeddings, searched by matrix multiply.

Layout, beside the index database:

    embeddings.f32        raw float32, N rows x DIM, each row L2-normalized
    embeddings.meta.json  row count, dim, model name/det_size, checksum

Why a flat file instead of a column in SQLite: the vectors are 99% of the data
(2,048 bytes each) and every query does the same thing to all of them -- one
dot product per row. numpy over a memmap does that for a million faces in about
13 ms, so there is nothing an index could add, and the database stays small
enough to stay fast at everything else.

**Append-only.** `face.emb_row` in the database points at a row here, so rows
are never moved or rewritten; a re-scan appends and the old rows keep their
numbers. Rows are handed out in one contiguous block per album, which turns
"search within this album" into a slice rather than a gather.

**Crash recovery.** The scanner appends and fsyncs here *before* committing the
database rows that reference those vectors, so an interrupted scan can leave a
tail of orphan rows. The database is the authority: `truncate(rows)` cuts the
file back to the committed count.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

DEFAULT_DIM = 512
DTYPE = np.float32
ITEMSIZE = int(np.dtype(DTYPE).itemsize)

# Which rows to search: everything, a half-open [start, end) block, or an
# explicit list of row numbers.
RowSelector = Union[None, Tuple[int, int], Sequence[int], np.ndarray]


class VectorStoreError(RuntimeError):
    pass


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Rows scaled to unit length, so a dot product is a cosine similarity.

    InsightFace already hands us normed embeddings (measured: norm 1.0 across
    every scanned face), but a caller passing raw ones would otherwise make
    every score meaningless, and normalizing twice costs nothing.
    """
    arr = np.ascontiguousarray(vectors, dtype=DTYPE)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    # A zero vector has no direction; leave it alone rather than divide by zero.
    norms[norms == 0] = 1.0
    return arr / norms


class VectorStore:
    def __init__(self, path: Union[str, Path], dim: int = DEFAULT_DIM) -> None:
        self.path = Path(path)
        self.meta_path = self.path.with_suffix(self.path.suffix + ".meta.json")
        self.dim = int(dim)
        self._row_bytes = self.dim * ITEMSIZE
        self._lock = threading.Lock()
        self._mmap: Optional[np.memmap] = None
        self._mmap_rows = -1

    # ---- size -------------------------------------------------------------

    @property
    def rows(self) -> int:
        """Rows actually on disk. The file length is the truth, not the meta."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return 0
        if size % self._row_bytes:
            raise VectorStoreError(
                f"{self.path} is {size} bytes, not a whole number of {self.dim}-d rows"
            )
        return size // self._row_bytes

    def __len__(self) -> int:
        return self.rows

    # ---- write ------------------------------------------------------------

    def append(self, vectors: np.ndarray) -> Tuple[int, int]:
        """Append rows; return the half-open [start, end) range they landed in."""
        arr = l2_normalize(vectors)
        if arr.shape[1] != self.dim:
            raise VectorStoreError(f"expected {self.dim}-d vectors, got {arr.shape[1]}-d")

        with self._lock:
            start = self.rows
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab") as fh:
                fh.write(arr.tobytes(order="C"))
                fh.flush()
                # The database rows that point here are committed after this
                # returns, so the bytes must be on disk first.
                os.fsync(fh.fileno())
            self._invalidate()
            end = start + arr.shape[0]
        self._write_meta(end)
        return start, end

    def truncate(self, rows: int) -> int:
        """Cut the file back to `rows` (crash recovery). Returns rows dropped."""
        with self._lock:
            current = self.rows
            if rows > current:
                raise VectorStoreError(f"cannot grow by truncating: {rows} > {current}")
            if rows == current:
                return 0
            with open(self.path, "r+b") as fh:
                fh.truncate(rows * self._row_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            self._invalidate()
        self._write_meta(rows)
        return current - rows

    # ---- read -------------------------------------------------------------

    def _memmap(self) -> Optional[np.memmap]:
        rows = self.rows
        if rows == 0:
            return None
        if self._mmap is None or self._mmap_rows != rows:
            self._mmap = np.memmap(self.path, dtype=DTYPE, mode="r", shape=(rows, self.dim))
            self._mmap_rows = rows
        return self._mmap

    def _invalidate(self) -> None:
        self._mmap = None
        self._mmap_rows = -1

    def read(self, rows: Union[int, Iterable[int]]) -> np.ndarray:
        """The vectors at these row numbers, as a fresh array."""
        mm = self._memmap()
        if mm is None:
            raise VectorStoreError("vector store is empty")
        if isinstance(rows, (int, np.integer)):
            return np.array(mm[int(rows)], dtype=DTYPE)
        idx = np.asarray(list(rows), dtype=np.int64)
        return np.array(mm[idx], dtype=DTYPE)

    def search(
        self,
        query: np.ndarray,
        top_k: int = 50,
        rows: RowSelector = None,
        min_score: Optional[float] = None,
    ) -> List[Tuple[int, float]]:
        """Rows most similar to `query`, as (row, cosine) sorted best first.

        `query` may be one vector or several -- several are averaged into a
        centroid first, which is how a visitor's handful of selfies becomes one
        robust query.
        """
        mm = self._memmap()
        if mm is None:
            return []

        q = l2_normalize(query)
        if q.shape[1] != self.dim:
            raise VectorStoreError(f"expected a {self.dim}-d query, got {q.shape[1]}-d")
        if q.shape[0] > 1:
            q = l2_normalize(q.mean(axis=0))
        q = q[0]

        block, offset = self._select(mm, rows)
        if block.shape[0] == 0:
            return []

        scores = block @ q
        k = min(int(top_k), scores.shape[0])
        if k <= 0:
            return []
        # argpartition first: sorting a million scores to take 50 is wasteful.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]

        out: List[Tuple[int, float]] = []
        for i in top:
            score = float(scores[i])
            if min_score is not None and score < min_score:
                break
            out.append((int(offset[i]) if offset is not None else int(i), score))
        return out

    def search_above(
        self,
        query: np.ndarray,
        min_score: float,
        rows: RowSelector = None,
        limit: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Every row at or above `min_score`, best first.

        `search` answers "the best k"; a gallery lookup wants "everyone who
        could be this person", which is a threshold, not a count. Scoring is
        the same matrix multiply -- only the selection differs.

        `limit` caps a pathological query (a blurred face can sit near many
        others) at a fixed amount of work rather than an unbounded list.
        """
        mm = self._memmap()
        if mm is None:
            return []

        q = l2_normalize(query)
        if q.shape[1] != self.dim:
            raise VectorStoreError(f"expected a {self.dim}-d query, got {q.shape[1]}-d")
        if q.shape[0] > 1:
            q = l2_normalize(q.mean(axis=0))
        q = q[0]

        block, offset = self._select(mm, rows)
        if block.shape[0] == 0:
            return []

        scores = block @ q
        hits = np.nonzero(scores >= float(min_score))[0]
        if hits.size == 0:
            return []
        hits = hits[np.argsort(-scores[hits])]
        if limit is not None and hits.size > int(limit):
            hits = hits[: int(limit)]
        return [
            (int(offset[i]) if offset is not None else int(i), float(scores[i]))
            for i in hits
        ]

    def _select(
        self, mm: np.memmap, rows: RowSelector
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """The rows to score, plus how to map their positions back to row ids."""
        if rows is None:
            return mm, None
        if isinstance(rows, tuple) and len(rows) == 2:
            start, end = int(rows[0]), int(rows[1])
            start = max(0, start)
            end = min(mm.shape[0], end)
            if end <= start:
                return mm[0:0], np.empty(0, dtype=np.int64)
            # A contiguous block is a view: no copy, whatever its size.
            return mm[start:end], np.arange(start, end, dtype=np.int64)
        idx = np.asarray(list(rows), dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < mm.shape[0])]
        return mm[idx], idx

    # ---- metadata ---------------------------------------------------------

    def meta(self) -> Dict[str, Any]:
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def set_model(self, model_name: str, det_size: Optional[int] = None) -> None:
        """Pin which model produced these vectors.

        Embeddings from two different models are not comparable, so anything
        that mixes stores (a merge, a model upgrade) has to be able to check.
        """
        meta = self.meta()
        existing = meta.get("model_name")
        if existing and existing != model_name and self.rows:
            raise VectorStoreError(
                f"{self.path} holds {self.rows} rows from {existing!r}; "
                f"refusing to mix in {model_name!r}"
            )
        meta["model_name"] = model_name
        if det_size is not None:
            meta["det_size"] = int(det_size)
        self._save_meta(meta)

    def _write_meta(self, rows: int) -> None:
        meta = self.meta()
        meta.update({"rows": int(rows), "dim": self.dim, "dtype": "float32"})
        self._save_meta(meta)

    def _save_meta(self, meta: Dict[str, Any]) -> None:
        meta.setdefault("rows", self.rows)
        meta.setdefault("dim", self.dim)
        meta.setdefault("dtype", "float32")
        tmp = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
        tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(self.meta_path)

    def verify(self) -> Dict[str, Any]:
        """What the file says versus what the metadata claims."""
        rows = self.rows
        meta = self.meta()
        return {
            "path": str(self.path),
            "rows": rows,
            "meta_rows": meta.get("rows"),
            "dim": self.dim,
            "model_name": meta.get("model_name"),
            "bytes": rows * self._row_bytes,
            "consistent": meta.get("rows") in (None, rows),
        }
