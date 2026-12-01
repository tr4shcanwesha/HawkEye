"""Persistent video metadata and FAISS-backed image embeddings."""

import json
import hashlib
import logging
import re
import shutil
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

import faiss
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
CROPS_DIR = DATA_DIR / "crops"
DATABASE_DIR = ROOT_DIR / "database"
VECTOR_STORE_DIR = ROOT_DIR / "vector_store"
DATABASE_PATH = DATABASE_DIR / "hawkeye.sqlite3"
INDEX_PATH = VECTOR_STORE_DIR / "people.faiss"
EMBEDDING_DIMENSION = 512
LOGGER = logging.getLogger(__name__)


@contextmanager
def _connect() -> Generator[sqlite3.Connection, None, None]:
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_storage() -> None:
    """Create persistent data directories and initialize the metadata database."""
    for directory in (
        UPLOADS_DIR,
        PROCESSED_DIR,
        CROPS_DIR,
        DATABASE_DIR,
        VECTOR_STORE_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS videos (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                upload_path TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                status TEXT NOT NULL,
                duration REAL,
                frame_count INTEGER,
                processed_path TEXT,
                error TEXT,
                class_ids TEXT NOT NULL DEFAULT '[0,1,2,3,5,7,9,11]'
            );
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id TEXT NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
                timestamp REAL NOT NULL,
                frame_number INTEGER NOT NULL,
                track_id INTEGER,
                bbox TEXT NOT NULL,
                crop_path TEXT NOT NULL,
                embedding BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS detections_video_time
                ON detections(video_id, timestamp);
            """
        )
        columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(videos)")
        }
        if "class_ids" not in columns:
            connection.execute(
                """
                ALTER TABLE videos
                ADD COLUMN class_ids TEXT NOT NULL DEFAULT '[0,1,2,3,5,7,9,11]'
                """
            )
            connection.execute(
                "UPDATE videos SET class_ids = '[0]' WHERE status = 'complete'"
            )

    _load_or_rebuild_index()


def _load_or_rebuild_index() -> faiss.IndexIDMap2:
    with _connect() as connection:
        count = connection.execute("SELECT COUNT(*) FROM detections").fetchone()[0]

    if INDEX_PATH.exists():
        try:
            index = faiss.read_index(str(INDEX_PATH))
            if index.ntotal == count and isinstance(index, faiss.IndexIDMap2):
                return index
        except (OSError, RuntimeError):
            LOGGER.warning("Could not read the FAISS index; rebuilding it from SQLite.")
    return _rebuild_index()


def _rebuild_index() -> faiss.IndexIDMap2:
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(EMBEDDING_DIMENSION))
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id, embedding FROM detections ORDER BY id"
        ).fetchall()
    if rows:
        ids = np.asarray([row["id"] for row in rows], dtype=np.int64)
        vectors = np.stack(
            [
                np.frombuffer(row["embedding"], dtype=np.float32)
                for row in rows
            ]
        )
        if vectors.shape[1] != EMBEDDING_DIMENSION:
            raise ValueError(
                f"Stored embeddings must have {EMBEDDING_DIMENSION} dimensions."
            )
        index.add_with_ids(vectors, ids)
    faiss.write_index(index, str(INDEX_PATH))
    return index


def save_upload(filename: str, content: bytes) -> dict[str, Any]:
    """Persist an uploaded video and register it, reusing identical uploads."""
    initialize_storage()
    suffix = Path(filename).suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise ValueError("Unsupported video format. Use MP4, AVI, MOV, or MKV.")
    if not content:
        raise ValueError("The uploaded video is empty.")

    video_id = hashlib.sha256(content).hexdigest()[:16]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name).strip("._")
    safe_name = safe_name or f"video{suffix}"
    upload_path = UPLOADS_DIR / f"{video_id}_{safe_name}"
    if not upload_path.exists():
        upload_path.write_bytes(content)

    with _connect() as connection:
        connection.execute(
            """
            INSERT OR IGNORE INTO videos
                (id, filename, upload_path, uploaded_at, status)
            VALUES (?, ?, ?, ?, 'uploaded')
            """,
            (
                video_id,
                safe_name,
                str(upload_path),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        row = connection.execute(
            "SELECT * FROM videos WHERE id = ?", (video_id,)
        ).fetchone()
    video = dict(row)
    video["class_ids"] = json.loads(video["class_ids"])
    return video


def get_video(video_id: str) -> dict[str, Any] | None:
    initialize_storage()
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT v.*, COUNT(d.id) AS detection_count
            FROM videos v
            LEFT JOIN detections d ON d.video_id = v.id
            WHERE v.id = ?
            GROUP BY v.id
            """,
            (video_id,),
        ).fetchone()
    if row is None:
        return None
    video = dict(row)
    video["class_ids"] = json.loads(video["class_ids"])
    return video


def list_videos() -> list[dict[str, Any]]:
    initialize_storage()
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT v.*, COUNT(d.id) AS detection_count
            FROM videos v
            LEFT JOIN detections d ON d.video_id = v.id
            GROUP BY v.id
            ORDER BY v.uploaded_at DESC
            """
        ).fetchall()
    videos = [dict(row) for row in rows]
    for video in videos:
        video["class_ids"] = json.loads(video["class_ids"])
    return videos


def set_video_status(
    video_id: str,
    status: str,
    *,
    duration: float | None = None,
    frame_count: int | None = None,
    processed_path: str | None = None,
    error: str | None = None,
    class_ids: list[int] | None = None,
) -> None:
    initialize_storage()
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE videos
            SET status = ?, duration = COALESCE(?, duration),
                frame_count = COALESCE(?, frame_count),
            processed_path = COALESCE(?, processed_path), error = ?,
            class_ids = COALESCE(?, class_ids)
            WHERE id = ?
            """,
            (
            status,
            duration,
            frame_count,
            processed_path,
            error,
            json.dumps(class_ids) if class_ids is not None else None,
            video_id,
            ),
        )
        if cursor.rowcount == 0:
            raise KeyError(f"Unknown video: {video_id}")


def save_detections(video_id: str, detections: list[dict[str, Any]]) -> None:
    """Replace a video's embeddings and rebuild its persisted FAISS index."""
    initialize_storage()
    with _connect() as connection:
        if connection.execute(
            "SELECT 1 FROM videos WHERE id = ?", (video_id,)
        ).fetchone() is None:
            raise KeyError(f"Unknown video: {video_id}")
        connection.execute("DELETE FROM detections WHERE video_id = ?", (video_id,))
        connection.executemany(
            """
            INSERT INTO detections
                (video_id, timestamp, frame_number, track_id, bbox, crop_path, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    video_id,
                    float(item["timestamp"]),
                    int(item["frame_number"]),
                    item.get("track_id"),
                    json.dumps(item["bbox"]),
                    str(item["crop_path"]),
                    np.asarray(item["embedding"], dtype=np.float32).tobytes(),
                )
                for item in detections
            ],
        )
    _rebuild_index()


def list_detections(video_id: str) -> list[dict[str, Any]]:
    initialize_storage()
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT id, video_id, timestamp, frame_number, track_id, bbox, crop_path
            FROM detections WHERE video_id = ? ORDER BY timestamp
            """,
            (video_id,),
        ).fetchall()
    results = [dict(row) for row in rows]
    for item in results:
        item["bbox"] = json.loads(item["bbox"])
    return results


def search_detections(
    query_embedding: np.ndarray,
    *,
    video_id: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return nearest person crops and their SQLite metadata."""
    initialize_storage()
    if limit < 1:
        raise ValueError("Search limit must be at least one.")
    query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
    if query.shape[1] != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Query embedding must have {EMBEDDING_DIMENSION} dimensions."
        )
    faiss.normalize_L2(query)
    index = _load_or_rebuild_index()
    if index.ntotal == 0:
        return []

    candidate_count = index.ntotal
    scores, ids = index.search(query, candidate_count)
    matched_ids = [
        (int(row_id), float(score))
        for row_id, score in zip(ids[0], scores[0])
        if row_id >= 0
    ]
    with _connect() as connection:
        results = []
        for row_id, score in matched_ids:
            row = connection.execute(
                """
                SELECT d.id, d.video_id, d.timestamp, d.frame_number, d.track_id,
                       d.bbox, d.crop_path, v.filename
                FROM detections d JOIN videos v ON v.id = d.video_id
                WHERE d.id = ? AND (? IS NULL OR d.video_id = ?)
                """,
                (row_id, video_id, video_id),
            ).fetchone()
            if row is not None:
                item = dict(row)
                item["bbox"] = json.loads(item["bbox"])
                item["score"] = score
                results.append(item)
                if len(results) >= limit:
                    break
    return results


def delete_video(video_id: str) -> None:
    initialize_storage()
    video = get_video(video_id)
    if video is None:
        raise KeyError(f"Unknown video: {video_id}")

    with _connect() as connection:
        connection.execute("DELETE FROM videos WHERE id = ?", (video_id,))
    _rebuild_index()

    for value in (video["upload_path"], video["processed_path"]):
        if value:
            path = Path(value).resolve()
            if path.parent in (UPLOADS_DIR.resolve(), PROCESSED_DIR.resolve()):
                path.unlink(missing_ok=True)
    crop_dir = (CROPS_DIR / video_id).resolve()
    if crop_dir.parent == CROPS_DIR.resolve() and crop_dir.exists():
        shutil.rmtree(crop_dir)
