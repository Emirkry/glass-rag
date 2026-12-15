import os
import sys
import time
import math
import zipfile
import urllib.request
import subprocess
import sqlite3
from datetime import datetime
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    Range,
)

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "screen_rag.db"
QDRANT_BIN_DIR = BASE_DIR / "bin"
QDRANT_EXE = QDRANT_BIN_DIR / ("qdrant.exe" if sys.platform == "win32" else "qdrant")
QDRANT_STORAGE_DIR = BASE_DIR / "qdrant_storage"
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "screen_captures"
VECTOR_DIM = 1024

# Official Qdrant Windows x86_64 release binary
QDRANT_WIN_ZIP_URL = (
    "https://github.com/qdrant/qdrant/releases/latest/download/"
    "qdrant-x86_64-pc-windows-msvc.zip"
)

_qdrant_client: QdrantClient | None = None


def _is_qdrant_alive() -> bool:
    try:
        with urllib.request.urlopen(f"{QDRANT_URL}/healthz", timeout=0.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _ensure_qdrant_binary() -> None:
    if QDRANT_EXE.exists():
        return
    QDRANT_BIN_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = QDRANT_BIN_DIR / "qdrant_release.zip"
    print("[SYSTEM] Downloading local Qdrant engine (one-time setup)...")
    urllib.request.urlretrieve(QDRANT_WIN_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(QDRANT_BIN_DIR)
    zip_path.unlink(missing_ok=True)


def _start_qdrant_daemon() -> None:
    if _is_qdrant_alive():
        return

    _ensure_qdrant_binary()
    QDRANT_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["QDRANT__STORAGE__STORAGE_PATH"] = str(QDRANT_STORAGE_DIR)
    env["QDRANT__SERVICE__HOST"] = "127.0.0.1"
    env["QDRANT__SERVICE__HTTP_PORT"] = "6333"
    env["QDRANT__TELEMETRY_DISABLED"] = "true"

    creation_flags = 0
    if sys.platform == "win32":
        # Runs completely invisible in the background without opening a console window
        creation_flags = subprocess.CREATE_NO_WINDOW | subprocess.DETACHED_PROCESS

    subprocess.Popen(
        [str(QDRANT_EXE)],
        cwd=str(QDRANT_BIN_DIR),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )

    for _ in range(30):
        if _is_qdrant_alive():
            return
        time.sleep(0.25)

    raise RuntimeError("Local Qdrant daemon failed to start on port 6333.")


def get_qdrant() -> QdrantClient:
    global _qdrant_client
    if _qdrant_client is None:
        _start_qdrant_daemon()
        _qdrant_client = QdrantClient(url=QDRANT_URL, timeout=10.0)
        if not _qdrant_client.collection_exists(COLLECTION_NAME):
            _qdrant_client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
    return _qdrant_client

def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db() -> None:
    get_qdrant()
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS captures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                ts_epoch REAL NOT NULL,
                monitor_id INTEGER DEFAULT 1,
                window_title TEXT NOT NULL,
                ocr_text TEXT NOT NULL,
                phash TEXT NOT NULL
            );
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_captures_timestamp ON captures(timestamp);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_captures_epoch ON captures(ts_epoch);")
        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS captures_fts USING fts5(
                ocr_text,
                window_title,
                content='captures',
                content_rowid='id'
            );
        """)
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS captures_ai AFTER INSERT ON captures BEGIN
                INSERT INTO captures_fts(rowid, ocr_text, window_title)
                VALUES (new.id, new.ocr_text, new.window_title);
            END;
        """)
        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS captures_ad AFTER DELETE ON captures BEGIN
                INSERT INTO captures_fts(captures_fts, rowid, ocr_text, window_title)
                VALUES ('delete', old.id, old.ocr_text, old.window_title);
            END;
        """)


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0
    return dot / (norm1 * norm2)


def insert_capture(
    window_title: str,
    ocr_text: str,
    phash: str,
    embedding: list[float],
    monitor_id: int = 1,
) -> int:
    now = datetime.now()
    timestamp = now.isoformat(timespec="seconds")
    ts_epoch = now.timestamp()

    with get_connection() as conn:
        cur = conn.execute(
            """
            INSERT INTO captures (timestamp, ts_epoch, monitor_id, window_title, ocr_text, phash)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (timestamp, ts_epoch, monitor_id, window_title, ocr_text, phash),
        )
        row_id = cur.lastrowid

    if embedding and len(embedding) == VECTOR_DIM:
        qdrant = get_qdrant()
        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(
                    id=row_id,
                    vector=embedding,
                    payload={"ts_epoch": ts_epoch, "monitor_id": monitor_id},
                )
            ],
        )

    return row_id


def get_last_capture(monitor_id: int = 1) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT id, timestamp, monitor_id, window_title, ocr_text, phash
            FROM captures
            WHERE monitor_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (monitor_id,),
        ).fetchone()
        return dict(row) if row else None


def _apply_mmr(candidates: list[dict], top_k: int, lambda_param: float = 0.72) -> list[dict]:
    """Selects diverse top_k results using Maximal Marginal Relevance (MMR)."""
    if len(candidates) <= top_k:
        return candidates

    selected = [candidates[0]]
    remaining = candidates[1:]

    while len(selected) < top_k and remaining:
        best_idx = 0
        best_mmr_score = -float("inf")

        for idx, cand in enumerate(remaining):
            rel_score = cand["rrf_score"]
            cand_vec = cand.get("_vec", [])
            max_sim_to_selected = 0.0

            if cand_vec:
                for sel in selected:
                    sel_vec = sel.get("_vec", [])
                    if sel_vec:
                        sim = _cosine_similarity(cand_vec, sel_vec)
                        if sim > max_sim_to_selected:
                            max_sim_to_selected = sim

            mmr_score = lambda_param * (rel_score * 30.0) - (1.0 - lambda_param) * max_sim_to_selected
            if mmr_score > best_mmr_score:
                best_mmr_score = mmr_score
                best_idx = idx

        selected.append(remaining.pop(best_idx))

    return selected


def _stitch_neighbor_context(conn: sqlite3.Connection, results: list[dict]) -> list[dict]:
    """Appends adjacent capture text from the same window within 3 minutes to fix cut-off paragraphs."""
    for item in results:
        rec_id = item["id"]
        win_title = item["window_title"]
        try:
            base_dt = datetime.fromisoformat(item["timestamp"])
        except ValueError:
            continue

        neighbors = conn.execute(
            """
            SELECT id, timestamp, window_title, ocr_text
            FROM captures
            WHERE id IN (?, ?) AND window_title = ?
            ORDER BY id ASC
            """,
            (rec_id - 1, rec_id + 1, win_title),
        ).fetchall()

        merged_parts = []
        for n in neighbors:
            if n["id"] < rec_id:
                try:
                    if abs((base_dt - datetime.fromisoformat(n["timestamp"])).total_seconds()) <= 180:
                        merged_parts.append(f"[Prev Slice]\n{n['ocr_text'][:600]}")
                except ValueError:
                    pass

        merged_parts.append(item["ocr_text"])

        for n in neighbors:
            if n["id"] > rec_id:
                try:
                    if abs((datetime.fromisoformat(n["timestamp"]) - base_dt).total_seconds()) <= 180:
                        merged_parts.append(f"[Next Slice]\n{n['ocr_text'][:600]}")
                except ValueError:
                    pass

        item["ocr_text"] = "\n\n".join(merged_parts)

    return results


def hybrid_search(
    query_text: str,
    query_embedding: list[float],
    top_k: int = 5,
    since_iso: str | None = None,
    until_iso: str | None = None,
    rrf_k: int = 60,
    stitch_neighbors: bool = True,
) -> list[dict]:
    """Performs HNSW Vector Search (Qdrant) + Lexical Search (SQLite FTS5) with RRF, MMR & Stitching."""
    candidate_pool_size = max(top_k * 4, 30)
    rrf_scores: dict[int, float] = {}
    records: dict[int, dict] = {}

    since_epoch = datetime.fromisoformat(since_iso).timestamp() if since_iso else None
    until_epoch = datetime.fromisoformat(until_iso).timestamp() if until_iso else None

    time_clauses = []
    time_params: list[float] = []
    if since_epoch is not None:
        time_clauses.append("c.ts_epoch >= ?")
        time_params.append(since_epoch)
    if until_epoch is not None:
        time_clauses.append("c.ts_epoch <= ?")
        time_params.append(until_epoch)
    time_sql = (" AND " + " AND ".join(time_clauses)) if time_clauses else ""

    with get_connection() as conn:
        # 1. Lexical Search via SQLite FTS5
        clean_fts = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in query_text).strip()
        if clean_fts:
            fts_terms = " OR ".join(f'"{w}"' for w in clean_fts.split() if len(w) > 1)
            if fts_terms:
                try:
                    fts_rows = conn.execute(
                        f"""
                        SELECT c.id, c.timestamp, c.monitor_id, c.window_title, c.ocr_text
                        FROM captures_fts f
                        JOIN captures c ON f.rowid = c.id
                        WHERE captures_fts MATCH ?{time_sql}
                        ORDER BY bm25(captures_fts)
                        LIMIT ?
                        """,
                        (fts_terms, *time_params, candidate_pool_size),
                    ).fetchall()

                    for rank, row in enumerate(fts_rows, start=1):
                        rec_id = row["id"]
                        rrf_scores[rec_id] = rrf_scores.get(rec_id, 0.0) + (1.0 / (rrf_k + rank))
                        if rec_id not in records:
                            records[rec_id] = {
                                "id": rec_id,
                                "timestamp": row["timestamp"],
                                "monitor_id": row["monitor_id"],
                                "window_title": row["window_title"],
                                "ocr_text": row["ocr_text"],
                                "_vec": [],
                            }
                except sqlite3.OperationalError:
                    pass

        # 2. HNSW Semantic Vector Search via Local Qdrant
        if query_embedding and len(query_embedding) == VECTOR_DIM:
            qdrant = get_qdrant()
            q_filter = None
            if since_epoch is not None or until_epoch is not None:
                q_filter = Filter(
                    must=[
                        FieldCondition(
                            key="ts_epoch",
                            range=Range(gte=since_epoch, lte=until_epoch),
                        )
                    ]
                )

            q_hits = qdrant.query_points(
                collection_name=COLLECTION_NAME,
                query=query_embedding,
                query_filter=q_filter,
                limit=candidate_pool_size,
                score_threshold=0.25,
                with_vectors=True,
            ).points

            missing_ids = [hit.id for hit in q_hits if hit.id not in records]
            fetched_rows = {}
            if missing_ids:
                placeholders = ",".join("?" for _ in missing_ids)
                rows = conn.execute(
                    f"SELECT id, timestamp, monitor_id, window_title, ocr_text FROM captures WHERE id IN ({placeholders})",
                    tuple(missing_ids),
                ).fetchall()
                fetched_rows = {r["id"]: r for r in rows}

            for rank, hit in enumerate(q_hits, start=1):
                rec_id = hit.id
                vec = hit.vector if isinstance(hit.vector, list) else []
                rrf_scores[rec_id] = rrf_scores.get(rec_id, 0.0) + (1.0 / (rrf_k + rank))

                if rec_id in records:
                    records[rec_id]["_vec"] = vec
                elif rec_id in fetched_rows:
                    row = fetched_rows[rec_id]
                    records[rec_id] = {
                        "id": rec_id,
                        "timestamp": row["timestamp"],
                        "monitor_id": row["monitor_id"],
                        "window_title": row["window_title"],
                        "ocr_text": row["ocr_text"],
                        "_vec": vec,
                    }

        ranked_candidates = []
        for rec_id, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:candidate_pool_size]:
            item = records[rec_id]
            item["rrf_score"] = round(score, 5)
            ranked_candidates.append(item)

        # 3. Apply MMR diversity filter
        diverse_results = _apply_mmr(ranked_candidates, top_k=top_k)

        # 4. Stitch adjacent slices from the same window to preserve cut-off paragraphs
        if stitch_neighbors and diverse_results:
            diverse_results = _stitch_neighbor_context(conn, diverse_results)

        for item in diverse_results:
            item.pop("_vec", None)

        return diverse_results