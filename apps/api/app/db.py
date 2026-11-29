"""Lightweight SQLite store for palm analysis history."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from palm_core.pipeline.types import AnalysisResponse


class HistoryStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    record_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    image_relpath TEXT NOT NULL,
                    roi_relpath TEXT NOT NULL,
                    handedness TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    detected_main_lines INTEGER NOT NULL,
                    classifier_backend TEXT NOT NULL,
                    response_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save(
        self,
        response: AnalysisResponse,
        filename: str,
        image_relpath: str,
        roi_relpath: str,
    ) -> None:
        detected_main = sum(
            1
            for k in ("heart_line", "head_line", "life_line")
            if k in response.lines and response.lines[k].detected
        )
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    record_id, created_at, filename, image_relpath, roi_relpath,
                    handedness, headline, detected_main_lines, classifier_backend, response_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.record_id,
                    response.created_at,
                    filename,
                    image_relpath,
                    roi_relpath,
                    response.hand_shape.handedness,
                    response.interpretation.headline,
                    detected_main,
                    response.classifier_backend,
                    response.model_dump_json(),
                ),
            )
            conn.commit()

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT record_id, created_at, filename, image_relpath, roi_relpath,
                       handedness, headline, detected_main_lines, classifier_backend
                FROM analyses
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "record_id": r["record_id"],
                "created_at": r["created_at"],
                "filename": r["filename"],
                "image_url": f"/static/uploads/{r['image_relpath']}",
                "roi_image_url": f"/static/uploads/{r['roi_relpath']}",
                "handedness": r["handedness"],
                "headline": r["headline"],
                "detected_main_lines": r["detected_main_lines"],
                "classifier_backend": r["classifier_backend"],
            }
            for r in rows
        ]

    def get(self, record_id: str) -> AnalysisResponse | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT response_json FROM analyses WHERE record_id = ?",
                (record_id,),
            ).fetchone()
        if row is None:
            return None
        return AnalysisResponse.model_validate(json.loads(row["response_json"]))

    def delete(self, record_id: str) -> tuple[bool, list[str]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT image_relpath, roi_relpath FROM analyses WHERE record_id = ?",
                (record_id,),
            ).fetchone()
            if row is None:
                return False, []
            files = [row["image_relpath"], row["roi_relpath"]]
            conn.execute("DELETE FROM analyses WHERE record_id = ?", (record_id,))
            conn.commit()
            return True, files
