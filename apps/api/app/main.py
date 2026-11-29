"""FastAPI entrypoint for AIHand v2."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.service import AnalysisService
from palm_core.config.settings import PROJECT_ROOT, get_settings
from palm_core.pipeline.analyzer import HandNotDetectedError
from palm_core.pipeline.types import AnalysisResponse, GenderType, UserProfile

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
}


def create_app(service: AnalysisService | None = None) -> FastAPI:
    settings = get_settings()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    svc = service or AnalysisService(settings=settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        svc.close()

    app = FastAPI(
        title="AIHand v2 API",
        description="AI 掌纹分割、拓扑提取、DeepSeek 主线分类与手相解读服务",
        version="2.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.service = svc

    @app.get("/api/v1/health")
    async def health() -> dict[str, Any]:
        return svc.health()

    @app.post("/api/v1/analyze", response_model=AnalysisResponse)
    async def analyze_palm(
        file: UploadFile = File(...),
        age: int | None = Form(default=None),
        gender: str = Form(default="unspecified"),
    ) -> AnalysisResponse:
        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的文件类型 ({file.content_type})，请上传 JPG / PNG / WebP 手掌图片。",
            )

        if age is not None and not (10 <= age <= 99):
            raise HTTPException(status_code=400, detail="年龄请输入 10 至 99 之间的整数。")
        norm_gender: GenderType = gender if gender in ("male", "female", "unspecified") else "unspecified"  # type: ignore[assignment]
        profile = UserProfile(age=age, gender=norm_gender)

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="上传文件为空。")
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="图片体积超过 15MB 上限，请压缩后重试。")

        try:
            return await anyio.to_thread.run_sync(
                svc.analyze_bytes, raw, file.filename or "upload.jpg", profile
            )
        except HandNotDetectedError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/v1/history")
    async def list_history(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        return {"items": svc.list_history(limit=limit)}

    @app.get("/api/v1/history/{record_id}", response_model=AnalysisResponse)
    async def get_history_record(record_id: str) -> AnalysisResponse:
        record = svc.get_record(record_id)
        if record is None:
            raise HTTPException(status_code=404, detail="未找到对应的分析记录。")
        return record

    @app.delete("/api/v1/history/{record_id}")
    async def delete_history_record(record_id: str) -> dict[str, Any]:
        ok = svc.delete_record(record_id)
        if not ok:
            raise HTTPException(status_code=404, detail="未找到对应的分析记录。")
        return {"deleted": True, "record_id": record_id}

    # Serve uploaded original & ROI images
    app.mount(
        "/static/uploads",
        StaticFiles(directory=str(svc.storage_dir)),
        name="uploads",
    )

    # Optionally serve built React production bundle if present
    web_dist = PROJECT_ROOT / "apps" / "web" / "dist"
    if web_dist.exists():
        assets_dir = web_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="web-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            target = web_dist / full_path
            if full_path and target.is_file():
                return FileResponse(target)
            return FileResponse(web_dist / "index.html")

    return app


app = create_app()
