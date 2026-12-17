"""FastAPI application entry point for KnowledgeHub."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from main import get_sqlite_checkpointer
from src.backend.deps import validate_auth_secret
from src.backend.routers import auth, chat, claims, reports
from src.config import settings
from src.database import ensure_default_staff
from src.memory import create_memory_store
from src.workflows import build_graph, build_report_workflow


def create_app(
    checkpoints_db_path=None,
    claims_db_path=None,
    graph=None,
    report_graph=None,
    store=None,
) -> FastAPI:
    """Create and configure the KnowledgeHub FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        validate_auth_secret()
        ensure_default_staff(db_path=claims_db_path)
        application.state.db_path = claims_db_path
        application.state.store = store or create_memory_store()

        with get_sqlite_checkpointer(db_path=checkpoints_db_path) as checkpointer:
            application.state.checkpointer = checkpointer
            application.state.graph = graph or build_graph(
                checkpointer=checkpointer,
                store=application.state.store,
            )
            application.state.report_graph = report_graph or build_report_workflow(
                checkpointer=checkpointer,
                store=application.state.store,
                db_path=claims_db_path,
            )
            yield

    application = FastAPI(
        title="KnowledgeHub Motor Claims API",
        version="1.0.0",
        description="FastAPI backend for KnowledgeHub Motor Claims Management.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8501", "http://localhost:8501"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    application.include_router(auth.router)
    application.include_router(claims.router)
    application.include_router(chat.router)
    application.include_router(reports.router)

    @application.get("/health", tags=["health"])
    def health_check():
        return {
            "status": "ok",
            "google_api_key_configured": bool(settings.GOOGLE_API_KEY),
        }

    return application


app = create_app()
