from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.config import Settings
from app.core.llm import LLMEngine


def create_app(engine: Optional[LLMEngine] = None) -> FastAPI:
    """Build the app. Models load at startup unless an engine is passed in (as tests do)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or LLMEngine.load(Settings.from_env())
        yield

    app = FastAPI(
        title="Mini LLM Server",
        description="A minimal server for local LLMs with inference optimizations",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173"],  # Frontend URL
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(api_router, prefix="/api")

    @app.get("/")
    def root():
        return {"message": "Welcome to Mini LLM Server"}

    return app


app = create_app()
