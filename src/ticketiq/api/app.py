"""FastAPI application.

    python -m uvicorn ticketiq.api.app:create_app --factory --host 127.0.0.1 --port 8000

The web app is served at /. There is no authentication: keep it bound to localhost, or set
TICKETIQ_PUBLIC_DEMO=1 before exposing it.
"""

import logging
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from ticketiq.api.evaluation import load_evaluation
from ticketiq.api.guards import RateLimiter, add_guards
from ticketiq.api.schemas import FeedbackIn, SearchIn, TicketIn, TicketOut
from ticketiq.core.logging import configure_logging
from ticketiq.core.settings import Settings
from ticketiq.database.models import Feedback, Prediction, Ticket, make_engine
from ticketiq.inference.service import ModelService
from ticketiq.models.specs import TASKS
from ticketiq.monitoring.report import monitoring_report

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parents[1] / "web"
# Some Windows registries map .js to text/plain, which browsers refuse to run as a module.
mimetypes.add_type("text/javascript", ".js")


def create_app(settings: Settings | None = None, service: ModelService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        app.state.engine = make_engine(settings.database_url, settings.libpq_dir)
        app.state.service = service
        if service is None:
            try:
                app.state.service = ModelService(settings.artifacts_dir, settings.nltk_dir)
                app.state.service.warm_up()
            except (FileNotFoundError, ValueError):
                # Serve /health with a clear status instead of crashing at start-up.
                logger.exception("models could not be loaded")
        yield
        app.state.engine.dispose()

    app = FastAPI(title="TicketIQ", version="0.1.0", lifespan=lifespan)
    add_guards(app)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    limiter = RateLimiter(settings.rate_limit_per_minute)

    def limited() -> None:
        if settings.public_demo and not limiter.allow():
            raise HTTPException(429, "the demo is busy; try again in a minute")

    def private() -> None:
        # Without accounts, one visitor would see what another typed.
        if settings.public_demo:
            raise HTTPException(403, "disabled in the public demo")

    inference = [Depends(limited)]
    owner_only = [Depends(private)]

    def models(request: Request) -> ModelService:
        if request.app.state.service is None:
            raise HTTPException(503, "models are not loaded; run the training pipeline")
        return request.app.state.service

    def session(request: Request):
        with Session(request.app.state.engine) as db:
            yield db

    Service = Annotated[ModelService, Depends(models)]
    Db = Annotated[Session, Depends(session)]

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_request: Request, error: SQLAlchemyError) -> JSONResponse:
        logger.error("database error", exc_info=error)
        return JSONResponse({"detail": "database unavailable"}, status_code=503)

    def find(db: Session, ticket_id: int) -> Ticket:
        ticket = db.get(Ticket, ticket_id)
        if ticket is None:
            raise HTTPException(404, "ticket not found")
        return ticket

    # Endpoints are sync on purpose: FastAPI runs them in a thread pool, so CPU-bound
    # inference does not block the event loop.
    @app.get("/", include_in_schema=False)
    def web_app() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/config")
    def public_config() -> dict:
        return {"public_demo": settings.public_demo}

    @app.get("/evaluation")
    def evaluation() -> dict:
        """Offline test results of the served models."""
        return load_evaluation(settings.artifacts_dir)

    @app.get("/health")
    def health(request: Request, db: Db) -> dict:
        db.execute(text("SELECT 1"))
        loaded = request.app.state.service is not None
        return {"status": "ok" if loaded else "degraded", "models_loaded": loaded}

    @app.get("/models")
    def list_models(service: Service) -> list[dict]:
        return service.describe()

    @app.post("/analyze", dependencies=inference)
    def analyze(ticket: TicketIn, service: Service) -> dict:
        """Predict without storing anything."""
        return service.analyze(
            ticket.track, ticket.subject, ticket.body, settings.similar_k, ticket.project
        )

    @app.post("/tickets", status_code=201, dependencies=owner_only)
    def create_ticket(
        ticket: TicketIn,
        service: Service,
        db: Db,
    ) -> dict:
        result = service.analyze(
            ticket.track, ticket.subject, ticket.body, settings.similar_k, ticket.project
        )
        record = Ticket(
            track=ticket.track,
            subject=ticket.subject,
            body=ticket.body,
            word_count=result["word_count"],
            sentiment=(result["sentiment"] or {}).get("label"),
            latency_ms=result["latency_ms"],
            predictions=[
                Prediction(
                    task=p["task"],
                    label=p["label"],
                    confidence=p["confidence"],
                    model_version=p["model_version"],
                )  # fmt: skip
                for p in result["predictions"]
            ],
        )
        db.add(record)
        db.commit()
        return {"id": record.id, **result}

    @app.get("/tickets", response_model=list[TicketOut], dependencies=owner_only)
    def list_tickets(
        db: Db,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        query = (
            select(Ticket)
            .options(selectinload(Ticket.predictions), selectinload(Ticket.feedback))
            .order_by(Ticket.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return db.scalars(query).all()

    @app.get("/tickets/{ticket_id}", response_model=TicketOut, dependencies=owner_only)
    def get_ticket(ticket_id: int, db: Db):
        return find(db, ticket_id)

    @app.post("/tickets/{ticket_id}/feedback", status_code=201, dependencies=owner_only)
    def add_feedback(ticket_id: int, item: FeedbackIn, db: Db) -> dict:
        ticket = find(db, ticket_id)
        if TASKS[item.task].track != ticket.track:
            raise HTTPException(422, f"task '{item.task}' does not apply to {ticket.track}")
        db.add(Feedback(ticket_id=ticket.id, task=item.task, label=item.label))
        db.commit()
        return {"ticket_id": ticket_id, "task": item.task, "label": item.label}

    @app.post("/search", dependencies=inference)
    def search(query: SearchIn, service: Service) -> list[dict]:
        return service.search(query.track, query.subject, query.body, query.k, query.project)

    @app.get("/stats", dependencies=owner_only)
    def stats(db: Db) -> dict:
        counts = db.execute(
            select(Prediction.task, Prediction.label, func.count()).group_by(
                Prediction.task, Prediction.label
            )
        ).all()
        distribution: dict[str, dict[str, int]] = {}
        for task, label, count in counts:
            distribution.setdefault(task, {})[label] = count
        return {"tickets": db.scalar(select(func.count(Ticket.id))), "predictions": distribution}

    @app.get("/monitoring", dependencies=owner_only)
    def monitoring(
        service: Service, db: Db, window: Annotated[int, Query(ge=1, le=10_000)] = 1000
    ) -> dict:
        return monitoring_report(db, service, window)

    return app
