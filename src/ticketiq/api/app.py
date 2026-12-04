"""FastAPI application.

    python -m uvicorn ticketiq.api.app:create_app --factory --host 127.0.0.1 --port 8000

The web app is served at /. Without Supabase settings there is no sign-in: keep it bound to
localhost, or set TICKETIQ_PUBLIC_DEMO=1 before exposing it.
"""

import logging
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from ticketiq.api.auth import InvalidToken, KeysUnavailable, TokenVerifier
from ticketiq.api.evaluation import load_evaluation
from ticketiq.api.guards import RateLimiter, add_guards
from ticketiq.api.schemas import FeedbackIn, SearchIn, TicketIn, TicketOut
from ticketiq.core.logging import configure_logging
from ticketiq.core.settings import Settings
from ticketiq.database.engine import Database
from ticketiq.database.models import Feedback, Prediction, Ticket
from ticketiq.inference.service import ModelService
from ticketiq.models.specs import TASKS
from ticketiq.monitoring.report import monitoring_report

logger = logging.getLogger(__name__)
WEB_DIR = Path(__file__).parents[1] / "web"
MAX_FEEDBACK_PER_TICKET = 50
# Some Windows registries map .js to text/plain, which browsers refuse to run as a module.
mimetypes.add_type("text/javascript", ".js")


def create_app(
    settings: Settings | None = None,
    service: ModelService | None = None,
    verifier: TokenVerifier | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    if settings.accounts and verifier is None:
        verifier = TokenVerifier(settings.supabase_url)
    # The public demo without sign-in stores nothing, so it needs no database at all.
    uses_database = settings.accounts or not settings.public_demo

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        app.state.database = Database(settings.database_url, settings.libpq_dir)
        if uses_database:
            app.state.database.available()
        sqlite = app.state.database.engine.dialect.name == "sqlite"
        if sqlite and settings.public_demo and settings.accounts:
            logger.warning("accounts with SQLite: a host may discard saved tickets")
        app.state.service = service
        if service is None:
            try:
                app.state.service = ModelService(settings.artifacts_dir, settings.nltk_dir)
                app.state.service.warm_up()
            except (FileNotFoundError, ValueError):
                # Serve /health with a clear status instead of crashing at start-up.
                logger.exception("models could not be loaded")
        yield
        app.state.database.dispose()

    app = FastAPI(title="TicketIQ", version="0.1.0", lifespan=lifespan)
    add_guards(app, connect_to=settings.supabase_url)
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
    limiter = RateLimiter(settings.rate_limit_per_minute)

    def limited() -> None:
        if settings.public_demo and not limiter.allow():
            raise HTTPException(429, "the demo is busy; try again in a minute")

    def owner_id(request: Request) -> str | None:
        """Whose tickets this request may touch."""
        if not settings.accounts:
            # Without accounts, one visitor would see what another typed.
            if settings.public_demo:
                raise HTTPException(403, "disabled in the public demo")
            return None
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not token:
            raise HTTPException(401, "sign in to use saved tickets")
        try:
            return verifier.verify(token).id
        except InvalidToken as error:
            raise HTTPException(401, "your sign-in is not valid; sign in again") from error
        except KeysUnavailable as error:
            raise HTTPException(503, "sign-in cannot be checked right now") from error

    inference = [Depends(limited)]
    Owner = Annotated[str | None, Depends(owner_id)]

    def models(request: Request) -> ModelService:
        if request.app.state.service is None:
            raise HTTPException(503, "models are not loaded; run the training pipeline")
        return request.app.state.service

    def session(request: Request):
        request.app.state.database.ensure_ready()
        with Session(request.app.state.database.engine) as db:
            yield db

    Service = Annotated[ModelService, Depends(models)]
    Db = Annotated[Session, Depends(session)]

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_request: Request, error: SQLAlchemyError) -> JSONResponse:
        logger.error("database error", exc_info=error)
        return JSONResponse({"detail": "database unavailable"}, status_code=503)

    def find(db: Session, ticket_id: int, owner: str | None) -> Ticket:
        ticket = db.get(Ticket, ticket_id)
        # Someone else's ticket looks exactly like a missing one.
        if ticket is None or ticket.owner_id != owner:
            raise HTTPException(404, "ticket not found")
        return ticket

    # Endpoints are sync on purpose: FastAPI runs them in a thread pool, so CPU-bound
    # inference does not block the event loop.
    @app.get("/", include_in_schema=False)
    def web_app() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/config")
    def public_config() -> dict:
        accounts = (
            {"url": settings.supabase_url, "key": settings.supabase_key}
            if settings.accounts
            else None
        )
        return {"public_demo": settings.public_demo, "accounts": accounts}

    @app.get("/evaluation")
    def evaluation() -> dict:
        """Offline test results of the served models."""
        return load_evaluation(settings.artifacts_dir)

    @app.get("/health")
    def health(request: Request) -> dict:
        """Always 200 while the server runs, so a host does not restart it for a paused database."""
        loaded = request.app.state.service is not None
        if not uses_database:
            database = "not used"
        elif settings.public_demo:
            # A paused database must not make the host's health check slow or failing.
            database = "not checked"
        else:
            database = "ok" if request.app.state.database.available() else "unavailable"
        healthy = loaded and database != "unavailable"
        return {
            "status": "ok" if healthy else "degraded",
            "models_loaded": loaded,
            "database": database,
        }

    @app.get("/models")
    def list_models(service: Service) -> list[dict]:
        return service.describe()

    @app.post("/analyze", dependencies=inference)
    def analyze(ticket: TicketIn, service: Service) -> dict:
        """Predict without storing anything."""
        return service.analyze(
            ticket.track, ticket.subject, ticket.body, settings.similar_k, ticket.project
        )

    @app.post("/tickets", status_code=201, dependencies=inference)
    def create_ticket(ticket: TicketIn, owner: Owner, service: Service, db: Db) -> dict:
        if owner is not None:
            stored = db.scalar(select(func.count(Ticket.id)).where(Ticket.owner_id == owner))
            if stored >= settings.max_tickets_per_user:
                raise HTTPException(409, "ticket limit reached; delete some to save more")
        result = service.analyze(
            ticket.track, ticket.subject, ticket.body, settings.similar_k, ticket.project
        )
        record = Ticket(
            owner_id=owner,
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

    @app.get("/me")
    def me(owner: Owner) -> dict:
        return {"id": owner}

    @app.get("/tickets", response_model=list[TicketOut])
    def list_tickets(
        owner: Owner,
        db: Db,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ):
        query = (
            select(Ticket)
            .where(Ticket.owner_id == owner)
            .options(selectinload(Ticket.predictions), selectinload(Ticket.feedback))
            .order_by(Ticket.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return db.scalars(query).all()

    @app.get("/tickets/{ticket_id}", response_model=TicketOut)
    def get_ticket(ticket_id: int, owner: Owner, db: Db):
        return find(db, ticket_id, owner)

    @app.delete("/tickets/{ticket_id}", status_code=204)
    def delete_ticket(ticket_id: int, owner: Owner, db: Db) -> Response:
        db.delete(find(db, ticket_id, owner))
        db.commit()
        return Response(status_code=204)

    @app.delete("/tickets")
    def delete_all_tickets(owner: Owner, db: Db) -> dict:
        """Remove everything the caller has saved."""
        tickets = db.scalars(select(Ticket).where(Ticket.owner_id == owner)).all()
        for ticket in tickets:
            db.delete(ticket)
        db.commit()
        return {"deleted": len(tickets)}

    @app.post("/tickets/{ticket_id}/feedback", status_code=201)
    def add_feedback(ticket_id: int, item: FeedbackIn, owner: Owner, db: Db) -> dict:
        ticket = find(db, ticket_id, owner)
        if TASKS[item.task].track != ticket.track:
            raise HTTPException(422, f"task '{item.task}' does not apply to {ticket.track}")
        if len(ticket.feedback) >= MAX_FEEDBACK_PER_TICKET:
            raise HTTPException(409, "feedback limit reached for this ticket")
        db.add(Feedback(ticket_id=ticket.id, task=item.task, label=item.label))
        db.commit()
        return {"ticket_id": ticket_id, "task": item.task, "label": item.label}

    @app.post("/search", dependencies=inference)
    def search(query: SearchIn, service: Service) -> list[dict]:
        return service.search(query.track, query.subject, query.body, query.k, query.project)

    @app.get("/stats")
    def stats(owner: Owner, db: Db) -> dict:
        counts = db.execute(
            select(Prediction.task, Prediction.label, func.count())
            .join(Ticket)
            .where(Ticket.owner_id == owner)
            .group_by(Prediction.task, Prediction.label)
        ).all()
        distribution: dict[str, dict[str, int]] = {}
        for task, label, count in counts:
            distribution.setdefault(task, {})[label] = count
        total = db.scalar(select(func.count(Ticket.id)).where(Ticket.owner_id == owner))
        return {"tickets": total, "predictions": distribution}

    @app.get("/monitoring")
    def monitoring(
        owner: Owner,
        service: Service,
        db: Db,
        window: Annotated[int, Query(ge=1, le=10_000)] = 1000,
    ) -> dict:
        return monitoring_report(db, service, window, owner)

    return app
