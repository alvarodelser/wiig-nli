# wiig-nli/api/main.py
"""Zero-shot NLI (Spanish XNLI model). /nli scores hypotheses in order, with an
optional short-circuit; /nli/classify exposes the classifier as is, for callers
that pick the best of N (wiig-geotag)."""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response

from api.warmth import get_missing, mark_warm

logging.basicConfig(
    level=os.environ.get("NLP_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("wiig_nli")


@asynccontextmanager
async def lifespan(app: FastAPI):
    from nlp import nli as _nli
    _nli._ensure_loaded()
    mark_warm("nli")
    log.info("wiig-nli ready")
    yield
    log.info("wiig-nli shutting down")


app = FastAPI(title="wiig-nli", lifespan=lifespan)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz(response: Response) -> dict:
    missing = get_missing({"nli"})
    if missing:
        response.status_code = 503
        return {"status": "warming", "missing": missing}
    return {"status": "ready"}


from api.routers import nli as _nli_router  # noqa: E402
app.include_router(_nli_router.router)
