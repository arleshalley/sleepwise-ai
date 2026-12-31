import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from day15 import runtime
from .service import BUNDLE, LOG, load

LIMIT = 8192


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    gender: str = Field(alias="Gender")
    age: int | float = Field(alias="Age")
    occupation: str = Field(alias="Occupation")
    sleep: int | float = Field(alias="Sleep Duration")
    activity: int | float = Field(alias="Physical Activity Level")
    stress: int | float = Field(alias="Stress Level")
    bmi: str = Field(alias="BMI Category")
    bp: int | float = Field(alias="Systolic_BP")
    heart: int | float = Field(alias="Heart Rate")


class Score(BaseModel):
    probability: float = Field(ge=0,le=1,allow_inf_nan=False)
    decision: Literal[0,1]


class Result(BaseModel):
    version: str
    research_only: Literal[True]
    synthetic: bool
    threshold: float
    logistic: Score
    gradient_boosting: Score


class Error(BaseModel):
    error: str


def error(status, code):
    return JSONResponse({"error":code},status_code=status)


def bad_number(_):
    raise ValueError("Nonstandard JSON constant")


def create_app(directory=BUNDLE, *, demo=False):
    @asynccontextmanager
    async def lifespan(app):
        app.state.model = None
        try:
            app.state.model = load(directory,demo)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, IndexError):
            LOG.error("Startup model check failed. Scoring disabled.")
        try:
            yield
        finally:
            app.state.model = None

    api = FastAPI(title="Sleepwise AI · local research",version="1.0.0",
                  docs_url=None,redoc_url=None,redirect_slashes=False,lifespan=lifespan)
    api.state.model = None
    version = "synthetic-test" if demo else "v1"

    @api.middleware("http")
    async def boundary(request, call_next):
        rid = uuid.uuid4().hex
        host = request.headers.get("host","").lower()
        origin = request.headers.get("origin")
        if host.split(":")[0] not in ("127.0.0.1","localhost") or (origin and origin != "http://"+host):
            response = error(403,"local_only")
        elif request.scope.get("query_string"):
            response = error(400,"query_not_allowed")
        else:
            try:
                response = await call_next(request)
            except Exception:
                response = error(500,"internal_error")
        response.headers["X-Request-ID"] = rid
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = ("default-src 'none'; script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        LOG.info("request_id=%s status=%s",rid,response.status_code)
        return response

    @api.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(exc.status_code,{404:"not_found",405:"method_not_allowed"}.get(exc.status_code,"http_error"))

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return error(422,"invalid_profile")

    @api.get("/health")
    async def health():
        return {"status":"alive"}

    @api.get("/ready",responses={503:{"model":Error}})
    async def ready():
        if api.state.model is None:
            return error(503,"model_unavailable")
        return {"status":"ready","version":version,"synthetic":demo}

    @api.get("/v1/model",responses={503:{"model":Error}})
    async def metadata():
        m = api.state.model
        if m is None:
            return error(503,"model_unavailable")
        return dict(version=version,research_only=True,synthetic=demo,calibrated=False,
                    candidates=m["winners"],threshold=m["threshold"],target=m["target"],
                    features=m["features"])

    @api.get("/docs",include_in_schema=False)
    async def docs():
        return HTMLResponse(Path(__file__).with_name("docs.html").read_text(encoding="utf-8"))

    @api.get("/v1/example",responses={503:{"model":Error}})
    async def example():
        m = api.state.model
        if m is None:
            return error(503,"model_unavailable")
        return m["probe"]

    @api.post("/v1/predict",response_model=Result,
              responses={code:{"model":Error} for code in (400,403,413,415,422,500,503)},
              openapi_extra={"requestBody":{"required":True,"content":{
                  "application/json":{"schema":Profile.model_json_schema(by_alias=True)}}}})
    async def score(request: Request):
        """One complete research profile. No diagnosis or clinical recommendation."""
        m = api.state.model
        if m is None:
            return error(503,"model_unavailable")
        if (request.headers.get("content-type","").partition(";")[0].strip().lower() != "application/json"
                or request.headers.get("content-encoding","identity") != "identity"):
            return error(415,"expected_json")
        body = bytearray()
        async for chunk in request.stream():
            if len(body)+len(chunk)>LIMIT:
                return error(413,"payload_too_large")
            body.extend(chunk)
        try:
            raw = json.loads(body.decode("utf-8"),object_pairs_hook=runtime.unique,parse_constant=bad_number)
        except (ValueError,RecursionError):
            return error(400,"invalid_json")
        try:
            row = Profile.model_validate(raw).model_dump(by_alias=True)
            runtime.encode(m["schema"],row)
        except (ValidationError,ValueError,OverflowError):
            return error(422,"invalid_profile")
        return Result(version=version,threshold=.5,**runtime.predict(m,row))

    return api


app = create_app()
