import logging
from collections.abc import Sequence
from typing import Final, assert_never

from pydantic import BaseModel, TypeAdapter, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from codebench_pipeline.artifact_views import ArtifactDataService, ArtifactKey, ArtifactQuery
from codebench_pipeline.data_view_models import DatasetQueryRequest, DatasetViewError
from codebench_pipeline.data_views import DatasetDataService
from codebench_pipeline.dataset_identity import CODEBENCH_DATASET_ID
from codebench_pipeline.human_review import HumanReviewError, ReviewPartition, review_artifact_id
from codebench_pipeline.models import Digest, Identifier
from codebench_pipeline.object_store import ObjectStore, sha256
from codebench_pipeline.review_api_models import (
    CompletionRequest,
    DecisionRequest,
    EvidenceTarget,
    NextReviewRequest,
    PublicationTarget,
    RetractionRequest,
    ReviewBackend,
    ReviewQueryRequest,
)
from codebench_pipeline.review_stages import ReviewRegistration, ReviewStageList, annotation_stage
from codebench_pipeline.rules_report_document import read_report
from codebench_pipeline.storage import IntegrityError
from codebench_pipeline.table_query import QueryModel, TableQueryError

MAX_BODY_BYTES: Final = 64 * 1024


class ReviewPartitionsRequest(ArtifactKey):
    scope_id: str | None = None


class ReviewPartitionsResponse(QueryModel):
    partitions: tuple[ReviewPartition, ...]


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


def _json(model: BaseModel) -> Response:
    return Response(model.model_dump_json(), media_type="application/json")


async def _body[T: BaseModel](request: Request, model: type[T]) -> T:
    content_types = request.headers.getlist("content-type")
    if len(content_types) != 1 or content_types[0].split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(422)
    if request.query_params:
        raise HTTPException(422)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise HTTPException(413)
        body.extend(chunk)
    return model.model_validate_json(bytes(body))


def _target[T: BaseModel](request: Request, model: type[T]) -> T:
    allowed = {"dataset_id", "artifact_id", "scope_id"} & model.model_fields.keys()
    if "dataset_id" not in request.query_params or set(request.query_params) - allowed:
        raise HTTPException(422)
    if any(len(request.query_params.getlist(key)) != 1 for key in request.query_params):
        raise HTTPException(422)
    path = {key: value for key, value in request.path_params.items() if key != "review_stage"}
    return model.model_validate({**dict(request.query_params), **path})


async def _http_error(_request: Request, error: Exception) -> Response:
    match error:
        case HTTPException(status_code=404):
            return _error(404, "not_found", "API resource not found")
        case HTTPException(status_code=413):
            return _error(413, "invalid_request", "Request body exceeds 64 KiB")
        case HTTPException(status_code=status):
            return _error(status, "invalid_request", "Invalid API request")
        case _:
            return _error(500, "internal_error", "API request failed")


def make_dataset_api(
    data: DatasetDataService | None,
    review: ReviewBackend | None,
    port: int,
    *,
    stages: Sequence[ReviewRegistration] = (),
    artifacts: ArtifactDataService | None = None,
) -> Starlette:
    if not 1 <= port <= 65535:
        raise ValueError("API port must be between 1 and 65535")
    allowed_hosts = {f"localhost:{port}", f"127.0.0.1:{port}"}
    registered = (
        *((ReviewRegistration(annotation_stage(), review),) if review is not None else ()),
        *stages,
    )
    registry = {entry.stage.stage_id: entry for entry in registered}
    if len(registry) != len(registered):
        raise ValueError("Review stage IDs must be unique")
    if artifacts is not None:
        artifact_data = artifacts
    elif data is not None:
        artifact_data = data.artifacts
    else:
        raise ValueError("An artifact data service is required")

    def backend(request: Request) -> ReviewBackend:
        stage_id = request.path_params.get("review_stage", "annotations")
        if stage_id not in registry:
            raise HTTPException(404)
        return registry[stage_id].backend

    async def boundary(request: Request, call_next: RequestResponseEndpoint) -> Response:
        hosts = request.headers.getlist("host")
        origins = request.headers.getlist("origin")
        if (
            len(hosts) != 1
            or hosts[0] not in allowed_hosts
            or (request.method != "GET" and (len(origins) != 1 or origins[0] != f"http://{hosts[0]}"))
        ):
            response = _error(403, "forbidden", "Request host or origin is not allowed")
        else:
            try:
                response = await call_next(request)
            except (ValidationError, TableQueryError):
                response = _error(422, "invalid_request", "Invalid API request")
            except DatasetViewError as error:
                match error.code:
                    case "not_ready":
                        response = _error(
                            409,
                            error.code,
                            error.detail,
                        )
                    case "not_found":
                        response = _error(404, error.code, "Dataset or stage not found.")
                    case "not_materialized":
                        response = _error(404, error.code, "This stage has no persisted output.")
                    case _:
                        assert_never(error.code)
            except HumanReviewError as error:
                match error.code:
                    case "not_found":
                        response = _error(404, error.code, "Review batch or record not found.")
                    case "conflict":
                        response = _error(
                            409, error.code, "Another review operation is in progress. Refresh and retry."
                        )
                    case "stale":
                        response = _error(
                            409, error.code, "The snapshot or decision changed. Refresh before saving."
                        )
                    case "pending":
                        response = _error(
                            409, error.code, "Decide every pending record before completing review."
                        )
                    case "ineligible":
                        response = _error(
                            409, error.code, "Human approval cannot override this record's eligibility."
                        )
                    case "selection":
                        response = _error(
                            409, error.code, "Approved records do not satisfy this stage's selection bounds."
                        )
                    case "completed":
                        response = _error(
                            409, error.code, "This review is completed. Reopen it before editing."
                        )
                    case "publication_failed":
                        response = _error(
                            500, error.code, "Publication failed. Refresh the review to recover."
                        )
                    case "continuation_failed":
                        response = _error(
                            500,
                            error.code,
                            "Pipeline continuation failed. Inspect the run, refresh, and retry.",
                        )
                    case _:
                        assert_never(error.code)
            except Exception as error:
                logging.getLogger("uvicorn.error").error(
                    "CodeBench API request failed: %s", type(error).__name__
                )
                response = _error(500, "internal_error", "API request failed")
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    async def datasets(request: Request) -> Response:
        if data is None:
            raise HTTPException(404)
        if request.query_params:
            raise HTTPException(422)
        return _json(await run_in_threadpool(data.datasets))

    async def review_stages(request: Request) -> Response:
        if request.query_params:
            raise HTTPException(422)
        return _json(ReviewStageList(stages=tuple(entry.stage for entry in registered)))

    async def table(request: Request) -> Response:
        if data is None:
            raise HTTPException(404)
        query = await _body(request, DatasetQueryRequest)
        return _json(await run_in_threadpool(data.query, request.path_params["stage"], query))

    async def artifact_partitions(request: Request) -> Response:
        key = await _body(request, ArtifactKey)
        return _json(await run_in_threadpool(artifact_data.partitions, key))

    async def artifact_table(request: Request) -> Response:
        query = await _body(request, ArtifactQuery)
        return _json(await run_in_threadpool(artifact_data.query, query))

    async def view(request: Request) -> Response:
        query = await _body(request, ReviewQueryRequest)
        return _json(await run_in_threadpool(backend(request).view, query))

    async def review_partitions(request: Request) -> Response:
        key = await _body(request, ReviewPartitionsRequest)
        stage_id = request.path_params["review_stage"]
        selected_backend = backend(request)
        if key.asset_key not in registry[stage_id].stage.asset_keys:
            raise HTTPException(404)
        partitions = await run_in_threadpool(selected_backend.partitions, scope_id=key.scope_id)
        artifact_id = review_artifact_id(key.asset_key)
        return _json(ReviewPartitionsResponse(
            partitions=tuple(partition for partition in partitions if partition.artifact_id in {"", artifact_id})
        ))

    async def next_pending(request: Request) -> Response:
        query = await _body(request, NextReviewRequest)
        item = await run_in_threadpool(backend(request).next_pending, query)
        return _json(item) if item is not None else JSONResponse(None)

    async def item(request: Request) -> Response:
        target = _target(request, EvidenceTarget)
        return _json(await run_in_threadpool(backend(request).item, target))

    async def decide(request: Request) -> Response:
        change = await _body(request, DecisionRequest)
        return _json(await run_in_threadpool(backend(request).decide, change))

    async def complete(request: Request) -> Response:
        expected = await _body(request, CompletionRequest)
        return _json(await run_in_threadpool(backend(request).complete, expected))

    async def reopen(request: Request) -> Response:
        expected = await _body(request, CompletionRequest)
        return _json(await run_in_threadpool(backend(request).reopen, expected))

    async def retract(request: Request) -> Response:
        change = await _body(request, RetractionRequest)
        return _json(await run_in_threadpool(backend(request).retract, change))

    async def continue_review(request: Request) -> Response:
        expected = await _body(request, CompletionRequest)
        return _json(await run_in_threadpool(backend(request).continue_review, expected))

    async def evidence(request: Request) -> Response:
        target = _target(request, EvidenceTarget)
        return _json(await run_in_threadpool(backend(request).evidence, target))

    async def download(request: Request) -> Response:
        if review is None:
            raise HTTPException(404)
        target = _target(request, PublicationTarget)
        payload = await run_in_threadpool(review.download, target)
        return Response(
            payload,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="commands.csv"'},
        )

    async def html_report(request: Request) -> Response:
        if data is None:
            raise HTTPException(404)
        if request.query_params:
            raise HTTPException(422)
        digest = TypeAdapter(Digest).validate_python(request.path_params["digest"])
        registry = data.registry

        def document() -> bytes:
            if "dataset_id" in request.path_params:
                dataset_id = TypeAdapter(Identifier).validate_python(request.path_params["dataset_id"])
                revision = TypeAdapter(Digest).validate_python(request.path_params["revision"])
                store = ObjectStore.from_environment(registry.storage(dataset_id, revision=revision))
                payload = store.read(f"reports/release-stats/{digest}.html")
                if sha256(payload) != digest:
                    raise IntegrityError("Release report does not match its content address")
                return payload
            store = ObjectStore.from_environment(registry.storage(CODEBENCH_DATASET_ID))
            return read_report(store, digest)

        try:
            payload = await run_in_threadpool(document)
        except FileNotFoundError as error:
            raise HTTPException(404) from error
        return Response(payload, media_type="text/html", headers={
            "Content-Security-Policy": "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; "
                                       "style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            "Referrer-Policy": "no-referrer",
        })

    return Starlette(
        routes=[
            Route("/reports/rules-eval/{digest}.html", html_report, methods=["GET"]),
            Route("/reports/release-stats/{dataset_id}/{revision}/{digest}.html", html_report, methods=["GET"]),
            Route("/datasets", datasets, methods=["GET"]),
            Route("/review-stages", review_stages, methods=["GET"]),
            Route("/data/{stage:path}", table, methods=["POST"]),
            Route("/artifacts/partitions", artifact_partitions, methods=["POST"]),
            Route("/artifacts/data", artifact_table, methods=["POST"]),
            Route("/review", view, methods=["POST"]),
            Route("/review/next", next_pending, methods=["POST"]),
            Route("/review/{batch_id}/item/{candidate_id}", item, methods=["GET"]),
            Route("/review/decision", decide, methods=["PUT"]),
            Route("/review/complete", complete, methods=["POST"]),
            Route("/review/reopen", reopen, methods=["POST"]),
            Route("/review/retract", retract, methods=["POST"]),
            Route("/review/continue", continue_review, methods=["POST"]),
            Route("/review/{batch_id}/evidence/{candidate_id}", evidence, methods=["GET"]),
            Route("/reviews/{review_stage}", view, methods=["POST"]),
            Route("/reviews/{review_stage}/partitions", review_partitions, methods=["POST"]),
            Route("/reviews/{review_stage}/next", next_pending, methods=["POST"]),
            Route("/reviews/{review_stage}/{batch_id}/item/{candidate_id}", item, methods=["GET"]),
            Route("/reviews/{review_stage}/decision", decide, methods=["PUT"]),
            Route("/reviews/{review_stage}/complete", complete, methods=["POST"]),
            Route("/reviews/{review_stage}/reopen", reopen, methods=["POST"]),
            Route("/reviews/{review_stage}/retract", retract, methods=["POST"]),
            Route("/reviews/{review_stage}/continue", continue_review, methods=["POST"]),
            Route("/reviews/{review_stage}/{batch_id}/evidence/{candidate_id}", evidence, methods=["GET"]),
            Route("/publications/{publication_id}/commands.csv", download, methods=["GET"]),
        ],
        middleware=[Middleware(BaseHTTPMiddleware, dispatch=boundary)],
        exception_handlers={HTTPException: _http_error},
    )
