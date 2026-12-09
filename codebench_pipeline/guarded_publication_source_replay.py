"""Verify nonliteral repository examples against the original reviewed extractor."""

from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.grounding_sources import RepositoryCandidate
from codebench_pipeline.repository_config import RepositoryOrigin
from codebench_pipeline.repository_etl import authorize_adapter, repository_rows
from codebench_pipeline.repository_receipts import sha256
from codebench_pipeline.source_transform_contract import TRANSFORM_OPTIONS, TransformContext
from codebench_pipeline.storage import IntegrityError


def verify_extracted_command(
    candidate: CandidateRecord, original_id: str, source: RepositoryCandidate, body: bytes, origin_bytes: bytes
) -> None:
    origin = RepositoryOrigin.model_validate_json(origin_bytes)
    adapter = authorize_adapter(origin.transform)
    context = TransformContext(
        source.source_id, source.source_url, source.capture_sha256,
        TRANSFORM_OPTIONS.validate_json(adapter.transform.options_json),
    )
    identity = sha256(f"{source.source_id}\n{candidate.source_position}\n{candidate.command}".encode())
    if identity == original_id and any(
        row.source_position == candidate.source_position
        and row.command == candidate.command
        and row.context == candidate.context
        and row.transformations == candidate.transformations
        for row in repository_rows(body.decode(), adapter, context)
    ):
        return
    raise IntegrityError("Repository command at its recorded source span did not match extractor replay")
