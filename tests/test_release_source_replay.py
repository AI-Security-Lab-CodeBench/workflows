from unittest import TestCase

from test_repository import repository_config_fixture

from codebench_pipeline.dataset_records import CandidateRecord
from codebench_pipeline.grounding_sources import RepositoryCandidate
from codebench_pipeline.guarded_publication_source_replay import verify_extracted_command
from codebench_pipeline.repository_etl import authorize_adapter, repository_rows, source_span
from codebench_pipeline.repository_receipts import canonical, sha256
from codebench_pipeline.source_transform_contract import TRANSFORM_OPTIONS, TransformContext
from codebench_pipeline.storage import IntegrityError


class ReleaseSourceReplayTests(TestCase):
    def test_exact_transformed_row_is_bound_to_its_original_capture_and_position(self) -> None:
        origin = next(o for o in repository_config_fixture().documentation if o.scope == "aws_examples")
        raw = b"Example::\r\n\r\n    aws example inspect --filter 'two\r\n    lines'\r\n"
        context = TransformContext("fixture", "https://example.org/manual", sha256(raw),
                                   TRANSFORM_OPTIONS.validate_json(origin.transform.options_json))
        extracted, = repository_rows(raw.decode(), authorize_adapter(origin.transform), context)
        self.assertNotIn(extracted.command.encode(), raw)
        source = RepositoryCandidate(
            source_id=context.source_id, origin_id=origin.origin_id, source_url=context.source_url,
            capture_key="blobs/fixture", capture_sha256=context.source_sha256,
            source_position=extracted.source_position, source_span=source_span(raw.decode(), extracted.source_position),
            license=origin.license_id, attribution=origin.attribution,
        )
        identity = sha256(f"fixture\n{extracted.source_position}\n{extracted.command}".encode())
        candidate = CandidateRecord(
            **extracted.model_dump(), source_id="documentation:fixture", source_url=context.source_url,
            util="aws", candidate_id=f"documentation:{identity}", risk_candidates=[],
        )
        pin = canonical(origin.model_dump(mode="json"))
        verify_extracted_command(candidate, identity, source, raw, pin)
        for edit in ({"command": extracted.command + " altered"}, {"context": "different"},
                     {"source_position": "document; lines 1:1"}, {"transformations": []}):
            with self.subTest(edit=edit), self.assertRaises(IntegrityError):
                verify_extracted_command(candidate.model_copy(update=edit), identity, source, raw, pin)
