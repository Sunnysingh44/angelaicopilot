"""Unit tests for scripts/analyse_data_room.py (TASK 027).

Deterministic: no Ollama, Qdrant, GPU, network access, real documents or
external services. Every application module the runner imports is replaced
by a lightweight stub registered in sys.modules before the runner is
loaded, so the tests exercise the runner's own control flow, validation,
discovery, exit codes and its delegation to the existing services.

Run with::

    PYTHONPATH=. python -m pytest tests/unit/test_analyse_data_room.py -v
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_SOURCE = (REPO_ROOT / "scripts" / "analyse_data_room.py").read_text(
    encoding="utf-8"
)


# ---------------------------------------------------------------------------
# Stub application modules (installed before the runner is imported)
# ---------------------------------------------------------------------------


class _StubCatalogue:
    """Stand-in for the existing DocumentCatalogue (first-run schema call)."""

    def __init__(self, database_path):
        self.database_path = Path(database_path)
        self.initialised = False

    def initialise(self):
        self.initialised = True


class _RecordingPipeline:
    """Stand-in for the existing DocumentPipeline (checksum dedupe included)."""

    instances: list["_RecordingPipeline"] = []
    markdown_dir: Path | None = None  # when set, records carry a real .md file
    as_skipped: bool = False  # when set, documents are reported as unchanged

    def __init__(self, database_path, output_root, **kwargs):
        self.database_path = Path(database_path)
        self.output_root = Path(output_root)
        self.init_kwargs = kwargs
        self.catalogue = _StubCatalogue(database_path)
        self.calls: list[list[Path]] = []
        _RecordingPipeline.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return None

    def process_documents(self, input_paths):
        paths = list(input_paths)
        self.calls.append(paths)
        return _batch_report(
            paths,
            markdown_dir=_RecordingPipeline.markdown_dir,
            as_skipped=_RecordingPipeline.as_skipped,
        )


class _RecordingChunker:
    """Stand-in for the existing Chunker."""

    instances: list["_RecordingChunker"] = []

    def __init__(self, *args, **kwargs):
        self.calls: list[tuple[str, object]] = []
        _RecordingChunker.instances.append(self)

    def chunk(self, content, metadata):
        self.calls.append((content, metadata))
        checksum = getattr(metadata, "checksum", "checksum")
        return [SimpleNamespace(chunk_id=f"{checksum}:0", content=content[:64])]


class _RecordingEmbeddingService:
    """Stand-in for the existing EmbeddingService."""

    instances: list["_RecordingEmbeddingService"] = []

    def __init__(self, config=None, **kwargs):
        self.calls: list[list[object]] = []
        _RecordingEmbeddingService.instances.append(self)

    def embed_chunks(self, chunks):
        chunks = list(chunks)
        self.calls.append(chunks)
        return [
            SimpleNamespace(chunk_id=getattr(chunk, "chunk_id", "c"), embedding=[0.0])
            for chunk in chunks
        ]

    def close(self):
        pass


class _RecordingVectorStore:
    """Stand-in for the existing QdrantVectorStore."""

    instances: list["_RecordingVectorStore"] = []

    def __init__(self, config=None):
        self.upserts: list[list[object]] = []
        self.deletes: list[str] = []
        _RecordingVectorStore.instances.append(self)

    def upsert(self, embedded_chunks):
        embedded_chunks = list(embedded_chunks)
        self.upserts.append(embedded_chunks)
        return len(embedded_chunks)

    def delete_document(self, document_checksum):
        self.deletes.append(document_checksum)
        return 0

    def close(self):
        pass


class _Noop:
    """Constructor-tolerant stand-in for infrastructure components."""

    def __init__(self, *args, **kwargs):
        pass

    def close(self):
        pass


class _Settings:
    """Stand-in for LLMSettings.from_env().to_config()."""

    @classmethod
    def from_env(cls):
        return SimpleNamespace(to_config=lambda: object())


def _batch_report(paths, markdown_dir=None, as_skipped=False):
    """Build an object shaped like the existing BatchReport."""
    records = []
    for index, path in enumerate(paths):
        record = SimpleNamespace(source_path=str(path), checksum=f"ck{index:02d}")
        if markdown_dir is not None:
            markdown_path = markdown_dir / (path.name + ".md")
            markdown_path.write_text(
                f"# Test markdown for {path.name}\n", encoding="utf-8"
            )
            record.markdown_path = str(markdown_path)
        records.append(record)
    if as_skipped:
        return SimpleNamespace(processed=[], skipped=records, failed=[], ok=True)
    return SimpleNamespace(processed=records, skipped=[], failed=[], ok=True)


def _stub_modules() -> dict[str, types.ModuleType]:
    """Create stub app modules covering every import the runner performs."""

    class ScoringError(ValueError):
        """Stand-in for the existing ScoringError."""

    orchestrator = types.ModuleType("app.services.investment_analysis")

    class PipelineStageError(RuntimeError):
        def __init__(self, stage, cause):
            super().__init__(f"stage {stage} failed: {cause}")
            self.stage = stage
            self.cause = cause

    class InvestmentAnalysisService:
        instances: list["InvestmentAnalysisService"] = []

        def __init__(self, **collaborators):
            self.collaborators = collaborators
            self.requests: list[object] = []
            self.memo = SimpleNamespace(
                investment_score=7.4,
                recommendation="INVEST",
                executive_summary="Summary",
            )
            InvestmentAnalysisService.instances.append(self)

        def analyze(self, request):
            self.requests.append(request)
            return self.memo

    orchestrator.InvestmentAnalysisService = InvestmentAnalysisService
    orchestrator.PipelineStageError = PipelineStageError

    document_pipeline = types.ModuleType("app.services.document_pipeline")
    document_pipeline.DocumentPipeline = _RecordingPipeline
    document_pipeline.BatchReport = object

    watcher = types.ModuleType("app.services.document_watcher")
    watcher.SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".pptx", ".xlsx"})

    memo = types.ModuleType("app.services.investment_memo")
    memo.calls: list[dict] = []
    memo.render_calls = 0
    memo.InvestmentMemo = object

    class EvidenceItem:
        """Stand-in for the memo builder's EvidenceItem value type."""

        def __init__(
            self,
            id,
            claim,
            source_document,
            source_location,
            confidence=None,
            excerpt=None,
        ):
            self.id = id
            self.claim = claim
            self.source_document = source_document
            self.source_location = source_location
            self.confidence = confidence
            self.excerpt = excerpt

    memo.EvidenceItem = EvidenceItem

    def build_investment_memo(**kwargs):
        memo.calls.append(kwargs)
        return SimpleNamespace(
            investment_score=7.4, recommendation="INVEST", executive_summary="Summary"
        )

    def render_memo_markdown(memo_obj):
        memo.render_calls += 1
        return "# Investment Memo"

    memo.build_investment_memo = build_investment_memo
    memo.render_memo_markdown = render_memo_markdown

    exporter = types.ModuleType("app.core.markdown_export")
    exporter.calls = []

    def write_markdown(markdown, output_file):
        exporter.calls.append((markdown, Path(output_file)))
        return Path(output_file)

    exporter.write_markdown = write_markdown
    exporter.path_id = lambda path: path.resolve().parent.name

    chunking = types.ModuleType("app.rag.chunking")
    chunking.Chunker = _RecordingChunker
    chunking.Chunk = object

    modules = {
        "app": types.ModuleType("app"),
        "app.core": types.ModuleType("app.core"),
        "app.core.investment_analysis_engine": types.ModuleType(
            "app.core.investment_analysis_engine"
        ),
        "app.core.markdown_export": exporter,
        "app.embeddings": types.ModuleType("app.embeddings"),
        "app.embeddings.service": types.ModuleType("app.embeddings.service"),
        "app.llm": types.ModuleType("app.llm"),
        "app.llm.config": types.ModuleType("app.llm.config"),
        "app.llm.service": types.ModuleType("app.llm.service"),
        "app.rag": types.ModuleType("app.rag"),
        "app.rag.chunking": chunking,
        "app.rag.evidence": types.ModuleType("app.rag.evidence"),
        "app.rag.investor_analysis_prompt_builder": types.ModuleType(
            "app.rag.investor_analysis_prompt_builder"
        ),
        "app.rag.rag_service": types.ModuleType("app.rag.rag_service"),
        "app.rag.structured_analysis_contract": types.ModuleType(
            "app.rag.structured_analysis_contract"
        ),
        "app.rag.vector_store": types.ModuleType("app.rag.vector_store"),
        "app.services": types.ModuleType("app.services"),
        "app.services.document_pipeline": document_pipeline,
        "app.services.document_watcher": watcher,
        "app.services.investment_analysis": orchestrator,
        "app.services.investment_memo": memo,
        "app.services.investment_scoring": types.ModuleType(
            "app.services.investment_scoring"
        ),
    }
    modules["app.services.investment_scoring"].ScoringError = ScoringError
    modules["app.core.investment_analysis_engine"].InvestmentAnalysisEngine = _Noop
    modules["app.embeddings.service"].EmbeddingService = _RecordingEmbeddingService
    modules["app.embeddings.service"].EmbeddingConfig = _Noop
    modules["app.llm.config"].LLMSettings = _Settings
    modules["app.llm.service"].LocalLLMService = _Noop
    modules["app.rag.evidence"].assemble_evidence = lambda results: SimpleNamespace(
        items=[]
    )
    modules[
        "app.rag.investor_analysis_prompt_builder"
    ].construct_investor_analysis_prompt = lambda question, evidence: None
    modules["app.rag.rag_service"].RAGService = _Noop
    modules["app.rag.structured_analysis_contract"].analysis_to_dict = lambda result: {}
    modules["app.rag.vector_store"].QdrantVectorStore = _RecordingVectorStore
    modules["app.rag.vector_store"].VectorStoreConfig = _Noop
    modules["app.services.investment_scoring"].score_investment_analysis = (
        lambda analysis: {}
    )
    return modules


@pytest.fixture(autouse=True)
def stubbed_app_modules(monkeypatch):
    """Register stub app modules, load the runner, clean up afterwards."""
    for stub in (
        _RecordingPipeline,
        _RecordingChunker,
        _RecordingEmbeddingService,
        _RecordingVectorStore,
    ):
        stub.instances.clear()
    _RecordingPipeline.markdown_dir = None
    _RecordingPipeline.as_skipped = False
    modules = _stub_modules()
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    runner = importlib.import_module("scripts.analyse_data_room")
    runner = importlib.reload(runner)
    yield SimpleNamespace(runner=runner, modules=modules)
    sys.modules.pop("scripts.analyse_data_room", None)


def _data_room(tmp_path: Path, *names: str) -> Path:
    """Create a data-room directory containing the given (empty) files."""
    room = tmp_path / "Acme_Corp"
    room.mkdir()
    for name in names:
        (room / name).write_bytes(b"")
    return room


def _happy(room: Path, fixture, *extra_args: str) -> int:
    """Run the runner's main() against a populated data room."""
    return fixture.runner.main(["analyse_data_room.py", *extra_args, str(room)])


# ---------------------------------------------------------------------------
# 1-4. Argument and path validation
# ---------------------------------------------------------------------------


def test_missing_argument_exits_with_usage_error(stubbed_app_modules):
    runner = stubbed_app_modules.runner
    assert runner.main(["analyse_data_room.py"]) == runner.EXIT_USAGE == 2


def test_flag_without_directory_exits_with_usage_error(stubbed_app_modules):
    runner = stubbed_app_modules.runner
    assert runner.main(["analyse_data_room.py", "--reindex"]) == runner.EXIT_USAGE == 2


def test_nonexistent_path_exits_nonzero(stubbed_app_modules, tmp_path):
    runner = stubbed_app_modules.runner
    code = runner.main(["analyse_data_room.py", str(tmp_path / "missing")])
    assert code == runner.EXIT_INVALID_PATH == 3


def test_file_instead_of_directory_exits_nonzero(stubbed_app_modules, tmp_path):
    room = _data_room(tmp_path, "deck.pdf")
    code = stubbed_app_modules.runner.main(
        ["analyse_data_room.py", str(room / "deck.pdf")]
    )
    assert code == stubbed_app_modules.runner.EXIT_INVALID_PATH == 3


def test_empty_data_room_exits_without_processing(stubbed_app_modules, tmp_path):
    runner = stubbed_app_modules.runner
    room = _data_room(tmp_path)
    assert (
        runner.main(["analyse_data_room.py", str(room)])
        == runner.EXIT_NO_DOCUMENTS
        == 4
    )
    pipeline = stubbed_app_modules.modules[
        "app.services.document_pipeline"
    ].DocumentPipeline
    assert pipeline.instances == [] or all(not i.calls for i in pipeline.instances)


# ---------------------------------------------------------------------------
# 5-6. Document discovery
# ---------------------------------------------------------------------------


def test_supported_documents_are_discovered(stubbed_app_modules, tmp_path):
    runner = stubbed_app_modules.runner
    room = _data_room(tmp_path, "a.pdf", "b.docx", "c.pptx", "d.xlsx")
    found = runner.discover_documents(room)
    assert [path.name for path in found] == ["a.pdf", "b.docx", "c.pptx", "d.xlsx"]


def test_unsupported_files_are_ignored(stubbed_app_modules, tmp_path):
    runner = stubbed_app_modules.runner
    room = _data_room(tmp_path, "a.pdf", "notes.txt", "photo.png", ".hidden.pdf")
    found = runner.discover_documents(room)
    assert [path.name for path in found] == [".hidden.pdf", "a.pdf"]


# ---------------------------------------------------------------------------
# 7-8. Existing services are invoked
# ---------------------------------------------------------------------------


def test_existing_document_pipeline_is_invoked(stubbed_app_modules, tmp_path):
    room = _data_room(tmp_path, "a.pdf", "b.docx")
    assert _happy(room, stubbed_app_modules) == 0
    pipeline = stubbed_app_modules.modules[
        "app.services.document_pipeline"
    ].DocumentPipeline.instances[-1]
    assert len(pipeline.calls) == 1
    assert sorted(str(p) for p in pipeline.calls[0]) == sorted(
        str(p) for p in room.iterdir()
    )


def test_catalogue_is_initialised_before_processing(stubbed_app_modules, tmp_path):
    """First-run safety: the catalogue schema must exist before dedupe reads."""
    room = _data_room(tmp_path, "a.pdf")
    assert _happy(room, stubbed_app_modules) == 0
    pipeline = stubbed_app_modules.modules[
        "app.services.document_pipeline"
    ].DocumentPipeline.instances[-1]
    assert pipeline.catalogue.initialised is True


def test_existing_orchestrator_is_invoked(stubbed_app_modules, tmp_path):
    service_cls = stubbed_app_modules.modules[
        "app.services.investment_analysis"
    ].InvestmentAnalysisService
    service_cls.instances.clear()
    room = _data_room(tmp_path, "a.pdf")
    assert _happy(room, stubbed_app_modules) == 0
    assert len(service_cls.instances) == 1
    service = service_cls.instances[-1]
    assert len(service.requests) == 1
    assert service.requests[0].company_name == "Acme_Corp"


# ---------------------------------------------------------------------------
# 9. Company identifier
# ---------------------------------------------------------------------------


def test_company_identifier_derived_from_directory_name(stubbed_app_modules, tmp_path):
    runner = stubbed_app_modules.runner
    room = tmp_path / "Bug_Biome"
    room.mkdir()
    assert runner.derive_company_identifier(room) == "Bug_Biome"


# ---------------------------------------------------------------------------
# 10-11. Memo export and output path
# ---------------------------------------------------------------------------


def test_memo_exported_through_existing_exporter(stubbed_app_modules, tmp_path):
    exporter = stubbed_app_modules.modules["app.core.markdown_export"]
    exporter.calls.clear()
    memo_module = stubbed_app_modules.modules["app.services.investment_memo"]
    memo_module.render_calls = 0
    room = _data_room(tmp_path, "a.pdf")
    assert _happy(room, stubbed_app_modules) == 0
    assert memo_module.render_calls == 1
    assert len(exporter.calls) == 1
    markdown, output_file = exporter.calls[0]
    assert markdown == "# Investment Memo"
    assert output_file.parts[-4:] == (
        "exports",
        "Acme_Corp",
        tmp_path.name,
        "investment_memo.md",
    )


def test_output_path_is_beneath_data_exports(stubbed_app_modules):
    runner = stubbed_app_modules.runner
    export_root = Path("data") / "exports"
    path = runner.memo_output_path(Path("rooms") / "Bug_Biome", export_root)
    assert path == Path("data/exports/Bug_Biome/rooms/investment_memo.md")


def test_same_named_data_rooms_export_separate_memos(stubbed_app_modules, tmp_path):
    exporter = stubbed_app_modules.modules["app.core.markdown_export"]
    exporter.calls.clear()
    for parent in ("clients", "archive"):
        (tmp_path / parent).mkdir()
        room = _data_room(tmp_path / parent, "a.pdf")
        assert _happy(room, stubbed_app_modules) == 0
    first, second = (output_file for _, output_file in exporter.calls)
    assert first != second


# ---------------------------------------------------------------------------
# 12-13. Exit codes
# ---------------------------------------------------------------------------


def test_successful_run_exits_zero(stubbed_app_modules, tmp_path):
    room = _data_room(tmp_path, "a.pdf", "b.docx", "c.pptx", "d.xlsx")
    assert _happy(room, stubbed_app_modules) == 0


def test_pipeline_failure_exits_nonzero_and_produces_no_memo(
    stubbed_app_modules, tmp_path, monkeypatch
):
    service_cls = stubbed_app_modules.modules[
        "app.services.investment_analysis"
    ].InvestmentAnalysisService
    exporter = stubbed_app_modules.modules["app.core.markdown_export"]
    exporter.calls.clear()

    def failing_analyze(self, request):
        raise stubbed_app_modules.modules[
            "app.services.investment_analysis"
        ].PipelineStageError(
            SimpleNamespace(value="scoring"), RuntimeError("ollama down")
        )

    monkeypatch.setattr(service_cls, "analyze", failing_analyze)
    room = _data_room(tmp_path, "a.pdf")
    code = _happy(room, stubbed_app_modules)
    assert code == stubbed_app_modules.runner.EXIT_PIPELINE_FAILURE == 5
    assert exporter.calls == []


# ---------------------------------------------------------------------------
# Indexing stage (chunk -> embed -> vector store)
# ---------------------------------------------------------------------------


def test_indexing_uses_existing_chunking_embedding_and_store(
    stubbed_app_modules, tmp_path
):
    """Processed documents are chunked, embedded and upserted via the stubs."""
    _RecordingPipeline.markdown_dir = tmp_path / "markdown"
    _RecordingPipeline.markdown_dir.mkdir()
    room = _data_room(tmp_path, "a.pdf", "b.docx")
    assert _happy(room, stubbed_app_modules) == 0

    chunker = _RecordingChunker.instances[-1]
    # Indexing creates the first embedder/store; build_investment_service
    # creates later ones for the RAG service, so index [0] is the indexer's.
    embedder = _RecordingEmbeddingService.instances[0]
    store = _RecordingVectorStore.instances[0]
    assert len(chunker.calls) == 2
    assert all("Test markdown" in content for content, _ in chunker.calls)
    assert len(embedder.calls) == 2
    assert sum(len(batch) for batch in store.upserts) == 2
    assert store.deletes == ["ck00", "ck01"]


def test_skipped_documents_are_not_indexed_by_default(stubbed_app_modules, tmp_path):
    """Unchanged (catalogue-reused) documents are not re-embedded."""
    _RecordingPipeline.markdown_dir = tmp_path / "markdown"
    _RecordingPipeline.markdown_dir.mkdir()
    _RecordingPipeline.as_skipped = True
    room = _data_room(tmp_path, "a.pdf")
    assert _happy(room, stubbed_app_modules) == 0
    assert _RecordingChunker.instances == [] or all(
        not chunker.calls for chunker in _RecordingChunker.instances
    )


def test_reindex_flag_indexes_catalogued_documents(stubbed_app_modules, tmp_path):
    """--reindex (re)embeds documents reused from the catalogue."""
    _RecordingPipeline.markdown_dir = tmp_path / "markdown"
    _RecordingPipeline.markdown_dir.mkdir()
    _RecordingPipeline.as_skipped = True
    room = _data_room(tmp_path, "a.pdf")
    assert _happy(room, stubbed_app_modules, "--reindex") == 0
    chunker = _RecordingChunker.instances[-1]
    # Index [0]: indexing runs before build_investment_service creates
    # the RAG service's own store instance.
    store = _RecordingVectorStore.instances[0]
    assert len(chunker.calls) == 1
    assert sum(len(batch) for batch in store.upserts) == 1


# ---------------------------------------------------------------------------
# Output envelope normalisation (discovered on real runs)
# ---------------------------------------------------------------------------


def test_unwrap_envelope_prefers_answer_object(stubbed_app_modules):
    """An {"answer": {...}, "sources": [...]} envelope yields the analysis."""
    runner = stubbed_app_modules.runner
    raw = '{"answer": {"company_overview": {}}, "sources": []}'
    assert json.loads(runner._unwrap_envelope(raw)) == {"company_overview": {}}


def test_unwrap_envelope_strips_code_fences(stubbed_app_modules):
    """Fenced envelope output is unwrapped to the inner analysis object."""
    runner = stubbed_app_modules.runner
    raw = '```json\n{"answer": {"company_overview": {}}, "sources": []}\n```'
    assert json.loads(runner._unwrap_envelope(raw)) == {"company_overview": {}}


def test_unwrap_envelope_passes_through_clean_contract(stubbed_app_modules):
    """Contract-shaped output without an envelope is returned unchanged."""
    runner = stubbed_app_modules.runner
    raw = '{"company_overview": {}, "overall_assessment": "mixed"}'
    assert json.loads(runner._unwrap_envelope(raw)) == json.loads(raw)


def test_derive_assessment_maps_models_own_words(stubbed_app_modules):
    """An object-shaped assessment maps to the enum via the model's words."""
    runner = stubbed_app_modules.runner
    section = {"analysis": "BugBiome shows promise with strong support."}
    assert runner._derive_assessment(section) == "promising"


def test_normalise_converts_section_shaped_assessment(stubbed_app_modules):
    """A 17th-section overall_assessment becomes the derived enum string.

    The other sections are defaulted to the contract's empty form, so the
    expected output carries all 16 sections plus the derived assessment.
    """
    runner = stubbed_app_modules.runner
    raw = json.dumps(
        {
            "company_overview": {},
            "overall_assessment": {
                "facts": ["x"],
                "analysis": "The opportunity is concerning overall.",
                "missing": [],
                "source_refs": [],
            },
        }
    )
    empty = {"facts": [], "analysis": [], "missing": [], "source_refs": []}
    expected = {name: dict(empty) for name in runner._CONTRACT_SECTIONS}
    expected["overall_assessment"] = "concerning"
    assert json.loads(runner._normalise_contract_output(raw)) == expected


def test_complete_assessment_derives_from_section_text(stubbed_app_modules):
    """When all sections exist but the key is omitted, it is derived."""
    runner = stubbed_app_modules.runner
    payload = {name: {} for name in runner._CONTRACT_SECTIONS}
    payload["key_strengths"] = {
        "facts": [],
        "analysis": "The opportunity shows promise with strong support.",
        "missing": [],
        "source_refs": [],
    }
    result = runner._complete_assessment(json.dumps(payload))
    assert result is not None
    assert json.loads(result)["overall_assessment"] == "promising"


def test_complete_assessment_returns_none_when_sections_missing(
    stubbed_app_modules,
):
    """Incomplete sections are never papered over."""
    runner = stubbed_app_modules.runner
    partial = {"company_overview": {}}
    assert runner._complete_assessment(json.dumps(partial)) is None


def test_complete_assessment_returns_none_when_key_present(stubbed_app_modules):
    """An existing overall_assessment is never overridden."""
    runner = stubbed_app_modules.runner
    payload = {name: {} for name in runner._CONTRACT_SECTIONS}
    payload["overall_assessment"] = "mixed"
    assert runner._complete_assessment(json.dumps(payload)) is None


def test_normalise_passes_clean_contract_through(stubbed_app_modules):
    """A complete, already-valid object is returned without alteration."""
    runner = stubbed_app_modules.runner
    empty = {"facts": [], "analysis": [], "missing": [], "source_refs": []}
    full = {name: dict(empty) for name in runner._CONTRACT_SECTIONS}
    full["overall_assessment"] = "mixed"
    raw = json.dumps(full)
    assert json.loads(runner._normalise_contract_output(raw)) == full


def test_normalise_wraps_bare_string_section_fields(stubbed_app_modules):
    """Bare-string list fields are wrapped; non-object refs are dropped."""
    runner = stubbed_app_modules.runner
    raw = json.dumps(
        {
            "company_overview": {
                "facts": "BugBiome develops microbial insecticides.",
                "analysis": "",
                "missing": None,
                "source_refs": ["1", {"document": "a.pdf", "chunk_id": "c1"}],
            },
            "overall_assessment": "mixed",
        }
    )
    result = json.loads(runner._normalise_contract_output(raw))
    section = result["company_overview"]
    assert section["facts"] == ["BugBiome develops microbial insecticides."]
    assert section["analysis"] == []
    assert section["missing"] == []
    assert section["source_refs"] == [{"document": "a.pdf", "chunk_id": "c1"}]
    assert result["overall_assessment"] == "mixed"


def test_complete_assessment_prefers_explicit_signal(stubbed_app_modules):
    """A clear word in the section text wins over the neutral default."""
    runner = stubbed_app_modules.runner
    payload = {name: {} for name in runner._CONTRACT_SECTIONS}
    payload["key_concerns"] = {
        "facts": [],
        "analysis": "The regulatory position is concerning.",
        "missing": [],
        "source_refs": [],
    }
    result = runner._complete_assessment(json.dumps(payload))
    assert result is not None
    assert json.loads(result)["overall_assessment"] == "concerning"


def test_complete_assessment_defaults_to_mixed_when_ambiguous(stubbed_app_modules):
    """Ambiguous section text settles on the neutral contract example."""
    runner = stubbed_app_modules.runner
    payload = {name: {} for name in runner._CONTRACT_SECTIONS}
    payload["company_overview"] = {
        "facts": ["BugBiome develops microbial insecticides."],
        "analysis": "The position is hard to judge on current data.",
        "missing": [],
        "source_refs": [],
    }
    result = runner._complete_assessment(json.dumps(payload))
    assert result is not None
    assert json.loads(result)["overall_assessment"] == "mixed"


def test_complete_assessment_returns_none_on_empty_sections(stubbed_app_modules):
    """No text means nothing can be classified - the contract decides."""
    runner = stubbed_app_modules.runner
    payload = {name: {} for name in runner._CONTRACT_SECTIONS}
    assert runner._complete_assessment(json.dumps(payload)) is None


# ---------------------------------------------------------------------------
# 14-19. No duplicated business logic; existing components reused
# ---------------------------------------------------------------------------


def test_runner_contains_no_document_parsing():
    # Catch real parsing *implementations* (imports/calls), not prose.
    for forbidden in (
        "docling",  # e.g. "from docling ..." or "import docling"
        "DocumentConverter",
        "python-docx",
        "openpyxl",
        "pdfminer",
        "import fitz",
    ):
        assert forbidden not in RUNNER_SOURCE


def test_runner_contains_no_scoring_implementation():
    assert "def score_investment" not in RUNNER_SOURCE
    assert "CATEGORY_WEIGHTS" not in RUNNER_SOURCE


def test_runner_contains_no_red_flag_detection():
    lowered = RUNNER_SOURCE.lower()
    assert "def detect_red_flags" not in lowered
    assert "red_flag_rules" not in lowered
    assert "flag_patterns" not in lowered


def test_runner_contains_no_embedding_implementation():
    assert "def embed" not in RUNNER_SOURCE
    assert "numpy" not in RUNNER_SOURCE
    assert "cosine" not in RUNNER_SOURCE.lower()


def test_runner_contains_no_vector_store_implementation():
    assert "qdrant_client" not in RUNNER_SOURCE
    assert "class QdrantVectorStore" not in RUNNER_SOURCE
    assert "PointStruct" not in RUNNER_SOURCE


def test_runner_contains_no_chunking_implementation():
    assert "class Chunker" not in RUNNER_SOURCE
    assert "def chunk(" not in RUNNER_SOURCE


def test_runner_reuses_existing_components():
    for reused in (
        "from app.services.document_pipeline import",
        "from app.services.document_watcher import SUPPORTED_EXTENSIONS",
        "from app.services.investment_analysis import",
        "from app.services.investment_memo import",
        "from app.core.markdown_export import path_id, write_markdown",
        "from app.rag.chunking import",
    ):
        assert reused in RUNNER_SOURCE


# ---------------------------------------------------------------------------
# 20. Application-code guard (first real run, 2026-08-27)
# ---------------------------------------------------------------------------

PARSER_SOURCE = (REPO_ROOT / "app" / "parsers" / "parser.py").read_text(
    encoding="utf-8"
)


def test_document_parser_returns_canonical_parse_result_for_xlsx():
    """DocumentParser.parse() must not leak the XLSX parser's ParseResult.

    app/core/metadata.py validates isinstance(parse_result, ParseResult)
    against this module's canonical class; returning the XLSX parser's own
    dataclass makes every .xlsx fail at the [extract] stage with
    "Invalid parse result" (discovered on the first real data-room run).
    """
    assert "return self._xlsx_parser.parse(path)" not in PARSER_SOURCE


# ---------------------------------------------------------------------------
# TASK 027.1 — scoring-input preservation regressions
# ---------------------------------------------------------------------------


def test_normalise_preserves_scoring_signals_block(stubbed_app_modules):
    """The normaliser must NOT drop scoring_signals (the 027.1 root cause)."""
    runner = stubbed_app_modules.runner
    payload = {name: {} for name in runner._CONTRACT_SECTIONS}
    payload["overall_assessment"] = "mixed"
    payload["scoring_signals"] = {
        "team": {
            "signals": {"relevant_founder_experience": "extensive"},
            "contradictions": [],
        }
    }
    out = json.loads(runner._normalise_contract_output(json.dumps(payload)))
    assert "scoring_signals" in out
    assert (
        out["scoring_signals"]["team"]["signals"]["relevant_founder_experience"]
        == "extensive"
    )


def test_normalise_still_drops_genuine_extra_keys(stubbed_app_modules):
    """Non-contract noise keys are still dropped after the fix."""
    runner = stubbed_app_modules.runner
    payload = {name: {} for name in runner._CONTRACT_SECTIONS}
    payload["overall_assessment"] = "mixed"
    payload["insights"] = ["noise"]
    out = json.loads(runner._normalise_contract_output(json.dumps(payload)))
    assert "insights" not in out
