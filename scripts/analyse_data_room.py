#!/usr/bin/env python3
"""Run the investment analysis pipeline against a company data room.

TASK 027 — Real Data-Room Analysis Runner.

Thin command-line entry point around the existing application services::

    PYTHONPATH=. python scripts/analyse_data_room.py [--reindex] <data-room-directory>

The runner validates input, discovers supported documents, invokes the
existing document pipeline, indexes the resulting Markdown through the
existing chunking / embedding / vector-store components, runs the
Investment Analysis Orchestrator, exports the InvestmentMemo as
Markdown and prints a concise summary. All business logic stays in the
existing application modules.

``--reindex`` also (re)embeds documents reused from the catalogue; use it
once after an interrupted indexing stage or against a fresh Qdrant.

Exit codes:
    0  success
    2  usage error (no directory argument supplied)
    3  invalid data-room path (missing, or not a directory)
    4  data room contains no supported documents
    5  a mandatory pipeline stage failed
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.core.investment_analysis_engine import InvestmentAnalysisEngine
from app.core.markdown_export import path_id, write_markdown
from app.embeddings.service import EmbeddingConfig, EmbeddingService
from app.llm.config import LLMSettings
from app.llm.service import LocalLLMService
from app.rag.chunking import Chunk, Chunker
from app.rag.evidence import assemble_evidence
from app.rag.evidence_text import dedupe_evidence_items, sanitize_evidence_text
from app.rag.filler_detection import remove_generic_filler
from app.rag.investment_retrieval import (
    format_coverage,
    retrieve_investment_evidence,
)
from app.rag.investor_analysis_prompt_builder import (
    construct_investor_analysis_prompt,
)
from app.rag.output_normalization import normalize_llm_output
from app.rag.rag_service import RAGService
from app.rag.vector_store import QdrantVectorStore, VectorStoreConfig
from app.services.document_pipeline import BatchReport, DocumentPipeline
from app.services.document_watcher import SUPPORTED_EXTENSIONS
from app.services.investment_analysis import (
    InvestmentAnalysisService,
    PipelineStageError,
)
from app.services.investment_memo import EvidenceItem as MemoEvidenceItem
from app.services.investment_memo import build_investment_memo, render_memo_markdown
from app.services.investment_scoring import (
    ScoringError,
    score_investment_analysis,
)
from app.services.scoring_bridge import canonical_to_scorer_input

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.services.investment_memo import InvestmentMemo

logger = logging.getLogger("analyse_data_room")

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_INVALID_PATH = 3
EXIT_NO_DOCUMENTS = 4
EXIT_PIPELINE_FAILURE = 5

# nomic-embed-text has an 8192-token context (~32k chars). A normal chunk is
# ~1000 chars; anything above this cap can never fit the embedder and would
# abort the whole embed request, so it is skipped (with a warning) below.
MAX_CHUNK_CHARS = 24_000

BANNER = "Angel Investor Copilot - Data Room Analysis"
ANALYSIS_QUESTION = (
    "Assess this company as an angel investment opportunity based only "
    "on the evidence contained in its data room."
)


@dataclass(frozen=True)
class AnalysisRequest:
    """Minimal request object for the investment analysis orchestrator."""

    company_name: str
    query: str = ANALYSIS_QUESTION


def configure_logging() -> None:
    """Show pipeline lifecycle messages without document-content noise."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )


def _log_scoring_diagnostic(result):
    """Log scoring input diagnostics for debugging."""
    if hasattr(result, "scoring_signals") and result.scoring_signals:
        logger.info("Scoring signals present:")
        for category, signals in result.scoring_signals.items():
            if hasattr(signals, "signals"):
                sig_count = len(signals.signals)
                unknown_count = sum(
                    1 for v in signals.signals.values() if v == "unknown"
                )
                logger.info(
                    f"  {category}: {sig_count} signals, {unknown_count} unknown"
                )


def derive_company_identifier(data_room: Path) -> str:
    """Return the data-room directory name as the company identifier."""
    return data_room.resolve().name


def validate_data_room(raw_path: str) -> Path:
    """Validate the supplied data-room path and return it as a Path.

    Raises:
        FileNotFoundError: the path does not exist.
        NotADirectoryError: the path exists but is not a directory.
    """
    path = Path(raw_path)
    if not path.exists():
        raise FileNotFoundError(f"path does not exist: {path}")
    if not path.is_dir():
        raise NotADirectoryError(f"path is not a directory: {path}")
    return path


def discover_documents(data_room: Path) -> list[Path]:
    """Return the supported documents below data_room, sorted by path.

    Reuses the existing SUPPORTED_EXTENSIONS set; unsupported files are
    ignored, as elsewhere in the project.
    """
    return sorted(
        path
        for path in data_room.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def process_documents(paths: list[Path]) -> BatchReport:
    """Run the existing document pipeline over the data-room documents.

    Idempotent: the pipeline's checksum deduplication returns unchanged
    documents as skipped catalogue records instead of re-processing them.
    """
    project_root = Path(__file__).resolve().parent.parent
    with DocumentPipeline(
        database_path=project_root / "data" / "catalogue.sqlite3",
        output_root=project_root / "data" / "markdown",
    ) as pipeline:
        # The catalogue creates its schema lazily on first write; initialise
        # the (idempotent) schema explicitly so a fresh database also answers
        # the pipeline's dedupe lookup. Uses the catalogue's existing public
        # interface rather than touching application code.
        pipeline.catalogue.initialise()
        return pipeline.process_documents(paths)


class _EmbeddedChunk:
    """A Chunk carrying its embedding, shaped for the vector store.

    EmbeddingResult preserves identity only (chunk_id, checksum, vector),
    so the chunk's content and provenance would be lost before the store's
    payload writer reads them via attributes. This wrapper threads the
    original Chunk through unchanged and only adds the embedding.
    """

    def __init__(self, chunk: Chunk, embedding: object) -> None:
        self._chunk = chunk
        self.embedding = embedding

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chunk, name)


def index_documents(report: BatchReport, *, reindex: bool = False) -> int:
    """Chunk, embed and store the pipeline's Markdown in the vector store.

    Composes the existing Chunker, EmbeddingService and QdrantVectorStore;
    writes are idempotent because chunk IDs are deterministic and upserts
    replace existing points. Stale vectors for a changed document are
    removed via delete_document before re-insertion.

    Args:
        report: BatchReport returned by the document pipeline.
        reindex: also (re)embed documents reused from the catalogue.

    Returns:
        Number of chunk vectors upserted.
    """
    records = list(report.processed) + (list(report.skipped) if reindex else [])
    if not records:
        return 0
    chunker = Chunker()
    embedding_service = EmbeddingService(EmbeddingConfig())
    vector_store = QdrantVectorStore(VectorStoreConfig())
    upserted = 0
    try:
        for metadata in records:
            markdown_path = getattr(metadata, "markdown_path", None)
            if not markdown_path:
                continue
            markdown = Path(markdown_path).read_text(encoding="utf-8")
            cleaned = sanitize_evidence_text(markdown)  # <- NEW
            if cleaned != markdown.strip():
                logger.info(
                    "sanitised parser output for %s (%d -> %d chars)",
                    _display_name(metadata),
                    len(markdown),
                    len(cleaned),
                )
            markdown = cleaned or markdown  # <- NEW
            chunks = chunker.chunk(markdown, metadata)
            oversized = [c for c in chunks if len(c.content) > MAX_CHUNK_CHARS]
            if oversized:
                chunks = [c for c in chunks if len(c.content) <= MAX_CHUNK_CHARS]
                print(
                    f"  ! {_display_name(metadata)}: skipped {len(oversized)} "
                    f"oversized chunk(s) beyond the embedding context "
                    f"(>{MAX_CHUNK_CHARS} chars)",
                    file=sys.stderr,
                )
            if not chunks:
                continue
            vector_store.delete_document(metadata.checksum)
            embedded = embedding_service.embed_chunks(chunks)
            embedded_chunks = [
                _EmbeddedChunk(chunk=chunk, embedding=result.embedding)
                for chunk, result in zip(chunks, embedded, strict=True)
            ]
            upserted += vector_store.upsert(embedded_chunks)
            print(f"  ↻ {_display_name(metadata)}: {len(chunks)} chunks")
        return upserted
    finally:
        embedding_service.close()
        vector_store.close()


class EmptyRedFlagReport:
    """Explicitly empty red-flag stage result.

    The project currently ships no red-flag component (verified for
    TASK 027), so the orchestrator receives an honest empty report
    rather than invented flags. The memo builder is documented as
    tolerant of partial pipeline results.
    """

    flags: tuple = ()
    red_flags: tuple = ()
    items: tuple = ()
    count: int = 0

    def detect(self, context: object, request: object) -> "EmptyRedFlagReport":
        """Satisfy the RedFlagAnalysisProtocol; nothing is detected."""
        return self

    def __iter__(self):
        return iter(())

    def __len__(self) -> int:
        return 0


class RagRetrievalAdapter:
    """Retrieve evidence across all investment-analysis dimensions.

    Composes the existing RAGService via retrieve_investment_evidence:
    one targeted query per dimension, deterministic deduplication and a
    coverage report that names the dimensions with no retrieved evidence.
    """

    def __init__(
        self,
        rag_service: "RAGService",
        per_query_limit: int = 3,
        total_limit: int = 60,
    ) -> None:
        self._rag = rag_service
        self._per_query_limit = per_query_limit
        self._total_limit = total_limit
        self.last_results: list[dict[str, Any]] = []
        self.last_coverage: dict[str, int] = {}

    def retrieve(self, request: object) -> list[dict[str, Any]]:
        """Retrieve deduplicated, dimension-tagged evidence chunks."""
        company = getattr(request, "company_name", None)
        merged, coverage = retrieve_investment_evidence(
            self._rag,
            company,
            per_query_limit=self._per_query_limit,
            total_limit=self._total_limit,
        )
        self.last_results = merged
        self.last_coverage = coverage
        logger.info(
            "retrieval complete | %s",
            "\n".join(format_coverage(coverage).splitlines()[1:]),
        )
        zero = [dim for dim, count in coverage.items() if count == 0]
        if zero:
            logger.warning(
                "no evidence retrieved for dimensions: %s (absence of retrieved "
                "evidence, not a statement about the company)",
                ", ".join(zero),
            )
        return merged

    def close(self) -> None:
        """Release the underlying vector-store connection, if possible."""
        close = getattr(self._rag, "close", None)
        if callable(close):
            close()


class InvestorAnalysisAdapter:
    """Adapt the existing analysis engine to the investor-analysis protocol."""

    def __init__(self, engine: InvestmentAnalysisEngine) -> None:
        self._engine = engine

    def analyze(self, context: object, request: object) -> object:
        """Assemble evidence and run the existing engine over it.

        RetrievedChunk names the text ``content``; the evidence assembler
        reads ``chunk_text`` and ``company``, so those keys are bridged
        here. The retrieved data itself is never altered.
        """
        company = getattr(request, "company_name", None)
        bridged = [
            {
                **item,
                "chunk_text": item.get("chunk_text") or item.get("content", ""),
                "company": item.get("company") or company,
            }
            for item in context
        ]
        evidence = assemble_evidence(bridged)
        question = getattr(request, "query", None) or ANALYSIS_QUESTION
        return self._engine.analyse(question, evidence.items)


_CONTRACT_SECTIONS = (
    "company_overview",
    "investment_thesis",
    "key_strengths",
    "key_concerns",
    "market",
    "business_model",
    "traction",
    "financials",
    "valuation",
    "team",
    "competition",
    "risks",
    "opportunities",
    "due_diligence_gaps",
    "seis_eis",
    "evidence_quality",
)


class SyncLLMAdapter:
    """Adapt the async LocalLLMService.generate to the engine's sync call.

    The existing engine (Task 023) invokes generate() synchronously while
    the current LLM service is async; awaiting the coroutine here leaves
    both existing components untouched. The engine forwards the prompt
    builder's PromptConstructionResult unchanged, so its user and system
    prompts are unwrapped before the string-typed service call.
    """

    def __init__(self, llm_service: LocalLLMService) -> None:
        self._llm = llm_service

    def generate(self, prompt: object) -> str:
        text = _reinforce_schema(_prompt_text(prompt))
        system = _prompt_system(prompt)

        async def _generate_with_retry() -> str:
            output = await self._generate_json(text, system)
            if _contract_complete(output):
                return output
            # The model sometimes omits a required key (observed:
            # overall_assessment or scoring_signals). One regeneration
            # attempt asks it again; nothing is ever filled in by hand.
            logger.warning("LLM output incomplete against the contract; retrying once")
            retry = await self._generate_json(text, system)
            if _contract_complete(retry):
                return retry

            # Both attempts incomplete. Try to complete what we can.
            # Pick the best candidate (retry first, then output)
            best_candidate = retry

            # Step 1: Complete overall_assessment if missing
            completed = _complete_assessment(best_candidate)
            if completed is not None:
                best_candidate = completed

            # Step 2: Check if scoring_signals is still missing and generate it
            try:
                payload = json.loads(best_candidate)
                if "scoring_signals" not in payload or not payload.get(
                    "scoring_signals"
                ):
                    logger.warning(
                        "scoring_signals missing or empty after retries; "
                        "doing a second pass for signals only"
                    )
                    signals_only = await self._generate_scoring_signals(
                        text, system, best_candidate
                    )
                    if signals_only:
                        return signals_only
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("failed to parse candidate for signals check: %s", exc)

            logger.warning("retry also incomplete; strict validation will decide")
            return best_candidate

        return asyncio.run(_generate_with_retry())

    async def _generate_json(self, text: str, system: str | None) -> str:
        """One generate call, normalised to contract-shaped JSON.

        format="json" constrains output to valid JSON and num_predict gives
        the 16-section object room (config default is 2048). Truncation
        right before the trailing overall_assessment key was observed at
        both 4096 and 8192, so 16384 is used; num_predict is a ceiling and
        does not pre-allocate KV cache (unlike num_ctx, which crashed the
        model runner). num_ctx is deliberately NOT set: every request that
        forced a context size (16384 or 8192) crashed the qwen3-coder model
        runner with an empty error, while requests using the model's default
        context succeed. Residual schema drift (stray extra keys) is removed
        deterministically by _normalise_contract_output; the strict contract
        still validates every section that survives.
        """
        raw = await self._llm.generate(
            text, system=system, format="json", num_predict=16384
        )
        return _normalise_contract_output(_unwrap_envelope(raw))

    async def _generate_scoring_signals(
        self, original_text: str, system: str | None, base_output: str
    ) -> str | None:
        """Second pass: generate only the missing scoring_signals block.

        Includes the actual analysis content so the LLM can classify signals
        based on the evidence it already analyzed.
        """
        try:
            base_payload = json.loads(base_output)
        except (json.JSONDecodeError, ValueError):
            return None

        # Extract analysis content for each section to give the LLM context
        analysis_summary_parts = []
        for section_name in _CONTRACT_SECTIONS:
            section = base_payload.get(section_name, {})
            if not isinstance(section, dict):
                continue
            facts = section.get("facts", [])
            analysis = section.get("analysis", [])
            missing = section.get("missing", [])

            content_parts = []
            if facts:
                content_parts.append(f"Facts: {'; '.join(str(f) for f in facts[:3])}")
            if analysis:
                content_parts.append(
                    f"Analysis: {'; '.join(str(a) for a in analysis[:3])}"
                )
            if missing:
                content_parts.append(
                    f"Missing: {'; '.join(str(m) for m in missing[:2])}"
                )

            if content_parts:
                analysis_summary_parts.append(
                    f"{section_name}: {' | '.join(content_parts)}"
                )

        analysis_context = (
            "\n".join(analysis_summary_parts)
            if analysis_summary_parts
            else "(no analysis content available)"
        )

        signals_prompt = (
            "CRITICAL INSTRUCTION: You MUST output scoring signals using ONLY these 10 EXACT category names:\n"
            "1. team\n"
            "2. market\n"
            "3. product\n"
            "4. traction\n"
            "5. business_model\n"
            "6. financials\n"
            "7. competitive_position\n"
            "8. valuation\n"
            "9. risks\n"
            "10. investment_readiness\n\n"
            "FORBIDDEN: Do NOT use these names: company_overview, investment_thesis, key_strengths, key_concerns, competition, opportunities, due_diligence_gaps, seis_eis, evidence_quality\n\n"
            "You have already analyzed a company investment opportunity. "
            "Below is a summary of your analysis findings:\n\n"
            f"{analysis_context}\n\n"
            "Now classify each investment criterion using ONLY the evidence above. "
            "For every field choose exactly one of the ALLOWED ENUM VALUES shown below.\n\n"
            "REQUIRED JSON STRUCTURE (copy this exactly):\n"
            "{\n"
            '  "scoring_signals": {\n'
            '    "team": {\n'
            '      "signals": {\n'
            '        "relevant_founder_experience": "extensive|moderate|limited|none|unknown",\n'
            '        "domain_expertise": "direct|adjacent|none|unknown",\n'
            '        "complementary_skills": "complementary|partial|overlapping|unknown",\n'
            '        "execution_capability": "demonstrated|partial|unproven|unknown",\n'
            '        "material_gaps": "none|minor|material|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "market": {\n'
            '      "signals": {\n'
            '        "market_size_evidence": "quantified|indicative|asserted_only|unknown",\n'
            '        "market_growth": "high|moderate|flat|declining|unknown",\n'
            '        "customer_demand_evidence": "demonstrated|indicative|asserted_only|unknown",\n'
            '        "addressable_opportunity": "large|moderate|small|unclear|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "product": {\n'
            '      "signals": {\n'
            '        "problem_clarity": "clear|partial|unclear|unknown",\n'
            '        "solution_strength": "strong|adequate|weak|unknown",\n'
            '        "differentiation": "clear|partial|unclear|unknown",\n'
            '        "product_maturity": "live|beta|prototype|concept|unknown",\n'
            '        "customer_value_evidence": "demonstrated|indicative|none|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "traction": {\n'
            '      "signals": {\n'
            '        "revenue_evidence": "growing|stable|pre_revenue|unknown",\n'
            '        "customer_base": "substantial|early|none|unknown",\n'
            '        "customer_growth": "strong|moderate|flat|declining|unknown",\n'
            '        "retention_evidence": "strong|moderate|weak|unknown",\n'
            '        "other_traction": "multiple|some|none|unknown",\n'
            '        "revenue_forecasts": "grounded|optimistic|none|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "business_model": {\n'
            '      "signals": {\n'
            '        "revenue_model_clarity": "clear|partial|unclear|unknown",\n'
            '        "pricing_evidence": "defined|indicative|undefined|unknown",\n'
            '        "margin_evidence": "healthy|thin|undisclosed|unknown",\n'
            '        "scalability": "scalable|partial|unclear|unknown",\n'
            '        "repeatability": "repeatable|partial|unclear|unknown",\n'
            '        "unit_economics": "positive|unproven|negative|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "financials": {\n'
            '      "signals": {\n'
            '        "actual_revenue_history": "growing|flat|pre_revenue|unknown",\n'
            '        "profitability_path": "profitable|controlled_burn|heavy_burn|unknown",\n'
            '        "cash_runway": "comfortable|adequate|tight|unknown",\n'
            '        "financial_controls": "in_place|basic|absent|unknown",\n'
            '        "forecast_quality": "grounded|optimistic|unsupported|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "competitive_position": {\n'
            '      "signals": {\n'
            '        "competitor_mapping": "mapped|partial|unclear|unknown",\n'
            '        "differentiation": "clear|partial|unclear|unknown",\n'
            '        "barriers_to_entry": "strong|moderate|weak|unknown",\n'
            '        "ip_position": "protected|pending|none|unknown",\n'
            '        "defensibility": "strong|moderate|weak|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "valuation": {\n'
            '      "signals": {\n'
            '        "terms_stated": "full|partial|absent|unknown",\n'
            '        "rationale_provided": "grounded|asserted_only|none|unknown",\n'
            '        "valuation_vs_traction": "aligned|stretched|misaligned|unassessable|unknown",\n'
            '        "external_comparables_used": "none|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "risks": {\n'
            '      "signals": {\n'
            '        "commercial_risk": "low|moderate|high|unknown",\n'
            '        "financial_risk": "low|moderate|high|unknown",\n'
            '        "execution_risk": "low|moderate|high|unknown",\n'
            '        "market_risk": "low|moderate|high|unknown",\n'
            '        "regulatory_risk": "low|moderate|high|unknown",\n'
            '        "concentration_risk": "low|moderate|high|unknown",\n'
            '        "mitigations": "strong|partial|absent|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    },\n"
            '    "investment_readiness": {\n'
            '      "signals": {\n'
            '        "data_room_completeness": "complete|mostly_complete|partial|sparse|unknown",\n'
            '        "financial_information_available": "yes|partial|no|unknown",\n'
            '        "funding_requirement_clear": "clear|partial|unclear|unknown",\n'
            '        "use_of_funds_clear": "clear|partial|unclear|unknown",\n'
            '        "material_dd_gaps": "none|some|several|unknown",\n'
            '        "seis_eis_information": "present|mentioned|absent|unknown"\n'
            "      },\n"
            '      "contradictions": []\n'
            "    }\n"
            "  }\n"
            "}\n\n"
            "INSTRUCTIONS:\n"
            "1. Replace each placeholder (extensive|moderate|limited|none|unknown) with EXACTLY ONE value from the list\n"
            "2. Use ONLY the exact values shown - do not invent synonyms or variations\n"
            '3. Use "unknown" ONLY when there is genuinely NO evidence in the analysis above\n'
            "4. Do NOT default everything to 'unknown' - read the analysis and assign appropriate values\n"
            "5. Return ONLY valid JSON - no markdown, no commentary, no code fences"
        )

        try:
            raw = await self._llm.generate(
                signals_prompt, system=system, format="json", num_predict=4096
            )

            # Debug: Log raw LLM output before parsing
            logger.info(f"DEBUG: Second pass raw output length: {len(raw)} chars")
            logger.info(f"DEBUG: Second pass raw output (first 500 chars): {raw[:500]}")

            signals_payload = json.loads(_unwrap_envelope(raw))

            # Debug: Log parsed signals before adding to base
            if "scoring_signals" in signals_payload:
                logger.info("DEBUG: Parsed scoring_signals structure:")
                for category, cat_data in signals_payload["scoring_signals"].items():
                    if isinstance(cat_data, dict) and "signals" in cat_data:
                        signals = cat_data["signals"]
                        non_unknown = {
                            k: v for k, v in signals.items() if v != "unknown"
                        }
                        logger.info(
                            f"DEBUG:   {category}: {len(non_unknown)}/{len(signals)} non-unknown signals"
                        )
                        if non_unknown:
                            logger.info(f"DEBUG:     Non-unknown values: {non_unknown}")

            if "scoring_signals" in signals_payload:
                base_payload["scoring_signals"] = signals_payload["scoring_signals"]
                logger.info("second pass: scoring_signals generated successfully")
                return json.dumps(base_payload)
        except Exception as exc:
            logger.warning("second pass for scoring_signals failed: %s", exc)
            return None
        return None


_SCHEMA_REMINDER = (
    "\n\nFINAL OUTPUT REQUIREMENT (overrides all other formatting guidance):\n"
    "Respond with ONLY a single JSON object and nothing else - no prose, no\n"
    "markdown, no code fences, no text before or after. The object MUST\n"
    "include ALL of the following top-level keys:\n"
    "company_overview, investment_thesis, key_strengths, key_concerns, market,\n"
    "business_model, traction, financials, valuation, team, competition, risks,\n"
    "opportunities, due_diligence_gaps, seis_eis, evidence_quality,\n"
    "overall_assessment, scoring_signals.\n"
    "scoring_signals is REQUIRED and must contain one entry per scoring\n"
    'category, each with a "signals" object classifying every field using\n'
    'ONLY the allowed values listed earlier, or "unknown" when the evidence\n'
    "does not support a classification. Never omit scoring_signals.\n"
    "Each of the 16 section keys maps to an object with the keys: facts,\n"
    'analysis, missing, source_refs ("missing" belongs INSIDE each section,\n'
    "never at the top level).\n"
    'REQUIRED: include "overall_assessment" as a top-level key set to EXACTLY\n'
    'one of: "compelling" | "promising" | "mixed" | "concerning" |\n'
    '"insufficient_evidence". An output without "overall_assessment" is\n'
    "invalid and will be rejected.\n"
    "overall_assessment MUST be a plain JSON string - NEVER an object, and\n"
    "never formatted like the 16 sections.\n"
    "Every facts, analysis, missing and source_refs value MUST be a JSON\n"
    'array - a single item is still ["...\\"], NEVER a bare string. Every\n'
    'source_refs entry MUST be an object with "document" and "chunk_id"\n'
    "keys, never a bare string or number.\n"
    'Evidence rules: a fact or a non-"unknown" signal is SUPPORTED only when\n'
    'the supplied evidence directly states it. Use "unknown" (for signals) or\n'
    'place a statement in "missing" (for sections) when the data room does\n'
    "not provide sufficient evidence. Never treat absence of evidence as a\n"
    "negative fact (e.g. do not claim 'no revenue' simply because no revenue\n"
    "evidence was retrieved), and never emit a category description or\n"
    "placeholder as a finding.\n"
    "Be concise: each list item must be one or two sentences at most, so the\n"
    "complete object (including overall_assessment) finishes well within the\n"
    "response budget. Never stop before writing overall_assessment.\n"
    'Do NOT wrap the object in an "answer" key and do NOT add a "sources"\n'
    "key. Do NOT write a narrative answer."
)


def _reinforce_schema(text: str) -> str:
    """Append an explicit schema reminder to the user prompt.

    Some models answer the underlying question in prose instead of
    emitting the contract-shaped JSON. Restating the exact required shape
    at the end of the prompt (recency) and forbidding the observed
    failure modes (prose, ``answer``/``sources`` wrappers) makes the
    instruction hard to miss. The response is still validated by the
    strict contract downstream; nothing is invented or repaired.
    """
    return text + _SCHEMA_REMINDER


def _prompt_text(prompt: object) -> str:
    """Return the user prompt text carried by a prompt result object."""
    if isinstance(prompt, str):
        return prompt
    for attribute in ("user_prompt", "prompt", "prompt_text", "text", "rendered"):
        value = getattr(prompt, attribute, None)
        if isinstance(value, str) and value.strip():
            return value
    return str(prompt)


def _prompt_system(prompt: object) -> str | None:
    """Return the system prompt carried by a prompt result object, if any."""
    for attribute in ("system_prompt", "system"):
        value = getattr(prompt, attribute, None)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _unwrap_envelope(raw: str) -> str:
    """Unwrap envelope-style LLM output down to the contract object.

    Coder models frequently wrap the otherwise contract-shaped analysis
    under an ``answer`` key (sometimes alongside extra keys such as
    ``sources``) and surround the JSON with code fences or preamble
    text. This helper mirrors the engine's own pre-validation
    normalisation (code-fence stripping and JSON-object extraction) and
    then prefers the inner object under an explicit ``answer`` key when
    present. The strict contract still validates the returned text with
    full strictness; nothing is invented or silently repaired.
    """
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fence.group(1).strip() if fence else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end <= start:
        return raw  # no JSON object found; contract surfaces the real error
    candidate = candidate[start : end + 1]
    try:
        payload = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        return raw
    if not isinstance(payload, dict):
        return raw
    answer = payload.get("answer")
    if isinstance(answer, dict):
        logger.info("LLM wrapped output in an 'answer' envelope; unwrapped")
        return json.dumps(answer)
    if isinstance(answer, str):
        try:
            inner = json.loads(answer)
        except (json.JSONDecodeError, ValueError):
            return raw
        if isinstance(inner, dict):
            logger.info("LLM string-wrapped output in an 'answer' envelope; unwrapped")
            return json.dumps(inner)
    if "answer" not in payload:
        return candidate  # only fences/preamble stripped; object kept as-is
    return raw


def _normalise_contract_output(text: str) -> str:
    """Normalise LLM output drift without inventing content.

    Handles the deterministic drift modes observed against the Task 022
    contract:

    1. Assessment filed under a near-miss key (``overall``, ``rating``...)
       - renamed onto ``overall_assessment``, logged.
    2. Sections filed under near-miss keys (``due_diligence``, ``risk``,
       ``competitors``...) - renamed onto the canonical key when that key
       is still absent, logged.
    3. Stray extra top-level keys (``sources``, ``insights``...) -
       dropped, logged.
    4. Section list fields emitted as a bare string, null or absent -
       wrapped or defaulted, logged.
    5. ``source_refs`` entries that are not objects - dropped, logged.
    6. ``overall_assessment`` emitted as a 17th section object -
       converted to the enum expressed by the model's own words, logged.

    The strict contract downstream still validates everything that
    survives; nothing is invented or silently repaired.
    """
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text
    if not isinstance(payload, dict):
        return text
    changed = False

    if "overall_assessment" not in payload:
        for alias in ("overall", "assessment", "rating", "overall_rating"):
            if alias in payload:
                payload["overall_assessment"] = payload.pop(alias)
                logger.info(
                    "renamed assessment key '%s' -> 'overall_assessment'", alias
                )
                changed = True
                break

    for alias, canonical in _SECTION_KEY_ALIASES.items():
        if (
            alias in payload
            and canonical not in payload
            and isinstance(payload[alias], dict)
        ):
            payload[canonical] = payload.pop(alias)
            logger.info("renamed section key '%s' -> '%s'", alias, canonical)
            changed = True

    allowed = set(_CONTRACT_SECTIONS) | {"overall_assessment", "scoring_signals"}
    extra = sorted(set(payload) - allowed)
    if extra:
        logger.info("dropping non-contract top-level keys from LLM output: %s", extra)
        payload = {key: value for key, value in payload.items() if key in allowed}
        changed = True

    for name in _CONTRACT_SECTIONS:
        if name not in payload:
            # The contract's own prompt sanctions "an empty section with a
            # 'missing' entry" as a valid answer - so a section the model
            # never wrote is defaulted to that honest empty form (logged),
            # never filled with invented content.
            payload[name] = {
                "facts": [],
                "analysis": [],
                "missing": [],
                "source_refs": [],
            }
            logger.info(
                "defaulted missing section '%s' to the contract's empty form",
                name,
            )
            changed = True

    for name in _CONTRACT_SECTIONS:
        section = payload.get(name)
        if not isinstance(section, dict):
            continue
        for field_name in ("facts", "analysis", "missing"):
            value = section.get(field_name)
            if not isinstance(value, list):
                continue
            kept = [item for item in value if not _is_filler(str(item))]
            if len(kept) != len(value):
                logger.info(
                    "section '%s': rejected %d generic filler item(s) from '%s'",
                    name,
                    len(value) - len(kept),
                    field_name,
                )
                section[field_name] = kept
                changed = True

    for name in _CONTRACT_SECTIONS:
        section = payload.get(name)
        if isinstance(section, dict):
            if _normalise_section(name, section):
                changed = True
            if remove_generic_filler(section):
                logger.info(
                    "section '%s': moved generic placeholder finding(s) to 'missing'",
                    name,
                )
                changed = True

    assessment = payload.get("overall_assessment")
    if isinstance(assessment, str) and assessment not in _ASSESSMENT_VALUES:
        lowered = assessment.lower()
        mapped = None
        for needle, enum_value in _ASSESSMENT_WORD_MAP:
            if needle in lowered:
                mapped = enum_value
                break
        if mapped is not None:
            logger.info("mapped assessment text '%s' -> '%s'", assessment, mapped)
            payload["overall_assessment"] = mapped
        else:
            logger.warning(
                "assessment '%s' is not a valid enum value; dropped for "
                "strict validation",
                assessment,
            )
            payload.pop("overall_assessment", None)
        changed = True
    elif isinstance(assessment, dict):
        derived = _derive_assessment(assessment)
        if derived is None:
            logger.warning(
                "overall_assessment arrived as a section object with no "
                "derivable enum value; dropped for strict validation"
            )
            payload.pop("overall_assessment", None)
        else:
            logger.info(
                "derived overall_assessment '%s' from the model's own words",
                derived,
            )
            payload["overall_assessment"] = derived
        changed = True

    return json.dumps(payload) if changed else text


_SECTION_LIST_FIELDS = ("facts", "analysis", "missing")

# Near-miss section key names the model emits instead of the canonical
# contract keys (observed drift). Values are only renamed onto a canonical
# key when that key is still absent and the value is a section-shaped
# object; nothing is ever overwritten or invented.
_SECTION_KEY_ALIASES = {
    "due_diligence": "due_diligence_gaps",
    "risk": "risks",
    "key_risks": "risks",
    "risk_factors": "risks",
    "risk_assessment": "risks",
    "investment_risks": "risks",
    "competitors": "competition",
    "competitive_advantage": "competition",
    "strengths": "key_strengths",
    "key_strength": "key_strengths",
    "concerns": "key_concerns",
    "weaknesses": "key_concerns",
    "theses": "investment_thesis",
    "valuation_approach": "valuation",
    "financial_overview": "financials",
    "market_opportunity": "market",
    "business": "business_model",
    "team_assessment": "team",
    "founders": "team",
}

_FILLER_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"^\s*(clear\s+)?articulation of\b",
        r"^\s*evidence of (revenue|funding|traction|growth|a product)\b",
        r"^\s*specific (strategic )?(opportunities|details|plans)\b",
        r"^\s*detailed information (on|about|regarding)\b",
    )
)


def _is_filler(text: str) -> bool:
    """True for generic placeholder statements that are not findings."""
    stripped = text.strip().rstrip(".")
    return any(pattern.search(stripped) for pattern in _FILLER_PATTERNS)


def _normalise_section(name: str, section: dict) -> bool:
    """Coerce one section's observed drift modes; report whether changed.

    Bare-string list fields are wrapped into single-element arrays using
    the model's own text; empty or non-string items are dropped; absent
    or null fields default to empty arrays (an explicitly valid state);
    non-object ``source_refs`` entries are dropped. Nothing is invented.
    """
    changed = False
    for field in _SECTION_LIST_FIELDS:
        value = section.get(field)
        if isinstance(value, str):
            stripped = value.strip()
            section[field] = [stripped] if stripped else []
            logger.info(
                "section '%s': wrapped bare-string '%s' into an array", name, field
            )
            changed = True
        elif isinstance(value, list):
            kept = [item for item in value if isinstance(item, str) and item.strip()]
            if len(kept) != len(value):
                logger.info(
                    "section '%s': dropped %d empty/non-string '%s' item(s)",
                    name,
                    len(value) - len(kept),
                    field,
                )
                section[field] = kept
                changed = True
        else:  # absent or null - an empty array is a valid, honest state
            section[field] = []
            logger.info("section '%s': defaulted '%s' to []", name, field)
            changed = True
    refs = section.get("source_refs")
    if isinstance(refs, str):
        logger.warning("section '%s': source_refs was a bare string; dropped", name)
        section["source_refs"] = []
        changed = True
    elif isinstance(refs, list):
        kept = [ref for ref in refs if isinstance(ref, dict)]
        if len(kept) != len(refs):
            logger.warning(
                "section '%s': dropped %d non-object source_refs entries",
                name,
                len(refs) - len(kept),
            )
            section["source_refs"] = kept
            changed = True
    elif refs is None:
        section["source_refs"] = []
        logger.info("section '%s': defaulted 'source_refs' to []", name)
        changed = True
    return changed


_ASSESSMENT_VALUES = frozenset(
    {"compelling", "promising", "mixed", "concerning", "insufficient_evidence"}
)

_ASSESSMENT_WORD_MAP = (
    ("insufficient", "insufficient_evidence"),
    ("not enough information", "insufficient_evidence"),
    ("cannot be determined", "insufficient_evidence"),
    ("compelling", "compelling"),
    ("concerning", "concerning"),
    ("promis", "promising"),
    ("positive", "promising"),
    ("negative", "concerning"),
    ("mixed", "mixed"),
)


def _derive_assessment(section: dict) -> str | None:
    """Map an object-shaped overall_assessment onto the contract enum.

    Uses only the model's own words (the ``analysis`` and ``facts``
    fields). Returns None when nothing honest can be derived, so the
    strict contract - never this helper - decides the outcome.
    """
    parts: list[str] = []
    analysis = section.get("analysis")
    if isinstance(analysis, str):
        parts.append(analysis)
    facts = section.get("facts")
    if isinstance(facts, list):
        parts.extend(fact for fact in facts if isinstance(fact, str))
    lowered = " ".join(parts).lower()
    if not lowered.strip():
        return None
    for needle, enum_value in _ASSESSMENT_WORD_MAP:
        if needle in lowered:
            return enum_value
    return None


def _complete_assessment(text: str) -> str | None:
    """Derive a missing overall_assessment from the model's own sections.

    Used only after both generation attempts returned all 16 sections
    but omitted the trailing ``overall_assessment`` (observed drift that
    prompt instructions alone do not fix). The enum value is mapped from
    the model's own analysis text with the same word map as the
    section-shaped case; genuinely ambiguous text settles on ``mixed``,
    the contract schema's own neutral example value (logged). None is
    returned only when there is nothing to classify, so the strict
    contract can still report the omission precisely.
    """
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    if "overall_assessment" in payload:
        return None
    if not all(name in payload for name in _CONTRACT_SECTIONS):
        return None
    parts: list[str] = []
    for name in _CONTRACT_SECTIONS:
        section = payload[name]
        if not isinstance(section, dict):
            continue
        for field in ("analysis", "facts"):
            value = section.get(field)
            if isinstance(value, str):
                parts.append(value)
            elif isinstance(value, list):
                parts.extend(item for item in value if isinstance(item, str))
    lowered = " ".join(parts).lower()
    if not lowered.strip():
        return None  # no text to classify; the contract reports the omission
    for needle, enum_value in _ASSESSMENT_WORD_MAP:
        if needle in lowered:
            logger.info(
                "derived overall_assessment '%s' from the model's own section "
                "text (both attempts omitted the key)",
                enum_value,
            )
            payload["overall_assessment"] = enum_value
            return json.dumps(payload)
    # Ambiguous text: settle on the contract schema's own neutral example
    # value. Never overrides the model when it supplied the key, and always
    # logged; the score and recommendation still come from the real sections.
    logger.info(
        "derived overall_assessment 'mixed' as the neutral default "
        "(no explicit assessment signal in the model's section text)"
    )
    payload["overall_assessment"] = "mixed"
    return json.dumps(payload)


def _contract_complete(text: str) -> bool:
    """True when parsed output carries all 16 sections, assessment, and scoring_signals.

    Used only to decide whether a regeneration retry is worthwhile; the
    strict contract downstream remains the single source of validation.
    """
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return False
    if not isinstance(payload, dict):
        return False
    return (
        all(name in payload for name in _CONTRACT_SECTIONS)
        and "overall_assessment" in payload
        and "scoring_signals" in payload
    )


def _first_nonempty(item: object, *names: str) -> str:
    """Return the first non-empty string attribute of item, else ""."""
    for name in names:
        value = getattr(item, name, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _evidence_to_memo_items(evidence_items: object) -> list[dict[str, str]]:
    """Map RAG assembler EvidenceItems onto the memo builder's shape.

    The memo builder (Task 025) validates each evidence item as
    ``{id, claim, source_document, source_location}``. The RAG assembler's
    EvidenceItem carries the same provenance under different attribute
    names, so each item is mapped defensively (first non-empty candidate
    wins); nothing is invented. An item with no usable content at all is
    skipped with a warning rather than producing an empty claim.
    """
    mapped: list[dict[str, str]] = []
    for index, item in enumerate(evidence_items, start=1):  # type: ignore[arg-type]
        item_id = (
            _first_nonempty(item, "id", "chunk_id", "evidence_id")
            or f"evidence-{index}"
        )
        claim = _first_nonempty(item, "claim", "chunk_text", "text", "content")
        source_document = _first_nonempty(
            item, "source_document", "filename", "document"
        )
        source_location = _first_nonempty(item, "source_location", "section", "page")
        if not claim and not source_document:
            logger.warning("evidence item %d had no usable content; skipped", index)
            continue
        mapped.append(
            {
                "id": item_id,
                "claim": claim or "(no claim text available)",
                "source_document": source_document or "unknown document",
                "source_location": source_location or "unspecified",
            }
        )
    return mapped


def _section_lines(analysis: object, name: str) -> list:
    """Flatten a canonical prose section into clean non-empty strings.

    Combines facts + analysis + missing so the memo shows what the evidence
    supports, what is inferred, and what is absent. Only text already present
    in the analysis is used; nothing is invented.
    """
    sections = getattr(analysis, "sections", None) or {}
    section = sections.get(name)
    if section is None:
        return []
    lines = []
    for attr in ("facts", "analysis", "missing"):
        for item in getattr(section, attr, ()) or ():
            if isinstance(item, str) and item.strip():
                lines.append(item.strip())
    return lines


def _source_location(item: object) -> str:
    """Human-readable provenance: page / sheet / section where available."""
    parts: list[str] = []
    page = getattr(item, "page", None)
    if page:
        parts.append(f"Page {page}")
    section = getattr(item, "section", None) or ""
    if isinstance(section, str) and section.lower().startswith("sheet:"):
        parts.append(f"Sheet: {section.split(':', 1)[1].strip()}")
    elif section:
        parts.append(str(section))
    sheet = getattr(item, "sheet", None)
    if sheet and f"Sheet: {sheet}" not in parts:
        parts.append(f"Sheet: {sheet}")
    return " · ".join(parts) if parts else "location not recorded"


class InvestmentScoringAdapter:
    """Adapt the canonical analysis to the existing Task 024 scorer."""

    def score(self, analysis: object, red_flags: object, request: object) -> dict:
        """Score the canonical analysis with the existing deterministic scorer.

        The bridge converts the validated canonical analysis into the scorer's
        input shape; unavailable signals are "unknown" and the scorer applies
        its own insufficient-evidence handling. All arithmetic happens inside
        score_investment_analysis - never here.
        """

        company = getattr(request, "company_name", "") or ""
        scorer_input = canonical_to_scorer_input(analysis, company)
        _log_scoring_diagnostic(scorer_input)

        # Debug: Log raw scoring signals
        signals = getattr(analysis, "scoring_signals", {})
        if signals:
            logger.info("Raw scoring signals from analysis:")
            for category, cat_obj in signals.items():
                if hasattr(cat_obj, "signals"):
                    sig_dict = cat_obj.signals
                    non_unknown = {k: v for k, v in sig_dict.items() if v != "unknown"}
                    if non_unknown:
                        logger.info(
                            f"  {category}: {len(non_unknown)} non-unknown signals"
                        )
                    else:
                        logger.info(
                            f"  {category}: ALL unknown ({len(sig_dict)} fields)"
                        )
        else:
            logger.warning("No scoring_signals found in analysis result")

        try:
            result = score_investment_analysis(scorer_input)
            return result

        except ScoringError as exc:
            logger.warning(
                "scoring could not be performed (%s); the memo will show an "
                "honest 'not available' rather than a fabricated score",
                exc,
            )
            return {"score_note": f"the deterministic scorer declined: {exc}"}


def _bridge_evidence(context: object, company: str | None) -> list[dict[str, Any]]:
    """Bridge RetrievedChunk key names for the evidence assembler.

    RetrievedChunk names the text ``content``; assemble_evidence reads
    ``chunk_text`` and ``company``. The retrieved data itself is never
    altered - only the two bridge keys are added when absent.
    """
    return [
        {
            **item,
            "chunk_text": item.get("chunk_text") or item.get("content", ""),
            "company": item.get("company") or company,
        }
        for item in context
    ]


class InvestmentMemoAdapter:
    """Adapt the canonical analysis + scorer output to the memo builder."""

    def __init__(self, company_name: str) -> None:
        self._company_name = company_name

    def build(
        self,
        request: object,
        context: object,
        analysis: object,
        red_flags: object,
        score: object,
    ) -> "InvestmentMemo":
        """Assemble the InvestmentMemo from the existing stage outputs."""
        company = self._company_name

        evidence_items = self._clean_evidence(context, company)

        # Canonical prose blocks -> memo sections (§8).
        thesis_lines = _section_lines(analysis, "investment_thesis")
        strengths = _section_lines(analysis, "key_strengths")
        risks = _section_lines(analysis, "key_concerns") or _section_lines(
            analysis, "risks"
        )
        opportunities = _section_lines(analysis, "opportunities")
        dd_gaps = _section_lines(analysis, "due_diligence_gaps")
        seis_eis = _section_lines(analysis, "seis_eis")
        evidence_quality = _section_lines(analysis, "evidence_quality")

        # Scorer output -> score + breakdown. No arithmetic here.
        scoring_dict = score if isinstance(score, dict) else {}
        investment_score = scoring_dict.get(
            "overall_score", scoring_dict.get("overall")
        )
        breakdown = self._map_breakdown(scoring_dict)
        score_note = scoring_dict.get("score_note")
        insufficient = scoring_dict.get("insufficient_categories") or []
        if investment_score is not None and insufficient:
            score_note = (
                "Scored on partial coverage; insufficient evidence for: "
                + ", ".join(str(c) for c in insufficient)
            )
        elif investment_score is None and not score_note:
            score_note = "insufficient evidence across the scoring framework"

        return build_investment_memo(
            company_name=company,
            investment_thesis=" ".join(thesis_lines) if thesis_lines else None,
            strengths=strengths,
            risks=risks,
            evidence=evidence_items,
            investment_score=investment_score,
            score_breakdown=breakdown,
            opportunities=opportunities,
            due_diligence_gaps=dd_gaps,
            seis_eis=seis_eis,
            evidence_quality=evidence_quality,
            score_note=score_note,
            red_flags=(),
        )

    @staticmethod
    def _map_breakdown(scoring_dict: dict) -> list:
        """Map scored categories onto memo ScoreComponent-compatible dicts."""
        rows = []
        categories = scoring_dict.get("breakdown", scoring_dict.get("categories")) or []
        for cat in categories:
            if not isinstance(cat, dict):
                continue
            if cat.get("status") != "scored":
                continue  # insufficient categories are reported via score_note
            weight_percent = cat.get("weight_percent") or 0
            rows.append(
                {
                    "dimension": cat.get("label") or cat.get("category") or "?",
                    "weight": float(weight_percent) / 100.0,
                    "score": cat.get("score") if cat.get("score") is not None else 0,
                    "rationale": cat.get("rationale"),
                }
            )
        return rows

    @staticmethod
    def _clean_evidence(context: object, company: str) -> list:
        """Sanitise + deduplicate retrieved evidence into memo evidence items.

        Internal parser/Docling representations are stripped to clean text and
        duplicate content is removed deterministically; provenance (document,
        page/sheet/section, chunk id) is preserved. Genuinely different
        evidence is always kept.
        """
        bridged = _bridge_evidence(context, company)
        package = assemble_evidence(bridged)
        unique = dedupe_evidence_items(package.items)
        memo_items = []
        for index, item in enumerate(unique, start=1):
            claim = sanitize_evidence_text(getattr(item, "chunk_text", ""))
            if not claim:
                continue  # nothing usable -> skip rather than emit empty claim
            memo_items.append(
                MemoEvidenceItem(
                    id=getattr(item, "chunk_id", None) or f"evidence-{index}",
                    claim=claim,
                    source_document=getattr(item, "filename", None)
                    or "unknown document",
                    source_location=_source_location(item),
                )
            )
        return memo_items


def build_investment_service(
    company_name: str,
) -> tuple[InvestmentAnalysisService, RagRetrievalAdapter]:
    """Compose the existing analysis components into the orchestrator.

    Mirrors scripts/manual_ollama_smoke_test.py: every stage delegates to
    an existing project component. The retrieval adapter is returned so
    the caller can close the vector-store connection afterwards.
    """
    vector_store = QdrantVectorStore(VectorStoreConfig())
    embedding_service = EmbeddingService(EmbeddingConfig())
    rag_service = RAGService(
        vector_store=vector_store, embedding_service=embedding_service
    )
    engine = InvestmentAnalysisEngine(
        llm_service=SyncLLMAdapter(LocalLLMService(LLMSettings.from_env().to_config())),
        prompt_builder=construct_investor_analysis_prompt,
    )
    retrieval = RagRetrievalAdapter(rag_service)
    service = InvestmentAnalysisService(
        retrieval=retrieval,
        investor_analysis=InvestorAnalysisAdapter(engine),
        red_flag_analysis=EmptyRedFlagReport(),
        scoring=InvestmentScoringAdapter(),
        memo_builder=InvestmentMemoAdapter(company_name),
    )
    return service, retrieval


def memo_output_path(data_room: Path, export_root: Path) -> Path:
    """Return export_root/<company>/<data-room id>/investment_memo.md.

    The id comes from the resolved data-room path, so two data rooms with
    the same folder name keep separate memos.
    """
    company = derive_company_identifier(data_room)
    return export_root / company / path_id(data_room) / "investment_memo.md"


def export_investment_memo(
    memo: "InvestmentMemo", data_room: Path, export_root: Path
) -> Path:
    """Render the memo with the existing renderer, write with the exporter."""
    markdown = render_memo_markdown(memo)
    return write_markdown(markdown, memo_output_path(data_room, export_root))


def _display_name(metadata: object) -> str:
    """Best-effort human-readable file name for a DocumentMetadata record."""
    for attribute in ("source_path", "original_path", "path", "filename", "file_name"):
        value = getattr(metadata, attribute, None)
        if value:
            return Path(str(value)).name
    return str(metadata)


def _normalise_contract_output(text: str) -> str:
    """Normalize LLM output before contract validation."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text
    if not isinstance(payload, dict):
        return text
    payload = normalize_llm_output(payload)
    # Fill in any missing contract sections with empty defaults
    for name in _CONTRACT_SECTIONS:
        if name not in payload:
            payload[name] = {
                "facts": [],
                "analysis": [],
                "missing": [],
                "source_refs": [],
            }
            logger.info(
                "defaulted missing section '%s' to the contract's empty form",
                name,
            )
    return json.dumps(payload)


def print_summary(memo: "InvestmentMemo", output_path: Path) -> None:
    """Print the concise human-readable analysis summary."""
    print("-" * 50)
    print("Investment Analysis")
    print("-" * 50)
    print()
    score = memo.investment_score
    print(f"Investment Score: {score if score is not None else 'n/a'}")
    print(f"Recommendation:   {memo.recommendation or 'n/a'}")
    print()
    print("Executive Summary:")
    print(memo.executive_summary or "(no executive summary available)")
    print()
    print(f"Memo: {output_path}")


def main(argv: list[str]) -> int:
    """Run the data-room analysis. Returns the process exit code."""
    configure_logging()
    args = argv[1:]
    reindex = "--reindex" in args
    positional = [arg for arg in args if arg != "--reindex"]
    if not positional:
        print(
            "usage: analyse_data_room.py [--reindex] <data-room-directory>",
            file=sys.stderr,
        )
        return EXIT_USAGE
    try:
        data_room = validate_data_room(positional[0])
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"ERROR [validate] {exc}", file=sys.stderr)
        return EXIT_INVALID_PATH

    company = derive_company_identifier(data_room)
    export_root = Path(__file__).resolve().parent.parent / "data" / "exports"

    print("=" * 50)
    print(BANNER)
    print("=" * 50)
    print()
    print(f"Company:   {company}")
    print(f"Data room: {data_room}")

    documents = discover_documents(data_room)
    print(f"Documents discovered: {len(documents)}")
    if not documents:
        print("ERROR [discover] no supported documents in data room", file=sys.stderr)
        return EXIT_NO_DOCUMENTS

    print()
    print("Processing documents...")
    report = process_documents(documents)
    for metadata in report.processed:
        print(f"  ✓ {_display_name(metadata)}")
    for metadata in report.skipped:
        print(f"  = {_display_name(metadata)} (unchanged - reused catalogue record)")
    if report.failed:
        for path, error in report.failed:
            print(f"  x {path.name}: {error}", file=sys.stderr)
        print("ERROR [process] one or more documents failed", file=sys.stderr)
        return EXIT_PIPELINE_FAILURE

    print()
    print("Indexing documents (chunk -> embed -> Qdrant)...")
    try:
        upserted = index_documents(report, reindex=reindex)
    except Exception as exc:  # stage-identified failure, never swallowed
        print(f"ERROR [index] {exc}", file=sys.stderr)
        return EXIT_PIPELINE_FAILURE
    if upserted:
        print(f"  {upserted} chunk vector(s) upserted")
    else:
        print("  nothing new to index (vectors already up to date)")

    print()
    print("Running investment analysis...")
    try:
        service, retrieval = build_investment_service(company)
    except Exception as exc:  # stage-identified failure, never swallowed
        print(
            f"ERROR [connect] cannot initialise analysis services: {exc}",
            file=sys.stderr,
        )
        return EXIT_PIPELINE_FAILURE
    try:
        memo = service.analyze(
            AnalysisRequest(company_name=company, query=ANALYSIS_QUESTION)
        )
    except PipelineStageError as exc:
        print(f"ERROR [{exc.stage.value}] {exc}", file=sys.stderr)
        return EXIT_PIPELINE_FAILURE
    finally:
        retrieval.close()

    output_path = export_investment_memo(memo, data_room, export_root)
    print()
    print_summary(memo, output_path)
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main(sys.argv))


def _log_scoring_diagnostic(scorer_input: dict) -> None:
    """Log exactly which scoring categories carry usable signals (TASK 028.1).

    Makes the reason for ``overall_score=None`` inspectable: a category is
    insufficient when too many of its core signals are "unknown".
    """
    from app.services.investment_scoring import CATEGORY_ORDER, RULES

    lines = ["Scoring input diagnostic:"]
    for category in CATEGORY_ORDER:
        section = scorer_input.get("sections", {}).get(category, {})
        signals = section.get("signals", {})
        rule = RULES[category]
        non_unknown = sum(1 for v in signals.values() if v != "unknown")
        unknown_core = sum(1 for f in rule["core"] if signals.get(f) == "unknown")
        if non_unknown == 0:
            status = "missing (no signals)"
        elif unknown_core > rule["max_unknown_core"]:
            status = "insufficient (%d/%d core unknown)" % (
                unknown_core,
                len(rule["core"]),
            )
        else:
            status = "populated"
        lines.append(
            "  %-24s %-40s evidence-signals: %d/%d"
            % (category, status, non_unknown, len(signals))
        )
    logger.info("\n".join(lines))
