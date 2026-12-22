# File: app/rag/investment_retrieval.py
"""Multi-dimensional investment evidence retrieval (TASK 028.2).

The investment analysis needs coverage across the whole data room, not a
single generic top-k. This module composes the EXISTING ``RAGService``
(``retrieve_context``) into a deterministic, evidence-oriented strategy:

* multiple targeted queries per investment-analysis dimension (the dimensions
  are derived from the Task 022 contract sections, which already mirror the
  Task 024 scoring categories — nothing here is BugBiome-specific);
* duplicate chunks removed deterministically by a normalised-text
  fingerprint (chunk id as the fallback for text-less chunks), via the
  existing evidence boundary so "duplicate" is defined in one place;
* a coverage report so a data room that lacks evidence for a dimension is
  immediately visible (zero means "no relevant evidence retrieved", never
  "the fact does not exist");
* stable ordering and a hard total cap so the analysis prompt stays within
  the model's context budget.

No searching, ranking, embedding or scoring logic is reimplemented here:
every query is delegated to the existing ``RAGService``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.rag.evidence import EvidenceItem
from app.rag.evidence_text import evidence_fingerprint

#: Investment-analysis dimensions -> multiple targeted retrieval queries.
#: Each dimension has multiple queries to improve semantic coverage.
#: Generic vocabulary only; works for any company data room.
DIMENSION_QUERIES: Dict[str, List[str]] = {
    "company_overview": [
        "company overview what the business does history structure",
        "business description mission vision strategy",
        "company formation legal structure incorporation",
        "about the company background founding story",
    ],
    "investment_thesis": [
        "investment thesis rationale why invest growth story",
        "investment opportunity value proposition competitive advantage",
        "why invest growth potential market opportunity",
        "investment highlights key differentiators moat",
    ],
    "product_technology": [
        "product technology solution how it works science",
        "product features capabilities technical architecture",
        "technology platform innovation proprietary technology",
        "product roadmap development pipeline technical specifications",
        "scientific approach methodology research development",
    ],
    "market": [
        "market size growth demand opportunity addressable",
        "total addressable market TAM SAM SOM market opportunity",
        "market trends growth drivers market dynamics",
        "customer segments target market market segmentation",
        "competitive landscape market position market share",
    ],
    "traction": [
        "revenue sales customers commercial traction history",
        "customer acquisition sales pipeline conversion rates",
        "traction metrics growth rate customer retention",
        "commercial success market adoption customer feedback",
        "sales performance revenue growth customer base",
    ],
    "partnerships": [
        "partnerships collaboration support letters LOI customers",
        "strategic partnerships alliances collaborations",
        "partner agreements MOU letters of intent LOI",
        "customer partnerships commercial relationships",
        "support letters endorsement partnerships",
    ],
    "business_model": [
        "business model pricing revenue streams licensing royalties",
        "revenue model monetization strategy pricing strategy",
        "business model canvas revenue streams cost structure",
        "licensing model royalty structure revenue model",
        "commercial model go-to-market strategy distribution",
    ],
    "financials": [
        "financial model assumptions margins cash runway burn forecast",
        "financial projections forecasts assumptions financials",
        "profit margins gross margin net margin EBITDA",
        "cash flow burn rate runway financial health",
        "financial performance historical financials P&L balance sheet",
        "financial assumptions projections scenarios",
    ],
    "funding": [
        "funding raise financing round capital requirement use of funds",
        "funding round raise capital investment funding",
        "use of funds allocation capital deployment",
        "funding history previous rounds investors",
        "capital requirements funding needs raise amount",
    ],
    "valuation": [
        "valuation rNPV DCF comparables equity dilution terms series",
        "company valuation pre-money post-money valuation",
        "valuation methodology rNPV DCF comparables",
        "equity dilution cap table share structure",
        "series A series B funding round terms",
        "valuation assumptions valuation drivers",
    ],
    "team": [
        "team founders management board experience expertise",
        "founders CEO CTO CTO leadership team",
        "management team executive team leadership",
        "board of directors advisers advisors",
        "team experience qualifications expertise background",
        "founder background CEO experience CTO expertise",
        "scientific team technical team research team",
        "commercial team sales team marketing team",
    ],
    "ip_regulatory": [
        "intellectual property patent regulatory approval EPA licence",
        "patents patent filed patent applications intellectual property",
        "IP portfolio patents intellectual property protection",
        "regulatory pathway regulatory approval regulatory compliance",
        "EPA approval FDA approval regulatory clearance",
        "freedom to operate FTO patent protection",
        "regulatory strategy regulatory requirements compliance",
        "licensing agreements IP licensing technology licensing",
    ],
    "seis_eis": [
        "SEIS EIS shares tax relief eligibility company age",
        "SEIS EIS eligibility tax relief investment relief",
        "SEIS EIS qualification company age trading history",
        "tax relief SEIS EIS investment scheme",
        "SEIS EIS shares qualifying shares",
    ],
    "risks": [
        "risks concerns challenges dependencies uncertainties",
        "risk factors key risks business risks",
        "challenges obstacles risks threats",
        "dependencies risks mitigations risk mitigation",
        "uncertainties risk factors risk assessment",
        "commercial risks market risks operational risks",
        "regulatory risks compliance risks legal risks",
        "technology risks technical risks execution risks",
    ],
    "opportunities": [
        "opportunities expansion upside pipeline growth options",
        "growth opportunities expansion opportunities market opportunities",
        "upside potential growth potential future opportunities",
        "product pipeline development pipeline opportunities",
        "market expansion new markets geographic expansion",
        "licensing opportunities partnership opportunities",
        "commercial opportunities revenue opportunities",
        "strategic opportunities future growth",
    ],
    "due_diligence_gaps": [
        "legal technical diligence findings outstanding items",
        "due diligence gaps outstanding items missing information",
        "legal due diligence legal issues legal matters",
        "technical due diligence technical issues technical gaps",
        "outstanding items pending items action items",
        "information gaps missing data outstanding queries",
    ],
}

#: Map dimensions onto the Task 024 scoring categories where they align, so
#: retrieval coverage can be read against the scorer's framework.
DIMENSION_TO_SCORING_CATEGORY: Dict[str, str] = {
    "company_overview": "investment_readiness",
    "product_technology": "product",
    "market": "market",
    "traction": "traction",
    "partnerships": "traction",
    "business_model": "business_model",
    "financials": "financials",
    "funding": "investment_readiness",
    "valuation": "valuation",
    "team": "team",
    "ip_regulatory": "competitive_position",
    "risks": "risks",
}

DEFAULT_PER_QUERY_LIMIT = 3
DEFAULT_TOTAL_LIMIT = 80


def retrieve_investment_evidence(
    rag_service: Any,
    company: str | None = None,
    *,
    per_query_limit: int = DEFAULT_PER_QUERY_LIMIT,
    total_limit: int = DEFAULT_TOTAL_LIMIT,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Retrieve evidence across all investment-analysis dimensions.

    Uses multiple targeted queries per dimension to improve coverage.
    Deduplicates by normalised-text fingerprint across all queries.

    Args:
        rag_service: The existing RAG service exposing ``retrieve_context``.
        company: Optional company name used to focus every query.
        per_query_limit: Max chunks requested per query.
        total_limit: Hard cap on the merged evidence set.

    Returns:
        (merged_chunks, coverage) where merged_chunks is a deduplicated,
        deterministically ordered list of retrieval dicts (each tagged with
        ``retrieval_dimension``) and diagnostics contains detailed retrieval
        statistics per dimension.
    """
    merged: List[Dict[str, Any]] = []
    seen: set[str] = set()
    diagnostics: Dict[str, Any] = {
        "per_dimension": {},
        "total_queries": 0,
        "total_raw_results": 0,
        "total_unique_chunks": 0,
        "documents_represented": set(),
    }

    for dimension, queries in DIMENSION_QUERIES.items():
        if len(merged) >= total_limit:
            diagnostics["per_dimension"][dimension] = {
                "queries": 0,
                "raw_results": 0,
                "unique_chunks": 0,
                "documents": set(),
            }
            continue

        dim_diagnostics = {
            "queries": len(queries),
            "raw_results": 0,
            "unique_chunks": 0,
            "documents": set(),
        }

        for query in queries:
            if len(merged) >= total_limit:
                break

            full_query = f"{query} company:{company}" if company else query
            hits = rag_service.retrieve_context(full_query, limit=per_query_limit)
            dim_diagnostics["raw_results"] += len(hits)
            diagnostics["total_raw_results"] += len(hits)

            for hit in hits:
                if len(merged) >= total_limit:
                    break

                content = hit.get("content", "")
                # Deterministic dedupe by normalised-text fingerprint, with the
                # chunk id as the fallback for text-less chunks. This removes
                # genuine duplicates even when two chunk ids carry identical
                # content, while never collapsing genuinely different evidence.
                # (Reuses the existing evidence boundary so the definition of
                # "duplicate" stays in one place.)
                probe = EvidenceItem(
                    chunk_text=content,
                    chunk_id=hit.get("chunk_id"),
                    document_checksum=hit.get("document_checksum"),
                    filename=hit.get("filename"),
                )
                fingerprint = evidence_fingerprint(probe)
                if fingerprint in seen:
                    continue
                seen.add(fingerprint)
                merged.append({**hit, "retrieval_dimension": dimension})
                dim_diagnostics["unique_chunks"] += 1
                diagnostics["total_unique_chunks"] += 1
                if filename := hit.get("filename"):
                    dim_diagnostics["documents"].add(filename)
                    diagnostics["documents_represented"].add(filename)

        diagnostics["per_dimension"][dimension] = dim_diagnostics

    # Convert sets to sorted lists for serialization
    diagnostics["documents_represented"] = sorted(diagnostics["documents_represented"])
    for dim_diag in diagnostics["per_dimension"].values():
        dim_diag["documents"] = sorted(dim_diag["documents"])

    return merged, diagnostics


def format_coverage(diagnostics: Dict[str, Any]) -> str:
    """Render the coverage report as a compact, loggable block.

    A zero means "no relevant evidence was retrieved in this data room" —
    it never means the fact does not exist.
    """
    lines = ["Investment evidence retrieval:"]
    per_dimension = diagnostics.get("per_dimension", {})

    for dimension, dim_diag in per_dimension.items():
        queries = dim_diag.get("queries", 0)
        raw = dim_diag.get("raw_results", 0)
        unique = dim_diag.get("unique_chunks", 0)
        docs = dim_diag.get("documents", [])

        if unique == 0:
            lines.append(
                f"  {dimension}: {queries} queries -> {raw} raw results -> 0 unique chunks (no evidence retrieved)"
            )
        else:
            doc_list = ", ".join(docs[:3])
            if len(docs) > 3:
                doc_list += f" (+{len(docs) - 3} more)"
            lines.append(
                f"  {dimension}: {queries} queries -> {raw} raw results -> {unique} unique chunks -> {doc_list}"
            )

    total_queries = diagnostics.get("total_queries", 0)
    total_raw = diagnostics.get("total_raw_results", 0)
    total_unique = diagnostics.get("total_unique_chunks", 0)
    docs_rep = diagnostics.get("documents_represented", [])

    lines.append(
        f"  total: {total_queries} queries -> {total_raw} raw results -> {total_unique} unique chunks"
    )
    if docs_rep:
        lines.append(f"  documents represented: {', '.join(docs_rep[:5])}")
        if len(docs_rep) > 5:
            lines.append(f"    (+{len(docs_rep) - 5} more)")

    return "\n".join(lines)
