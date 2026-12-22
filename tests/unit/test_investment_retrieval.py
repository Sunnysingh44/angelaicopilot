"""Unit tests for multi-dimensional investment evidence retrieval (TASK 028.2).

Deterministic: uses a fake RAG service; no Ollama, Qdrant, network or
filesystem. Includes fixtures proving that team, IP/regulatory, risk and
opportunity evidence is retrievable with the multi-query strategy.
"""

from __future__ import annotations

from app.rag.investment_retrieval import (
    DIMENSION_QUERIES,
    format_coverage,
    retrieve_investment_evidence,
)


class FakeRAGService:
    """Returns canned chunks whose content matches query keywords."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.queries: list[str] = []

    def retrieve_context(self, query, limit=10):
        self.queries.append(query)
        lowered = query.lower()
        hits = [
            chunk
            for chunk in self.chunks
            if any(keyword in lowered for keyword in chunk["_matches"])
        ]
        return [
            {k: v for k, v in chunk.items() if k != "_matches"}
            for chunk in hits[:limit]
        ]


def _chunk(chunk_id, content, matches, filename="doc.pdf"):
    return {
        "chunk_id": chunk_id,
        "content": content,
        "filename": filename,
        "document_checksum": f"sum-{chunk_id}",
        "_matches": matches,
    }


# A generic financial-model fixture: content, not hard-coded conclusions.
FINANCIAL_CHUNKS = [
    _chunk(
        "fm-1",
        "Total rNPV pulled live from Licensing + Partnership at the active scenario.",
        ["valuation", "rnpv", "licensing"],
        filename="Financial_Model.xlsx",
    ),
    _chunk(
        "fm-2",
        "Founder equity is illustrative — assumes no secondary, single common pool.",
        ["valuation", "equity", "dilution"],
        filename="Financial_Model.xlsx",
    ),
    _chunk(
        "fm-3",
        "Market sizing uses the US market as an illustrative example.",
        ["market", "sizing"],
        filename="Financial_Model.xlsx",
    ),
    _chunk(
        "fm-4",
        "Cash runway of 9 months at the current burn rate.",
        ["financial", "cash", "runway"],
        filename="Financial_Model.xlsx",
    ),
]


TEAM_CHUNKS = [
    _chunk(
        "team-1",
        "Dr Alicia Showering — CEO & Co-Founder with 15 years industry experience.",
        ["ceo", "founder", "ceo & co-founder"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "team-2",
        "Chris Mosedale — CTO & Co-Founder, PhD in synthetic biology.",
        ["cto", "founder", "cto & co-founder"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "team-3",
        "Complementary founders and multidisciplinary scientific team.",
        ["founder", "team", "scientific team"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "team-4",
        "Advisory board includes commercial advisers and regulatory consultant.",
        ["adviser", "advisory board", "regulatory consultant"],
        filename="Pitch_Deck.pdf",
    ),
]

IP_REGULATORY_CHUNKS = [
    _chunk(
        "ip-1",
        "1 platform patent filed, 2 patent applications in progress.",
        ["patent", "patent filed", "patent application"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "ip-2",
        "Proprietary technology platform with freedom to operate confirmed.",
        ["proprietary technology", "freedom to operate", "fto"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "ip-3",
        "EPA approval pathway identified for lead product candidate.",
        ["epa", "regulatory approval", "regulatory pathway"],
        filename="Pitch_Deck.pdf",
    ),
]

RISK_CHUNKS = [
    _chunk(
        "risk-1",
        "Key risks include regulatory approval timeline and manufacturing scale-up.",
        ["risk", "regulatory approval", "manufacturing"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "risk-2",
        "Commercial risks: customer concentration and pricing pressure.",
        ["commercial risk", "customer concentration", "pricing"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "risk-3",
        "Technology risks: scale-up challenges and process optimisation.",
        ["technology risk", "scale-up", "process"],
        filename="Pitch_Deck.pdf",
    ),
]

OPPORTUNITY_CHUNKS = [
    _chunk(
        "opp-1",
        "Market expansion opportunities in EU and Asia-Pacific regions.",
        ["market expansion", "eu", "asia-pacific"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "opp-2",
        "Licensing opportunities with strategic partners for adjacent indications.",
        ["licensing opportunity", "strategic partner", "indication"],
        filename="Pitch_Deck.pdf",
    ),
    _chunk(
        "opp-3",
        "Product pipeline: 3 additional products in development pipeline.",
        ["product pipeline", "development pipeline", "additional product"],
        filename="Pitch_Deck.pdf",
    ),
]


def test_retrieval_uses_multiple_queries_per_dimension():
    """Multiple queries are issued per dimension for better coverage."""
    fake = FakeRAGService(FINANCIAL_CHUNKS)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # Should have issued multiple queries per dimension
    total_queries = sum(dim["queries"] for dim in diagnostics["per_dimension"].values())
    assert total_queries > len(DIMENSION_QUERIES)

    # Each dimension should have multiple queries
    for dim_name, dim_diag in diagnostics["per_dimension"].items():
        assert dim_diag["queries"] >= 1


def test_team_evidence_is_retrievable():
    """Team evidence (CEO, CTO, founders, advisers) is retrievable."""
    fake = FakeRAGService(TEAM_CHUNKS)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # Team dimension should retrieve evidence
    assert diagnostics["per_dimension"]["team"]["unique_chunks"] >= 1

    # Should retrieve CEO/CTO/founder content
    all_contents = [hit["content"] for hit in merged]
    assert any("CEO" in text or "founder" in text.lower() for text in all_contents)


def test_ip_regulatory_evidence_is_retrievable():
    """IP/regulatory evidence (patents, EPA, regulatory) is retrievable."""
    fake = FakeRAGService(IP_REGULATORY_CHUNKS)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # IP/regulatory dimension should retrieve evidence
    assert diagnostics["per_dimension"]["ip_regulatory"]["unique_chunks"] >= 1

    # Should retrieve patent/regulatory content
    all_contents = [hit["content"] for hit in merged]
    assert any(
        "patent" in text.lower()
        or "regulatory" in text.lower()
        or "epa" in text.lower()
        for text in all_contents
    )


def test_risk_evidence_is_retrievable():
    """Risk evidence (commercial, regulatory, technology risks) is retrievable."""
    fake = FakeRAGService(RISK_CHUNKS)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # Risks dimension should retrieve evidence
    assert diagnostics["per_dimension"]["risks"]["unique_chunks"] >= 1

    # Should retrieve risk-related content
    all_contents = [hit["content"] for hit in merged]
    assert any("risk" in text.lower() for text in all_contents)


def test_opportunity_evidence_is_retrievable():
    """Opportunity evidence (expansion, licensing, pipeline) is retrievable."""
    fake = FakeRAGService(OPPORTUNITY_CHUNKS)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # Opportunities dimension should retrieve evidence
    assert diagnostics["per_dimension"]["opportunities"]["unique_chunks"] >= 1

    # Should retrieve opportunity-related content
    all_contents = [hit["content"] for hit in merged]
    assert any(
        "expansion" in text.lower()
        or "licensing" in text.lower()
        or "pipeline" in text.lower()
        for text in all_contents
    )


def test_xlsx_financial_evidence_is_retrievable():
    """Meaningful financial-model content is retrievable from an XLSX."""
    fake = FakeRAGService(FINANCIAL_CHUNKS)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")
    all_contents = [hit["content"] for hit in merged]
    assert any("rNPV" in text for text in all_contents)
    assert any("equity" in text.lower() for text in all_contents)
    assert diagnostics["per_dimension"]["valuation"]["unique_chunks"] >= 1
    assert diagnostics["per_dimension"]["financials"]["unique_chunks"] >= 1


def test_duplicate_chunks_are_removed_deterministically():
    """The same chunk returned by several queries appears once."""
    shared = _chunk(
        "dup-1", "Shared partnership evidence.", ["partnerships", "traction"]
    )
    fake = FakeRAGService([shared])
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")
    assert len(merged) == 1
    assert merged[0]["chunk_id"] == "dup-1"
    # Counted under the first dimension that reached it only.
    assert diagnostics["total_unique_chunks"] == 1


def test_identical_text_with_different_ids_is_deduplicated():
    """Two chunk ids with identical content collapse to one item."""
    a = _chunk("a1", "Identical evidence text.", ["market"])
    b = _chunk("b2", "Identical evidence text.", ["market"])
    fake = FakeRAGService([a, b])
    merged, _ = retrieve_investment_evidence(fake, "Acme")
    assert len(merged) == 1


def test_genuinely_different_evidence_is_preserved():
    """Distinct financial facts from the same workbook stay separate."""
    fake = FakeRAGService(FINANCIAL_CHUNKS)
    merged, _ = retrieve_investment_evidence(fake, "Acme")
    fm_hits = [hit for hit in merged if hit["filename"] == "Financial_Model.xlsx"]
    assert len(fm_hits) >= 3  # rNPV, equity and cash facts are all distinct


def test_total_cap_is_respected():
    """The merged set never exceeds the configured total limit."""
    many = [_chunk(f"c{i}", f"Distinct evidence {i}.", ["market"]) for i in range(200)]
    fake = FakeRAGService(many)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme", total_limit=25)
    assert len(merged) <= 25
    assert diagnostics["total_unique_chunks"] == len(merged)


def test_ordering_is_deterministic():
    """Two runs over the same data produce identical merged evidence."""
    fake_a = FakeRAGService(FINANCIAL_CHUNKS)
    fake_b = FakeRAGService(FINANCIAL_CHUNKS)
    merged_a, diagnostics_a = retrieve_investment_evidence(fake_a, "Acme")
    merged_b, diagnostics_b = retrieve_investment_evidence(fake_b, "Acme")
    assert [hit["chunk_id"] for hit in merged_a] == [
        hit["chunk_id"] for hit in merged_b
    ]
    assert diagnostics_a == diagnostics_b


def test_company_name_focuses_every_query():
    fake = FakeRAGService([])
    retrieve_investment_evidence(fake, "Bug_Biome")
    assert all("company:Bug_Biome" in query for query in fake.queries)


def test_coverage_report_shows_detailed_diagnostics():
    """Coverage report shows queries, raw results, unique chunks per dimension."""
    fake = FakeRAGService(FINANCIAL_CHUNKS)
    _, diagnostics = retrieve_investment_evidence(fake, "Acme")
    report = format_coverage(diagnostics)

    # Should show detailed diagnostics
    assert "queries ->" in report
    assert "raw results ->" in report
    assert "unique chunks ->" in report
    assert "total:" in report


def test_coverage_report_names_empty_dimensions():
    """Zero coverage is reported honestly, not hidden."""
    fake = FakeRAGService(FINANCIAL_CHUNKS)  # nothing matches 'team'
    _, diagnostics = retrieve_investment_evidence(fake, "Acme")
    report = format_coverage(diagnostics)
    assert "team:" in report
    assert "0 unique chunks" in report
    assert "no evidence retrieved" in report


def test_zero_coverage_is_never_fabricated_into_evidence():
    """A dimension with no hits contributes no chunks at all."""
    fake = FakeRAGService([])  # empty data room
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")
    assert merged == []
    assert diagnostics["total_unique_chunks"] == 0


def test_diagnostics_include_source_documents():
    """Diagnostics track which source documents are represented."""
    fake = FakeRAGService(FINANCIAL_CHUNKS + TEAM_CHUNKS)
    _, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # Should track source documents
    assert "documents_represented" in diagnostics
    assert len(diagnostics["documents_represented"]) >= 1

    # Per-dimension diagnostics should also track documents
    for dim_name, dim_diag in diagnostics["per_dimension"].items():
        assert "documents" in dim_diag


def test_multiple_queries_improve_coverage():
    """Multiple queries per dimension retrieve more diverse evidence."""
    # Create chunks that match different query variations
    chunks = [
        _chunk(
            "c1", "CEO and founder experience.", ["ceo", "founder"], filename="doc1.pdf"
        ),
        _chunk(
            "c2",
            "Management team background.",
            ["management", "team"],
            filename="doc2.pdf",
        ),
        _chunk(
            "c3", "Advisory board members.", ["advisory", "board"], filename="doc3.pdf"
        ),
    ]
    fake = FakeRAGService(chunks)
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # Team dimension should retrieve multiple chunks via different queries
    team_chunks = diagnostics["per_dimension"]["team"]["unique_chunks"]
    assert team_chunks >= 2  # Should retrieve at least 2 different chunks


def test_deduplication_across_queries():
    """Chunks matching multiple queries are deduplicated."""
    # Same chunk matches multiple queries
    shared = _chunk(
        "shared",
        "CEO founder leadership team.",
        ["ceo", "founder", "leadership", "team"],
    )
    fake = FakeRAGService([shared])
    merged, diagnostics = retrieve_investment_evidence(fake, "Acme")

    # Should appear only once despite matching multiple queries
    assert len(merged) == 1
    assert diagnostics["total_unique_chunks"] == 1
