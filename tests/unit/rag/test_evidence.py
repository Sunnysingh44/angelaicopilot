# File: tests/unit/rag/test_evidence.py

"""
Unit tests for the Evidence Assembly Service.

Tests the evidence assembly service that converts retrieval results into
structured, traceable evidence packages. Fully offline: uses deterministic
fake retrieval results only. No Ollama service or vector database required.
"""

from app.rag.evidence import EvidenceItem, EvidencePackage, assemble_evidence


class TestEvidenceAssembly:
    def test_assemble_evidence_empty_results(self):
        """Test that empty retrieval results produce empty evidence package."""
        results = []
        evidence_package = assemble_evidence(results)

        assert evidence_package is not None
        assert len(evidence_package.items) == 0

    def test_assemble_evidence_single_item(self):
        """Test that single retrieval result produces single evidence item."""
        results = [
            {
                "chunk_text": "Test content 1",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "test.pdf",
                "document_type": "pdf",
                "score": 0.95,
                "page": "5",
            }
        ]

        evidence_package = assemble_evidence(results)

        assert evidence_package is not None
        assert len(evidence_package.items) == 1

        item = evidence_package.items[0]
        assert item.chunk_text == "Test content 1"
        assert item.chunk_id == "chunk-001"
        assert item.document_checksum == "checksum-001"
        assert item.filename == "test.pdf"
        assert item.document_type == "pdf"
        assert item.score == 0.95
        assert item.page == "5"

    def test_assemble_evidence_multiple_items(self):
        """Test that multiple retrieval results produce multiple evidence items."""
        results = [
            {
                "chunk_text": "Test content 1",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "test1.pdf",
                "document_type": "pdf",
                "score": 0.95,
                "page": "5",
            },
            {
                "chunk_text": "Test content 2",
                "chunk_id": "chunk-002",
                "document_checksum": "checksum-002",
                "filename": "test2.docx",
                "document_type": "docx",
                "score": 0.85,
                "page": "10",
            },
        ]

        evidence_package = assemble_evidence(results)

        assert evidence_package is not None
        assert len(evidence_package.items) == 2

        item1 = evidence_package.items[0]
        assert item1.chunk_text == "Test content 1"
        assert item1.chunk_id == "chunk-001"
        assert item1.filename == "test1.pdf"
        assert item1.score == 0.95

        item2 = evidence_package.items[1]
        assert item2.chunk_text == "Test content 2"
        assert item2.chunk_id == "chunk-002"
        assert item2.filename == "test2.docx"
        assert item2.score == 0.85

    def test_assemble_evidence_preserves_ordering(self):
        """Test that original relevance ordering is preserved as provided."""
        # The retriever is responsible for ordering; the assembler must not
        # silently reorder, re-rank, or deduplicate the results.
        results = [
            {
                "chunk_text": "First result",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "test1.pdf",
                "score": 0.95,
            },
            {
                "chunk_text": "Second result",
                "chunk_id": "chunk-002",
                "document_checksum": "checksum-002",
                "filename": "test2.pdf",
                "score": 0.85,
            },
            {
                "chunk_text": "Third result",
                "chunk_id": "chunk-003",
                "document_checksum": "checksum-003",
                "filename": "test3.pdf",
                "score": 0.30,
            },
        ]

        evidence_package = assemble_evidence(results)

        assert evidence_package is not None
        assert len(evidence_package.items) == 3

        assert evidence_package.items[0].chunk_text == "First result"
        assert evidence_package.items[1].chunk_text == "Second result"
        assert evidence_package.items[2].chunk_text == "Third result"

    def test_assemble_evidence_with_full_metadata(self):
        """Test that all available metadata is preserved."""
        results = [
            {
                "chunk_text": "Complete metadata content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "financial_model.xlsx",
                "source_path": "/documents/financial_model.xlsx",
                "document_type": "xlsx",
                "company": "Acme Corp",
                "page": "15",
                "section": "Revenue Forecast",
                "sheet": "Sheet1",
                "chunk_index": 42,
                "score": 0.92,
                "metadata": {"created_date": "2023-01-01", "author": "John Doe"},
            }
        ]

        evidence_package = assemble_evidence(results)

        assert evidence_package is not None
        assert len(evidence_package.items) == 1

        item = evidence_package.items[0]
        assert item.chunk_text == "Complete metadata content"
        assert item.chunk_id == "chunk-001"
        assert item.document_checksum == "checksum-001"
        assert item.filename == "financial_model.xlsx"
        assert item.source_path == "/documents/financial_model.xlsx"
        assert item.document_type == "xlsx"
        assert item.company == "Acme Corp"
        assert item.page == "15"
        assert item.section == "Revenue Forecast"
        assert item.sheet == "Sheet1"
        assert item.chunk_index == 42
        assert item.score == 0.92
        assert item.metadata is not None
        assert item.metadata["created_date"] == "2023-01-01"

    def test_assemble_evidence_missing_optional_metadata(self):
        """Test that missing optional metadata doesn't cause failures."""
        results = [
            {
                "chunk_text": "Minimal content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "minimal.pdf",
                "score": 0.75,
                # Missing optional fields
            }
        ]

        evidence_package = assemble_evidence(results)

        assert evidence_package is not None
        assert len(evidence_package.items) == 1

        item = evidence_package.items[0]
        assert item.chunk_text == "Minimal content"
        assert item.chunk_id == "chunk-001"
        assert item.filename == "minimal.pdf"
        assert item.score == 0.75
        assert item.source_path is None
        assert item.document_type is None

    def test_assemble_evidence_handles_none_values_in_metadata(self):
        """Test that None values in metadata are handled properly."""
        results = [
            {
                "chunk_text": "Content with None values",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "test.pdf",
                "page": None,
                "section": None,
                "score": None,
            }
        ]

        evidence_package = assemble_evidence(results)

        assert evidence_package is not None
        assert len(evidence_package.items) == 1

        item = evidence_package.items[0]
        assert item.chunk_text == "Content with None values"
        assert item.chunk_id == "chunk-001"
        assert item.filename == "test.pdf"
        assert item.page is None
        assert item.section is None
        assert item.score is None

    def test_to_llm_prompt_format_empty(self):
        """Test LLM prompt format with empty evidence package."""
        empty_package = EvidencePackage(items=[])
        result = empty_package.to_llm_prompt_format()
        assert result == "No relevant evidence found."

    def test_to_llm_prompt_format_single_item(self):
        """Test LLM prompt format with single evidence item."""
        item = EvidenceItem(
            chunk_text="Sample content",
            chunk_id="chunk-001",
            document_checksum="checksum-001",
            filename="test.pdf",
            score=0.95,
        )
        package = EvidencePackage(items=[item])
        result = package.to_llm_prompt_format()

        expected_lines = [
            "EVIDENCE 1",
            "Source: test.pdf",
            "Chunk ID: chunk-001",
            "Relevance: 0.95",
            "Content:",
            "Sample content",
            "",
        ]
        expected = "\n".join(expected_lines)
        assert result == expected

    def test_to_llm_prompt_format_multiple_items(self):
        """Test LLM prompt format with multiple evidence items."""
        item1 = EvidenceItem(
            chunk_text="Content 1",
            chunk_id="chunk-001",
            document_checksum="checksum-001",
            filename="test1.pdf",
            score=0.95,
        )
        item2 = EvidenceItem(
            chunk_text="Content 2",
            chunk_id="chunk-002",
            document_checksum="checksum-002",
            filename="test2.pdf",
            score=0.85,
        )
        package = EvidencePackage(items=[item1, item2])
        result = package.to_llm_prompt_format()

        expected_part1 = (
            "EVIDENCE 1\nSource: test1.pdf\nChunk ID: chunk-001\n"
            "Relevance: 0.95\nContent:\nContent 1\n"
        )
        expected_part2 = (
            "EVIDENCE 2\nSource: test2.pdf\nChunk ID: chunk-002\n"
            "Relevance: 0.85\nContent:\nContent 2\n"
        )
        expected = f"{expected_part1}\n{expected_part2}"
        assert result == expected

    def test_to_llm_prompt_format_with_all_metadata(self):
        """Test LLM prompt format with all available metadata."""
        item = EvidenceItem(
            chunk_text="Full metadata content",
            chunk_id="chunk-001",
            document_checksum="checksum-001",
            filename="financial_report.xlsx",
            source_path="/docs/financial_report.xlsx",
            document_type="xlsx",
            company="Acme Corp",
            page="10",
            section="Revenue Analysis",
            sheet="Q3",
            score=0.88,
        )
        package = EvidencePackage(items=[item])
        result = package.to_llm_prompt_format()

        assert "EVIDENCE 1" in result
        assert "Source: financial_report.xlsx" in result
        assert "Document type: xlsx" in result
        assert "Company: Acme Corp" in result
        assert "Page: 10" in result
        assert "Section: Revenue Analysis" in result
        assert "Sheet: Q3" in result
        assert "Chunk ID: chunk-001" in result
        assert "Relevance: 0.88" in result
        assert "Content:" in result
        assert "Full metadata content" in result

    def test_to_llm_prompt_format_with_no_filename_uses_source_path(self):
        """Test LLM prompt format uses source path when filename is absent."""
        item = EvidenceItem(
            chunk_text="Path-only content",
            chunk_id="chunk-001",
            document_checksum="checksum-001",
            filename=None,
            source_path="/documents/test.pdf",
            score=0.75,
        )
        package = EvidencePackage(items=[item])
        result = package.to_llm_prompt_format()

        assert "Source: /documents/test.pdf" in result

    def test_to_llm_prompt_format_with_no_source_identifiers(self):
        """Test LLM prompt format when filename and source_path are both None."""
        item = EvidenceItem(
            chunk_text="Unknown source content",
            chunk_id="chunk-001",
            document_checksum="checksum-001",
            filename=None,
            source_path=None,
            score=0.75,
        )
        package = EvidencePackage(items=[item])
        result = package.to_llm_prompt_format()

        assert "Source: unknown" in result

    def test_evidence_item_immutability(self):
        """Test that EvidenceItem is immutable (frozen)."""
        item = EvidenceItem(
            chunk_text="Test content",
            chunk_id="chunk-001",
            document_checksum="checksum-001",
            filename="test.pdf",
        )

        try:
            item.chunk_text = "Modified content"
            assert False, "Expected AttributeError for frozen dataclass"
        except AttributeError:
            pass  # Expected behavior

    def test_duplicate_chunks_preserved(self):
        """Test that duplicate chunks are preserved as per requirements."""
        results = [
            {
                "chunk_text": "Duplicate content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "test1.pdf",
                "score": 0.90,
            },
            {
                "chunk_text": "Duplicate content",  # Same content
                "chunk_id": "chunk-002",  # Different chunk ID
                "document_checksum": "checksum-002",  # Different doc
                "filename": "test2.pdf",
                "score": 0.85,
            },
        ]

        evidence_package = assemble_evidence(results)

        assert len(evidence_package.items) == 2
        assert evidence_package.items[0].chunk_text == "Duplicate content"
        assert evidence_package.items[1].chunk_text == "Duplicate content"

    def test_deterministic_output_same_input(self):
        """Test that the same input produces deterministic output."""
        results = [
            {
                "chunk_text": "Deterministic content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "test.pdf",
                "score": 0.80,
            }
        ]

        package1 = assemble_evidence(results)
        package2 = assemble_evidence(results)

        assert package1.to_llm_prompt_format() == package2.to_llm_prompt_format()

    def test_invalid_input_missing_chunk_text(self):
        """Test handling of a dict result that has no chunk_text."""
        invalid_results = [
            {
                "chunk_id": "chunk-001",
                "filename": "test.pdf",
                # Missing chunk_text
            }
        ]

        try:
            assemble_evidence(invalid_results)
            assert False, "Expected ValueError for missing chunk_text"
        except ValueError:
            pass  # Expected behavior

    def test_invalid_input_wrong_type(self):
        """Test handling of a result that is neither a dict nor EvidenceItem."""
        invalid_results = ["not_a_dict", {"chunk_text": "valid"}]

        try:
            assemble_evidence(invalid_results)
            assert False, "Expected TypeError for wrong input type"
        except TypeError:
            pass  # Expected behavior

    def test_metadata_defensive_copy(self):
        """Test that metadata is defensively copied against external mutation."""
        original_metadata = {"key": "value"}
        results = [
            {
                "chunk_text": "Test content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "test.pdf",
                "metadata": original_metadata,
            }
        ]

        package = assemble_evidence(results)
        item = package.items[0]

        original_metadata["key"] = "modified_value"

        assert item.metadata["key"] == "value"

    def test_no_llm_imports(self):
        """Test that the evidence module does not import LLM stack modules.

        Static AST check of app/rag/evidence.py's own imports. Asserting on
        the interpreter's global sys.modules is order-dependent: the parser
        tests legitimately load torch/transformers via RapidOCR, which would
        fail this in any full-suite run.
        """
        import ast
        import pathlib

        # tests/unit/rag/test_evidence.py -> parents: [rag, unit, tests, ROOT]
        root = pathlib.Path(__file__).resolve().parents[3]
        evidence_file = root / "app" / "rag" / "evidence.py"

        banned = {
            "openai",
            "ollama",
            "transformers",
            "torch",
            "tensorflow",
            "sentence_transformers",
        }
        imported: set[str] = set()
        for node in ast.walk(ast.parse(evidence_file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])

        leaked = imported & banned
        assert not leaked, f"Evidence imports LLM stack: {sorted(leaked)}"

    def test_evidence_package_with_mixed_input_types(self):
        """Test assembling evidence from both dict and EvidenceItem inputs."""
        dict_result = {
            "chunk_text": "Dict content",
            "chunk_id": "chunk-001",
            "document_checksum": "checksum-001",
            "filename": "dict.pdf",
            "score": 0.85,
        }

        item_result = EvidenceItem(
            chunk_text="Item content",
            chunk_id="chunk-002",
            document_checksum="checksum-002",
            filename="item.pdf",
            score=0.90,
        )

        results = [dict_result, item_result]
        package = assemble_evidence(results)

        assert len(package.items) == 2
        assert package.items[0].chunk_text == "Dict content"
        assert package.items[1].chunk_text == "Item content"
        assert package.items[1].filename == "item.pdf"
        assert package.items[1].score == 0.90

    def test_large_content_handling(self):
        """Test handling of large content strings."""
        large_content = "A" * 10000  # 10k character string
        results = [
            {
                "chunk_text": large_content,
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "large.pdf",
                "score": 0.75,
            }
        ]

        package = assemble_evidence(results)

        assert len(package.items) == 1
        assert package.items[0].chunk_text == large_content
        assert len(package.items[0].chunk_text) == 10000

    def test_special_characters_in_content(self):
        """Test handling of special characters in content."""
        special_content = (
            "Line 1\nLine 2\tTabbed\tContent with 'quotes' and \"double quotes\"."
        )
        results = [
            {
                "chunk_text": special_content,
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "special.pdf",
                "score": 0.80,
            }
        ]

        package = assemble_evidence(results)
        formatted = package.to_llm_prompt_format()

        assert special_content in formatted

    def test_edge_case_empty_strings(self):
        """Test handling of edge case with empty strings."""
        results = [
            {
                "chunk_text": "",
                "chunk_id": "",
                "document_checksum": "",
                "filename": "",
                "score": 0.0,
            }
        ]

        package = assemble_evidence(results)

        assert len(package.items) == 1
        item = package.items[0]
        assert item.chunk_text == ""
        assert item.chunk_id == ""
        assert item.document_checksum == ""
        assert item.filename == ""
        assert item.score == 0.0

    def test_zero_score_handling(self):
        """Test handling of zero scores."""
        results = [
            {
                "chunk_text": "Zero score content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "zero.pdf",
                "score": 0.0,
            }
        ]

        package = assemble_evidence(results)
        formatted = package.to_llm_prompt_format()

        assert "Relevance: 0.00" in formatted

    def test_negative_score_handling(self):
        """Test handling of negative scores (if they occur)."""
        results = [
            {
                "chunk_text": "Negative score content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "negative.pdf",
                "score": -0.5,
            }
        ]

        package = assemble_evidence(results)
        formatted = package.to_llm_prompt_format()

        assert "Relevance: -0.50" in formatted

    def test_high_precision_score_formatting(self):
        """Test formatting of high precision scores."""
        results = [
            {
                "chunk_text": "High precision content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "precision.pdf",
                "score": 0.123456789,
            }
        ]

        package = assemble_evidence(results)
        formatted = package.to_llm_prompt_format()

        # Should be rounded to 2 decimal places: 0.12
        assert "Relevance: 0.12" in formatted

    def test_none_score_handling(self):
        """Test handling of None scores."""
        results = [
            {
                "chunk_text": "None score content",
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "none.pdf",
                "score": None,
            }
        ]

        package = assemble_evidence(results)
        formatted = package.to_llm_prompt_format()

        # Score line should not appear when None
        assert "Relevance:" not in formatted

    def test_original_chunk_text_preservation(self):
        """Test that original chunk text is not modified."""
        original_text = (
            "Original text with    multiple    spaces and\tspecial\tcharacters."
        )
        results = [
            {
                "chunk_text": original_text,
                "chunk_id": "chunk-001",
                "document_checksum": "checksum-001",
                "filename": "preserve.pdf",
                "score": 0.80,
            }
        ]

        package = assemble_evidence(results)
        item = package.items[0]

        assert item.chunk_text == original_text

    def test_integration_with_task_018_interface(self):
        """Test that the interface matches what Task 018 would provide."""
        task_018_results = [
            {
                "chunk_text": "Financial projections indicate growth",
                "chunk_id": "chunk-finance-001",
                "document_checksum": "chk-finance-2023",
                "filename": "company_financials.xlsx",
                "source_path": "/docs/company_financials.xlsx",
                "document_type": "xlsx",
                "company": "Example Corp",
                "sheet": "Projections",
                "page": None,  # Not applicable for Excel
                "score": 0.92,
                "metadata": {"year": 2023, "quarter": "Q4"},
            }
        ]

        package = assemble_evidence(task_018_results)

        assert len(package.items) == 1
        item = package.items[0]
        assert item.chunk_text == "Financial projections indicate growth"
        assert item.filename == "company_financials.xlsx"
        assert item.company == "Example Corp"
        assert item.sheet == "Projections"
        assert item.score == 0.92
        assert item.metadata["year"] == 2023
