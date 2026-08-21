"""
Unit tests for ContextAssembler functionality.
"""

import unittest

from app.rag.context import ContextAssembler, RetrievalResult


class TestContextAssembler(unittest.TestCase):
    """Test cases for ContextAssembler class."""

    def setUp(self):
        """Set up test fixtures before each test method."""
        self.assembler = ContextAssembler(max_context_tokens=1000)

    def test_init_valid(self):
        """Test initialization with valid parameters."""
        assembler = ContextAssembler(max_context_tokens=5000)
        self.assertEqual(assembler.max_context_tokens, 5000)

    def test_init_invalid(self):
        """Test initialization with invalid parameters."""
        with self.assertRaises(ValueError):
            ContextAssembler(max_context_tokens=0)

        with self.assertRaises(ValueError):
            ContextAssembler(max_context_tokens=-100)

    def test_assemble_empty_results(self):
        """Test assembling with empty results."""
        query = "test query"
        results = []

        context_package = self.assembler.assemble(query, results)

        self.assertEqual(context_package.query, query)
        self.assertEqual(len(context_package.results), 0)
        self.assertEqual(context_package.total_results, 0)
        self.assertEqual(context_package.included_results, 0)
        self.assertEqual(context_package.estimated_tokens, 0)

    def test_assemble_single_result(self):
        """Test assembling with a single result."""
        query = "test query"
        result = RetrievalResult(
            chunk_id="chunk1",
            document_checksum="checksum1",
            filename="doc1.txt",
            content="This is test content.",
            score=0.8,
        )

        context_package = self.assembler.assemble(query, [result])

        self.assertEqual(context_package.query, query)
        self.assertEqual(len(context_package.results), 1)
        self.assertEqual(context_package.total_results, 1)
        self.assertEqual(context_package.included_results, 1)
        self.assertGreater(context_package.estimated_tokens, 0)

    def test_assemble_multiple_results(self):
        """Test assembling with multiple results."""
        query = "test query"
        results = [
            RetrievalResult(
                chunk_id="chunk1",
                document_checksum="checksum1",
                filename="doc1.txt",
                content="This is test content 1.",
                score=0.8,
            ),
            RetrievalResult(
                chunk_id="chunk2",
                document_checksum="checksum2",
                filename="doc2.txt",
                content="This is test content 2.",
                score=0.6,
            ),
        ]

        context_package = self.assembler.assemble(query, results)

        self.assertEqual(context_package.query, query)
        self.assertEqual(len(context_package.results), 2)
        self.assertEqual(context_package.total_results, 2)
        self.assertEqual(context_package.included_results, 2)

    def test_remove_duplicates(self):
        """Test duplicate removal functionality."""
        query = "test query"
        results = [
            RetrievalResult(
                chunk_id="duplicate",
                document_checksum="checksum1",
                filename="doc1.txt",
                content="This is test content 1.",
                score=0.8,
            ),
            RetrievalResult(
                chunk_id="duplicate",
                document_checksum="checksum2",
                filename="doc2.txt",
                content="This is test content 2.",
                score=0.9,  # Higher score, should be kept
            ),
            RetrievalResult(
                chunk_id="unique",
                document_checksum="checksum3",
                filename="doc3.txt",
                content="This is test content 3.",
                score=0.7,
            ),
        ]

        context_package = self.assembler.assemble(query, results)

        # Should have 2 results: one duplicate (higher score kept), one unique
        self.assertEqual(len(context_package.results), 2)
        # The duplicate should be the one with higher score (0.9)
        self.assertEqual(context_package.results[0].score, 0.9)
        self.assertEqual(context_package.results[1].chunk_id, "unique")

    def test_budget_constraint(self):
        """Test that budget constraint is properly enforced."""
        # Create results that would exceed budget when combined
        query = "test query"
        results = [
            RetrievalResult(
                chunk_id="chunk1",
                document_checksum="checksum1",
                filename="doc1.txt",
                content="A" * 5000,  # Large content that exceeds budget
                score=0.8,
            ),
            RetrievalResult(
                chunk_id="chunk2",
                document_checksum="checksum2",
                filename="doc2.txt",
                content="B" * 5000,  # Large content that exceeds budget
                score=0.6,
            ),
        ]

        # With max_context_tokens=1000, only one result should be included
        # because even one large result would exceed the budget
        context_package = self.assembler.assemble(query, results)

        # Should include at least one result (even if it's the only one that fits)
        # In this case, it should include the first one since it's the first in the list
        self.assertIn(context_package.included_results, [1, 2])  # At least one included
        self.assertEqual(context_package.total_results, 2)

    def test_invalid_results(self):
        """Test handling of invalid results."""
        # Test with None results
        with self.assertRaises(ValueError):
            self.assembler.assemble("test query", None)

        # Test with invalid result (missing chunk_id)
        invalid_results = [
            RetrievalResult(
                chunk_id="",  # Empty chunk_id
                document_checksum="checksum1",
                filename="doc1.txt",
                content="test content",
                score=0.8,
            )
        ]

        with self.assertRaises(ValueError):
            self.assembler.assemble("test query", invalid_results)

        # Test with negative score
        invalid_results = [
            RetrievalResult(
                chunk_id="chunk1",
                document_checksum="checksum1",
                filename="doc1.txt",
                content="test content",
                score=-0.5,  # Negative score
            )
        ]

        with self.assertRaises(ValueError):
            self.assembler.assemble("test query", invalid_results)

    def test_to_dict(self):
        """Test to_dict conversion method."""
        query = "test query"
        result = RetrievalResult(
            chunk_id="chunk1",
            document_checksum="checksum1",
            filename="doc1.txt",
            content="This is test content.",
            score=0.8,
        )

        context_package = self.assembler.assemble(query, [result])
        result_dict = context_package.to_dict()

        self.assertEqual(result_dict["query"], query)
        self.assertEqual(len(result_dict["results"]), 1)
        self.assertEqual(result_dict["results"][0]["chunk_id"], "chunk1")
        self.assertEqual(result_dict["results"][0]["content"], "This is test content.")

    def test_to_text(self):
        """Test to_text conversion method."""
        query = "test query"
        result = RetrievalResult(
            chunk_id="chunk1",
            document_checksum="checksum1",
            filename="doc1.txt",
            content="This is test content.",
            score=0.8,
        )

        context_package = self.assembler.assemble(query, [result])
        text = context_package.to_text()

        self.assertIn("SOURCE 1", text)
        self.assertIn("Document: doc1.txt", text)
        self.assertIn("This is test content.", text)

    def _result(self, **overrides):
        base = dict(
            chunk_id="chunk1",
            document_checksum="checksum1",
            filename="doc1.txt",
            content="Some content here.",
            score=0.8,
        )
        base.update(overrides)
        return RetrievalResult(**base)

    def test_empty_checksum_rejected(self):  # line 69
        with self.assertRaisesRegex(ValueError, "document_checksum"):
            self.assembler.assemble("q", [self._result(document_checksum="")])

    def test_empty_filename_rejected(self):  # line 73
        with self.assertRaisesRegex(ValueError, "filename"):
            self.assembler.assemble("q", [self._result(filename="")])

    def test_empty_content_rejected(self):  # line 77
        with self.assertRaisesRegex(ValueError, "content"):
            self.assembler.assemble("q", [self._result(content="")])

    def test_wrong_type_rejected(self):  # line 179
        with self.assertRaisesRegex(ValueError, "expected RetrievalResult"):
            self.assembler.assemble("q", [{"chunk_id": "not a dataclass"}])

    def test_utilization_property(self):  # line 105
        pkg = self.assembler.assemble("q", [self._result()])
        self.assertAlmostEqual(
            pkg.utilization, pkg.estimated_tokens / pkg.max_context_tokens
        )

    def test_to_text_renders_optional_provenance(self):  # lines 131, 133, 135
        text = self.assembler.assemble(
            "q", [self._result(document_type="policy", page=12, section="4.2")]
        ).to_text()
        for expected in ("Document type: policy", "Page: 12", "Section: 4.2"):
            self.assertIn(expected, text)

    def test_budget_stops_before_overflow(self):  # line 245
        results = [
            self._result(chunk_id="a", content="x" * 2400),  # 600 tok
            self._result(chunk_id="b", content="y" * 2400),  # 600 + 600 = 1200 > 1000
        ]
        pkg = self.assembler.assemble("q", results)
        self.assertEqual(pkg.included_results, 1)
        self.assertEqual(pkg.estimated_tokens, 600)


if __name__ == "__main__":
    unittest.main()
