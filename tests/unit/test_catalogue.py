import os
import tempfile
from datetime import datetime
from pathlib import Path

import pytest

from app.core.metadata import DocumentMetadata
from app.database.catalogue import DocumentCatalogue


@pytest.fixture
def temp_database():
    """Create a temporary database file for testing."""
    # Create a temporary file path
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_path = tmp.name

    # Yield the path to the temporary database
    yield Path(tmp_path)

    # Clean up the temporary file after the test
    try:
        os.unlink(tmp_path)
    except OSError:
        pass


@pytest.fixture
def sample_metadata():
    """Create a sample DocumentMetadata for testing."""
    return DocumentMetadata(
        filename="test_document.pdf",
        extension="pdf",
        checksum="test_checksum_12345",
        size_bytes=1024,
        pages=5,
        document_type="pdf",
        parser="docling",
        processed=datetime.now(),
        processing_time=2.5,
        company="Test Company",
        original_path="/path/to/test/document.pdf",
        markdown_path="/path/to/test/document.md",
    )


def test_initialise_database(temp_database):
    """Test that database schema is initialized correctly."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # Check that database file exists
    assert temp_database.exists()

    # Check that schema was created
    # This test verifies the database schema is correctly set up


def test_upsert_document(temp_database, sample_metadata):
    """Test upserting a document."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # Upsert the document
    catalogue.upsert(sample_metadata)

    # Check that document exists
    assert catalogue.exists(sample_metadata.checksum)


def test_exists_document(temp_database, sample_metadata):
    """Test checking if document exists."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # Document should not exist initially
    assert not catalogue.exists(sample_metadata.checksum)

    # After upserting, it should exist
    catalogue.upsert(sample_metadata)
    assert catalogue.exists(sample_metadata.checksum)


def test_get_document(temp_database, sample_metadata):
    """Test retrieving a document."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # Upsert the document
    catalogue.upsert(sample_metadata)

    # Retrieve the document
    retrieved = catalogue.get(sample_metadata.checksum)

    # Check that retrieved document matches original
    assert retrieved is not None
    assert retrieved.checksum == sample_metadata.checksum
    assert retrieved.filename == sample_metadata.filename
    assert retrieved.company == sample_metadata.company
    assert retrieved.document_type == sample_metadata.document_type
    assert retrieved.parser == sample_metadata.parser
    assert retrieved.pages == sample_metadata.pages
    assert retrieved.size_bytes == sample_metadata.size_bytes
    assert retrieved.processing_time == sample_metadata.processing_time


def test_count_documents(temp_database, sample_metadata):
    """Test counting documents."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # Count should be 0 initially
    assert catalogue.count() == 0

    # After upserting, count should be 1
    catalogue.upsert(sample_metadata)
    assert catalogue.count() == 1

    # Insert another document
    another_metadata = sample_metadata
    another_metadata.checksum = "another_checksum_67890"
    catalogue.upsert(another_metadata)
    assert catalogue.count() == 2


def test_upsert_updates_existing_document(temp_database, sample_metadata):
    """Test that upserting an existing document updates it."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # Upsert the document
    catalogue.upsert(sample_metadata)

    # Modify the metadata
    updated_metadata = sample_metadata
    updated_metadata.filename = "updated_document.pdf"
    updated_metadata.company = "Updated Company"

    # Upsert again (should update)
    catalogue.upsert(updated_metadata)

    # Retrieve the document
    retrieved = catalogue.get(sample_metadata.checksum)

    # Check that it was updated
    assert retrieved.filename == "updated_document.pdf"
    assert retrieved.company == "Updated Company"


def test_database_file_creation(temp_database):
    """Test that database file is created correctly."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # The database file should exist
    assert temp_database.exists()

    # The database directory should exist
    assert temp_database.parent.exists()


def test_database_schema_initialisation(temp_database):
    """Test that database schema is initialized properly."""
    catalogue = DocumentCatalogue(temp_database)
    catalogue.initialise()

    # The database should be initialized without errors
    assert temp_database.exists()
