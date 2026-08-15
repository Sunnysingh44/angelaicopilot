"""
SQLite catalogue for storing document metadata.

This module provides a DocumentCatalogue class that stores metadata for
processed documents in a SQLite database. It does not store document contents,
embeddings, or chunks.
"""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.core.metadata import DocumentMetadata

logger = None


def _get_logger():
    """Get or create logger instance."""
    global logger
    if logger is None:
        import logging

        logger = logging.getLogger(__name__)
    return logger


class DocumentCatalogue:
    """
    SQLite catalogue for storing document metadata.

    This class provides methods to store and retrieve document metadata
    in a SQLite database without storing document contents, embeddings,
    or chunks.
    """

    def __init__(self, database_path: Path):
        """
        Initialize the DocumentCatalogue.

        Args:
            database_path: Path to the SQLite database file
        """
        self.database_path = database_path
        self._ensure_database_exists()

    def _ensure_database_exists(self):
        """Ensure the database file and directory exist."""
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            conn = sqlite3.connect(self.database_path)
            conn.close()
        except sqlite3.Error as e:
            raise sqlite3.DatabaseError(f"Failed to create database: {e}")

    def initialise(self):
        """
        Initialise the database schema.

        Creates the 'documents' table if it doesn't exist.
        """
        logger = _get_logger()
        logger.info("Initialising database schema")

        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY,
                    checksum TEXT UNIQUE,
                    filename TEXT,
                    company TEXT,
                    document_type TEXT,
                    parser TEXT,
                    pages INTEGER,
                    size_bytes INTEGER,
                    processed TEXT,
                    processing_time REAL,
                    original_path TEXT,
                    markdown_path TEXT
                )
            """
            )

            conn.commit()
            conn.close()
            logger.info("Schema created successfully")
        except sqlite3.Error as e:
            raise sqlite3.DatabaseError(f"Failed to create schema: {e}")

    def upsert(self, metadata: DocumentMetadata):
        """
        Insert or update document metadata in the catalogue.

        If a document with the same checksum already exists, update the record.
        Otherwise, insert a new row.

        Args:
            metadata: DocumentMetadata object to store
        """
        logger = _get_logger()
        logger.info("Upserting document metadata")

        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            # Check if document with this checksum already exists
            cursor.execute(
                "SELECT id FROM documents WHERE checksum = ?", (metadata.checksum,)
            )
            existing = cursor.fetchone()

            if existing:
                # Update existing record
                cursor.execute(
                    """
                    UPDATE documents SET
                        filename = ?,
                        company = ?,
                        document_type = ?,
                        parser = ?,
                        pages = ?,
                        size_bytes = ?,
                        processed = ?,
                        processing_time = ?,
                        original_path = ?,
                        markdown_path = ?
                    WHERE checksum = ?
                """,
                    (
                        metadata.filename,
                        metadata.company,
                        metadata.document_type,
                        metadata.parser,
                        metadata.pages,
                        metadata.size_bytes,
                        metadata.processed.isoformat() if metadata.processed else None,
                        metadata.processing_time,
                        metadata.original_path,
                        metadata.markdown_path,
                        metadata.checksum,
                    ),
                )
                logger.info(f"Document updated: {metadata.checksum}")
            else:
                # Insert new record
                cursor.execute(
                    """
                    INSERT INTO documents (
                        checksum, filename, company, document_type, parser,
                        pages, size_bytes, processed, processing_time,
                        original_path, markdown_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        metadata.checksum,
                        metadata.filename,
                        metadata.company,
                        metadata.document_type,
                        metadata.parser,
                        metadata.pages,
                        metadata.size_bytes,
                        metadata.processed.isoformat() if metadata.processed else None,
                        metadata.processing_time,
                        metadata.original_path,
                        metadata.markdown_path,
                    ),
                )
                logger.info(f"Document inserted: {metadata.checksum}")

            conn.commit()
            conn.close()
        except sqlite3.Error as e:
            raise sqlite3.DatabaseError(f"Failed to upsert document: {e}")

    def exists(self, checksum: str) -> bool:
        """
        Check if a document with the given checksum exists in the catalogue.

        Args:
            checksum: The document checksum to check

        Returns:
            True if document exists, False otherwise
        """
        logger = _get_logger()
        logger.debug(f"Checking if document exists: {checksum}")

        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cursor.execute("SELECT id FROM documents WHERE checksum = ?", (checksum,))
            result = cursor.fetchone()
            conn.close()

            return result is not None
        except sqlite3.Error as e:
            raise sqlite3.DatabaseError(f"Failed to check document existence: {e}")

    def get(self, checksum: str) -> Optional[DocumentMetadata]:
        """
        Retrieve document metadata by checksum.

        Args:
            checksum: The document checksum to retrieve

        Returns:
            DocumentMetadata object if found, None otherwise
        """
        logger = _get_logger()
        logger.debug(f"Retrieving document: {checksum}")

        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cursor.execute("SELECT * FROM documents WHERE checksum = ?", (checksum,))
            row = cursor.fetchone()

            conn.close()

            if row is None:
                return None

            # The row columns are: id, checksum, filename, company, document_type, parser, pages, size_bytes, processed, processing_time, original_path, markdown_path
            # We need to map these to DocumentMetadata constructor
            return DocumentMetadata(
                filename=row[2],  # filename
                extension="",  # extension - not stored in database, so we provide empty string
                checksum=row[1],  # checksum
                size_bytes=row[7],  # size_bytes
                pages=row[6],  # pages
                document_type=row[4],  # document_type
                parser=row[5],  # parser
                processed=(
                    datetime.fromisoformat(row[8]) if row[8] else None
                ),  # processed
                processing_time=row[9],  # processing_time
                company=row[3],  # company
                original_path=row[10],  # original_path
                markdown_path=row[11],  # markdown_path
            )
        except sqlite3.Error as e:
            logger.error(f"Database error in get: {e}")
            raise sqlite3.DatabaseError(f"Failed to retrieve document: {e}")
        except Exception as e:
            logger.error(f"General error in get: {e}")
            raise e

    def count(self) -> int:
        """
        Count the number of documents in the catalogue.

        Returns:
            The number of documents in the catalogue.
        """
        # logger = _get_logger()
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()

            cursor.execute("SELECT COUNT(*) FROM documents")
            count = cursor.fetchone()[0]

            conn.close()
            return count
        except sqlite3.Error as e:
            raise sqlite3.DatabaseError(f"Failed to count documents: {e}")
