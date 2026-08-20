"""
Vector store implementation for Qdrant.
"""

from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue, Point, VectorParams

from app.embeddings.service import EmbeddingResult
from app.rag.vector_store import VectorStoreConfig


class QdrantVectorStore:
    """Qdrant implementation of VectorStore."""

    def __init__(self, config: VectorStoreConfig):
        """Initialize the Qdrant vector store."""
        self.config = config
        self.client = QdrantClient(url=config.url)
        self._ensure_collection()

    def _ensure_collection(self):
        """Ensure the collection exists with correct configuration."""
        try:
            collection_info = self.client.get_collection(self.config.collection_name)
            # Validate that the existing collection has the correct vector size
            if collection_info.config.params.vectors.size != self.config.vector_size:
                raise Exception(
                    f"Collection '{self.config.collection_name}' exists with vector size "
                    f"{collection_info.config.params.vectors.size}, but expected {self.config.vector_size}"
                )
        except Exception:
            # Collection doesn't exist, create it
            self.client.recreate_collection(
                collection_name=self.config.collection_name,
                vectors_config=VectorParams(
                    size=self.config.vector_size,
                    distance="Cosine",  # This needs to be capitalized correctly
                ),
            )

    def upsert(self, chunks: List[EmbeddingResult]) -> int:
        """Upsert chunks into the vector store."""
        if not chunks:
            return 0

        # Validate chunks
        for chunk in chunks:
            if not chunk.chunk_id:
                raise Exception("Chunk ID is required")
            if len(chunk.embedding) != self.config.vector_size:
                raise Exception(
                    f"Vector dimension mismatch. Expected {self.config.vector_size}, "
                    f"got {len(chunk.embedding)}"
                )

        # Prepare points for upsert
        points = [
            Point(
                id=chunk.chunk_id,
                vector=chunk.embedding,
                payload={
                    "document_checksum": chunk.document_checksum,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "filename": chunk.filename,
                    "document_type": chunk.document_type,
                    "section": chunk.section,
                    "page": chunk.page,
                },
            )
            for chunk in chunks
        ]

        # Perform upsert
        self.client.upsert(collection_name=self.config.collection_name, points=points)

        return len(chunks)

    def delete_document(self, document_checksum: str) -> int:
        """Delete all chunks for a given document."""
        if not document_checksum:
            raise Exception("Document checksum is required")

        # Create filter to delete all chunks with this document checksum
        filter_condition = Filter(
            must=[
                FieldCondition(
                    key="document_checksum", match=MatchValue(value=document_checksum)
                )
            ]
        )

        # Perform delete
        response = self.client.delete(
            collection_name=self.config.collection_name,
            points_selector=filter_condition,
        )

        return len(response.deleted)

    def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        score_threshold: Optional[float] = None,
        filter_payload: Optional[dict] = None,
    ) -> List[dict]:
        """Search for similar vectors in Qdrant."""
        # Build the search filter
        search_filter = Filter()

        # Add payload filters if provided
        if filter_payload:
            must_clauses = []
            if "document_checksum" in filter_payload:
                must_clauses.append(
                    FieldCondition(
                        key="document_checksum",
                        match=MatchValue(value=filter_payload["document_checksum"]),
                    )
                )
            if "document_type" in filter_payload:
                must_clauses.append(
                    FieldCondition(
                        key="document_type",
                        match=MatchValue(value=filter_payload["document_type"]),
                    )
                )
            if must_clauses:
                search_filter.must = must_clauses

        # Add score threshold if provided
        if score_threshold is not None:
            # Qdrant's min_score parameter is used for score threshold
            search_params = {"min_score": score_threshold}
        else:
            search_params = {}

        # Perform the search
        results = self.client.search(
            collection_name=self.config.collection_name,
            query_vector=query_vector,
            query_filter=search_filter,
            limit=limit,
            **search_params,
        )

        # Format results
        formatted_results = []
        for result in results:
            # Extract the payload data
            payload = result.payload or {}

            # Create result dictionary with required fields
            formatted_result = {
                "chunk_id": result.id,
                "content": payload.get("content", ""),
                "score": result.score,
                "document_checksum": payload.get("document_checksum", ""),
                "filename": payload.get("filename", ""),
                "chunk_index": payload.get("chunk_index", 0),
                "document_type": payload.get("document_type", ""),
                "section": payload.get("section", ""),
                "page": payload.get("page", ""),
            }

            formatted_results.append(formatted_result)

        return formatted_results
