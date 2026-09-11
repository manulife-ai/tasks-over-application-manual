"""Backward-compatible Azure Search names.

New code should import from :mod:`baselines.legal_rag.search`.
"""

from .search import (
    VECTOR_FIELD_NAME,
    build_embeddings_client,
    build_index_schema,
    chunked,
    create_azure_clients as create_clients,
    embed_documents as embed_and_prepare_documents,
    ensure_azure_index as ensure_index,
    search_index,
    upload_azure_documents as upload_documents,
)

__all__ = [
    "VECTOR_FIELD_NAME",
    "build_embeddings_client",
    "build_index_schema",
    "chunked",
    "create_clients",
    "embed_and_prepare_documents",
    "ensure_index",
    "search_index",
    "upload_documents",
]