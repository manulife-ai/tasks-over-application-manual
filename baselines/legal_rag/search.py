from __future__ import annotations

from collections.abc import Iterable
import logging
from typing import TYPE_CHECKING

from langchain_core.embeddings import Embeddings
from tqdm.auto import tqdm

from baselines.local_vector_index import (
    build_embeddings,
    index_documents as index_local_documents,
    search_documents as search_local_documents,
)

from .chunking import ChunkRecord
from .config import LegalRAGConfig

if TYPE_CHECKING:
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.indexes.models import SearchIndex


VECTOR_FIELD_NAME = "content_vector"
logger = logging.getLogger(__name__)


def build_embeddings_client(config: LegalRAGConfig) -> Embeddings:
    return build_embeddings(config.embedding_model)


def build_index_schema(index_name: str, vector_dimensions: int) -> SearchIndex:
    from azure.search.documents.indexes.models import (
        HnswAlgorithmConfiguration,
        SearchField,
        SearchFieldDataType,
        SearchIndex,
        SearchableField,
        SimpleField,
        VectorSearch,
        VectorSearchProfile,
    )

    return SearchIndex(
        name=index_name,
        fields=[
            SimpleField(name="chunk_id", type=SearchFieldDataType.String, key=True, filterable=True, sortable=True),
            SearchableField(name="source_type", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="source_year", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
            SearchableField(name="document_title", type=SearchFieldDataType.String),
            SearchableField(name="chunk_title", type=SearchFieldDataType.String),
            SearchableField(name="semantic_path", type=SearchFieldDataType.String),
            SimpleField(name="citation", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="source_path", type=SearchFieldDataType.String, filterable=True),
            SearchableField(name="text", type=SearchFieldDataType.String),
            SimpleField(name="estimated_tokens", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
            SearchField(
                name=VECTOR_FIELD_NAME,
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=vector_dimensions,
                vector_search_profile_name="vector-profile",
            ),
        ],
        vector_search=VectorSearch(
            algorithms=[HnswAlgorithmConfiguration(name="hnsw-config")],
            profiles=[VectorSearchProfile(name="vector-profile", algorithm_configuration_name="hnsw-config")],
        ),
    )


def chunked(items: list[dict[str, object]], size: int) -> Iterable[list[dict[str, object]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def create_azure_clients(config: LegalRAGConfig) -> tuple[SearchIndexClient, SearchClient]:
    try:
        from azure.core.credentials import AzureKeyCredential
        from azure.search.documents import SearchClient
        from azure.search.documents.indexes import SearchIndexClient
    except ImportError as exc:
        raise RuntimeError(
            "Azure Search support is not installed. Run: python -m pip install -e '.[azure]'"
        ) from exc

    endpoint = config.search_service.endpoint
    api_key = config.search_service.api_key
    if not endpoint or not api_key:
        raise RuntimeError("Azure search requires AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY.")
    credential = AzureKeyCredential(api_key)
    return (
        SearchIndexClient(endpoint=endpoint, credential=credential),
        SearchClient(endpoint=endpoint, index_name=config.index_name, credential=credential),
    )


def ensure_azure_index(
    index_client: SearchIndexClient,
    index_name: str,
    vector_dimensions: int,
    recreate: bool,
) -> None:
    from azure.core.exceptions import ResourceNotFoundError

    if recreate:
        logger.info("Recreating Azure Search index %s", index_name)
        try:
            index_client.delete_index(index_name)
        except ResourceNotFoundError:
            pass
        index_client.create_index(build_index_schema(index_name, vector_dimensions))
        return

    try:
        index_client.get_index(index_name)
        logger.info("Using existing Azure Search index %s", index_name)
    except ResourceNotFoundError:
        logger.info("Creating Azure Search index %s", index_name)
        index_client.create_index(build_index_schema(index_name, vector_dimensions))


def embed_documents(
    config: LegalRAGConfig,
    chunks: list[ChunkRecord],
) -> tuple[list[dict[str, object]], int]:
    logger.info(
        "Embedding %s chunks with batch size %s using %s",
        len(chunks),
        config.embedding_batch_size,
        config.embedding_model,
    )
    embeddings = build_embeddings_client(config)
    documents: list[dict[str, object]] = []
    vector_dimensions = 0
    for start in tqdm(
        range(0, len(chunks), config.embedding_batch_size),
        desc="embedding batches",
        unit="batch",
    ):
        batch = chunks[start : start + config.embedding_batch_size]
        vectors = embeddings.embed_documents([chunk.text for chunk in batch])
        for chunk, vector in zip(batch, vectors, strict=True):
            document = chunk.to_document()
            document[VECTOR_FIELD_NAME] = vector
            documents.append(document)
            vector_dimensions = len(vector)
    return documents, vector_dimensions


def upload_azure_documents(
    search_client: SearchClient,
    config: LegalRAGConfig,
    documents: list[dict[str, object]],
) -> None:
    logger.info(
        "Uploading %s documents to Azure Search with batch size %s",
        len(documents),
        config.upload_batch_size,
    )
    for batch in tqdm(
        list(chunked(documents, config.upload_batch_size)),
        desc="upload batches",
        unit="batch",
    ):
        results = search_client.merge_or_upload_documents(batch)
        failed = [result.key for result in results if not result.succeeded]
        if failed:
            raise RuntimeError(f"Azure Search upload failed for {len(failed)} document(s): {failed[:5]}")


def index_chunks(
    config: LegalRAGConfig,
    chunks: list[ChunkRecord],
    *,
    recreate: bool,
) -> dict[str, object]:
    if config.search_backend == "local":
        return index_local_documents(
            index_path=config.local_index_path,
            embedding_model=config.embedding_model,
            records=[chunk.to_document() for chunk in chunks],
            batch_size=config.embedding_batch_size,
            recreate=recreate,
        )

    index_client, search_client = create_azure_clients(config)
    documents, vector_dimensions = embed_documents(config, chunks)
    ensure_azure_index(index_client, config.index_name, vector_dimensions, recreate=recreate)
    upload_azure_documents(search_client, config, documents)
    return {
        "indexed_documents": len(documents),
        "vector_dimensions": vector_dimensions,
    }


def search_documents(
    config: LegalRAGConfig,
    query_text: str,
    top_k: int,
    *,
    source_year: int | None = None,
    source_type: str | None = None,
) -> list[dict[str, object]]:
    if config.search_backend == "local":
        metadata_filter: dict[str, object] = {}
        if source_year is not None:
            metadata_filter["source_year"] = source_year
        if source_type:
            metadata_filter["source_type"] = source_type
        return search_local_documents(
            index_path=config.local_index_path,
            embedding_model=config.embedding_model,
            query_text=query_text,
            top_k=top_k,
            metadata_filter=metadata_filter or None,
        )

    _, search_client = create_azure_clients(config)
    query_vector = build_embeddings_client(config).embed_query(query_text)
    filter_clauses: list[str] = []
    if source_year is not None:
        filter_clauses.append(f"source_year eq {int(source_year)}")
    if source_type:
        escaped_source_type = source_type.replace("'", "''")
        filter_clauses.append(f"source_type eq '{escaped_source_type}'")
    results = list(
        search_client.search(
            search_text=query_text,
            vector_queries=[
                {
                    "kind": "vector",
                    "vector": query_vector,
                    "fields": VECTOR_FIELD_NAME,
                    "k": top_k,
                }
            ],
            top=top_k,
            filter=" and ".join(filter_clauses) if filter_clauses else None,
            select=[
                "chunk_id",
                "source_type",
                "source_year",
                "document_title",
                "chunk_title",
                "semantic_path",
                "citation",
                "source_path",
                "text",
            ],
        )
    )
    return [
        {
            "chunk_id": result.get("chunk_id"),
            "source_type": result.get("source_type"),
            "source_year": result.get("source_year"),
            "document_title": result.get("document_title"),
            "chunk_title": result.get("chunk_title"),
            "semantic_path": result.get("semantic_path"),
            "citation": result.get("citation"),
            "source_path": result.get("source_path"),
            "score": result.get("@search.score"),
            "text": result.get("text") or "",
        }
        for result in results
    ]


def search_index(config: LegalRAGConfig, query_text: str, top_k: int) -> list[dict[str, object]]:
    return [
        {
            **result,
            "text_preview": str(result.get("text") or "")[:500],
        }
        for result in search_documents(config, query_text, top_k)
    ]
