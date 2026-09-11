from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain.embeddings import init_embeddings
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import AzureOpenAIEmbeddings


AZURE_EMBEDDING_PROVIDERS = {"azure", "azure_openai", "azure-openai"}


def _first_non_empty(*values: str | None) -> str | None:
    for value in values:
        if value and value.strip():
            return value.strip()
    return None


def _azure_endpoint(value: str) -> str:
    endpoint = value.rstrip("/")
    if endpoint.endswith("/openai/v1"):
        return endpoint[: -len("/openai/v1")]
    return endpoint


def build_embeddings(model_spec: str) -> Embeddings:
    provider, separator, model_name = model_spec.partition(":")
    if separator and provider.lower() in AZURE_EMBEDDING_PROVIDERS:
        endpoint = _first_non_empty(os.environ.get("AZURE_OPENAI_ENDPOINT"), os.environ.get("OPENAI_API_BASE"))
        api_key = _first_non_empty(os.environ.get("AZURE_OPENAI_API_KEY"), os.environ.get("OPENAI_API_KEY"))
        api_version = _first_non_empty(
            os.environ.get("AZURE_OPENAI_API_VERSION"),
            os.environ.get("OPENAI_API_VERSION"),
            "2025-04-01-preview",
        )
        if endpoint is None or api_key is None or not model_name:
            raise RuntimeError(
                "Azure embeddings require a provider-qualified model plus "
                "AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY."
            )
        original_openai_api_base = os.environ.pop("OPENAI_API_BASE", None)
        try:
            return AzureOpenAIEmbeddings(
                model=model_name,
                deployment=model_name,
                azure_endpoint=_azure_endpoint(endpoint),
                openai_api_key=api_key,
                openai_api_version=api_version,
            )
        finally:
            if original_openai_api_base is not None:
                os.environ["OPENAI_API_BASE"] = original_openai_api_base
    return init_embeddings(model_spec)


def _manifest_path(index_path: Path) -> Path:
    return index_path.with_name(f"{index_path.name}.meta.json")


def _read_manifest(index_path: Path) -> dict[str, Any]:
    manifest_path = _manifest_path(index_path)
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Local vector-index metadata is missing: {manifest_path}. Rebuild with --recreate-index."
        )
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid local vector-index metadata: {manifest_path}")
    return payload


def _check_embedding_model(index_path: Path, embedding_model: str) -> dict[str, Any]:
    manifest = _read_manifest(index_path)
    indexed_model = str(manifest.get("embedding_model") or "")
    if indexed_model != embedding_model:
        raise RuntimeError(
            f"Local index {index_path} was built with {indexed_model!r}, not {embedding_model!r}. "
            "Use the original embedding model or rebuild with --recreate-index."
        )
    return manifest


@lru_cache(maxsize=8)
def _load_store(index_path: str, embedding_model: str) -> InMemoryVectorStore:
    path = Path(index_path)
    if not path.is_file():
        raise RuntimeError(f"Local vector index not found: {path}. Run the matching chunking script first.")
    _check_embedding_model(path, embedding_model)
    return InMemoryVectorStore.load(str(path), embedding=build_embeddings(embedding_model))


def index_documents(
    *,
    index_path: Path,
    embedding_model: str,
    records: list[dict[str, object]],
    batch_size: int,
    recreate: bool,
) -> dict[str, int | str]:
    resolved_path = index_path.expanduser().resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    _load_store.cache_clear()

    if resolved_path.is_file() and not recreate:
        _check_embedding_model(resolved_path, embedding_model)
        store = InMemoryVectorStore.load(
            str(resolved_path), embedding=build_embeddings(embedding_model)
        )
    else:
        store = InMemoryVectorStore(embedding=build_embeddings(embedding_model))

    effective_batch_size = max(int(batch_size), 1)
    for start in range(0, len(records), effective_batch_size):
        batch = records[start : start + effective_batch_size]
        documents = [
            Document(
                id=str(record["chunk_id"]),
                page_content=str(record.get("text") or ""),
                metadata={
                    key: value
                    for key, value in record.items()
                    if key not in {"text", "content_vector"}
                },
            )
            for record in batch
        ]
        store.add_documents(documents, ids=[str(record["chunk_id"]) for record in batch])

    temporary_path = resolved_path.with_name(f"{resolved_path.name}.tmp")
    store.dump(str(temporary_path))
    temporary_path.replace(resolved_path)

    stored_records = list(store.store.values())
    first_vector = stored_records[0].get("vector", []) if stored_records else []
    manifest = {
        "backend": "langchain_in_memory_vector_store",
        "embedding_model": embedding_model,
        "document_count": len(stored_records),
        "vector_dimensions": len(first_vector),
    }
    manifest_path = _manifest_path(resolved_path)
    temporary_manifest_path = manifest_path.with_name(f"{manifest_path.name}.tmp")
    temporary_manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest_path.replace(manifest_path)
    _load_store.cache_clear()
    return {
        "indexed_documents": len(stored_records),
        "vector_dimensions": len(first_vector),
        "local_index_path": str(resolved_path),
    }


def search_documents(
    *,
    index_path: Path,
    embedding_model: str,
    query_text: str,
    top_k: int,
    metadata_filter: dict[str, object] | None = None,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    resolved_path = index_path.expanduser().resolve()
    store = _load_store(str(resolved_path), embedding_model)

    def matches_filter(document: Document) -> bool:
        if not metadata_filter:
            return True
        return all(document.metadata.get(key) == value for key, value in metadata_filter.items())

    matches = store.similarity_search_with_score(
        query=query_text,
        k=top_k,
        filter=matches_filter if metadata_filter else None,
    )
    return [
        {
            **document.metadata,
            "chunk_id": document.metadata.get("chunk_id") or document.id,
            "text": document.page_content,
            "score": float(score),
        }
        for document, score in matches
    ]
