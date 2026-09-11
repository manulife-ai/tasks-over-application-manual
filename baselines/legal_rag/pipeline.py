from __future__ import annotations

import json

from .chunking import ChunkRecord, build_all_chunks
from .config import LegalRAGConfig
from .search import index_chunks, search_index


def summarize_chunks(config: LegalRAGConfig, chunks: list[ChunkRecord]) -> dict[str, object]:
    source_counts: dict[str, int] = {}
    year_counts: dict[str, int] = {}
    total_tokens = 0
    for chunk in chunks:
        source_counts[chunk.source_type] = source_counts.get(chunk.source_type, 0) + 1
        year_key = str(chunk.source_year)
        year_counts[year_key] = year_counts.get(year_key, 0) + 1
        total_tokens += chunk.estimated_tokens

    summary: dict[str, object] = {
        "chunk_count": len(chunks),
        "chunk_counts_by_source": source_counts,
        "chunk_counts_by_year": year_counts,
        "estimated_embedding_tokens": total_tokens,
    }
    if config.embedding_cost_per_1m_tokens is not None:
        summary["estimated_embedding_cost"] = round(
            (total_tokens / 1_000_000.0) * config.embedding_cost_per_1m_tokens,
            6,
        )
    return summary


def apply_source_limit(chunks: list[ChunkRecord], per_source_limit: int | None) -> list[ChunkRecord]:
    if per_source_limit is None:
        return chunks

    counts: dict[str, int] = {}
    selected: list[ChunkRecord] = []
    for chunk in chunks:
        current = counts.get(chunk.source_type, 0)
        if current >= per_source_limit:
            continue
        selected.append(chunk)
        counts[chunk.source_type] = current + 1
    return selected


def run_balanced_chunk_and_upload(
    config: LegalRAGConfig,
    limit: int | None,
    per_source_limit: int | None,
    recreate_index: bool,
    skip_upload: bool,
    years: set[int] | None = None,
) -> dict[str, object]:
    chunks = build_all_chunks(config, years=years)
    chunks = apply_source_limit(chunks, per_source_limit)
    if limit is not None:
        chunks = chunks[:limit]
    if not chunks:
        raise RuntimeError("No legal chunks were produced.")

    summary = summarize_chunks(config, chunks)
    summary["index_name"] = config.index_name
    summary["search_backend"] = config.search_backend
    summary["embedding_model"] = config.embedding_model
    summary["manuals_root"] = str(config.manuals_root)
    summary["ussg_root"] = str(config.ussg_root)
    summary["title18_root"] = str(config.title18_root)
    if config.search_backend == "local":
        summary["local_index_path"] = str(config.local_index_path)
    if years is not None:
        summary["years"] = sorted(years)
    if per_source_limit is not None:
        summary["per_source_limit"] = per_source_limit

    if skip_upload:
        return summary

    summary.update(index_chunks(config, chunks, recreate=recreate_index))
    return summary


def run_query(config: LegalRAGConfig, query_text: str, top_k: int) -> dict[str, object]:
    result = {
        "index_name": config.index_name,
        "search_backend": config.search_backend,
        "embedding_model": config.embedding_model,
        "local_index_path": str(config.local_index_path) if config.search_backend == "local" else None,
        "query": query_text,
        "top_k": top_k,
        "results": search_index(config, query_text, top_k),
    }
    return result


def summary_to_json(summary: dict[str, object]) -> str:
    return json.dumps(summary, indent=2, sort_keys=True)