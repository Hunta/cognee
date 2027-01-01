import asyncio

from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.ontology.base_ontology_resolver import BaseOntologyResolver
from cognee.modules.pipelines.tasks.task import task_summary
from cognee.shared.data_models import KnowledgeGraph
from cognee.tasks.graph.cascade_extract.utils.extract_content_nodes_and_relationship_names import (
    extract_content_nodes_and_relationship_names,
)
from cognee.tasks.graph.cascade_extract.utils.extract_edge_triplets import (
    extract_edge_triplets,
)
from cognee.tasks.graph.cascade_extract.utils.extract_nodes import extract_nodes
from cognee.tasks.graph.extract_graph_from_data import integrate_chunk_graphs


_LLM_CALL_SLOTS = asyncio.Semaphore(2)


async def _bounded_gather(*aws, limit=2):
    """Run awaitables with at most two LLM calls in flight across the whole process.

    The model serves one request at a time, so a shared cap keeps the gateway queue
    short and stops callers timing out and retrying.
    """

    async def run(a):
        async with _LLM_CALL_SLOTS:
            return await a

    return await asyncio.gather(*(run(a) for a in aws))


SKIPPED_LOG = "/cognee-storage/system/skipped_chunks.jsonl"


async def _skip_bad_output(aw, empty, chunk_id, stage):
    """Let a chunk whose model output fails schema validation be skipped, not fail the whole run.

    Only ValidationError is skipped. Connection and other errors still propagate. Every skipped chunk
    is recorded so it can be re-run.
    """
    from pydantic import ValidationError

    try:
        return await aw
    except ValidationError as e:
        import json as _json
        import time as _time

        with open(SKIPPED_LOG, "a") as f:
            f.write(_json.dumps({"ts": _time.time(), "chunk_id": str(chunk_id), "stage": stage, "error": str(e)[:300]}) + "\n")
        return empty() if callable(empty) else empty



@task_summary("Extracted graph from {n} chunk(s)")
async def extract_graph_from_data(
    data_chunks: list[DocumentChunk],
    n_rounds: int = 2,
    ontology_resolver: BaseOntologyResolver = None,
    ctx=None,
) -> list[DocumentChunk]:
    """Extract and update graph data from document chunks using cascade extraction.

    This function performs multi-step graph extraction from document chunks,
    using cascade extraction techniques to build comprehensive knowledge graphs.

    Args:
        data_chunks: List of document chunks to process
        n_rounds: Number of extraction rounds to perform (default: 2)
        ontology_resolver: Resolver for matching and enriching extracted entities
            from the ontology (annotation only by default; ONTOLOGY_MODE=strict drops
            entities with no ontology grounding)

    Returns:
        List of updated DocumentChunk objects with extracted graph data
    """
    chunk_nodes = await _bounded_gather(
        *[_skip_bad_output(extract_nodes(chunk.text, n_rounds), list, chunk.id, "nodes") for chunk in data_chunks]
    )

    chunk_results = await _bounded_gather(
        *[
            _skip_bad_output(extract_content_nodes_and_relationship_names(chunk.text, nodes, n_rounds), lambda: ([], []), chunk.id, "names")
            for chunk, nodes in zip(data_chunks, chunk_nodes)
        ]
    )

    updated_nodes, relationships = zip(*chunk_results)

    chunk_graphs = await _bounded_gather(
        *[
            _skip_bad_output(extract_edge_triplets(chunk.text, nodes, rels, n_rounds), KnowledgeGraph, chunk.id, "edges")
            for chunk, nodes, rels in zip(data_chunks, updated_nodes, relationships)
        ]
    )

    return await integrate_chunk_graphs(
        data_chunks=data_chunks,
        chunk_graphs=chunk_graphs,
        graph_model=KnowledgeGraph,
        ontology_resolver=ontology_resolver,
        ctx=ctx,
    )
