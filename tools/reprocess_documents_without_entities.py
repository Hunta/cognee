"""Let cognify process documents again that finished without any entity.

Cognify skips a document it has marked finished, also when extraction returned an
empty graph for it. This tool works in two steps and never calls an LLM:

    select --out ids.json        list the finished documents without an entity
    reset --ids ids.json         count what would be reset (dry run)
    reset --ids ids.json --apply clear their finished cognify stamp

``--apply`` moves each reset id in ids.json from ``datasets`` to ``reset``, so the
next ``--limit`` batch takes other documents, also after cognify finished the
earlier ones again. Keep using the same file between batches: a new ``select``
starts without that record and lists again any document that still has no entity.
A reset document whose cognify fails stays unfinished, so the next cognify takes it.

Then run cognify on the dataset as usual. It processes the reset documents and
skips the rest. No chunk, vector or raw file is deleted.

``select`` opens the graph. A file based graph (Ladybug, Kuzu) cannot be opened
while a server holds it, so run it with the server stopped or against a copy of
the storage. ``reset`` only writes the relational database.

Fix the extraction first: a document that gets an empty graph again is marked
finished again.
"""

import argparse
import asyncio
import json
import os
from collections.abc import Callable
from uuid import UUID

from sqlalchemy import select

from cognee.context_global_variables import set_database_global_context_variables
from cognee.infrastructure.databases.graph import get_graph_engine
from cognee.infrastructure.databases.relational import get_relational_engine
from cognee.modules.data.methods.publish_updated_data import reset_data_pipeline_status
from cognee.modules.data.models import Data, Dataset
from cognee.modules.pipelines.models.DataItemStatus import is_data_item_completed

PIPELINE = "cognify_pipeline"
ENTITY_TYPES = {"Entity", "Timestamp"}


def _finished(data: Data, dataset_id: str) -> bool:
    status = (data.pipeline_status or {}).get(PIPELINE) or {}
    return is_data_item_completed(status.get(dataset_id))


async def _documents_in_graph() -> tuple[dict[str, int], set[str]]:
    """Chunk count per document id, and the ids of documents with an entity."""
    nodes, edges = await (await get_graph_engine()).get_graph_data()
    types = {str(node_id): properties.get("type") for node_id, properties in nodes}

    document_of_chunk = {}
    chunks_with_entity = set()
    for source, target, relationship, *_ in edges:
        source, target = str(source), str(target)
        if types.get(source) != "DocumentChunk":
            continue
        if relationship == "is_part_of":
            document_of_chunk[source] = target
        elif types.get(target) in ENTITY_TYPES:
            chunks_with_entity.add(source)

    chunk_counts: dict[str, int] = {}
    for document in document_of_chunk.values():
        chunk_counts[document] = chunk_counts.get(document, 0) + 1
    with_entity = {
        document_of_chunk[chunk] for chunk in chunks_with_entity if chunk in document_of_chunk
    }
    return chunk_counts, with_entity


async def select_documents() -> dict:
    async with get_relational_engine().get_async_session() as session:
        datasets = (await session.execute(select(Dataset))).scalars().all()

    selected: dict[str, list[str]] = {}
    totals = {"finished": 0, "selected": 0, "selected_chunks": 0, "not_in_graph": 0}
    for dataset in datasets:
        dataset_id = str(dataset.id)
        async with get_relational_engine().get_async_session() as session:
            rows = await session.execute(select(Data).where(Data.dataset_id == dataset.id))
            finished = [str(data.id) for data in rows.scalars() if _finished(data, dataset_id)]
        if not finished:
            continue

        async with set_database_global_context_variables(dataset.id, dataset.owner_id):
            chunk_counts, with_entity = await _documents_in_graph()

        # A document with no chunk here is only counted: the wrong or an empty
        # graph would otherwise select every document.
        empty = sorted(i for i in finished if i in chunk_counts and i not in with_entity)
        totals["finished"] += len(finished)
        totals["not_in_graph"] += sum(i not in chunk_counts for i in finished)
        totals["selected"] += len(empty)
        totals["selected_chunks"] += sum(chunk_counts[i] for i in empty)
        if empty:
            selected[dataset_id] = empty

    return {"totals": totals, "datasets": selected}


async def reset_documents(
    selection: dict,
    apply: bool = False,
    limit: int | None = None,
    save: Callable[[dict], None] | None = None,
) -> int:
    """Reset the listed documents that are still marked finished, at most ``limit``.

    With ``apply``, each reset id is moved from ``selection["datasets"]`` to
    ``selection["reset"]`` and ``save`` is called, so it is not taken twice.
    """
    count = 0
    for dataset_id, data_ids in selection["datasets"].items():
        for data_id in list(data_ids):
            if limit is not None and count >= limit:
                return count
            async with get_relational_engine().get_async_session() as session:
                data = await session.get(Data, UUID(data_id))
            if data is None or not _finished(data, dataset_id):
                continue
            if apply:
                await reset_data_pipeline_status(data.id, UUID(dataset_id), (PIPELINE,))
                data_ids.remove(data_id)
                selection.setdefault("reset", {}).setdefault(dataset_id, []).append(data_id)
                if save:
                    save(selection)
            count += 1
    return count


def _write(path: str, selection: dict) -> None:
    # Replaced in one step: an interrupted write must not lose the record.
    with open(f"{path}.tmp", "w", encoding="utf-8") as handle:
        json.dump(selection, handle)
    os.replace(f"{path}.tmp", path)


async def reset_from_file(path: str, apply: bool = False, limit: int | None = None) -> int:
    with open(path, encoding="utf-8") as handle:
        selection = json.load(handle)
    return await reset_documents(selection, apply, limit, save=lambda new: _write(path, new))


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("select").add_argument("--out", required=True)
    reset = commands.add_parser("reset")
    reset.add_argument("--ids", required=True)
    reset.add_argument("--apply", action="store_true")
    reset.add_argument("--limit", type=_positive)
    args = parser.parse_args()

    if args.command == "select":
        result = asyncio.run(select_documents())
        _write(args.out, result)
        print(json.dumps(result["totals"]))
    else:
        count = asyncio.run(reset_from_file(args.ids, apply=args.apply, limit=args.limit))
        print(f"{'reset' if args.apply else 'would reset'}: {count}")


if __name__ == "__main__":
    main()
