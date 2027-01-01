import asyncio
from uuid import uuid5

from pydantic import BaseModel

from cognee.infrastructure.llm.extraction import extract_summary
from cognee.infrastructure.llm.pipeline_stage import pipeline_stage
from cognee.modules.chunking.models.DocumentChunk import DocumentChunk
from cognee.modules.cognify.config import get_cognify_config
from cognee.modules.pipelines.tasks.task import task_summary
from cognee.tasks.summarization.exceptions import InvalidSummaryInputsError
from cognee.tasks.summarization.models import TextSummary


SKIPPED_SUMMARY_LOG = "/cognee-storage/system/skipped_chunks.jsonl"


async def _skip_bad_summary(aw, chunk_id):
    """Skip a chunk whose summary fails schema validation, so one bad reply does not end the run.

    The chunk is recorded so its summary can be re-run. Returns an object with an empty summary.
    """
    import json as _json
    import time as _time
    from types import SimpleNamespace

    from pydantic import ValidationError

    try:
        return await aw
    except ValidationError as e:
        with open(SKIPPED_SUMMARY_LOG, "a") as f:
            f.write(_json.dumps({"ts": _time.time(), "chunk_id": str(chunk_id), "stage": "summary", "error": str(e)[:300]}) + "\n")
        return SimpleNamespace(summary="")


@task_summary("Summarized {n} chunk(s)")
async def summarize_text(
    data_chunks: list[DocumentChunk], summarization_model: type[BaseModel] | None = None
):
    """
    Summarize the text contained in the provided data chunks.

    If no summarization model is provided, the function retrieves the default model from the
    configuration. It processes the data chunks asynchronously and returns summaries for
    each chunk. If the provided list of data chunks is empty, it simply returns the list as
    is.

    Parameters:
    -----------

        - data_chunks (list[DocumentChunk]): A list of DocumentChunk objects containing text
          to be summarized.
        - summarization_model (Type[BaseModel]): An optional model used for summarizing
          text. If not provided, the default is fetched from the configuration. (default
          None)

    Returns:
    --------

        A list of TextSummary objects, each containing the summary of a corresponding
        DocumentChunk.
    """

    if not isinstance(data_chunks, list):
        raise InvalidSummaryInputsError("data_chunks must be a list.")
    if not all(hasattr(c, "text") for c in data_chunks):
        raise InvalidSummaryInputsError("each DocumentChunk must have a 'text' attribute.")

    if len(data_chunks) == 0:
        return data_chunks

    if summarization_model is None:
        cognee_config = get_cognify_config()
        summarization_model = cognee_config.summarization_model

    with pipeline_stage("summarization"):
        chunk_summaries = await asyncio.gather(
            *[_skip_bad_summary(extract_summary(chunk.text, summarization_model), chunk.id) for chunk in data_chunks]
        )

    summaries = [
        TextSummary(
            id=uuid5(chunk.id, "TextSummary"),
            made_from=chunk,
            source_chunk_id=str(chunk.id),
            belongs_to_set=chunk.belongs_to_set,
            text=chunk_summaries[chunk_index].summary,
            importance_weight=chunk.importance_weight,
        )
        for (chunk_index, chunk) in enumerate(data_chunks)
    ]

    return summaries
