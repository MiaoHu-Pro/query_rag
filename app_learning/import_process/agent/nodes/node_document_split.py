from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app_learning.import_process.agent.state import ImportGraphState, ChunkRecord
from app_learning.core.logger import logger
from app_learning.utils.task_utils import add_running_task, add_done_task


CHILD_TARGET_TOKENS = 650
CHILD_HARD_MAX_TOKENS = 900
DEFINITION_GROUP_SIZE = 5
RECITAL_GROUP_SIZE = 10


@dataclass
class NumberedBlock:
    label: str
    text: str


@dataclass
class LegalContext:
    law_id: str
    law_title: str
    source_file: str
    language: str = "en"
    status: str = "in_force"


ARTICLE_MARKER_RE = re.compile(r"^Article\s+(?P<number>[0-9]+[A-Za-z]?)$", re.IGNORECASE)
CHAPTER_MARKER_RE = re.compile(r"^(?P<kind>CHAPTER|TITLE|PART)\s+(?P<number>[IVXLCDM]+|[0-9]+|[A-Z])\b.*$", re.IGNORECASE)
SECTION_MARKER_RE = re.compile(r"^Section\s+[0-9]+[A-Za-z]?$", re.IGNORECASE)
NUMBERED_PARAGRAPH_RE = re.compile(r"^(?P<label>[0-9]+)\.\s+")
PAREN_NUMBER_RE = re.compile(r"^\((?P<label>[0-9]+)\)\s+")
LETTER_POINT_RE = re.compile(r"^\((?P<label>[a-z])\)\s+", re.IGNORECASE)


def step_1_get_content(state: ImportGraphState) -> tuple[str, str]:
    """Read and normalize Markdown content for law splitting."""
    md_content = state.get("md_content", "")

    if not md_content and state.get("md_path"):
        md_path = Path(state["md_path"])
        if md_path.exists():
            md_content = md_path.read_text(encoding="utf-8")
            state["md_content"] = md_content

    if not md_content:
        logger.error("[step_1_get_content] empty Markdown content; cannot split document.")
        raise ValueError("md_content is empty and md_path could not be read.")

    """
     It normalizes all line endings to \n.
    
      - \r\n: Windows line ending → \n
      - \r: old Mac line ending → \n
      - \n: Linux/macOS line ending, unchanged
    """
    md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")
    file_title = state.get("file_title") or _file_title_from_state(state)
    return md_content, file_title


def _file_title_from_state(state: ImportGraphState) -> str:
    for key in ("md_path", "local_file_path"):
        path = state.get(key, "")
        if path:
            return Path(path).stem
    return "default_file"


def _strip_heading(line: str) -> str:
    return re.sub(r"^\s*#{1,6}\s+", "", line.strip()).strip()


def _is_heading(line: str) -> bool:
    return bool(re.match(r"^\s*#{1,6}\s+\S", line))


def _clean_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _token_count(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))


def _slugify(value: str) -> str:
    value = value.lower().replace("&", " and ")
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "unknown"


def _infer_law_id(file_title: str, source_file: str = "") -> str:
    value = f"{file_title} {source_file}".lower()
    if "gdpr" in value or "general_data_protection_regulation" in value:
        return "gdpr"
    if "eu_data_act" in value or "data_act" in value or "data act" in value:
        return "eu_data_act"
    if "data_governance_act" in value or "data governance" in value:
        return "data_governance_act"
    if "eu_ai_act" in value or "ai_act" in value or "artificial intelligence act" in value:
        return "eu_ai_act"
    if "free_flow" in value or "non_personal_data" in value or "non-personal data" in value:
        return "free_flow_non_personal_data"
    return _slugify(file_title)


def _infer_law_title(md_content: str, file_title: str) -> str:
    for line in md_content.split("\n")[:80]:
        title = _strip_heading(line)
        if not title:
            continue
        if "REGULATION" in title.upper() and len(title) > 20:
            return title
    return file_title.replace("_", " ").replace("-", " ").strip()


def _build_context(state: ImportGraphState, md_content: str, file_title: str) -> LegalContext:
    source_file = state.get("md_path") or state.get("local_file_path") or file_title
    return LegalContext(
        law_id=_infer_law_id(file_title, source_file),
        law_title=_infer_law_title(md_content, file_title),
        source_file=source_file,
    )


def _article_number(line: str) -> str | None:
    match = ARTICLE_MARKER_RE.match(_strip_heading(line))
    if match:
        return match.group("number")
    return None


def _chapter_number(line: str) -> str | None:
    match = CHAPTER_MARKER_RE.match(_strip_heading(line))
    if match:
        return match.group("number")
    return None


def _is_chapter_marker(line: str) -> bool:
    return _chapter_number(line) is not None


def _is_annex_marker(line: str) -> bool:
    text = _strip_heading(line)
    return bool(re.match(r"^ANNEX\b", text, re.IGNORECASE))


def _is_whereas_marker(line: str) -> bool:
    return _strip_heading(line).rstrip(":").lower() == "whereas"


def _is_structural_marker(line: str) -> bool:
    return (
        _article_number(line) is not None
        or _is_chapter_marker(line)
        or _is_annex_marker(line)
        or _is_whereas_marker(line)
    )


def _looks_like_article_title(line: str) -> bool:
    text = _strip_heading(line)
    if not text:
        return False
    if _is_structural_marker(line):
        return False
    if SECTION_MARKER_RE.match(text):
        return False
    if NUMBERED_PARAGRAPH_RE.match(text) or PAREN_NUMBER_RE.match(text) or LETTER_POINT_RE.match(text):
        return False
    if len(text) > 180:
        return False
    return True


def _base_record(context: LegalContext) -> ChunkRecord:
    return {
        "law_id": context.law_id,
        "law_title": context.law_title,
        "language": context.language,
        "status": context.status,
        "source_file": context.source_file,
        "key_terms": [],
    }


def _article_parent_id(law_id: str, article_number: str) -> str:
    return f"{law_id}:article_{_slugify(article_number)}"


def _label_suffix(label: str) -> str:
    match = re.match(r"^(?P<paragraph>[0-9]+)\((?P<point>[a-z])\)$", label, re.IGNORECASE)
    if match:
        return f"{match.group('paragraph')}_point_{match.group('point').lower()}"
    return _slugify(label)


def _range_suffix(prefix: str, start: str, end: str) -> str:
    if start == end:
        return f"{prefix}_{_label_suffix(start)}"

    start_point = re.match(r"^(?P<paragraph>[0-9]+)\((?P<point>[a-z])\)$", start, re.IGNORECASE)
    end_point = re.match(r"^(?P<paragraph>[0-9]+)\((?P<point>[a-z])\)$", end, re.IGNORECASE)
    if start_point and end_point and start_point.group("paragraph") == end_point.group("paragraph"):
        return (
            f"{prefix}_{start_point.group('paragraph')}_points_"
            f"{start_point.group('point').lower()}_{end_point.group('point').lower()}"
        )

    return f"{prefix}s_{_label_suffix(start)}_{_label_suffix(end)}"


def _record_text(heading: str, title: str, body: str) -> str:
    parts = [heading]
    if title:
        parts.append(title)
    if body:
        parts.append(body)
    return _clean_text("\n\n".join(parts))


def _parse_numbered_blocks(lines: list[str], pattern: re.Pattern[str]) -> list[NumberedBlock]:
    blocks: list[NumberedBlock] = []
    current_label = ""
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        match = pattern.match(stripped)
        if match:
            if current_label and current_lines:
                blocks.append(NumberedBlock(current_label, _clean_text("\n".join(current_lines))))
            current_label = match.group("label")
            current_lines = [line]
        elif current_label:
            current_lines.append(line)

    if current_label and current_lines:
        blocks.append(NumberedBlock(current_label, _clean_text("\n".join(current_lines))))

    return [block for block in blocks if block.text]


def _split_paragraph_by_points(block: NumberedBlock) -> list[NumberedBlock]:
    lines = block.text.split("\n")
    preamble_lines: list[str] = []
    point_blocks: list[NumberedBlock] = []
    current_point = ""
    current_lines: list[str] = []

    for line in lines:
        match = LETTER_POINT_RE.match(line.strip())
        if match:
            if current_point and current_lines:
                point_blocks.append(NumberedBlock(f"{block.label}({current_point})", _clean_text("\n".join(current_lines))))
            current_point = match.group("label").lower()
            current_lines = [line]
        elif current_point:
            current_lines.append(line)
        else:
            preamble_lines.append(line)

    if current_point and current_lines:
        point_blocks.append(NumberedBlock(f"{block.label}({current_point})", _clean_text("\n".join(current_lines))))

    if not point_blocks:
        return [block]

    preamble = _clean_text("\n".join(preamble_lines))
    split_blocks: list[NumberedBlock] = []
    group: list[NumberedBlock] = []
    max_points_per_group = 3

    for point in point_blocks:
        candidate_text = _join_block_text(group + [point], preamble if not group else "")
        if group and (
            len(group) >= max_points_per_group
            or _token_count(candidate_text) > CHILD_HARD_MAX_TOKENS
        ):
            split_blocks.append(_point_group_to_block(block.label, group, preamble if not split_blocks else ""))
            group = [point]
        else:
            group.append(point)

    if group:
        split_blocks.append(_point_group_to_block(block.label, group, preamble if not split_blocks else ""))

    return split_blocks


def _point_group_to_block(paragraph_label: str, points: list[NumberedBlock], preamble: str) -> NumberedBlock:
    start_point = points[0].label.split("(", 1)[1].rstrip(")")
    end_point = points[-1].label.split("(", 1)[1].rstrip(")")
    label = f"{paragraph_label}({start_point})" if start_point == end_point else f"{paragraph_label}({start_point})-{paragraph_label}({end_point})"
    text = _join_block_text(points, preamble)
    return NumberedBlock(label, text)


def _join_block_text(blocks: list[NumberedBlock], prefix: str = "") -> str:
    parts = [prefix] if prefix else []
    parts.extend(block.text for block in blocks)
    return _clean_text("\n\n".join(parts))


def _normalise_group_label(label: str, *, first: bool = True) -> str:
    if "-" not in label:
        return label
    left, right = label.split("-", 1)
    return left if first else right


def _group_blocks(
    blocks: list[NumberedBlock],
    *,
    target_tokens: int = CHILD_TARGET_TOKENS,
    hard_max_tokens: int = CHILD_HARD_MAX_TOKENS,
    max_blocks: int | None = None,
) -> list[list[NumberedBlock]]:
    groups: list[list[NumberedBlock]] = []
    current: list[NumberedBlock] = []

    for block in blocks:
        if "-" in block.label:
            if current:
                groups.append(current)
                current = []
            groups.append([block])
            continue

        candidate = current + [block]
        too_many_blocks = max_blocks is not None and len(candidate) > max_blocks
        too_many_tokens = current and _token_count(_join_block_text(candidate)) > hard_max_tokens

        if too_many_blocks or too_many_tokens:
            groups.append(current)
            current = [block]
        else:
            current = candidate

        if _token_count(_join_block_text(current)) >= target_tokens:
            groups.append(current)
            current = []

    if current:
        groups.append(current)

    return [group for group in groups if group]


def _fallback_text_blocks(text: str) -> list[NumberedBlock]:
    paragraphs = [_clean_text(item) for item in re.split(r"\n\s*\n", text) if _clean_text(item)]
    if not paragraphs:
        return []

    blocks: list[NumberedBlock] = []
    for index, paragraph in enumerate(paragraphs, start=1):
        blocks.append(NumberedBlock(str(index), paragraph))
    return blocks


def _make_article_records(
    context: LegalContext,
    *,
    chapter_number: str,
    chapter_title: str,
    article_number: str,
    article_title: str,
    body: str,
) -> list[ChunkRecord]:
    records: list[ChunkRecord] = []
    parent_id = _article_parent_id(context.law_id, article_number)
    heading = f"Article {article_number}"
    parent_text = _record_text(heading, article_title, body)
    content_type = "definition" if "definition" in article_title.lower() else "article"

    parent = _base_record(context)
    parent.update(
        {
            "chunk_id": parent_id,
            "parent_id": parent_id,
            "chapter_number": chapter_number,
            "chapter_title": chapter_title,
            "article_number": article_number,
            "article_title": article_title,
            "record_type": "parent",
            "content_type": "article",
            "text": parent_text,
        }
    )
    records.append(parent)

    body_lines = body.split("\n")
    blocks = _parse_numbered_blocks(body_lines, PAREN_NUMBER_RE if content_type == "definition" else NUMBERED_PARAGRAPH_RE)
    if not blocks and content_type != "definition":
        blocks = _parse_numbered_blocks(body_lines, PAREN_NUMBER_RE)
    if not blocks:
        blocks = _fallback_text_blocks(body)

    expanded_blocks: list[NumberedBlock] = []
    for block in blocks:
        has_multiple_points = len([
            line
            for line in block.text.split("\n")
            if LETTER_POINT_RE.match(line.strip())
        ]) > 3
        if content_type != "definition" and (
            has_multiple_points
            or _token_count(block.text) > CHILD_HARD_MAX_TOKENS
        ):
            expanded_blocks.extend(_split_paragraph_by_points(block))
        else:
            expanded_blocks.append(block)

    max_blocks = DEFINITION_GROUP_SIZE if content_type == "definition" else None
    for group in _group_blocks(expanded_blocks, max_blocks=max_blocks):
        start = _normalise_group_label(group[0].label, first=True)
        end = _normalise_group_label(group[-1].label, first=False)
        text = _record_text(heading, article_title, _join_block_text(group))
        prefix = "definition" if content_type == "definition" else "paragraph"
        suffix = _range_suffix(prefix, start, end)

        child = _base_record(context)
        child.update(
            {
                "chunk_id": f"{parent_id}:{suffix}",
                "parent_id": parent_id,
                "chapter_number": chapter_number,
                "chapter_title": chapter_title,
                "article_number": article_number,
                "article_title": article_title,
                "paragraph_start": start,
                "paragraph_end": end,
                "record_type": "child",
                "content_type": content_type,
                "text": text,
            }
        )
        records.append(child)

    return records


def _make_recital_records(context: LegalContext, recital_lines: list[str]) -> list[ChunkRecord]:
    blocks = _parse_numbered_blocks(recital_lines, PAREN_NUMBER_RE)
    records: list[ChunkRecord] = []

    for group in _group_blocks(blocks, target_tokens=1500, hard_max_tokens=2200, max_blocks=RECITAL_GROUP_SIZE):
        start = group[0].label
        end = group[-1].label
        parent_id = f"{context.law_id}:recitals_{start}_{end}"

        parent = _base_record(context)
        parent.update(
            {
                "chunk_id": parent_id,
                "parent_id": parent_id,
                "paragraph_start": start,
                "paragraph_end": end,
                "record_type": "parent",
                "content_type": "recital",
                "text": _record_text("Whereas", f"Recitals {start}-{end}", _join_block_text(group)),
            }
        )
        records.append(parent)

        for block in group:
            child = _base_record(context)
            child.update(
                {
                    "chunk_id": f"{context.law_id}:recital_{block.label}",
                    "parent_id": parent_id,
                    "paragraph_start": block.label,
                    "paragraph_end": block.label,
                    "record_type": "child",
                    "content_type": "recital",
                    "text": _record_text("Whereas", f"Recital {block.label}", block.text),
                }
            )
            records.append(child)

    return records


def _make_annex_records(context: LegalContext, annex_title: str, annex_body: str, index: int) -> list[ChunkRecord]:
    parent_id = f"{context.law_id}:annex_{index}"
    parent = _base_record(context)
    parent.update(
        {
            "chunk_id": parent_id,
            "parent_id": parent_id,
            "record_type": "parent",
            "content_type": "annex",
            "article_title": annex_title,
            "text": _record_text(annex_title, "", annex_body),
        }
    )

    records: list[ChunkRecord] = [parent]
    blocks = _fallback_text_blocks(annex_body)
    for group_index, group in enumerate(_group_blocks(blocks), start=1):
        child = _base_record(context)
        child.update(
            {
                "chunk_id": f"{parent_id}:part_{group_index}",
                "parent_id": parent_id,
                "record_type": "child",
                "content_type": "annex",
                "article_title": annex_title,
                "paragraph_start": group[0].label,
                "paragraph_end": group[-1].label,
                "text": _record_text(annex_title, "", _join_block_text(group)),
            }
        )
        records.append(child)

    return records


def step_2_split_law_document(md_content: str, context: LegalContext) -> list[ChunkRecord]:
    """
    Parse one Markdown law document and create structure-aware RAG records.

    This function is the main structural parsing step. It scans the Markdown
    from top to bottom and recognizes the major legal units supported by this
    module:

    - a ``Whereas:`` section, which is converted into recital records;
    - chapter/title/part headings, whose metadata is attached to later Articles;
    - Article headings, which become Article parent and child records;
    - Annex headings, which become Annex parent and child records.

    The helper functions called below perform the finer splitting. For example,
    ``_make_article_records`` creates the complete Article parent and divides its
    body into legally meaningful child chunks such as numbered paragraphs,
    groups of lettered points, or definition groups. Therefore, this function
    finds the high-level section boundaries; it does not split legal sentences.

    Args:
        md_content: Complete Markdown text of one law or regulation.
        context: Document-level metadata shared by every generated record,
            including ``law_id``, title, source file, language, and status.

    Returns:
        A flat list containing both parent and child records. Parent-child
        relationships are represented by the records' ``parent_id`` values.
        The original legal order is preserved in the list.

    If no recognizable legal structure is found, the whole document is kept as
    one parent plus one child. This fallback prevents an unusual document from
    being silently lost during ingestion.
    """

    # Work with lines because legal headings and numbered units normally begin
    # on their own lines. Keeping the original order also makes boundary
    # detection deterministic.
    lines = md_content.split("\n")

    # All generated parent and child records are appended here in source order.
    records: list[ChunkRecord] = []

    # Chapter metadata is parser state: after a chapter heading is found, these
    # values are copied to every following Article until another chapter begins.
    current_chapter_number = ""
    current_chapter_title = ""

    # Annexes do not always have a usable numeric label, so a sequential index
    # guarantees stable IDs such as ``law_id:annex_1``.
    annex_index = 0

    # ``index`` is advanced manually because each recognized section consumes a
    # variable number of lines. After processing a section, it jumps directly to
    # the first line that belongs to the next section.
    index = 0

    while index < len(lines):
        line = lines[index]

        # A "Whereas:" marker introduces the regulation's recitals. Recitals are
        # explanatory material and must remain separate from operative Articles.
        if _is_whereas_marker(line):
            start = index + 1
            end = start

            # Collect recital lines until the next top-level legal structure.
            # ``end`` itself is not included, so that marker is processed again
            # by the appropriate branch on the next loop iteration.
            while end < len(lines) and not (_is_chapter_marker(lines[end])
                                            or _article_number(lines[end])
                                            or _is_annex_marker(lines[end])):
                end += 1

            # The helper recognizes individual numbered recitals and creates
            # recital parents/children without mixing them with Article text.
            records.extend(_make_recital_records(context, lines[start:end]))
            index = end
            continue

        # Chapter, Title, and Part headings provide context for Articles but do
        # not create standalone records in this implementation.
        chapter_number = _chapter_number(line)
        if chapter_number:
            current_chapter_number = chapter_number

            # Reset the old title immediately: a new chapter may have no title,
            # and it must not accidentally inherit the previous chapter's title.
            current_chapter_title = ""
            title_index = index + 1

            # Legal Markdown often has blank lines between a chapter number and
            # its title, so move to the next non-empty line.
            while title_index < len(lines) and not lines[title_index].strip():
                title_index += 1

            # Accept the next line as the chapter title only when it is ordinary
            # text, not another legal marker such as an Article or section label.
            if title_index < len(lines) and not _is_structural_marker(lines[title_index]):
                title_candidate = _strip_heading(lines[title_index])
                if title_candidate and not SECTION_MARKER_RE.match(title_candidate):
                    current_chapter_title = title_candidate

                    # The title line has been consumed together with the chapter
                    # marker, so continue scanning after it.
                    index = title_index + 1
                    continue

            # No separate title was found; consume only the chapter marker.
            index += 1
            continue

        # An Article is the normal parent unit for legal retrieval.
        article_number = _article_number(line)
        if article_number:
            title = ""
            title_index = index + 1

            # Skip spacing between ``Article N`` and a possible Article title.
            while title_index < len(lines) and not lines[title_index].strip():
                title_index += 1

            # By default, the first non-empty line belongs to the Article body.
            body_start = title_index

            # Some source files put a short title after the Article heading.
            # When the heuristic recognizes one, exclude it from the body and
            # store it separately as Article metadata.
            if title_index < len(lines) and _looks_like_article_title(lines[title_index]):
                title = _strip_heading(lines[title_index])
                body_start = title_index + 1

            # The Article body extends to, but does not include, the next Article,
            # chapter/title/part marker, or Annex. Internal numbered paragraphs
            # are intentionally not treated as top-level boundaries here.
            end = body_start
            while end < len(lines) and not (_article_number(lines[end]) or _is_chapter_marker(lines[end]) or _is_annex_marker(lines[end])):
                end += 1

            # Normalize whitespace before handing the complete Article to the
            # detailed Article splitter.
            body = _clean_text("\n".join(lines[body_start:end]))
            records.extend(
                _make_article_records(
                    context,
                    chapter_number=current_chapter_number,
                    chapter_title=current_chapter_title,
                    article_number=article_number,
                    article_title=title,
                    body=body,
                )
            )

            # Resume at the top-level marker that ended this Article.
            index = end
            continue

        # Annexes are stored separately because they may contain tables,
        # schedules, forms, or technical requirements rather than Article text.
        if _is_annex_marker(line):
            annex_index += 1
            annex_title = _strip_heading(line)
            start = index + 1
            end = start

            # An Annex continues until the next Annex marker or end of document.
            # Article-like text inside an Annex therefore remains inside it.
            while end < len(lines) and not _is_annex_marker(lines[end]):
                end += 1

            # The helper creates one complete Annex parent and smaller child
            # blocks while retaining the same parent ID.
            records.extend(_make_annex_records(context, annex_title, _clean_text("\n".join(lines[start:end])), annex_index))
            index = end
            continue

        # Ignore text outside recognized structures, such as a cover page,
        # publication metadata, or table of contents. Move forward one line.
        index += 1

    # Safety fallback for Markdown that uses an unsupported layout or contains
    # no recognizable recital, Article, or Annex headings.
    if not records:
        logger.warning("No legal structure found; falling back to one parent and one child record.")
        parent_id = f"{context.law_id}:document"
        text = _clean_text(md_content)

        # Keep the full source as a retrievable parent record.
        parent = _base_record(context)
        parent.update(
            {
                "chunk_id": parent_id,
                "parent_id": parent_id,
                "record_type": "parent",
                "content_type": "article",
                "text": text,
            }
        )

        # Also create a child because downstream embedding/vector-storage stages
        # operate on child records. ``dict`` makes a separate shallow copy before
        # changing its ID and record type.
        child = dict(parent)
        child.update(
            {
                "chunk_id": f"{parent_id}:part_1",
                "record_type": "child",
            }
        )
        records.extend([parent, child])

    # Records remain in document order and are validated by
    # ``step_3_refine_chunks`` before they are passed to storage nodes.
    return records


def step_3_refine_chunks(chunks: list[ChunkRecord]) -> list[ChunkRecord]:
    """
    Final safety pass after legal-structure splitting.

    The real legal splitting already happens in step_2_split_law_document. This
    step deliberately does not re-split by fixed size because that could break a
    legal sentence or point. It only removes empty records and validates stable
    parent-child metadata before downstream Elasticsearch/Milvus nodes run.
    """
    refined_chunks: list[ChunkRecord] = []
    seen_chunk_ids: set[str] = set()

    for chunk in chunks:
        chunk_id = chunk.get("chunk_id", "").strip()
        parent_id = chunk.get("parent_id", "").strip()
        text = _clean_text(chunk.get("text", ""))
        record_type = chunk.get("record_type", "")

        if not chunk_id:
            raise ValueError("Chunk record is missing chunk_id.")
        if chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id generated: {chunk_id}")
        if not parent_id:
            raise ValueError(f"Chunk {chunk_id} is missing parent_id.")
        if not text:
            logger.warning(f"Skipping empty legal chunk: {chunk_id}")
            continue
        if record_type not in {"parent", "child", "parent_child"}:
            raise ValueError(
                f"Chunk {chunk_id} has invalid record_type: {record_type!r}"
            )

        chunk["chunk_id"] = chunk_id
        chunk["parent_id"] = parent_id
        chunk["text"] = text
        chunk.setdefault("key_terms", [])
        chunk.setdefault("language", "en")
        chunk.setdefault("status", "in_force")

        refined_chunks.append(chunk)
        seen_chunk_ids.add(chunk_id)

    parent_ids = {
        chunk["chunk_id"]
        for chunk in refined_chunks
        if chunk.get("record_type") in {"parent", "parent_child"}
    }
    missing_parent_ids = sorted({
        chunk["parent_id"]
        for chunk in refined_chunks
        if (
            chunk.get("record_type") == "child"
            and chunk.get("parent_id") not in parent_ids
        )
    })

    if missing_parent_ids:
        raise ValueError(
            "Child chunks reference missing parent records: "
            + ", ".join(missing_parent_ids[:10])
        )

    return refined_chunks


def step_4_backup_chunks(state: ImportGraphState, sections: list[dict[str, Any]]) -> None:
    """Persist generated chunks beside the import output for inspection/debugging."""
    local_dir = state.get("local_dir") or str(Path(state.get("md_path", ".")).parent)
    os.makedirs(local_dir, exist_ok=True)
    backup_file_path = os.path.join(local_dir, "chunks.json")
    with open(backup_file_path, "w", encoding="utf-8") as f:
        json.dump(sections, f, ensure_ascii=False, indent=4)
    logger.info(f"Backed up law chunks to: {backup_file_path}")


def node_document_split(state: ImportGraphState) -> ImportGraphState:
    # 1. Log entry into the node and mark this task as running.
    function_name = sys._getframe().f_code.co_name
    logger.info(f">>> [{function_name}] Started. Current state: {state}")
    add_running_task(state["task_id"], function_name)

    md_content, file_title = step_1_get_content(state)

    logger.info(f"md_content: {md_content[:1000]} and file_title: {file_title}")

    context = _build_context(state, md_content, file_title)

    chunks = step_2_split_law_document(md_content, context)

    chunks = step_3_refine_chunks(chunks)

    state["chunks"] = chunks
    step_4_backup_chunks(state, chunks)

    parent_count = sum(1 for chunk in chunks if chunk.get("record_type") == "parent")
    child_count = sum(1 for chunk in chunks if chunk.get("record_type") == "child")
    logger.info(
        f"Law document split completed. law_id={context.law_id}, "
        f"parents={parent_count}, children={child_count}, total={len(chunks)}"
    )

    # 2. Log successful completion and move this task from running to done.
    logger.info(f">>> [{function_name}] Finished. Current state: {state}")
    add_done_task(state["task_id"], function_name)
    return state


def test_node_document_split() -> None:
    """Small local smoke test for legal parent-child splitting."""
    sample_md = """
# REGULATION TEST

## Whereas:

(1) First recital text.

(2) Second recital text.

## CHAPTER I

## GENERAL PROVISIONS

## Article 1

## Subject matter

1. This Regulation lays down rules.

2. It applies to data.

## Article 2

## Definitions

(1) ‘data’ means information;

(2) ‘metadata’ means descriptive information;
"""
    state: ImportGraphState = {
        "task_id": "test_law_split",
        "md_content": sample_md,
        "file_title": "Test_Regulation",
        "local_dir": "/tmp/law_split_test",
        "md_path": "",
    }
    result = node_document_split(state)
    chunks = result["chunks"]
    assert any(chunk["record_type"] == "parent" for chunk in chunks)
    assert any(chunk["record_type"] == "child" for chunk in chunks)
    assert any(chunk["content_type"] == "recital" for chunk in chunks)
    assert any(chunk["content_type"] == "definition" for chunk in chunks)
    logger.info(f"Smoke test generated {len(chunks)} chunks")


def test_node_document_split_with_md_img_example() -> None:
    """
    Local integration example retained from the previous splitter style.

    This mirrors the old manual test flow:
    node_md_img -> node_document_split -> inspect final chunks.
    It is intentionally not used by automated unittests because node_md_img can
    call external services depending on local configuration.
    """
    from app_learning.utils.path_util import PROJECT_ROOT
    from app_learning.import_process.agent.nodes.node_md_img_process import node_md_img

    logger.info(f"本地测试 - 项目根目录：{PROJECT_ROOT}")

    test_md_name = os.path.join(
        "output",
        "General_Data_Protection_Regulation_GDPR",
        "General_Data_Protection_Regulation_GDPR.md",
    )
    test_md_path = os.path.join(PROJECT_ROOT, test_md_name)

    if not os.path.exists(test_md_path):
        logger.error(f"本地测试 - 测试文件不存在：{test_md_path}")
        logger.info("请检查文件路径，或手动将测试MD文件放入项目根目录的output目录下")
        return

    test_state = {
        "md_path": test_md_path,
        "task_id": "test_task_123456",
        "md_content": "",
        "file_title": "General_Data_Protection_Regulation_GDPR",
        "local_dir": os.path.join(
            PROJECT_ROOT,
            "output",
            "General_Data_Protection_Regulation_GDPR",
        ),
    }

    logger.info("开始本地测试 - MD图片处理全流程")
    result_state = node_md_img(test_state)
    logger.info("本地MD图片处理全流程完成")
    logger.info("\n=== 开始执行文档切分节点集成测试 ===")

    logger.info(">> 开始运行当前节点：node_document_split（法律文档切分）")
    final_state = node_document_split(result_state)
    final_chunks = final_state.get("chunks", [])
    logger.info(f"✅ 测试成功：最终生成{len(final_chunks)}个有效Chunk{final_chunks}")


if __name__ == "__main__":
    # test_node_document_split()
    test_node_document_split_with_md_img_example()
