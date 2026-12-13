"""Provenance-aware text manifest loading and document-safe token windows.

The manifest is JSONL: one document record per line. Documents are assigned to
splits before training. A source group may belong to only one split, and exact
content duplicates may not appear in different splits.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Iterable

from nclm.neural.tokenizer import ByteTokenizer


_ALLOWED_SPLITS = {"train", "validation", "test"}
_REQUIRED_FIELDS = {
    "document_id",
    "text_file",
    "split",
    "source_group",
    "source",
    "license",
    "permission_basis",
}


class TextManifestError(ValueError):
    """Raised when a text manifest or one of its documents is unsafe/invalid."""


@dataclass(frozen=True)
class TextDocument:
    document_id: str
    text_file: str
    split: str
    source_group: str
    source: str
    license: str
    permission_basis: str
    text: str
    content_sha256: str
    byte_count: int
    curriculum_stage: int | None = None
    curriculum_stage_title: str | None = None
    lesson_id: str | None = None
    lesson_title: str | None = None
    learning_objective: str | None = None


@dataclass(frozen=True)
class LoadedTextCorpus:
    manifest_path: str
    manifest_sha256: str
    documents: tuple[TextDocument, ...]

    def split_documents(self, split: str) -> tuple[TextDocument, ...]:
        if split not in _ALLOWED_SPLITS:
            raise ValueError(f"split must be one of {sorted(_ALLOWED_SPLITS)}")
        return tuple(document for document in self.documents if document.split == split)

    def summary(self) -> dict[str, object]:
        counts = {name: 0 for name in sorted(_ALLOWED_SPLITS)}
        for document in self.documents:
            counts[document.split] += 1
        return {
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "document_count": len(self.documents),
            "documents_by_split": counts,
            "source_groups": len({item.source_group for item in self.documents}),
            "total_utf8_bytes": sum(item.byte_count for item in self.documents),
            "curriculum_stages": sorted({
                item.curriculum_stage for item in self.documents
                if item.curriculum_stage is not None
            }),
        }


@dataclass(frozen=True)
class SequenceExample:
    """One causal-LM token window and its document provenance."""

    token_ids: tuple[int, ...]
    document_id: str
    source_group: str
    split: str
    curriculum_stage: int | None = None


def _required_string(record: dict[str, object], field: str, line_number: int) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        raise TextManifestError(
            f"manifest line {line_number}: '{field}' must be a non-empty string"
        )
    return value.strip()


def load_text_manifest(manifest_path: str | Path) -> LoadedTextCorpus:
    """Load JSONL document records and validate provenance and split isolation.

    Required fields per line: document_id, text_file, split, source_group,
    source, license, permission_basis. `text_file` must resolve inside the
    directory containing the manifest. Text is decoded strictly as UTF-8.
    """
    source = Path(manifest_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Text manifest not found: {source}")
    manifest_bytes = source.read_bytes()
    try:
        manifest_text = manifest_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise TextManifestError("manifest must be UTF-8 encoded") from exc

    root = source.resolve().parent
    seen_ids: set[str] = set()
    group_splits: dict[str, str] = {}
    content_splits: dict[str, str] = {}
    documents: list[TextDocument] = []

    for line_number, raw_line in enumerate(manifest_text.splitlines(), start=1):
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise TextManifestError(
                f"manifest line {line_number}: invalid JSON ({exc.msg})"
            ) from exc
        if not isinstance(record, dict):
            raise TextManifestError(f"manifest line {line_number}: each row must be an object")
        missing = sorted(_REQUIRED_FIELDS - record.keys())
        if missing:
            raise TextManifestError(
                f"manifest line {line_number}: missing fields: {', '.join(missing)}"
            )

        document_id = _required_string(record, "document_id", line_number)
        text_file = _required_string(record, "text_file", line_number)
        split = _required_string(record, "split", line_number).lower()
        source_group = _required_string(record, "source_group", line_number)
        document_source = _required_string(record, "source", line_number)
        license_name = _required_string(record, "license", line_number)
        permission_basis = _required_string(record, "permission_basis", line_number)

        if document_id in seen_ids:
            raise TextManifestError(
                f"manifest line {line_number}: duplicate document_id '{document_id}'"
            )
        seen_ids.add(document_id)
        if split not in _ALLOWED_SPLITS:
            raise TextManifestError(
                f"manifest line {line_number}: split must be train, validation, or test"
            )
        previous_split = group_splits.setdefault(source_group, split)
        if previous_split != split:
            raise TextManifestError(
                f"source_group '{source_group}' appears in both '{previous_split}' and '{split}'"
            )

        relative_path = Path(text_file)
        if relative_path.is_absolute():
            raise TextManifestError(
                f"manifest line {line_number}: text_file must be a relative path"
            )
        document_path = (root / relative_path).resolve()
        if not document_path.is_relative_to(root):
            raise TextManifestError(
                f"manifest line {line_number}: text_file escapes the manifest directory"
            )
        if not document_path.is_file():
            raise TextManifestError(
                f"manifest line {line_number}: text file not found: {text_file}"
            )
        raw_bytes = document_path.read_bytes()
        try:
            document_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise TextManifestError(
                f"manifest line {line_number}: {text_file} is not valid UTF-8"
            ) from exc
        if not document_text.strip():
            raise TextManifestError(
                f"manifest line {line_number}: {text_file} is empty"
            )

        curriculum_stage = record.get("curriculum_stage")
        if curriculum_stage is not None:
            if (isinstance(curriculum_stage, bool)
                    or not isinstance(curriculum_stage, int)
                    or curriculum_stage < 1):
                raise TextManifestError(
                    f"manifest line {line_number}: 'curriculum_stage' must be a positive integer"
                )
        optional_metadata: dict[str, str | None] = {}
        for optional_field in (
            "curriculum_stage_title", "lesson_id", "lesson_title", "learning_objective"
        ):
            optional_value = record.get(optional_field)
            if optional_value is not None and (
                not isinstance(optional_value, str) or not optional_value.strip()
            ):
                raise TextManifestError(
                    f"manifest line {line_number}: '{optional_field}' must be a non-empty string when supplied"
                )
            optional_metadata[optional_field] = (
                optional_value.strip() if isinstance(optional_value, str) else None
            )

        content_hash = hashlib.sha256(raw_bytes).hexdigest()
        previous_content_split = content_splits.setdefault(content_hash, split)
        if previous_content_split != split:
            raise TextManifestError(
                f"document content is duplicated across '{previous_content_split}' and '{split}' splits"
            )

        documents.append(TextDocument(
            document_id=document_id,
            text_file=text_file,
            split=split,
            source_group=source_group,
            source=document_source,
            license=license_name,
            permission_basis=permission_basis,
            text=document_text,
            content_sha256=content_hash,
            byte_count=len(raw_bytes),
            curriculum_stage=curriculum_stage,
            curriculum_stage_title=optional_metadata["curriculum_stage_title"],
            lesson_id=optional_metadata["lesson_id"],
            lesson_title=optional_metadata["lesson_title"],
            learning_objective=optional_metadata["learning_objective"],
        ))

    if not documents:
        raise TextManifestError("text manifest contains no document records")
    if not any(item.split == "train" for item in documents):
        raise TextManifestError("text manifest has no training documents")
    if not any(item.split == "validation" for item in documents):
        raise TextManifestError("text manifest has no validation documents")

    return LoadedTextCorpus(
        manifest_path=str(source.resolve()),
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        documents=tuple(documents),
    )


def build_split_sequences(
    corpus: LoadedTextCorpus,
    split: str,
    *,
    context_length: int,
    tokenizer: ByteTokenizer | None = None,
    through_stage: int | None = None,
) -> list[SequenceExample]:
    """Tokenize split documents into windows with one-token boundary overlap.

    Overlapping by one token keeps the next-token target at chunk boundaries
    without mixing independent documents. Document/source provenance is kept
    on each generated window.
    """
    if split not in _ALLOWED_SPLITS:
        raise ValueError(f"split must be one of {sorted(_ALLOWED_SPLITS)}")
    if isinstance(context_length, bool) or not isinstance(context_length, int):
        raise TypeError("context_length must be an integer")
    if context_length < 2:
        raise ValueError("context_length must be at least 2")

    if through_stage is not None:
        if isinstance(through_stage, bool) or not isinstance(through_stage, int) or through_stage < 1:
            raise ValueError("through_stage must be a positive integer")
        if not all(item.curriculum_stage is not None for item in corpus.documents):
            raise ValueError("--through-stage requires curriculum_stage metadata on every manifest document")
        maximum_stage = max(
            item.curriculum_stage for item in corpus.documents
            if item.curriculum_stage is not None
        )
        if through_stage > maximum_stage:
            raise ValueError(
                f"through_stage ({through_stage}) exceeds the maximum curriculum stage ({maximum_stage})"
            )

    active_tokenizer = tokenizer or ByteTokenizer()
    examples: list[SequenceExample] = []
    selected_documents = corpus.split_documents(split)
    if through_stage is not None:
        selected_documents = tuple(
            item for item in selected_documents
            if item.curriculum_stage is not None and item.curriculum_stage <= through_stage
        )
    for document in selected_documents:
        token_ids = active_tokenizer.encode(document.text)
        start = 0
        while start < len(token_ids) - 1:
            window = token_ids[start:start + context_length]
            if len(window) >= 2:
                examples.append(SequenceExample(
                    token_ids=tuple(window),
                    document_id=document.document_id,
                    source_group=document.source_group,
                    split=document.split,
                    curriculum_stage=document.curriculum_stage,
                ))
            if start + context_length >= len(token_ids):
                break
            start += context_length - 1
    if not examples:
        suffix = f" through curriculum stage {through_stage}" if through_stage is not None else ""
        raise TextManifestError(f"split '{split}' produced no next-token sequences{suffix}")
    return examples


__all__ = [
    "LoadedTextCorpus",
    "SequenceExample",
    "TextDocument",
    "TextManifestError",
    "build_split_sequences",
    "load_text_manifest",
]
