from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    """Immutable provenance record for an autonomy action result."""

    id: str
    source_type: str
    uri: str
    content_hash: str
    timestamp: float
    actor: str
    action_id: str
    preview: str


class EvidenceStore:
    """Append-only JSONL evidence store with in-memory lookup index."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, EvidenceRecord] = {}
        if self.path.exists():
            self._load_existing()

    def capture_text(
        self,
        *,
        source_type: str,
        uri: str,
        text: str,
        actor: str,
        action_id: str,
    ) -> EvidenceRecord:
        if not source_type.strip():
            raise ValueError("source_type is required")
        if text is None:
            raise ValueError("evidence text must not be None")
        content_hash = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
        record_id = f"ev_{content_hash[:16]}"
        record = EvidenceRecord(
            id=record_id,
            source_type=source_type,
            uri=uri,
            content_hash=content_hash,
            timestamp=time.time(),
            actor=actor,
            action_id=action_id,
            preview=text[:500],
        )
        self._records[record.id] = record
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), sort_keys=True) + "\n")
        return record

    def get(self, evidence_id: str) -> EvidenceRecord | None:
        return self._records.get(evidence_id)

    def coverage_for(self, evidence_ids: Iterable[str]) -> float:
        ids = list(evidence_ids)
        if not ids:
            return 0.0
        present = sum(1 for evidence_id in ids if evidence_id in self._records)
        return present / len(ids)

    def _load_existing(self) -> None:
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            data = json.loads(line)
            record = EvidenceRecord(**data)
            self._records[record.id] = record
