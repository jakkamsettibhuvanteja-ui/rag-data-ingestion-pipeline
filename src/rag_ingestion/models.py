from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

@dataclass
class Document:
    """
    Represents an extracted document or document section.
    """

    content: str

    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class Chunk:
    """
    Represents a smaller piece of a document.
    """

    content: str

    metadata: dict[str, Any] = field(default_factory=dict)