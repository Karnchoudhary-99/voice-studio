"""Batch processing: run a whole job file of studio tasks in one go.

A job file is JSON::

    {
      "version": 1,
      "out_dir": "out",
      "defaults": {"voice": "Alice"},
      "jobs": [
        {"type": "speak", "text": "Hello, Mars.", "out": "hello.wav"},
        {"type": "speak", "voice": "Bob", "text": "Hi there.", "out": "bob.wav", "seed": 3},
        {"type": "clone", "wav": "base.wav", "out": "cloned.wav"},
        {"type": "analyze", "wav": ["ref.wav"], "name": "Carol", "out": "carol.json"},
        {"type": "evaluate", "wav": "clip.wav", "out": "eval.md"}
      ]
    }

Task types:

- ``speak`` — speak ``text`` in a cloned voice; writes a WAV.
- ``clone`` — reshape base recording ``wav`` toward a voice; writes a WAV.
- ``analyze`` — analyse one or more reference clips into a profile; writes JSON.
- ``evaluate`` — score a WAV against a voice; writes a Markdown report
  only when ``out`` is given, the verdict is always recorded.

Voices come from the library by name (``"voice"``) or from a profile
file (``"profile"``); a file-level ``"defaults"`` object supplies a
voice for tasks that do not name one. Output paths are relative to
``out_dir`` when given, otherwise to the job file's directory; input
paths are relative to the job file's directory. A failed task is
recorded and the batch carries on unless ``stop_on_error`` is set.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

JOB_FORMAT_VERSION = 1

TASK_TYPES = ("speak", "clone", "analyze", "evaluate")

# Required fields per task type, beyond "type" itself.
_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "speak": ("text",),
    "clone": ("wav",),
    "analyze": ("wav",),
    "evaluate": ("wav",),
}


@dataclass
class BatchTask:
    """One validated task from a job file, with its source line number."""

    index: int
    kind: str
    fields: dict

    def get(self, key: str, default=None):
        return self.fields.get(key, default)


@dataclass
class BatchJob:
    """A loaded job file: defaults, tasks, and where paths resolve."""

    tasks: list[BatchTask]
    defaults: dict = field(default_factory=dict)
    out_dir: str | None = None
    source_path: str = ""

    @property
    def base_dir(self) -> str:
        """Directory input paths are resolved against."""
        return os.path.dirname(os.path.abspath(self.source_path)) if self.source_path else "."

    def input_path(self, path: str) -> str:
        """Resolve an input path relative to the job file's directory."""
        return path if os.path.isabs(path) else os.path.join(self.base_dir, path)

    def output_path(self, path: str) -> str:
        """Resolve an output path relative to ``out_dir`` (or the job dir)."""
        if os.path.isabs(path):
            return path
        root = self.out_dir or self.base_dir
        return os.path.join(root, path)


def _validate_task(raw: object, index: int) -> BatchTask:
    if not isinstance(raw, dict):
        raise ValueError(f"job {index}: each job must be an object, got {type(raw).__name__}")
    kind = raw.get("type")
    if kind not in TASK_TYPES:
        raise ValueError(
            f"job {index}: unknown type {kind!r} (expected one of {', '.join(TASK_TYPES)})"
        )
    missing = [name for name in _REQUIRED_FIELDS[kind] if name not in raw]
    if missing:
        raise ValueError(f"job {index} ({kind}): missing required field(s): {', '.join(missing)}")
    if kind == "speak" and not isinstance(raw["text"], str):
        raise ValueError(f"job {index} (speak): 'text' must be a string")
    if kind == "analyze" and not isinstance(raw["wav"], (str, list)):
        raise ValueError(f"job {index} (analyze): 'wav' must be a path or a list of paths")
    return BatchTask(index=index, kind=kind, fields=dict(raw))


def load_job_file(path: str) -> BatchJob:
    """Load and validate a batch job file.

    Raises ``ValueError`` for malformed JSON, a wrong ``version``, or
    any task that fails validation (with its index in the message),
    and ``OSError`` when the file cannot be read.
    """
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: job file must be a JSON object")
    version = data.get("version", JOB_FORMAT_VERSION)
    if version != JOB_FORMAT_VERSION:
        raise ValueError(
            f"{path}: unsupported job version {version!r} (expected {JOB_FORMAT_VERSION})"
        )
    raw_jobs = data.get("jobs")
    if not isinstance(raw_jobs, list) or not raw_jobs:
        raise ValueError(f"{path}: 'jobs' must be a non-empty list")
    defaults = data.get("defaults") or {}
    if not isinstance(defaults, dict):
        raise ValueError(f"{path}: 'defaults' must be an object")
    out_dir = data.get("out_dir")
    if out_dir is not None and not isinstance(out_dir, str):
        raise ValueError(f"{path}: 'out_dir' must be a string")
    tasks = [_validate_task(raw, index) for index, raw in enumerate(raw_jobs)]
    return BatchJob(tasks=tasks, defaults=defaults, out_dir=out_dir, source_path=path)
