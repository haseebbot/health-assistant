"""Shared helpers for the test-suite."""
import contextlib
import io
import re

from app.rag.core import DEFAULT_DATA
from app.rag.llm_backends import MockBackend
from app.rag.pipeline import RAGPipeline

DATA = DEFAULT_DATA


def quiet(fn, *a, **k):
    """Run fn with stdout suppressed (the kb tools print progress)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


_CACHE = {}


def make(fn=None, data=None, **kw):
    """(pipeline, backend). fn is a scripted LLM: fn(system, user, call_number) -> text.

    Building a pipeline takes about a second but answering takes milliseconds, so pipelines are cached per
    configuration and only the scripted backend is swapped between tests."""
    key = (str(data or DATA), tuple(sorted(kw.items())))
    if key not in _CACHE:
        _CACHE[key] = RAGPipeline(data or DATA, **kw)
    pipe = _CACHE[key]
    pipe.backend = MockBackend(fn) if fn else None
    return pipe, pipe.backend


def faithful(system, user, n):
    """A well-behaved scripted LLM: quotes the first evidence block it finds, with its id."""
    m = re.search(r"\[(disease_symptoms::\w+)\]\nCondition: (.+)\nSymptoms and signs associated with .*?first: ([^,.(]+)", user)
    if m:
        return f"In this dataset, {m.group(2)} lists {m.group(3).strip()} [{m.group(1)}]."
    m = re.search(r"\[(disease_overview::\w+)\]\nCondition: (.+)\n", user)
    return f"In this dataset, {m.group(2)} is described [{m.group(1)}]."
