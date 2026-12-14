import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from finrag.pipeline import RAGPipeline  # noqa: E402


@pytest.fixture(scope="module")
def pipeline() -> RAGPipeline:
    pipe = RAGPipeline()
    pipe.ingest_directory(ROOT / "data" / "sample")
    return pipe
