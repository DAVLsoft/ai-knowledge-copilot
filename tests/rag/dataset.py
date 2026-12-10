import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

RAG_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = RAG_DIR / "documents"
GOLDEN_CASES_PATH = RAG_DIR / "golden_cases.json"

CaseCategory = Literal[
    "single_doc_lookup",
    "multi_doc_synthesis",
    "out_of_scope",
    "cross_workspace_isolation",
]


@dataclass(frozen=True, slots=True)
class SampleDocument:
    workspace: str
    filename: str
    path: Path


@dataclass(frozen=True, slots=True)
class GoldenCase:
    case_id: str
    category: CaseCategory
    workspace: str
    query: str
    expected_documents: tuple[str, ...]
    forbidden_documents: tuple[str, ...]
    expected_answer_substrings: tuple[str, ...]
    min_citations: int
    expect_grounded: bool
    force_ungrounded_llm: bool = False


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    workspaces: dict[str, tuple[SampleDocument, ...]]
    cases: tuple[GoldenCase, ...]


def load_evaluation_dataset() -> EvaluationDataset:
    """Load sample documents and golden evaluation cases from `tests/rag/`."""
    raw = json.loads(GOLDEN_CASES_PATH.read_text(encoding="utf-8"))
    workspaces: dict[str, tuple[SampleDocument, ...]] = {}
    for workspace_name, rel_paths in raw["workspaces"].items():
        docs: list[SampleDocument] = []
        for rel_path in rel_paths:
            path = DOCUMENTS_DIR / rel_path
            docs.append(SampleDocument(workspace=workspace_name, filename=path.name, path=path))
        workspaces[workspace_name] = tuple(docs)

    cases = tuple(
        GoldenCase(
            case_id=item["case_id"],
            category=item["category"],
            workspace=item["workspace"],
            query=item["query"],
            expected_documents=tuple(item["expected_documents"]),
            forbidden_documents=tuple(item["forbidden_documents"]),
            expected_answer_substrings=tuple(item["expected_answer_substrings"]),
            min_citations=int(item["min_citations"]),
            expect_grounded=bool(item["expect_grounded"]),
            force_ungrounded_llm=bool(item.get("force_ungrounded_llm", False)),
        )
        for item in raw["cases"]
    )
    return EvaluationDataset(workspaces=workspaces, cases=cases)
