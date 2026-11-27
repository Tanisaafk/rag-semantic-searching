"""Retrieval evaluation harness.

Computes Recall@k, Mean Reciprocal Rank (MRR), and hit-rate against the bundled
labeled corpus. The numbers this prints are the numbers in the README — nothing
here is hard-coded or mocked. Run it with::

    python -m ragkit.eval

All metrics are computed at the *document* level: a query is "hit" if any chunk
of its ground-truth document appears in the top-k retrieved passages.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import Settings
from .corpus import CORPUS, LABELED_QUERIES
from .retriever import Retriever


@dataclass(frozen=True)
class EvalReport:
    """Aggregated retrieval metrics.

    Attributes:
        num_queries: Number of labeled queries evaluated.
        recall_at_k: Mapping of k -> Recall@k (fraction of queries whose
            ground-truth doc appears in the top-k).
        mrr: Mean reciprocal rank of the ground-truth document.
        hit_rate: Fraction of queries with the ground-truth doc anywhere in the
            retrieved list (equivalent to Recall@max_k here).
        backend: Human-readable description of the active backends.
    """

    num_queries: int
    recall_at_k: dict[int, float]
    mrr: float
    hit_rate: float
    backend: str


def _ranked_doc_ids(retriever: Retriever, question: str, k: int) -> list[str]:
    """Retrieve top-k passages and collapse to unique doc ids, best rank first."""
    passages = retriever.query(question, top_k=k)
    seen: list[str] = []
    for p in passages:
        if p.doc_id not in seen:
            seen.append(p.doc_id)
    return seen


def evaluate(
    settings: Settings | None = None,
    ks: tuple[int, ...] = (1, 3, 5),
) -> EvalReport:
    """Index the bundled corpus and compute retrieval metrics over the queries."""
    settings = settings or Settings()
    max_k = max(ks)

    retriever = Retriever(settings)
    retriever.index(CORPUS)

    recall_hits = {k: 0 for k in ks}
    reciprocal_ranks: list[float] = []
    any_hits = 0

    for question, gold_doc in LABELED_QUERIES:
        ranked = _ranked_doc_ids(retriever, question, max_k)

        rank = ranked.index(gold_doc) + 1 if gold_doc in ranked else 0
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        if rank:
            any_hits += 1
        for k in ks:
            if gold_doc in ranked[:k]:
                recall_hits[k] += 1

    n = len(LABELED_QUERIES)
    backend = (
        f"embeddings={settings.embedding_backend}, "
        f"index={settings.index_backend}, dim<= {settings.embedding_dim}"
    )
    return EvalReport(
        num_queries=n,
        recall_at_k={k: recall_hits[k] / n for k in ks},
        mrr=sum(reciprocal_ranks) / n,
        hit_rate=any_hits / n,
        backend=backend,
    )


def format_report(report: EvalReport) -> str:
    """Render an :class:`EvalReport` as a readable block of text."""
    lines = [
        "Tanisa Semantic Search evaluation",
        "=" * 32,
        f"corpus documents : {len(CORPUS)}",
        f"labeled queries  : {report.num_queries}",
        f"backend          : {report.backend}",
        "-" * 32,
    ]
    for k, value in sorted(report.recall_at_k.items()):
        lines.append(f"Recall@{k:<9}: {value:.3f}")
    lines.append(f"MRR            : {report.mrr:.3f}")
    lines.append(f"Hit-rate       : {report.hit_rate:.3f}")
    return "\n".join(lines)


def main() -> None:
    report = evaluate()
    print(format_report(report))


if __name__ == "__main__":
    main()
