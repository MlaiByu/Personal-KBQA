"""检索效果评测：Hit@K / Recall@K / MRR / 负例拒答率。

两种用法：
    python -m app.evaluate --demo
    python -m app.evaluate eval/questions.jsonl --top-k 3 --min-score 0.15

题目文件为 JSONL（或 JSON 数组），每题一行：
    {"question": "...", "sources": ["笔记.md"], "answerable": true}
    {"question": "...", "sources": [], "answerable": false}

不带 --demo 时使用当前 data/docs 已建好的索引；加 --rebuild 可先按当前参数重建。
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import BASE_DIR, settings

EVAL_DIR = BASE_DIR / "eval"
DEMO_DOCS = EVAL_DIR / "demo_docs"
DEMO_QUESTIONS = EVAL_DIR / "demo_questions.jsonl"


@dataclass
class Case:
    question: str
    sources: set[str]
    answerable: bool = True


@dataclass
class Row:
    case: Case
    retrieved: list[str]
    latency_ms: float
    hit: bool = False
    recall: float = 0.0
    reciprocal_rank: float = 0.0
    rejected: bool = False


@dataclass
class Summary:
    positives: int = 0
    negatives: int = 0
    hits: int = 0
    recall_sum: float = 0.0
    rr_sum: float = 0.0
    rejected: int = 0
    latency_sum: float = 0.0
    rows: list[Row] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.hits / self.positives if self.positives else 0.0

    @property
    def mean_recall(self) -> float:
        return self.recall_sum / self.positives if self.positives else 0.0

    @property
    def mrr(self) -> float:
        return self.rr_sum / self.positives if self.positives else 0.0

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.negatives if self.negatives else 0.0

    @property
    def mean_latency(self) -> float:
        return self.latency_sum / len(self.rows) if self.rows else 0.0


def load_cases(path: Path) -> list[Case]:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        items = json.loads(raw)
        if isinstance(items, dict):
            items = items.get("questions", [])

    cases: list[Case] = []
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not item.get("question"):
            raise ValueError(f"第 {index} 题缺少 question 字段")
        sources = {str(s) for s in (item.get("sources") or [])}
        answerable = bool(item.get("answerable", bool(sources)))
        if answerable and not sources:
            raise ValueError(f"第 {index} 题是可回答问题，但 sources 为空")
        cases.append(Case(str(item["question"]), sources, answerable))
    if not cases:
        raise ValueError("题目文件为空")
    return cases


def run(cases: list[Case], top_k: int, use_rerank: bool) -> Summary:
    from .services.retriever import retrieve

    # 预热：首次调用会加载嵌入/重排模型，不能算进单题耗时
    if cases:
        retrieve(cases[0].question, top_k=top_k, use_rerank=use_rerank)

    summary = Summary()
    for case in cases:
        started = time.perf_counter()
        results = retrieve(case.question, top_k=top_k, use_rerank=use_rerank)
        latency = (time.perf_counter() - started) * 1000
        retrieved = [item["source"] for item in results]

        row = Row(case=case, retrieved=retrieved, latency_ms=latency)
        if case.answerable:
            summary.positives += 1
            row.hit = any(source in case.sources for source in retrieved)
            found = case.sources.intersection(retrieved)
            row.recall = len(found) / len(case.sources)
            first_rank = next(
                (rank for rank, source in enumerate(retrieved, start=1)
                 if source in case.sources),
                None,
            )
            row.reciprocal_rank = (1.0 / first_rank) if first_rank else 0.0
            summary.hits += int(row.hit)
            summary.recall_sum += row.recall
            summary.rr_sum += row.reciprocal_rank
        else:
            summary.negatives += 1
            row.rejected = len(results) == 0
            summary.rejected += int(row.rejected)

        summary.latency_sum += latency
        summary.rows.append(row)
    return summary


def print_report(summary: Summary, top_k: int, use_rerank: bool, min_score: float) -> None:
    print(
        f"共 {len(summary.rows)} 题"
        f"（正例 {summary.positives} / 负例 {summary.negatives}）"
        f"  top_k={top_k}  重排={'开' if use_rerank else '关'}  "
        f"阈值={min_score:.2f}"
    )
    print()
    for index, row in enumerate(summary.rows, start=1):
        if row.case.answerable:
            mark = "✓" if row.hit else "✗"
            print(f"{index}. {mark} {row.case.question}")
            print(
                f"   命中 {int(row.hit)} · 首个相关 "
                f"#{next((i for i, s in enumerate(row.retrieved, 1) if s in row.case.sources), '-')}"
                f" · 召回 {row.recall:.2f} · {row.latency_ms:.0f} ms"
            )
        else:
            mark = "✓" if row.rejected else "✗"
            print(f"{index}. {mark} {row.case.question}（负例）")
            print(
                f"   {'已拒答' if row.rejected else '未拒答，返回了 ' + str(len(row.retrieved)) + ' 条'}"
                f" · {row.latency_ms:.0f} ms"
            )
        if row.retrieved:
            print("   来源：" + "、".join(row.retrieved))
    print()
    print("汇总")
    print(f"  Hit@{top_k}      {summary.hit_rate:.1%}")
    print(f"  Recall@{top_k}   {summary.mean_recall:.1%}")
    print(f"  MRR         {summary.mrr:.3f}")
    if summary.negatives:
        print(f"  负例拒答率   {summary.rejection_rate:.1%}")
    print(f"  平均耗时     {summary.mean_latency:.0f} ms")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="评测知识库检索效果")
    parser.add_argument(
        "--demo", action="store_true",
        help="使用 eval/demo_docs 建临时索引并跑演示题（不碰现有知识库）",
    )
    parser.add_argument(
        "questions", nargs="?",
        help="题目文件（JSONL 或 JSON）；--demo 时可省略",
    )
    parser.add_argument("--top-k", type=int, default=settings.RERANK_TOP_N)
    parser.add_argument("--vector-top-k", type=int, default=settings.VECTOR_TOP_K)
    parser.add_argument("--bm25-top-k", type=int, default=settings.BM25_TOP_K)
    parser.add_argument("--min-score", type=float, default=settings.RERANK_MIN_SCORE)
    parser.add_argument("--chunk-size", type=int, default=settings.CHUNK_SIZE)
    parser.add_argument("--chunk-overlap", type=int, default=settings.CHUNK_OVERLAP)
    parser.add_argument("--no-rerank", action="store_true", help="只用 RRF 融合结果")
    parser.add_argument(
        "--rebuild", action="store_true",
        help="评测前按当前参数重建现有索引（会清空并重新入库 data/docs）",
    )
    return parser


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = build_parser().parse_args()
    if not args.demo and not args.questions:
        raise SystemExit("请提供题目文件，或加 --demo 跑演示评测")

    # 先应用检索/切块参数，再建索引或检索
    settings.VECTOR_TOP_K = args.vector_top_k
    settings.BM25_TOP_K = args.bm25_top_k
    settings.RERANK_MIN_SCORE = args.min_score
    settings.CHUNK_SIZE = args.chunk_size
    settings.CHUNK_OVERLAP = args.chunk_overlap

    questions_path = Path(args.questions) if args.questions else DEMO_QUESTIONS
    cases = load_cases(questions_path)

    use_rerank = not args.no_rerank
    temp_dir = None
    try:
        if args.demo:
            from .services.ingest import ingest

            temp_dir = tempfile.TemporaryDirectory(
                prefix="kb-eval-", ignore_cleanup_errors=True
            )
            settings.CHROMA_DIR = Path(temp_dir.name)
            settings.DOCS_DIR = DEMO_DOCS
            print(f"正在为演示语料建临时索引：{DEMO_DOCS}")
            ingest(rebuild=True)
        elif args.rebuild:
            from .services.ingest import ingest

            print("正在重建现有索引…")
            ingest(rebuild=True)
        else:
            from .services.retriever import rebuild_bm25

            rebuild_bm25()

        summary = run(cases, args.top_k, use_rerank)
        print()
        print_report(summary, args.top_k, use_rerank, args.min_score)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
