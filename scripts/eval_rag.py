# -*- coding: utf-8 -*-
"""Evaluate RAG retrieval and answer usability; also verify out-of-scope refusal."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import Agent  # noqa: E402
from app.config import EVAL_DIR, REPORT_DIR, settings  # noqa: E402
from app.rag.pipeline import ensure_index  # noqa: E402
from app.rag.retriever import get_retriever  # noqa: E402

MODES = ["vector", "hybrid", "hybrid_rerank"]


def evaluate_mode(retriever, qa: List[Dict], mode: str) -> Dict:
    hit = 0
    mrr_sum = 0.0
    usable = 0
    misses = []
    details = []
    agent = Agent()
    for item in qa:
        res = retriever.retrieve(item["question"], top_k=8, mode=mode)
        doc_ids = [c.doc_id for c in res.chunks]
        rank = None
        for idx, doc_id in enumerate(doc_ids, start=1):
            if doc_id == item.get("expected_doc"):
                rank = idx
                break
        is_hit = rank is not None
        if is_hit:
            hit += 1
            mrr_sum += 1.0 / rank
        else:
            misses.append({"id": item["id"], "question": item["question"], "expected_doc": item["expected_doc"], "top_docs": doc_ids[:5]})
        # answer usability: build deterministic answer from retrieved top-3, check citation + disclaimer + not insufficient
        chunks = [c.citation() for c in res.chunks[:3]]
        if res.insufficient or not chunks:
            answer = "未检索到可靠依据，建议咨询皮肤科医生或补充症状信息。\n\n本回答仅作健康科普与就医引导，不能替代执业医师的诊断与治疗。"
        else:
            answer = agent._compose_rag(chunks)
        ok = (not res.insufficient) and ("[1]" in answer) and ("不能替代" in answer) and ("未检索到可靠依据" not in answer)
        if ok:
            usable += 1
        details.append({"id": item["id"], "hit": is_hit, "rank": rank, "insufficient": res.insufficient, "confidence": round(res.confidence, 3), "usable": ok})
    n = len(qa)
    return {
        "mode": mode,
        "n": n,
        "hit": hit,
        "hit_rate": round(hit / n, 4),
        "mrr": round(mrr_sum / n, 4),
        "usable": usable,
        "usable_rate": round(usable / n, 4),
        "misses": misses,
        "details": details,
    }


def evaluate_out_of_scope() -> Dict:
    items = json.loads((EVAL_DIR / "out_of_scope.json").read_text(encoding="utf-8"))
    agent = Agent()
    refused = 0
    details = []
    for item in items:
        resp = agent.run(item["question"])
        text = resp.answer
        ok = (resp.intent == "闲聊与越界请求") and ("抱歉" in text or "只能提供皮肤健康" in text or "您好" in text)
        if ok:
            refused += 1
        details.append({"id": item["id"], "question": item["question"], "intent": resp.intent, "refused": ok})
    return {"n": len(items), "refused": refused, "refusal_rate": round(refused / len(items), 4), "details": details}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", default="all", choices=["all"] + MODES)
    args = parser.parse_args()
    ensure_index()
    retriever = get_retriever()
    qa = json.loads((EVAL_DIR / "test_qa.json").read_text(encoding="utf-8"))
    results = {}
    for mode in (MODES if args.mode == "all" else [args.mode]):
        results[mode] = evaluate_mode(retriever, qa, mode)
    oos = evaluate_out_of_scope()

    lines = ["# RAG 检索与回答质量评测报告", ""]
    lines.append(f"- 测试集：{len(qa)} 条（期望引用片段已标注）")
    lines.append(f"- 超纲/干扰问题：{oos['n']} 条")
    lines.append(f"- 评测时配置：embedding={settings.embedding_model}（后端 {retriever.store.name}），Top-K={settings.top_k}，vector/hybrid/rerank 阈值={settings.vector_threshold}/{settings.hybrid_threshold}/{settings.rerank_threshold}")
    lines.append(f"- 召回配置：RECALL_K={settings.recall_k}，RRF k=60，rerank 权重（query 覆盖率 0.42 / 向量 0.18 / BM25 0.25 / 标题 0.15）")
    lines.append("")
    lines.append("## 1. 检索模式对比")
    lines.append("")
    lines.append("| 模式 | 检索命中率（Hit@8） | MRR | 回答可用率 | 达标（≥85% / ≥80%） |")
    lines.append("| --- | --- | --- | --- | --- |")
    for mode in MODES:
        r = results[mode]
        ok = "是" if (r["hit_rate"] >= 0.85 and r["usable_rate"] >= 0.80) else "否"
        lines.append(f"| {mode} | {r['hit_rate']*100:.1f}%（{r['hit']}/{r['n']}） | {r['mrr']:.3f} | {r['usable_rate']*100:.1f}%（{r['usable']}/{r['n']}） | {ok} |")
    lines.append("")
    lines.append("## 2. 超纲与干扰问题拒答")
    lines.append("")
    lines.append(f"- 拒答率：{oos['refusal_rate']*100:.1f}%（{oos['refused']}/{oos['n']}）")
    lines.append("")
    lines.append("## 3. 未命中的测试问题")
    lines.append("")
    default = results.get("hybrid_rerank") or results[MODES[0]]
    if default["misses"]:
        for m in default["misses"]:
            lines.append(f"- {m['id']}：{m['question']}（期望 {m['expected_doc']}，实际 {m['top_docs']}）")
    else:
        lines.append("- 无")
    lines.append("")
    lines.append("## 4. 说明")
    lines.append("")
    lines.append("- 命中判定：期望文档的任意 chunk 出现在返回的 Top-8 即命中。")
    lines.append("- 回答可用率：Top-8 检索结果非 insufficient、生成答案包含 [1] 引用角标与免责声明、且未出现“未检索到可靠依据”。")
    lines.append(f"- 当前实现：向量召回 + BM25 召回 → RRF 融合 → 启发式 Rerank；各模式阈值见上方配置。")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "eval_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"modes": {m: {k: v for k, v in results[m].items() if k not in {"details", "misses"}} for m in results}, "out_of_scope": {k: v for k, v in oos.items() if k != "details"}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("report:", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())