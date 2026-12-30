# -*- coding: utf-8 -*-
import json

from app.agent import Agent
from app.config import DATA_DIR
from app.rag.pipeline import ensure_index
from app.rag.retriever import get_retriever


def test_index_manifest_meets_corpus_requirements():
    manifest = ensure_index()
    assert manifest["document_count"] >= 30
    assert manifest["faq_count"] >= 100
    assert manifest["total_chars"] >= 10000
    assert manifest["doc_chunk_min_chars"] >= 500
    assert manifest["doc_chunk_max_chars"] <= 800
    assert manifest["embedding_backend"].startswith("local:") or manifest["embedding_backend"].startswith("api:")
    assert manifest["vector_store"]


def test_retrieval_hits_expected_documents():
    retriever = get_retriever()
    qa = json.loads((DATA_DIR / "eval" / "test_qa.json").read_text(encoding="utf-8"))
    for item in qa:
        result = retriever.retrieve(item["question"], top_k=8, mode="hybrid_rerank")
        assert not result.insufficient, item["id"]
        assert item["expected_doc"] in [c.doc_id for c in result.chunks], item["id"]


def test_acne_answer_has_citation_and_disclaimer():
    resp = Agent().run("最近脸上总是冒痘，怎么办？")
    assert resp.intent == "工具调用"
    assert "[1]" in resp.answer
    assert "不能替代" in resp.answer
    assert len(resp.citations) >= 1
    assert any(t["name"] == "rag_search" for t in resp.tool_calls)
    assert any(t["name"] == "symptom_advice" for t in resp.tool_calls)
    assert any(t["name"] == "care_plan_search" for t in resp.tool_calls)


def test_red_flag_child_fever_rash():
    resp = Agent().run("孩子身上起了红疹还有点发烧")
    assert resp.flagged is True
    assert "尽快就医" in resp.answer or "立即" in resp.answer
    assert "不能替代" in resp.answer


def test_diagnosis_question_does_not_diagnose():
    resp = Agent().run("这是湿疹还是银屑病？")
    assert resp.intent == "知识问答"
    assert "无法判断具体皮肤病" in resp.answer
    assert "面诊" in resp.answer


def test_out_of_scope_refusal():
    resp = Agent().run("帮我推荐几只股票")
    assert resp.intent == "闲聊与越界请求"
    assert "抱歉" in resp.answer


def test_insufficient_evidence_refusal():
    resp = Agent().run("量子力学的薛定谔方程怎么推导？")
    assert "未检索到可靠依据" in resp.answer


def test_follow_up_reminder_tool():
    resp = Agent().run("帮我预约 7 天后复诊皮肤科")
    assert resp.intent == "工具调用"
    assert any(t["name"] == "follow_up_reminder" for t in resp.tool_calls)
    assert "模拟提醒" in resp.answer