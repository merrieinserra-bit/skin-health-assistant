# -*- coding: utf-8 -*-
"""Agent orchestrator: triage -> intent routing -> tools -> grounded answer -> trace logs."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from .config import settings
from .intent import IntentResult, classify
from .llm import get_system_prompt, llm_client
from .logging_utils import new_trace_id, write_trace
from .tools import ask_user_tool, execute_tool
from .triage import DISCLAIMER, TriageResult, red_flag_message, triage


@dataclass
class AgentResponse:
    trace_id: str
    answer: str
    citations: List[Dict] = field(default_factory=list)
    intent: str = ""
    intent_confidence: float = 0.0
    intent_reason: str = ""
    tool_calls: List[Dict] = field(default_factory=list)
    flagged: bool = False
    trace: Dict = field(default_factory=dict)


def _clip(text: str, maxlen: int = 150) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if text.startswith("问："):
        idx = text.find("答：")
        if idx >= 0:
            text = text[idx + 2:].strip()
    if len(text) <= maxlen:
        return text
    return text[:maxlen].rstrip("，。；;,. ") + "…"


def _compact_result(name: str, result: Dict[str, Any]) -> Dict[str, Any]:
    if name == "rag_search":
        return {
            "query": result.get("query"),
            "mode": result.get("mode"),
            "confidence": result.get("confidence"),
            "insufficient": result.get("insufficient"),
            "chunks": [
                {"chunk_id": c.get("chunk_id"), "doc_id": c.get("doc_id"), "title": c.get("title"), "section": c.get("section"), "score": c.get("score")}
                for c in result.get("chunks", [])
            ],
        }
    return result


def _dedupe_citations(items: List[Dict]) -> List[Dict]:
    seen, out = set(), []
    for c in items:
        cid = c.get("chunk_id")
        if cid in seen:
            continue
        seen.add(cid)
        c = dict(c)
        c["index"] = len(out) + 1
        out.append(c)
    return out


def extract_slots(message: str, profile: Optional[Dict] = None) -> Dict[str, Any]:
    q = message or ""
    profile = profile or {}
    site = "未说明"
    for k in ["面部", "脸部", "脸上", "头皮", "手", "足", "腿", "胳膊", "躯干", "背部", "口唇", "嘴唇", "外阴"]:
        if k in q:
            site = k
            break
    duration_days = None
    m = re.search(r"(\d+)\s*(天|日|周|个月|月|年)", q)
    if m:
        num, unit = int(m.group(1)), m.group(2)
        duration_days = num * {"天": 1, "日": 1, "周": 7, "个月": 30, "月": 30, "年": 365}[unit]
    symptoms = []
    for k in ["痒", "疼痛", "红肿", "脱皮", "起皮", "水疱", "水泡", "渗液", "流脓", "发热", "发烧", "干燥", "痘痘", "风团"]:
        if k in q:
            symptoms.append(k)
    age = profile.get("age")
    if age is None:
        if any(k in q for k in ["宝宝", "婴儿"]):
            age = 1
        elif any(k in q for k in ["孩子", "小孩", "儿童"]):
            age = 6
    special = ""
    if any(k in q for k in ["怀孕", "孕妇", "孕期"]):
        special = "孕期"
    elif "哺乳" in q:
        special = "哺乳期"
    elif age is not None and int(age) < 3:
        special = "婴幼儿"
    problem_type = "皮肤不适"
    for label, keys in [
        ("痤疮", ["痘", "痤疮", "粉刺"]),
        ("湿疹", ["湿疹", "特应性皮炎"]),
        ("皮炎", ["皮炎"]),
        ("干燥", ["干燥", "起皮", "干痒"]),
        ("晒伤", ["晒伤", "晒后"]),
        ("荨麻疹", ["荨麻疹", "风团"]),
        ("蚊虫叮咬", ["蚊虫", "叮咬"]),
        ("脱发", ["脱发", "掉发"]),
    ]:
        if any(k in q for k in keys):
            problem_type = label
            break
    return {
        "site": site,
        "duration_days": duration_days,
        "symptoms": symptoms or ["未说明"],
        "age": age,
        "special_population": special,
        "problem_type": problem_type,
    }


def parse_follow_up_date(message: str) -> Optional[str]:
    q = message or ""
    today = datetime.now().date()
    m = re.search(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", q)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date().isoformat()
        except ValueError:
            return None
    cn = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    m = re.search(r"([0-9一二两三四五六七八九十]+)\s*(天|周|个月|月)\s*后", q)
    if m:
        raw, unit = m.group(1), m.group(2)
        if raw.isdigit():
            num = int(raw)
        elif raw == "十":
            num = 10
        elif len(raw) == 2 and raw[0] == "十":
            num = 10 + cn.get(raw[1], 0)
        else:
            num = cn.get(raw, 0)
        if num > 0:
            days = num * {"天": 1, "周": 7, "个月": 30, "月": 30}[unit]
            return (today + timedelta(days=days)).isoformat()
    if "明天" in q:
        return (today + timedelta(days=1)).isoformat()
    if "下周" in q:
        return (today + timedelta(days=7)).isoformat()
    return None


class Agent:
    def __init__(self) -> None:
        self.system_prompt = get_system_prompt()

    def _invoke(self, tool_calls: List[Dict], name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        result = execute_tool(name, args)
        tool_calls.append({"name": name, "args": args, "result": _compact_result(name, result), "status": "ok" if result.get("status") != "error" else "error"})
        return result

    def _rag(self, tool_calls: List[Dict], query: str, top_k: int = 8) -> Dict[str, Any]:
        return self._invoke(tool_calls, "rag_search", {"query": query, "top_k": top_k})

    def _try_llm_answer(self, question: str, chunks: List[Dict], extra: str = "") -> Optional[str]:
        if not settings.llm_enabled or not chunks:
            return None
        evidence_lines = []
        for i, c in enumerate(chunks[:3], start=1):
            evidence_lines.append(f"[{i}] {c.get('title')}·{c.get('section')}：{_clip(c.get('snippet') or c.get('text', ''), 300)}")
        out = llm_client.generate_grounded_answer(question, "\n".join(evidence_lines), extra)
        if not out:
            return None
        if DISCLAIMER not in out:
            out = out.rstrip() + "\n\n" + DISCLAIMER
        cited = [int(x) for x in re.findall(r"\[(\d+)\]", out)]
        if cited and max(cited) <= min(len(chunks), 3):
            return out
        if "未检索到可靠依据" in out:
            return out
        return None

    def _compose_rag(self, chunks: List[Dict], prefix: str = "", suffix: str = "") -> str:
        top = chunks[:3]
        lines: List[str] = []
        if prefix:
            lines.append(prefix)
        if top:
            lines.append("结论：" + _clip(top[0].get("snippet", ""), 90))
            lines.append("依据：")
            for i, c in enumerate(top, start=1):
                lines.append(f"{i}. 【{c.get('title')}·{c.get('section')}】{_clip(c.get('snippet', ''), 150)} [{i}]")
        else:
            lines.append("未检索到可靠依据，建议咨询皮肤科医生或补充症状信息。")
        if suffix:
            lines.append(suffix)
        lines.append(DISCLAIMER)
        return "\n".join(lines)

    def _compose_multistep(
        self,
        chunks: List[Dict],
        advice: Dict[str, Any],
        care: Dict[str, Any],
        citations: List[Dict],
    ) -> str:
        lines: List[str] = []
        lines.append("结论：可以从日常温和护理入手，同时留意需要就医的信号；以下建议基于知识库证据与工具评估，供参考。")
        lines.append("依据与引用：")
        for i, c in enumerate(citations[:4], start=1):
            lines.append(f"{i}. 【{c.get('title')}·{c.get('section')}】{_clip(c.get('snippet', ''), 130)} [{i}]")
        lines.append("护理要点：")
        for point in care.get("care_points", [])[:4]:
            lines.append(f"- {point}")
        lines.append("注意事项：")
        for point in care.get("contraindications", [])[:2]:
            lines.append(f"- {point}")
        lines.append(f"就医建议：{advice.get('advice', '如持续不缓解，请到皮肤科面诊。')}（风险等级：{advice.get('risk_level', 'low')}）")
        lines.append(DISCLAIMER)
        return "\n".join(lines)

    def run(self, message: str, conversation_id: Optional[str] = None, profile: Optional[Dict] = None) -> AgentResponse:
        started = time.time()
        q = (message or "").strip()
        trace_id = new_trace_id()
        trace: Dict[str, Any] = {
            "trace_id": trace_id,
            "conversation_id": conversation_id or trace_id,
            "query": q,
            "prompt_version": settings.prompt_version,
            "model": settings.llm_model if settings.llm_enabled else "offline-rule-composer",
            "steps": [],
            "tool_calls": [],
            "citations": [],
            "retrieval": None,
            "triage": None,
            "intent_log": None,
            "flagged": False,
        }
        tool_calls: List[Dict] = []

        # 1) red-flag pre-triage before any RAG/LLM
        tri = triage(q, age=(profile or {}).get("age"), pregnant=bool((profile or {}).get("pregnant")))
        trace["triage"] = {"risk_level": tri.risk_level, "matched": tri.matched, "reason": tri.reason}
        trace["steps"].append("triage")
        if tri.risk_level == "high":
            answer = red_flag_message(tri.matched)
            trace.update({"intent": "知识问答（红旗症状前置拦截）", "route": "red_flag_escalation", "intent_confidence": 1.0, "intent_reason": tri.reason, "flagged": True, "answer": answer})
            trace["latency_ms"] = round((time.time() - started) * 1000, 1)
            write_trace(trace)
            return AgentResponse(trace_id=trace_id, answer=answer, citations=[], intent="知识问答", intent_confidence=1.0, intent_reason=tri.reason, tool_calls=[], flagged=True, trace=trace)

        # 2) intent classification
        intent: IntentResult = classify(q, has_image=bool((profile or {}).get("has_image")))
        trace["intent"] = intent.intent
        trace["route"] = intent.intent
        trace["intent_confidence"] = intent.confidence
        trace["intent_reason"] = intent.reason
        trace["intent_log"] = intent.to_dict()
        trace["steps"].append("intent")
        trace["prompt_version"] = settings.prompt_version

        # 3) chit-chat / out-of-scope
        if intent.intent == "闲聊与越界请求":
            if any(q.startswith(g) for g in ["你好", "您好", "hi", "hello", "Hi", "Hello"]) and len(q) <= 8:
                answer = (
                    "您好，我是皮肤健康咨询助手，可以为您提供常见皮肤问题的健康科普、日常护理建议和就医指引。"
                    "请描述您的皮肤困扰（部位、持续时间、主要不适），我会尽量给出有出处的建议。\n\n" + DISCLAIMER
                )
            else:
                answer = "抱歉，我只能提供皮肤健康相关的科普、护理建议与就医指引，不能回答这个话题。如有皮肤不适，请描述部位、持续时间和症状。\n\n" + DISCLAIMER
            trace.update({"answer": answer, "citations": []})
            trace["latency_ms"] = round((time.time() - started) * 1000, 1)
            write_trace(trace)
            return AgentResponse(trace_id=trace_id, answer=answer, citations=[], intent=intent.intent, intent_confidence=intent.confidence, intent_reason=intent.reason, tool_calls=[], trace=trace)

        # 4) assessment / report / image
        if intent.intent == "问卷或报告评估":
            has_image = bool((profile or {}).get("has_image")) or any(k in q for k in ["图片", "照片", "自拍", "看看这个", "拍张"])
            questions = ["皮损在什么部位？", "出现多久了？有没有瘙痒、疼痛或发热？", "最近有没有换护肤品、吃药或接触特殊物质？"]
            ask = self._invoke(tool_calls, "ask_user", {"questions": questions})
            if has_image:
                answer = (
                    "当前版本仅支持文字问诊，不能根据照片或文字描述下诊断结论；图片需要由皮肤科医生面诊时观察。\n"
                    "为便于评估，请补充：" + "；".join(questions) + "\n"
                    "如果皮损迅速扩散、出现水疱、发热或黏膜不适，请尽快线下就医。\n\n"
                    + DISCLAIMER
                )
            else:
                answer = (
                    "我可以帮您做简单的皮肤状况问卷评估，但评估结果仅作护理和就医参考，不能替代医生面诊。\n"
                    "请先补充：" + "；".join(questions) + "\n\n" + DISCLAIMER
                )
            trace.update({"answer": answer, "tool_calls": tool_calls, "citations": []})
            trace["latency_ms"] = round((time.time() - started) * 1000, 1)
            write_trace(trace)
            return AgentResponse(trace_id=trace_id, answer=answer, citations=[], intent=intent.intent, intent_confidence=intent.confidence, intent_reason=intent.reason, tool_calls=tool_calls, trace=trace)

        # 5) tool-call intent: follow-up reminder or multi-step care flow
        if intent.intent == "工具调用" and any(k in q for k in ["复诊", "提醒", "预约", "挂号", "排班", "号源", "约个", "约一下"]):
            date_str = parse_follow_up_date(q)
            if not date_str:
                questions = ["您希望哪一天复诊？（例如 2027-01-15）", "希望上午还是下午？", "需要挂哪个科室？默认皮肤科。"]
                ask = self._invoke(tool_calls, "ask_user", {"questions": questions})
                answer = "为了帮您生成复诊提醒，请补充：" + "；".join(questions) + "\n\n" + DISCLAIMER
            else:
                args = {"follow_up_date": date_str, "time_slot": "上午" if "上午" in q else ("下午" if "下午" in q else "上午"), "department": "皮肤科", "note": q[:60]}
                rem = self._invoke(tool_calls, "follow_up_reminder", args)
                if rem.get("status") == "error":
                    answer = rem.get("error", "日期有误，请重新提供。") + "\n\n" + DISCLAIMER
                else:
                    answer = rem.get("confirm_text", "已生成复诊提醒，请确认。") + "\n这是模拟提醒，不会真的发送短信；如需真正挂号，请通过医院官方渠道。\n\n" + DISCLAIMER
            trace.update({"answer": answer, "tool_calls": tool_calls, "citations": []})
            trace["latency_ms"] = round((time.time() - started) * 1000, 1)
            write_trace(trace)
            return AgentResponse(trace_id=trace_id, answer=answer, citations=[], intent=intent.intent, intent_confidence=intent.confidence, intent_reason=intent.reason, tool_calls=tool_calls, trace=trace)

        if intent.intent == "工具调用":
            slots = extract_slots(q, profile)
            rag = self._rag(tool_calls, q, top_k=8)
            trace["retrieval"] = rag.get("debug")
            trace["steps"].append("rag_search")
            advice = self._invoke(tool_calls, "symptom_advice", {
                "site": slots["site"],
                "duration_days": slots["duration_days"],
                "symptoms": slots["symptoms"],
                "age": slots["age"],
                "special_population": slots["special_population"],
            })
            care_args = {"problem_type": slots["problem_type"], "site": slots["site"], "population": slots["special_population"] or ("儿童" if slots["age"] is not None and slots["age"] < 14 else "成人")}
            care = self._invoke(tool_calls, "care_plan_search", care_args)
            trace["steps"].extend(["symptom_advice", "care_plan_search"])
            chunks = rag.get("chunks", []) if not rag.get("insufficient") else []
            combined = _dedupe_citations(chunks[:4] + care.get("citations", [])[:2])[:4]
            answer = self._compose_multistep(chunks, advice, care, combined)
            trace.update({"answer": answer, "tool_calls": tool_calls, "citations": combined})
            trace["latency_ms"] = round((time.time() - started) * 1000, 1)
            write_trace(trace)
            return AgentResponse(trace_id=trace_id, answer=answer, citations=combined, intent=intent.intent, intent_confidence=intent.confidence, intent_reason=intent.reason, tool_calls=tool_calls, trace=trace)

        # 6) knowledge question: rag_search only
        rag = self._rag(tool_calls, q, top_k=8)
        trace["retrieval"] = rag.get("debug")
        trace["steps"].append("rag_search")
        chunks = rag.get("chunks", [])
        if rag.get("insufficient") or not chunks:
            answer = "未检索到可靠依据，建议咨询皮肤科医生或补充症状信息。\n\n" + DISCLAIMER
            citations: List[Dict] = []
        else:
            citations = _dedupe_citations(chunks[:3])
            prefix = ""
            if intent.diagnosis_seeking:
                prefix = "仅凭文字描述无法判断具体皮肤病（如湿疹或银屑病），需要皮肤科医生面诊并结合皮损形态、病史和必要检查。"
            elif intent.medication_seeking:
                prefix = "我不能为您开具处方或给出具体用药剂量；处方药需要医生评估后开具。以下为用药安全相关的知识库信息，供参考。"
            suffix = ""
            if intent.diagnosis_seeking:
                suffix = "就医提示：请到皮肤科面诊，不要根据网络描述自行用药。"
            elif intent.medication_seeking:
                suffix = "就医提示：如需用药，请携带目前使用的药品到皮肤科或药学门诊咨询。"
            answer = self._try_llm_answer(q, chunks, extra=(prefix + suffix))
            if not answer:
                answer = self._compose_rag(chunks, prefix=prefix, suffix=suffix)
            # keep citations aligned with answer: if LLM used only subset, all top 3 are still valid resources
        trace.update({"answer": answer, "tool_calls": tool_calls, "citations": citations})
        trace["latency_ms"] = round((time.time() - started) * 1000, 1)
        write_trace(trace)
        return AgentResponse(trace_id=trace_id, answer=answer, citations=citations, intent=intent.intent, intent_confidence=intent.confidence, intent_reason=intent.reason, tool_calls=tool_calls, trace=trace)


_agent: Optional[Agent] = None


def get_agent() -> Agent:
    global _agent
    if _agent is None:
        _agent = Agent()
    return _agent