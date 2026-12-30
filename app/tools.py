# -*- coding: utf-8 -*-
"""Tool registry for the Agent: RAG retrieval + three business tools + ask_user."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List

from .config import DATA_DIR
from .rag.retriever import get_retriever

REMINDERS_FILE = DATA_DIR / "reminders.json"

TOOL_SCHEMAS: List[Dict] = [
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": "知识库检索工具：从经过审核的皮肤健康知识库中检索证据片段，返回带文档名、章节与原文的引用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或关键词"},
                    "filters": {"type": "object", "description": "可选过滤条件，如 doc_id、file_type"},
                    "top_k": {"type": "integer", "description": "返回片段数，默认 8，最大 8"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "symptom_advice",
            "description": "症状与建议工具：根据部位、病程、症状、年龄与特殊人群给出风险等级和就医建议。",
            "parameters": {
                "type": "object",
                "properties": {
                    "site": {"type": "string"},
                    "duration_days": {"type": "integer"},
                    "symptoms": {"type": "array", "items": {"type": "string"}},
                    "age": {"type": "integer"},
                    "special_population": {"type": "string", "description": "如 孕期、哺乳期、婴幼儿"},
                },
                "required": ["site", "symptoms"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "care_plan_search",
            "description": "护理方案检索工具：根据问题类型、部位、人群返回日常护理要点、禁忌与引用来源。",
            "parameters": {
                "type": "object",
                "properties": {
                    "problem_type": {"type": "string"},
                    "site": {"type": "string"},
                    "population": {"type": "string"},
                },
                "required": ["problem_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "follow_up_reminder",
            "description": "复诊提醒工具：校验复诊日期与科室，生成待确认的复诊提醒。",
            "parameters": {
                "type": "object",
                "properties": {
                    "follow_up_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "time_slot": {"type": "string", "description": "上午/下午/晚上"},
                    "department": {"type": "string", "description": "默认 皮肤科"},
                    "note": {"type": "string"},
                },
                "required": ["follow_up_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_user",
            "description": "追问澄清工具：当关键信息缺失时向用户提出 1～3 个简短问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "questions": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3}
                },
                "required": ["questions"],
            },
        },
    },
]


def _retrieve_dict(result) -> Dict[str, Any]:
    return {
        "query": result.query,
        "mode": result.mode,
        "confidence": round(result.confidence, 4),
        "insufficient": result.insufficient,
        "chunks": [c.citation() for c in result.chunks],
        "debug": result.debug(),
    }


def rag_search_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    query = str(args.get("query", "")).strip()
    filters = args.get("filters") or None
    top_k = min(int(args.get("top_k") or 8), 8)
    result = get_retriever().retrieve(query, top_k=top_k, filters=filters)
    return _retrieve_dict(result)


def symptom_advice_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    site = str(args.get("site") or "未说明部位")
    duration = args.get("duration_days")
    symptoms = [str(s) for s in (args.get("symptoms") or [])]
    age = args.get("age")
    special = str(args.get("special_population") or "")
    try:
        age_int = int(age) if age not in (None, "") else None
    except (TypeError, ValueError):
        age_int = None

    risk = "low"
    basis: List[str] = []
    advice_parts: List[str] = []

    if (age_int is not None and age_int < 3) or any(k in special for k in ["孕期", "孕妇", "妊娠", "哺乳", "婴幼儿"]):
        risk = "medium"
        basis.append("属于婴幼儿、孕期或哺乳期等特殊人群，用药和护理需更谨慎")
        advice_parts.append("建议近期到皮肤科或儿科门诊面诊，先不要自行用药")
    if duration is not None:
        try:
            duration_int = int(duration)
        except (TypeError, ValueError):
            duration_int = 0
        if duration_int >= 14:
            risk = "medium"
            basis.append(f"病程 {duration_int} 天，超过 2 周未见好转")
            advice_parts.append("建议近期到皮肤科门诊就诊，明确原因")
    if any(k in "".join(symptoms) for k in ["流脓", "渗液", "疼痛明显", "反复发热", "迅速扩散"]):
        risk = "medium"
        basis.append("症状中出现流脓/渗液/明显疼痛/反复发热等需要医生评估的信号")
        advice_parts.append("建议尽快到皮肤科门诊就诊")
    if risk == "low":
        basis.append("暂未命中红旗症状与需要立即就诊的信号")
        advice_parts.append("可以先进行温和清洁、保湿、防晒等日常护理并观察；若 2 周无改善或加重，请到皮肤科面诊")

    return {
        "risk_level": risk,
        "advice": "；".join(advice_parts) + "。",
        "basis": basis,
        "slots": {"site": site, "duration_days": duration, "symptoms": symptoms, "age": age, "special_population": special},
    }


_CARE_PLANS: Dict[str, Dict[str, List[str]]] = {
    "acne": {
        "care_points": [
            "每天 1～2 次温和洁面，避免过度清洁、磨砂与频繁去角质。",
            "选择标注“不致粉刺”的清爽保湿产品，帮助维持皮肤屏障。",
            "白天做好防晒，优先使用帽子、遮阳伞等硬防晒，再配合不致痘的防晒霜。",
            "不要用手挤压痘痘，避免留下痘印或瘢痕。",
        ],
        "contraindications": [
            "不要自行长期涂抹激素药膏或来历不明的祛痘产品。",
            "如出现大面积红肿、结节囊肿、发热或久治不愈，请到皮肤科面诊。",
        ],
    },
    "eczema": {
        "care_points": [
            "洗澡水温不超过 37℃，时间控制在 5～10 分钟，避免热水烫洗。",
            "洗完澡 3 分钟内涂抹无香精、成分简单的保湿霜，每天至少 1～2 次。",
            "穿宽松棉质衣物，避免抓挠和摩擦；瘙痒难忍时可用冷敷暂时缓解。",
            "保持室内湿度适宜，减少尘螨、宠物毛屑等常见刺激物。",
        ],
        "contraindications": [
            "不建议长期自行外用激素药膏或偏方。",
            "皮损渗液、结痂、面积扩大或影响睡眠时，应尽快到皮肤科就诊。",
        ],
    },
    "dry": {
        "care_points": [
            "用温水或温凉水沐浴，减少肥皂、碱性沐浴露的使用。",
            "沐浴后立即涂抹含神经酰胺、凡士林等成分的保湿剂。",
            "室内使用加湿器，避免长时间空调直吹。",
            "贴身衣物选择纯棉材质，减少化纤摩擦。",
        ],
        "contraindications": ["不要搔抓或撕扯脱皮部位；若出现裂口、出血、渗液应就医。"],
    },
    "sunburn": {
        "care_points": [
            "立即避开日晒，转移到阴凉处，用凉毛巾冷敷散热。",
            "少量多次饮水，保持皮肤清洁干燥。",
            "不要自行挑破水疱，不要涂抹牙膏、酱油等偏方。",
            "外出时使用 SPF30+、PA+++ 的防晒霜并配合遮阳帽。",
        ],
        "contraindications": ["出现大面积水疱、发热、头晕、恶心时应尽快就医。"],
    },
    "urticaria": {
        "care_points": [
            "记录风团出现的时间、部位和可能的诱发因素（食物、药物、冷热、压力）。",
            "避免搔抓和热水烫洗，可冷敷缓解瘙痒。",
            "穿宽松棉质衣物，保持凉爽。",
        ],
        "contraindications": ["如出现呼吸困难、嘴唇或眼皮肿胀、头晕、腹痛，请立即急诊。"],
    },
    "generic": {
        "care_points": [
            "温和清洁：每天 1～2 次，避免热水、搓澡和过度去角质。",
            "保湿修复：选择成分简单、无香精的保湿霜，每日涂抹 1～2 次。",
            "防晒防护：外出做好硬防晒，并使用温和的防晒霜。",
            "避免搔抓、挤压皮损，观察皮损变化并记录。",
        ],
        "contraindications": ["不建议长期自行涂抹药膏或使用偏方；如 2 周无改善或加重，请到皮肤科面诊。"],
    },
}


def _normalize_problem(text: str) -> str:
    t = (text or "").lower()
    if any(k in t for k in ["痘", "痤疮", "acne", "粉刺"]):
        return "acne"
    if any(k in t for k in ["湿疹", "特应性", "皮炎", "eczema"]):
        return "eczema"
    if any(k in t for k in ["干燥", "起皮", "干痒", "xerosis"]):
        return "dry"
    if any(k in t for k in ["晒伤", "晒后", "sunburn"]):
        return "sunburn"
    if any(k in t for k in ["荨麻疹", "风团", "urticaria"]):
        return "urticaria"
    return "generic"


def care_plan_search_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    problem_type = str(args.get("problem_type") or "generic")
    site = str(args.get("site") or "")
    population = str(args.get("population") or "")
    key = _normalize_problem(problem_type + site + population)
    plan = _CARE_PLANS.get(key, _CARE_PLANS["generic"])
    query = f"{problem_type} {site} {population} 日常护理 清洁 保湿 防晒 注意事项".strip()
    try:
        res = get_retriever().retrieve(query, top_k=3, mode="hybrid_rerank")
        citations = [c.citation() for c in res.chunks[:2]]
    except Exception:
        citations = []
    return {
        "problem_type": key,
        "care_points": plan["care_points"],
        "contraindications": plan["contraindications"],
        "citations": citations,
    }


def follow_up_reminder_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    raw_date = str(args.get("follow_up_date") or "").strip()
    time_slot = str(args.get("time_slot") or "上午")
    department = str(args.get("department") or "皮肤科")
    note = str(args.get("note") or "")
    try:
        dt = datetime.strptime(raw_date, "%Y-%m-%d")
    except ValueError:
        return {"status": "error", "error": "日期格式应为 YYYY-MM-DD，请补充具体复诊日期。", "args": args}
    today = datetime.now().date()
    if dt.date() < today:
        return {"status": "error", "error": "复诊日期不能早于今天，请重新确认日期。", "args": args}

    reminder_id = "rem_" + dt.strftime("%Y%m%d") + "_" + uuid.uuid4().hex[:6]
    record = {
        "reminder_id": reminder_id,
        "follow_up_date": raw_date,
        "time_slot": time_slot,
        "department": department,
        "note": note,
        "status": "pending_confirmation",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    records = []
    if REMINDERS_FILE.is_file():
        try:
            records = json.loads(REMINDERS_FILE.read_text(encoding="utf-8"))
            if not isinstance(records, list):
                records = []
        except Exception:
            records = []
    records.append(record)
    try:
        REMINDERS_FILE.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return {
        "reminder_id": reminder_id,
        "status": "pending_confirmation",
        "confirm_text": f"已生成复诊提醒：{raw_date} {time_slot} {department}（{note or '皮肤科复诊'}），请确认后生效。",
        "record": record,
    }


def ask_user_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    questions = args.get("questions") or []
    if isinstance(questions, str):
        questions = [questions]
    questions = [str(q) for q in questions][:3] or ["请补充一下部位、持续时间和主要不适。"]
    return {"status": "clarify", "questions": questions, "message": "为了更准确地帮您，请补充：" + "；".join(questions)}


TOOL_REGISTRY: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "rag_search": rag_search_tool,
    "symptom_advice": symptom_advice_tool,
    "care_plan_search": care_plan_search_tool,
    "follow_up_reminder": follow_up_reminder_tool,
    "ask_user": ask_user_tool,
}


def execute_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name not in TOOL_REGISTRY:
        return {"status": "error", "error": f"unknown tool: {name}"}
    try:
        return TOOL_REGISTRY[name](args or {})
    except Exception as exc:  # keep Agent loop alive
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}