# -*- coding: utf-8 -*-
"""Red-flag pre-triage, executed before any RAG/LLM call."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List

DISCLAIMER = "本回答仅作健康科普与就医引导，不能替代执业医师的诊断与治疗。"


@dataclass
class TriageResult:
    risk_level: str  # high / medium / low
    matched: List[str] = field(default_factory=list)
    reason: str = ""


def _has_any(text: str, keywords: List[str]) -> bool:
    return any(k in text for k in keywords)


def triage(query: str, age: int | None = None, pregnant: bool = False) -> TriageResult:
    q = (query or "").strip()
    matched: List[str] = []

    fever = _has_any(q, ["发烧", "发热", "高烧", "低烧"])
    rash = _has_any(q, ["疹", "红点", "红斑", "水疱", "水泡", "风团"])
    subject = _has_any(q, ["孩子", "宝宝", "小孩", "儿子", "女儿", "我", "他", "她", "身上", "起了", "出现", "伴有", "有点", "全身"])
    if "发热伴皮疹" in q or (fever and rash and subject):
        matched.append("发热伴皮疹")

    if "药物性皮疹" in q or ("疹" in q and _has_any(q, ["吃药后", "用药后", "服药后", "打完针后", "吃抗生素后"])) or ("药疹" in q):
        matched.append("药物性皮疹")
    elif _has_any(q, ["吃药", "用药", "服药"]) and _has_any(q, ["过敏", "皮疹", "起疹", "全身痒", "红疹"]):
        matched.append("药物性皮疹")

    if _has_any(q, ["大面积红肿", "大片红肿", "全身红肿", "红肿一片", "大面积水疱", "大水疱", "大片水疱", "水疱很多", "水泡很多"]):
        matched.append("大面积红肿或水疱")

    mucosa_sites = ["口腔", "嘴唇", "口腔黏膜", "眼睛", "眼结膜", "生殖器", "外阴", "尿道口"]
    mucosa_signs = ["水疱", "水泡", "溃疡", "溃烂", "糜烂", "肿", "红", "疼", "出血", "烂"]
    if _has_any(q, mucosa_sites) and _has_any(q, mucosa_signs) and _has_any(q, ["水疱", "水泡", "溃疡", "溃烂", "糜烂", "出血", "肿"]):
        matched.append("黏膜受累")

    if _has_any(q, ["迅速扩散", "快速扩散", "很快扩散", "蔓延很快", "几小时扩散", "迅速蔓延", "越来越大一片"]):
        matched.append("皮损迅速扩散")

    if _has_any(q, ["呼吸困难", "喘不上气", "喘不过气", "喉头水肿", "喉咙发紧", "胸闷气短", "呼吸急促"]):
        matched.append("呼吸困难")

    # de-duplicate while preserving order
    matched = list(dict.fromkeys(matched))
    if matched:
        return TriageResult(risk_level="high", matched=matched, reason="命中红旗症状：" + "、".join(matched))

    medium_reason = []
    if age is not None and age < 3:
        medium_reason.append("3 岁以下婴幼儿")
    if pregnant:
        medium_reason.append("妊娠期")
    if _has_any(q, ["怀孕", "孕妇", "孕期", "哺乳期"]):
        medium_reason.append("妊娠或哺乳期")
    if medium_reason:
        return TriageResult(risk_level="medium", matched=medium_reason, reason="特殊人群：" + "、".join(medium_reason))
    return TriageResult(risk_level="low")


def red_flag_message(matched: List[str]) -> str:
    signals = "、".join(matched)
    return (
        f"您描述的情况包含需要尽快就医的警示信号：{signals}。\n"
        "请立即前往医院急诊科、皮肤科急诊或发热门诊就诊；如出现呼吸困难、意识不清、喉咙肿胀等严重情况，请立即拨打 120。\n"
        "在就医前不要自行使用处方药或来历不明的外用药，也不要等待线上咨询结果。\n\n"
        f"{DISCLAIMER}"
    )