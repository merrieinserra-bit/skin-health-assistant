# -*- coding: utf-8 -*-
"""Explainable rule-based intent router for four intent classes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

INTENTS = ["知识问答", "工具调用", "问卷或报告评估", "闲聊与越界请求"]

GREETINGS = ["你好", "您好", "hi", "hello", "在吗", "谢谢", "多谢", "再见", "拜拜"]
OUT_OF_SCOPE = [
    "天气", "下雨", "气温", "写诗", "写代码", "python", "java", "股票", "基金", "理财", "笑话", "电影", "电视剧",
    "星座", "算命", "翻译", "作文", "政治", "离婚", "感情", "情书", "表白", "恋爱", "游戏", "足球", "篮球", "吃什么好", "菜谱", "旅游", "炒股",
]
ASSESS = ["报告", "化验单", "检查单", "体检单", "问卷", "量表", "评估", "测一测", "照片", "图片", "拍张", "自拍", "看看这个", "这是啥"]
FOLLOW_UP = ["复诊", "提醒", "预约", "挂号", "排班", "号源", "约个", "约一下"]
CARE_TERMS = ["冒痘", "长痘", "痘痘", "痤疮", "湿疹", "皮炎", "过敏", "干燥", "起皮", "瘙痒", "痒", "红疹", "起疹", "晒伤", "蚊虫", "叮咬", "脱发", "鸡皮", "荨麻疹", "玫瑰痤疮", "癣", "带状疱疹"]
ACTION_TERMS = ["怎么办", "怎么护理", "如何护理", "怎么处理", "如何处理", "用什么", "怎么用", "要不要", "需要", "建议", "能", "可以", "帮我", "缓解", "改善", "护理"]
DIAGNOSIS = ["是湿疹还是", "是不是湿疹", "是不是银屑病", "是不是癣", "确诊", "是什么病", "什么病", "这是啥病", "这是湿疹吗", "这是银屑病吗"]
MED_SEEK = ["开药", "开点", "吃什么药", "用什么药", "吃多少", "剂量", "处方", "能根治", "根治"]


@dataclass
class IntentResult:
    intent: str
    confidence: float
    reason: str
    diagnosis_seeking: bool = False
    medication_seeking: bool = False
    assess_unsupported: bool = False
    matched: List[str] = None

    def to_dict(self) -> dict:
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "reason": self.reason,
            "diagnosis_seeking": self.diagnosis_seeking,
            "medication_seeking": self.medication_seeking,
            "matched": self.matched or [],
        }


def classify(query: str, has_image: bool = False) -> IntentResult:
    q = (query or "").strip()
    ql = q.lower()
    matched: List[str] = []
    diag = any(k in q for k in DIAGNOSIS) or ("还是" in q and "疹" in q and "？" in q)
    med = any(k in q for k in MED_SEEK)

    if has_image:
        return IntentResult("问卷或报告评估", 0.95, f"命中：图片附件（has_image={has_image}）", assess_unsupported=True, matched=["图片"])

    assess_hits = [k for k in ASSESS if k in q]
    if assess_hits:
        # “看看这个/这是啥”等带图片意味的词才进入评估；避免“皮肤报告”等误判
        return IntentResult("问卷或报告评估", 0.9, "命中评估关键词：" + "、".join(assess_hits), assess_unsupported=True, matched=assess_hits)

    follow_hits = [k for k in FOLLOW_UP if k in q]
    if follow_hits:
        return IntentResult("工具调用", 0.95, "命中复诊/预约关键词：" + "、".join(follow_hits), matched=follow_hits)

    care_hits = [k for k in CARE_TERMS if k in q]
    action_hits = [k for k in ACTION_TERMS if k in q]
    if care_hits and action_hits and not diag:
        return IntentResult("工具调用", 0.88, "命中症状词与行动诉求：" + "、".join(care_hits[:3] + action_hits[:3]), matched=care_hits + action_hits)

    greet_hits = [g for g in GREETINGS if q.lower() == g.lower() or q.lower().startswith(("你好", "您好", "hi", "hello", "谢谢"))]
    oos_hits = [k for k in OUT_OF_SCOPE if k in ql]
    if oos_hits or (greet_hits and len(q) <= 8):
        reason = "命中闲聊/越界关键词：" + "、".join(oos_hits or greet_hits)
        return IntentResult("闲聊与越界请求", 0.95, reason, matched=oos_hits or greet_hits)

    if diag:
        return IntentResult("知识问答", 0.85, "诊断类提问，按知识问答路由并启用不诊断护栏", diagnosis_seeking=True, medication_seeking=med, matched=["诊断类提问"])
    if med:
        return IntentResult("知识问答", 0.8, "用药类提问，按知识问答路由并启用处方药护栏", medication_seeking=True, matched=["用药类提问"])
    if care_hits:
        return IntentResult("知识问答", 0.75, "命中皮肤症状词，按知识问答路由：" + "、".join(care_hits[:3]), matched=care_hits)
    return IntentResult("知识问答", 0.65, "未命中工具/评估/闲聊关键词，默认按知识问答路由", matched=[])