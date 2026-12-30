# -*- coding: utf-8 -*-
"""Client for the model service (OpenAI-compatible chat completions)."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional

import httpx

from .config import PROMPTS_DIR, settings
from .triage import DISCLAIMER


@lru_cache(maxsize=1)
def get_system_prompt() -> str:
    path = PROMPTS_DIR / "system_prompt.md"
    if not path.is_file():
        return "你是皮肤健康咨询助手，只做健康科普与就医引导，不诊断、不处方。"
    return path.read_text(encoding="utf-8")


class LLMClient:
    def __init__(self) -> None:
        self.enabled = settings.llm_enabled
        self.model = settings.llm_model

    def chat(self, messages: List[Dict[str, str]], tools: Optional[List[Dict]] = None, temperature: float = 0.3) -> Optional[str]:
        if not self.enabled:
            return None
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {settings.llm_api_key}", "Content-Type": "application/json"}
        try:
            with httpx.Client(timeout=settings.llm_timeout) as client:
                resp = client.post(f"{settings.llm_base_url}/chat/completions", headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
            return data["choices"][0]["message"].get("content") or ""
        except Exception:
            return None

    def generate_grounded_answer(self, question: str, evidence_block: str, extra_instruction: str = "") -> Optional[str]:
        """Generate a cited answer; returns None to let the caller use deterministic composer."""
        if not self.enabled:
            return None
        user_prompt = (
            "请基于以下知识库证据回答用户问题。要求：只使用证据中的信息；每个健康结论句末标注 [n] 引用；"
            "若证据不足，请回答“未检索到可靠依据”。不得诊断具体皮肤病，不得开处方或建议长期自行外用药。\n\n"
            f"用户问题：{question}\n\n证据：\n{evidence_block}\n\n{extra_instruction}\n"
            f"结尾必须附上：{DISCLAIMER}"
        )
        answer = self.chat(
            [
                {"role": "system", "content": get_system_prompt()},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        if not answer:
            return None
        if "不能替代" not in answer:
            answer = answer.rstrip() + "\n\n" + DISCLAIMER
        return answer


llm_client = LLMClient()