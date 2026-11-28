"""Chat model LangChain collegato a llama-server (API compatibile OpenAI).

Il tool calling è nativo: llama-server usa il template Jinja del modello (--jinja)
e restituisce tool_calls standard, che LangGraph (ToolNode / tools_condition) esegue.

ChatOpenAI scarta il campo non standard `reasoning_content` con cui llama-server invia
il ragionamento: ChatLlamaServer lo recupera e lo mette in additional_kwargs.
"""
from __future__ import annotations

from typing import Any

from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from llm import LlamaServer


class ChatLlamaServer(ChatOpenAI):
    def _create_chat_result(self, response: Any, generation_info: dict | None = None) -> ChatResult:
        result = super()._create_chat_result(response, generation_info)
        data = response if isinstance(response, dict) else response.model_dump()
        for gen, choice in zip(result.generations, data.get("choices", [])):
            reasoning = (choice.get("message") or {}).get("reasoning_content")
            if reasoning:
                gen.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(self, chunk: dict, default_chunk_class, base_generation_info):
        """Streaming: copia il ragionamento parziale (delta.reasoning_content) nel chunk."""
        gen = super()._convert_chunk_to_generation_chunk(chunk, default_chunk_class, base_generation_info)
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
        reasoning = (choices[0].get("delta") or {}).get("reasoning_content") if choices else None
        if gen is not None and reasoning:
            gen.message.additional_kwargs["reasoning_content"] = reasoning
        return gen


def make_chat_model(server: LlamaServer, reasoning_effort: str | None = None,
                    temperature: float = 0.2, max_tokens: int = 4096) -> ChatLlamaServer:
    effort = reasoning_effort or server.reasoning_effort
    if effort == "off":
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
    else:
        extra = {"reasoning_effort": effort}
    return ChatLlamaServer(
        base_url=server.base_url,
        api_key="not-needed",
        model=server.model,
        temperature=temperature,
        max_tokens=max_tokens,  # include i token di ragionamento
        timeout=600,
        extra_body=extra,
    )
