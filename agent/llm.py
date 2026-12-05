"""
agent/llm.py — one small helper for every Sonnet call in the advisor.

Structured outputs: we send a JSON schema in `output_config.format`, and the API
constrains Sonnet's generation to that schema. It can only produce our field
names, our enum values (e.g. the 7 tool names) and the right types; anything
else can't be generated. Pydantic still checks the result afterwards.

Why not a forced tool: Sonnet 5.5 rejects tool_choice "tool"/"any" with a 400.
Why no `temperature`: current models reject it.
`extra_body` is used so this works on any recent anthropic SDK version.
"""
from __future__ import annotations

import json
import os
from typing import Callable

ADVISOR_MODEL = os.getenv("HORIZON_ADVISOR_MODEL", "claude-sonnet-5-5")


class LLMError(RuntimeError):
    """The LLM call failed or returned something unusable."""


# (system, user_content, json_schema) -> parsed JSON dict
JsonCaller = Callable[[str, str, dict], dict]


def parse_json_response(resp) -> dict:
    """Pull the JSON out of a structured-output response, or raise LLMError."""
    reason = getattr(resp, "stop_reason", None)
    if reason == "refusal":
        raise LLMError("the model refused")
    if reason == "max_tokens":
        raise LLMError("the answer was cut off (max_tokens)")
    texts = [b.text for b in getattr(resp, "content", []) or [] if getattr(b, "type", None) == "text"]
    if not texts:
        raise LLMError("no JSON in the response")
    try:
        data = json.loads(texts[0])
    except json.JSONDecodeError as e:
        raise LLMError("invalid JSON") from e
    if not isinstance(data, dict):
        raise LLMError("expected a JSON object")
    return data


def anthropic_json_caller(client=None, model: str = ADVISOR_MODEL, max_tokens: int = 3000,
                          tracer=None, name: str = "llm") -> JsonCaller:
    """tracer: each call becomes a Langfuse generation (prompt, JSON reply, tokens, errors)."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic(timeout=60.0, max_retries=1)
    if tracer is None:
        from horizon.observability.tracing import NoopTracer
        tracer = NoopTracer()

    def call(system: str, user_content: str, schema: dict) -> dict:
        with tracer.generation(name, model=model,
                               input={"system": system, "user": user_content}) as gen:
            try:
                resp = client.messages.create(
                    model=model, max_tokens=max_tokens, system=system,
                    messages=[{"role": "user", "content": user_content}],
                    extra_body={"output_config": {"format": {"type": "json_schema",
                                                             "schema": schema}}})
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:300]}"
                gen.update(level="ERROR", status_message=err)
                raise LLMError(err) from e
            usage = getattr(resp, "usage", None)
            if usage is not None:
                gen.update(usage_details={"input": getattr(usage, "input_tokens", 0) or 0,
                                          "output": getattr(usage, "output_tokens", 0) or 0})
            try:
                data = parse_json_response(resp)
            except LLMError as e:
                gen.update(level="ERROR", status_message=str(e))
                raise
            gen.update(output=data)
            return data

    return call
