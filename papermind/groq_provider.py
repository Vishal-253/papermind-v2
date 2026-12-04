"""Groq chat completions for structured generation, vision and local tools."""
import base64
import inspect
import json

import httpx
from pydantic import ConfigDict, ValidationError, create_model

from papermind import config
from papermind.llm import LLMUnavailable

_URL = "https://api.groq.com/openai/v1/chat/completions"


def _complete(messages, **options):
    try:
        response = httpx.post(
            _URL,
            headers={"Authorization": f"Bearer {config.GROQ_API_KEY}"},
            json={"model": config.GROQ_MODEL, "messages": messages, **options},
            timeout=60,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        message = {
            401: "Groq rejected the API key. Check GROQ_API_KEY.",
            403: "The Groq key does not have permission for this request.",
            404: "Groq could not find the configured model. Check GROQ_MODEL.",
            429: "Groq quota or rate limit reached. Try again later.",
        }.get(code, f"Groq could not complete the request (provider status {code}).")
        raise LLMUnavailable(message) from exc
    except httpx.RequestError as exc:
        raise LLMUnavailable("Could not reach Groq. Try again later.") from exc

    try:
        message = response.json()["choices"][0]["message"]
        if not isinstance(message, dict):
            raise ValueError("Expected a message object")
        return message
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMUnavailable("Groq returned an incomplete response.") from exc


def generate(prompt, schema, *, system, images, temperature, think):
    instruction = (
        f"{system}\nReturn only a JSON object matching this schema:\n"
        + json.dumps(schema.model_json_schema())
    ).strip()
    content = prompt
    if images:
        content = [{"type": "text", "text": prompt}]
        for png in images:
            encoded = base64.b64encode(png).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
    options = {"temperature": temperature, "response_format": {"type": "json_object"}}
    if not images and config.GROQ_MODEL == "qwen/qwen3.8-27b":
        options["reasoning_effort"] = "none" if think == "MINIMAL" else think.lower()
        options["reasoning_format"] = "hidden"
    reply = _complete([
        {"role": "system", "content": instruction},
        {"role": "user", "content": content},
    ], **options)
    try:
        return schema.model_validate_json(reply.get("content") or "")
    except ValidationError as exc:
        raise LLMUnavailable("Groq returned JSON that did not match the expected response.") from exc


def _tool_arguments(tool):
    fields = {
        name: (p.annotation, ... if p.default is inspect.Parameter.empty else p.default)
        for name, p in inspect.signature(tool).parameters.items()
    }
    return create_model(tool.__name__, __config__=ConfigDict(extra="forbid", strict=True), **fields)


def chat(system, history, message, tools):
    handlers = {tool.__name__: (tool, _tool_arguments(tool)) for tool in tools}
    definitions = [
        {"type": "function", "function": {
            "name": name,
            "description": inspect.getdoc(tool),
            "parameters": arguments.model_json_schema(),
        }}
        for name, (tool, arguments) in handlers.items()
    ]
    turns = [*history, {"role": "user", "content": message}]
    for round_number in range(9):
        reply = _complete(
            [{"role": "system", "content": system}, *turns],
            tools=definitions, tool_choice="auto" if round_number < 8 else "none",
            parallel_tool_calls=False, temperature=0.6,
        )
        calls = reply.get("tool_calls") or []
        if not calls:
            text = reply.get("content")
            if not isinstance(text, str) or not text.strip():
                raise LLMUnavailable("Groq returned an empty chat reply.")
            turns.append({"role": "assistant", "content": text})
            return text, turns
        if round_number == 8:
            break
        turns.append({"role": "assistant", "content": reply.get("content"), "tool_calls": calls})
        for call in calls:
            function = call["function"]
            try:
                tool, arguments = handlers[function["name"]]
                kwargs = arguments.model_validate_json(function["arguments"]).model_dump()
            except (KeyError, ValidationError):
                result = {"error": "Unknown tool or invalid arguments."}
            else:
                result = tool(**kwargs)
            turns.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
    raise LLMUnavailable("Groq reached the tool-call limit. Try a shorter request.")
