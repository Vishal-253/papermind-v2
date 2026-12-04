import json

import httpx
import pytest

from papermind import assistant, config, db, generate, groq_provider, llm


@pytest.fixture
def groq(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_API_KEY", "mock-groq-key")
    monkeypatch.setattr(config, "GROQ_MODEL", "qwen/qwen3.8-27b")

    def fail_gemini(*args, **kwargs):
        pytest.fail("Groq mode must not call Gemini")

    monkeypatch.setattr(llm, "_client", fail_gemini)


def mock_completions(monkeypatch, replies):
    requests = []
    replies = iter(replies)

    def post(url, *, headers, json, timeout):
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer mock-groq-key"
        requests.append(json)
        message = next(replies)
        request = httpx.Request("POST", url)
        if isinstance(message, int):
            return httpx.Response(message, json={"error": "private provider detail"}, request=request)
        return httpx.Response(200, json={"choices": [{"message": message}]}, request=request)

    monkeypatch.setattr(groq_provider.httpx, "post", post)
    return requests


def test_groq_structured_generation_and_vision(monkeypatch, groq):
    expected = generate.ExamRequest(area="gate_da", exam="PRACTICE", num_questions=3)
    replies = [{"content": expected.model_dump_json()}] * 2 + [{"content": "{}"}, 429]
    requests = mock_completions(monkeypatch, replies)

    assert llm.generate("Three questions", generate.ExamRequest, think="LOW") == expected
    assert llm.generate("Read this page", generate.ExamRequest, images=[b"png"]) == expected
    assert requests[0]["response_format"] == {"type": "json_object"}
    assert "ExamRequest" in requests[0]["messages"][0]["content"]
    assert requests[1]["messages"][1]["content"][1]["image_url"]["url"] == "data:image/png;base64,cG5n"
    assert llm.model_name() == requests[0]["model"] == config.GROQ_MODEL
    with pytest.raises(llm.LLMUnavailable, match="did not match"):
        llm.generate("Read this page", generate.ExamRequest, images=[b"png"])
    with pytest.raises(llm.LLMUnavailable, match="rate limit"):
        llm.generate("Another prompt", generate.ExamRequest)


def test_groq_assistant_tools_and_existing_history(monkeypatch, groq):
    con = db.connect(":memory:")
    con.execute("INSERT INTO chats (student, history) VALUES (?, ?)", ("student", json.dumps([
        {"role": "user", "parts": [{"text": "Earlier question"}]},
        {"role": "model", "parts": [{"text": "Earlier answer"}]},
    ])))
    requests = mock_completions(monkeypatch, [
        {"tool_calls": [
            {"id": "progress-1", "type": "function", "function": {"name": "my_progress", "arguments": "{}"}},
        ]},
        {"content": "You have no attempts yet."},
        {"content": "Let's start with a practice question."},
    ])

    assert assistant.chat(con, "student", "How am I doing?") == "You have no attempts yet."
    assert requests[0]["messages"][1]["content"] == "Earlier question"
    tool = next(t["function"] for t in requests[0]["tools"] if t["function"]["name"] == "my_progress")
    assert tool["parameters"]["properties"]["area"]["type"] == "string"
    result = requests[1]["messages"][-1]
    assert result["role"] == "tool" and result["tool_call_id"] == "progress-1"
    assert json.loads(result["content"])["attempts"] == 0
    assert assistant.chat(con, "student", "What next?") == "Let's start with a practice question."
    assert requests[2]["messages"][-3] == result
    assert [t["text"] for t in assistant.history(con, "student")] == [
        "Earlier question", "Earlier answer", "How am I doing?", "You have no attempts yet.",
        "What next?", "Let's start with a practice question.",
    ]


def test_groq_missing_key_does_not_fall_back_to_gemini(monkeypatch, groq):
    monkeypatch.setattr(config, "GROQ_API_KEY", "")
    monkeypatch.setattr(config, "GEMINI_API_KEY", "otherwise-valid")
    assert not llm.available()
    with pytest.raises(llm.LLMUnavailable, match="GROQ_API_KEY"):
        llm.generate("Generate", generate.ExamRequest)
