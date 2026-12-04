"""Provider selection and structured model calls."""
import threading
import time

from google.genai import errors

from papermind import config


class LLMUnavailable(RuntimeError):
    pass


def available() -> bool:
    return bool(config.GROQ_API_KEY if config.LLM_PROVIDER == "groq" else config.GEMINI_API_KEY)


def provider_name() -> str:
    return "Groq" if config.LLM_PROVIDER == "groq" else "Gemini"


def key_name() -> str:
    return f"{provider_name().upper()}_API_KEY"


def model_name() -> str:
    return config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.GEMINI_MODEL


_local = threading.local()  # one client per thread: a shared client gets closed under concurrent use


def _client(reset: bool = False):
    if reset or getattr(_local, "client", None) is None:
        from google import genai

        _local.client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _local.client


_exhausted: set[str] = set()  # models whose daily free quota ran out this process


def provider_error(error: errors.APIError) -> LLMUnavailable:
    if error.code in (401, 403) or "API_KEY_INVALID" in str(error):
        return LLMUnavailable("Gemini rejected the API key or its permissions. Check GEMINI_API_KEY in .env.")
    if error.code == 404:
        return LLMUnavailable("Gemini could not find a configured model. Check the Gemini model names in .env.")
    if error.code == 429:
        return LLMUnavailable("Gemini quota or rate limit reached. Try again later or check your quota.")
    return LLMUnavailable(f"Gemini could not complete the request (provider status {error.code}).")


def generate(prompt: str, schema, *, system: str = "", images: list[bytes] = (), temperature: float = 0.7,
             think: str = "MEDIUM", bulk: bool = False):
    """Return an instance of `schema` parsed from the provider's JSON reply.
    bulk=True routes high-volume work (transcription, labelling) to the cheap model chain.
    think: MINIMAL/LOW for transcription and labelling, MEDIUM/HIGH when answers must be worked out."""
    if not available():
        raise LLMUnavailable(f"Set {key_name()} to enable generative features.")
    if config.LLM_PROVIDER == "groq":
        from papermind import groq_provider

        return groq_provider.generate(prompt, schema, system=system, images=images, temperature=temperature, think=think)

    chain = [m for m in (config.BULK_MODELS if bulk else config.GEN_MODELS) if m not in _exhausted]
    last = None
    for model in chain:
        try:
            return _call(model, prompt, schema, system, images, temperature, think)
        except errors.APIError as e:
            last = e
            if "per day" in str(e) or "PerDay" in str(e):
                _exhausted.add(model)
                continue
            if e.code in (404, 429, 500, 503):
                continue
            raise provider_error(e) from e
    if last is not None:
        raise provider_error(last) from last
    raise LLMUnavailable("Daily Gemini quota used up on every configured model; try again tomorrow or add billing.")


def _call(model, prompt, schema, system, images, temperature, think):
    from google.genai import types

    if "lite" in model and think in ("MEDIUM", "HIGH", "XHIGH"):
        think = "LOW"

    parts = [types.Part.from_bytes(data=img, mime_type="image/png") for img in images] + [prompt]
    cfg = types.GenerateContentConfig(
        system_instruction=system or None,
        response_mime_type="application/json",
        response_schema=schema,
        temperature=temperature,
        thinking_config=types.ThinkingConfig(thinking_level=think),
    )
    for attempt in range(5):  # free-tier rate limits: back off and retry
        try:
            resp = _client(reset=attempt > 0).models.generate_content(model=model, contents=parts, config=cfg)
            if resp.parsed is None and not resp.text:
                raise RuntimeError("UNAVAILABLE: empty response")
            break
        except Exception as e:
            retryable = any(c in str(e) for c in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "closed"))
            if attempt == 4 or not retryable or "per day" in str(e) or "PerDay" in str(e):
                raise
            time.sleep(5 * 2**attempt)
    if resp.parsed is None:
        return schema.model_validate_json(resp.text)
    return resp.parsed
