"""Part D task 1: a reliable client for the chat-completion API.

call_llm() talks to mock_llm.post by default (offline, no key, no cost). Setting the environment variable
LLM_MODE=live switches the same function to requests.post against the real OpenRouter endpoint, with the key
read from OPENROUTER_API_KEY (from the environment or a local, git-ignored .env file). No key is ever stored here.
"""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
URL = mock_llm.URL                     # same OpenRouter URL for mock and live mode
MOCK_TOKEN = "mock-key"                # dummy non-empty token: the mock only checks that one is present
BASE_DELAY = 0.05
MAX_RETRIES = 3
TIMEOUT = 30
NO_RETRY = {400, 401, 404}

log = logging.getLogger("llm_client")
if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

STATS = {"post_calls": 0, "rate_limited_recovered": 0, "length_truncations": 0, "last_truncated": False}


class LLMError(Exception):
    """Raised when the API returns a non-retryable status (400, 401, 404, other errors) or retries run out."""

    def __init__(self, status_code, message):
        """Keep the HTTP status code and the error message for the caller."""
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message


def reset_stats():
    """Set every counter in STATS back to zero (and clear the truncation flag)."""
    STATS.update(post_calls=0, rate_limited_recovered=0, length_truncations=0, last_truncated=False)


def _load_dotenv(path=".env"):
    """Read KEY=VALUE lines from a local .env file into os.environ without overriding variables already set."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _is_live():
    """Return True when the environment variable LLM_MODE is set to 'live'."""
    return os.environ.get("LLM_MODE", "").strip().lower() == "live"


def _transport():
    """Return (post_function, token): requests.post with the real key in live mode, mock_llm.post otherwise."""
    if _is_live():
        import requests
        _load_dotenv()
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise LLMError(401, "LLM_MODE=live but OPENROUTER_API_KEY is not set")
        return requests.post, key
    return mock_llm.post, MOCK_TOKEN


def _error_message(resp):
    """Extract a readable error message from an error response body."""
    try:
        return resp.json().get("error", {}).get("message", resp.text)
    except Exception:
        return getattr(resp, "text", "")


def call_llm(messages, temperature=0.0, max_tokens=300, *, url=None, token=None):
    """Send a chat-completion request and return the reply text.

    messages: list of {"role": ..., "content": ...} dicts. Returns the text only on HTTP 200.
    On 429 retries at most MAX_RETRIES times, sleeping BASE_DELAY * 2**n before retry n (n = 0, 1, 2).
    On 400/401/404 raises LLMError immediately without retrying; any other status also raises LLMError.
    If finish_reason is "length" a warning is logged and STATS["last_truncated"] is set.
    url and token override the endpoint and bearer token (used only to demonstrate the error paths).
    """
    post, default_token = _transport()
    headers = {"Authorization": f"Bearer {default_token if token is None else token}",
               "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    target = URL if url is None else url

    for attempt in range(MAX_RETRIES + 1):
        STATS["post_calls"] += 1
        resp = post(target, headers=headers, json=payload, timeout=TIMEOUT)
        status = resp.status_code
        if status == 200:
            if attempt > 0:
                STATS["rate_limited_recovered"] += attempt
            choice = resp.json()["choices"][0]
            truncated = choice.get("finish_reason") == "length"
            STATS["last_truncated"] = truncated
            if truncated:
                STATS["length_truncations"] += 1
                log.warning("reply cut off by max_tokens=%s (finish_reason='length')", max_tokens)
            return choice["message"]["content"]
        if status in NO_RETRY:
            raise LLMError(status, _error_message(resp))
        if status == 429:
            if attempt == MAX_RETRIES:
                raise LLMError(429, f"still rate limited after {MAX_RETRIES} retries")
            time.sleep(BASE_DELAY * 2 ** attempt)
            continue
        raise LLMError(status, _error_message(resp))


ROLES = {"system": "system", "human": "user", "ai": "assistant"}


def messages_from_prompt(prompt_value):
    """Turn a LangChain prompt value into chat-API messages, mapping system/human/ai to system/user/assistant."""
    return [{"role": ROLES[m.type], "content": m.content} for m in prompt_value.to_messages()]


def llm_fn(prompt_value):
    """Plain function for a LangChain pipe: send the prompt value's messages through call_llm and return the text."""
    return call_llm(messages_from_prompt(prompt_value))


def parse_with_retry(messages, parser, max_retries=2, first_reply=None):
    """Parse a model reply with a LangChain output parser, sending up to max_retries self-correction retries.

    Each retry appends the failed reply and a "VALIDATION ERROR: <error>" user message and calls the model again.
    first_reply, if given, is used instead of a first call_llm(messages) (for callers that already ran a chain).
    Returns (record or None, attempts, first_reply, last_error).
    """
    from langchain_core.exceptions import OutputParserException

    reply = call_llm(messages) if first_reply is None else first_reply
    first_reply, error = reply, None
    for attempt in range(1, max_retries + 2):
        try:
            return parser.parse(reply), attempt, first_reply, None
        except OutputParserException as e:
            error = str(e)
            if attempt == max_retries + 1:
                break
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
            reply = call_llm(messages)
    return None, max_retries + 1, first_reply, error
