"""Part D task 1 demonstrations of llm_client.call_llm against the offline mock.

(a) 401 without an Authorization header and 404 for a wrong URL (raw mock and through the client)
(b) max_tokens=3 gives finish_reason "length"
(c) the model has no memory between calls
(d) 30 calls recover from exactly 3 rate-limited responses using 33 posts

Run from the repo root:  python part_d_client_demo.py
"""
import logging

import pandas as pd

import mock_llm
from llm_client import LLMError, MODEL, STATS, call_llm, reset_stats
from report_utils import Report

logging.getLogger("llm_client").setLevel(logging.ERROR)   # the truncation warning is shown explicitly in (b)

HELLO = [{"role": "user", "content": "Hello"}]
PAYLOAD = {"model": MODEL, "messages": HELLO, "temperature": 0.0, "max_tokens": 300}
HEADERS = {"Authorization": "Bearer mock-key", "Content-Type": "application/json"}


def fresh():
    """Restart the mock's call counter and the client's counters before an independent demonstration."""
    mock_llm.reset()
    reset_stats()


def client_error(**kwargs):
    """Call call_llm with the given overrides and return (error class name, status code, posts used)."""
    try:
        call_llm(HELLO, **kwargs)
    except LLMError as e:
        return type(e).__name__, e.status_code, STATS["post_calls"]
    return "no error", None, STATS["post_calls"]


def main():
    """Run the four demonstrations, print got | ref for each and write reports/part_d_client.md."""
    rep = Report("part_d_client", "Part D task 1: a reliable chat-API client")

    # (a) authentication and URL errors
    rep.h("(a) 401 and 404")
    fresh()
    no_auth = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json=PAYLOAD, timeout=30)
    rep.check("mock_llm.post without Authorization header -> status", no_auth.status_code, 401)
    fresh()
    wrong = mock_llm.post(mock_llm.URL + "/wrong", headers=HEADERS, json=PAYLOAD, timeout=30)
    rep.check("mock_llm.post to a wrong URL -> status", wrong.status_code, 404)

    fresh()
    name, code, posts = client_error(token="")
    rep.check("call_llm with empty bearer token raises", f"{name} {code}", "LLMError 401")
    rep.check("posts used for the 401 (no retry)", posts, 1)
    fresh()
    name, code, posts = client_error(url=mock_llm.URL + "/wrong")
    rep.check("call_llm to a wrong URL raises", f"{name} {code}", "LLMError 404")
    rep.check("posts used for the 404 (no retry)", posts, 1)

    # (b) truncation
    rep.h("(b) max_tokens=3 is cut off")
    fresh()
    raw = mock_llm.post(mock_llm.URL, headers=HEADERS, json={**PAYLOAD, "max_tokens": 3}, timeout=30).json()
    rep.check("finish_reason with max_tokens=3", raw["choices"][0]["finish_reason"], "length")
    fresh()
    text = call_llm(HELLO, max_tokens=3)
    rep.check("call_llm flags truncation (STATS['last_truncated'])", STATS["last_truncated"], True)
    rep.p(f"Truncated reply: `{text}`. The client logs a warning and sets `STATS['last_truncated']` when this happens.")

    # (c) no memory
    rep.h("(c) the model has no memory")
    fresh()
    alone = call_llm([{"role": "user", "content": "What is my name?"}])
    rep.check("'What is my name?' alone", alone, "I do not know your name.")
    fresh()
    history = [{"role": "user", "content": "My name is Asha."},
               {"role": "assistant", "content": "Nice to meet you, Asha."},
               {"role": "user", "content": "What is my name?"}]
    with_history = call_llm(history)
    rep.check("same question with the earlier turn in messages", with_history, "Your name is Asha.")
    rep.p("Each request is independent: the model only knows what is in the messages list, so conversation "
          "memory means resending the earlier turns.")

    # (d) rate limiting
    rep.h("(d) rate limits and retry")
    fresh()
    replies = [call_llm([{"role": "user", "content": f"Hello {i}"}]) for i in range(30)]
    rep.check("successful replies", len(replies), 30)
    rep.check("rate-limited responses recovered", STATS["rate_limited_recovered"], 3)
    rep.check("total calls to post", STATS["post_calls"], 33)
    rep.p("The mock answers every 9th post with 429; the client sleeps BASE_DELAY × 2**n (0.05 s for the first "
          "retry) and retries, at most 3 times. 400, 401 and 404 are never retried.")

    # live switch
    rep.h("Switching to a real endpoint")
    rep.table(pd.DataFrame([
        ("default", "mock_llm.post", "dummy token `mock-key`"),
        ("LLM_MODE=live", "requests.post to the OpenRouter chat-completions URL", "OPENROUTER_API_KEY from the environment or a git-ignored .env"),
    ], columns=["mode", "transport", "key"]))
    rep.p("Setting the environment variable LLM_MODE=live makes the same call_llm use requests.post against the "
          "real URL with the key read from OPENROUTER_API_KEY; nothing else changes. No key is stored in code, "
          ".env is listed in .gitignore, and no live call is made by any script in this repository.")
    rep.write()


if __name__ == "__main__":
    main()
