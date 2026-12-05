# Part D task 1: a reliable chat-API client

## (a) 401 and 404

| figure | got | reference | match |
|---|---|---|---|
| mock_llm.post without Authorization header -> status | 401 | 401 | yes |
| mock_llm.post to a wrong URL -> status | 404 | 404 | yes |
| call_llm with empty bearer token raises | LLMError 401 | LLMError 401 | yes |
| posts used for the 401 (no retry) | 1 | 1 | yes |
| call_llm to a wrong URL raises | LLMError 404 | LLMError 404 | yes |
| posts used for the 404 (no retry) | 1 | 1 | yes |

## (b) max_tokens=3 is cut off

| figure | got | reference | match |
|---|---|---|---|
| finish_reason with max_tokens=3 | length | length | yes |
| call_llm flags truncation (STATS['last_truncated']) | True | True | yes |

Truncated reply: `I am`. The client logs a warning and sets `STATS['last_truncated']` when this happens.

## (c) the model has no memory

| figure | got | reference | match |
|---|---|---|---|
| 'What is my name?' alone | I do not know your name. | I do not know your name. | yes |
| same question with the earlier turn in messages | Your name is Asha. | Your name is Asha. | yes |

Each request is independent: the model only knows what is in the messages list, so conversation memory means resending the earlier turns.

## (d) rate limits and retry

| figure | got | reference | match |
|---|---|---|---|
| successful replies | 30 | 30 | yes |
| rate-limited responses recovered | 3 | 3 | yes |
| total calls to post | 33 | 33 | yes |

The mock answers every 9th post with 429; the client sleeps BASE_DELAY × 2**n (0.05 s for the first retry) and retries, at most 3 times. 400, 401 and 404 are never retried.

## Switching to a real endpoint

| mode | transport | key |
|---|---|---|
| default | mock_llm.post | dummy token `mock-key` |
| LLM_MODE=live | requests.post to the OpenRouter chat-completions URL | OPENROUTER_API_KEY from the environment or a git-ignored .env |

Setting the environment variable LLM_MODE=live makes the same call_llm use requests.post against the real URL with the key read from OPENROUTER_API_KEY; nothing else changes. No key is stored in code, .env is listed in .gitignore, and no live call is made by any script in this repository.
