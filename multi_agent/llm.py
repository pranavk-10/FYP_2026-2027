"""Language models for the four debate agents, with an automatic backup model.

Groq's free tier allows about 200,000 tokens per day for openai/gpt-oss-120b, and one four-input case uses
roughly 25-30k, so about six full cases a day. When the main model refuses a request (daily or per-minute limit,
outage), each agent retries the same request on a backup model with its own separate limit, so a demo does not
fall back to "Refer to Specialist / confidence 0" just because the quota ran out. Which model answered is
returned, so the transcript can say when the backup was used.

Override in .env: DEBATE_MODEL, DEBATE_BACKUP_MODEL.
"""
import os
import re
import time

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

MAIN_MODEL = os.environ.get("DEBATE_MODEL", "openai/gpt-oss-120b")
BACKUP_MODEL = os.environ.get("DEBATE_BACKUP_MODEL", "openai/gpt-oss-20b")


def _groq(model, temperature, max_tokens):
    # low reasoning effort: hidden reasoning tokens count against max_tokens and the tokens-per-minute limit
    return ChatGroq(model_name=model, temperature=temperature, max_tokens=max_tokens, max_retries=2,
                    reasoning_effort="low")


def _tokens(message):
    usage = getattr(message, "usage_metadata", None) or {}
    return int(usage.get("total_tokens") or 0)


MAX_MINUTE_WAIT = 30   # seconds; a per-minute limit is worth waiting for, a daily limit is not


def _minute_limit_wait(error):
    """Seconds to wait when Groq refused because of the per-minute token/request limit, else None.
    The 429 message says e.g. 'Limit 8000 ... tokens per minute (TPM) ... Please try again in 7.5s'."""
    text = str(error)
    if "429" not in text or "per day" in text or "(TPD)" in text or "(RPD)" in text:
        return None
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", text)
    if not m:
        return None
    wait = int(m.group(1) or 0) * 60 + float(m.group(2)) + 1.0
    return wait if wait <= MAX_MINUTE_WAIT else None


def _call(model, messages, temperature, max_tokens, schema):
    llm = _groq(model, temperature, max_tokens)
    if schema is None:
        response = llm.invoke(messages)
        return response, model, _tokens(response)
    # include_raw keeps the token usage, which the parsed object does not carry
    out = llm.with_structured_output(schema, include_raw=True).invoke(messages)
    if out.get("parsed") is None:
        raise ValueError(f"invalid structured output: {out.get('parsing_error')}")
    return out["parsed"], model, _tokens(out.get("raw"))


def invoke(messages, temperature, max_tokens, schema=None):
    """Runs one agent call on the main model, then on the backup model if the main one fails.
    A per-minute rate limit on the main model is waited out once (a second debate round sends several calls
    within a minute); a daily limit or outage goes straight to the backup model.
    Returns (result, model_name, tokens_used). With schema, result is the parsed Pydantic object."""
    last_error = None
    for model in (MAIN_MODEL, BACKUP_MODEL):
        for attempt in (1, 2):
            try:
                return _call(model, messages, temperature, max_tokens, schema)
            except Exception as e:  # rate limit, quota, outage or invalid structured output
                last_error = e
                wait = _minute_limit_wait(e) if attempt == 1 else None
                if wait:
                    print(f"[LLM] {model} per-minute limit; waiting {wait:.0f} s and retrying")
                    time.sleep(wait)
                    continue
                print(f"[LLM] {model} failed ({str(e)[:140]}); "
                      + ("trying backup model" if model == MAIN_MODEL else "no backup left"))
                break
    raise last_error


def call_record(agent, current_round, model, tokens):
    """One entry of DiagnosticState.llm_calls, used for the debate metrics."""
    return {"agent": agent, "round": current_round, "model": model, "backup": model != MAIN_MODEL, "tokens": tokens}


def backup_note(model):
    """Line appended to an agent's turn when the backup model answered."""
    return "" if model == MAIN_MODEL else f"\n\n_[Answered by backup model {model}: main model unavailable.]_"
