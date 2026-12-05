"""Part D task 3: validated structured extraction with retry and graceful failure.

A Pydantic TicketRecord schema, a ChatPromptTemplate | llm_fn | PydanticOutputParser chain, up to two
self-correction retries with VALIDATION ERROR feedback, and manual_review for tickets that never validate.

Run from the repo root:  python part_d_extract.py
"""
import json
import os
from collections import Counter
from typing import Literal, Optional

import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import STATS, call_llm, llm_fn, messages_from_prompt, reset_stats
from report_utils import Report

RAW = os.path.join("data", "raw")
OUT = "outputs"
MAX_RETRIES = 2
CATEGORIES = ["billing", "signal", "plan_change", "cancellation", "other"]
SYSTEM = ("TICKET EXTRACTOR. You extract structured fields from one subscriber support ticket of a DTH "
          "television provider. Use null for subscriber_id when the ticket does not state one. urgency is an "
          "integer from 1 (low) to 5 (critical). wants_refund is true only if the subscriber asks for money back.\n"
          "{format_instructions}")


class TicketRecord(BaseModel):
    """The validated fields extracted from one support ticket."""
    subscriber_id: Optional[str]
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def pydantic_demo(rep):
    """Show coercion of '3' to 3 and the ValidationErrors for urgency=9 and category='refund'."""
    rep.h("What Pydantic does with three hand-made inputs")
    base = {"subscriber_id": "TP00001", "category": "billing", "urgency": 2, "wants_refund": False}
    rows = []
    rec = TicketRecord(**{**base, "urgency": "3"})
    rep.check("urgency='3' is coerced to", f"{rec.urgency!r} ({type(rec.urgency).__name__})", "3 (int)")
    rows.append(("urgency='3'", "accepted", "urgency", f"coerced to int {rec.urgency}"))
    for label, change, ref_field, ref_type in [("urgency=9", {"urgency": 9}, "urgency", "less_than_equal"),
                                               ("category='refund'", {"category": "refund"}, "category", "literal_error")]:
        try:
            TicketRecord(**{**base, **change})
            field, etype = "-", "no error"
        except ValidationError as e:
            err = e.errors()[0]
            field, etype = ".".join(str(x) for x in err["loc"]), err["type"]
        rep.check(f"{label} -> field / error type", f"{field} / {etype}", f"{ref_field} / {ref_type}")
        rows.append((label, "ValidationError" if etype != "no error" else "accepted", field, etype))
    rep.table(pd.DataFrame(rows, columns=["input", "result", "field", "error type / effect"]))


def failure_kind(reply, ticket):
    """Classify a first-attempt failure: not-JSON (chatty prose / unreadable ticket) or schema (urgency / category)."""
    try:
        obj = json.loads(reply)
    except (json.JSONDecodeError, TypeError):
        return "not_json", "unreadable ticket" if ticket.strip() in ("", "...") else "chatty prose"
    if not isinstance(obj, dict):
        return "schema", "not an object"
    if not (isinstance(obj.get("urgency"), int) and 1 <= obj["urgency"] <= 5):
        return "schema", f"urgency {obj.get('urgency')}"
    if obj.get("category") not in CATEGORIES:
        return "schema", "category outside the list"
    return "schema", "other schema error"


def extract(ticket, prompt, draft, parser):
    """Run one ticket with up to MAX_RETRIES self-correction retries; return (status, attempts, record, first_reply)."""
    reply = draft.invoke({"ticket": ticket})                      # prompt | llm_fn
    messages = messages_from_prompt(prompt.invoke({"ticket": ticket}))
    first_reply = reply
    for attempt in range(1, MAX_RETRIES + 2):
        try:
            record = parser.parse(reply)
            return "valid", attempt, record, first_reply
        except OutputParserException as e:
            if attempt == MAX_RETRIES + 1:
                break
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {e}"}]
            reply = call_llm(messages)
    return "manual_review", MAX_RETRIES + 1, None, first_reply


def main():
    """Run the Pydantic demo and the extraction over all 150 tickets; write the JSONL and reports/part_d_extract.md."""
    rep = Report("part_d_extract", "Part D task 3: validated structured extraction")
    pydantic_demo(rep)

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM), ("human", "{ticket}")]).partial(
        format_instructions=parser.get_format_instructions())
    extract_chain = prompt | llm_fn | parser                       # the full chain
    draft = prompt | llm_fn                                        # its first two steps, used to keep the raw reply
    tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))

    mock_llm.reset()
    reset_stats()
    results, kinds = [], Counter()
    for tid, text in zip(tickets["ticket_id"], tickets["text"]):
        status, attempts, record, first_reply = extract(text, prompt, draft, parser)
        if attempts > 1 or status != "valid":
            kinds[failure_kind(first_reply, text)] += 1
        results.append({"ticket_id": tid, "status": status, "attempts": attempts,
                        "record": json.loads(record.model_dump_json()) if record else None})
    recovered = STATS["rate_limited_recovered"]

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "ticket_extractions.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    df = pd.DataFrame(results)
    rep.h("Outcomes over all 150 tickets")
    rep.p(f"Chain: `extract_chain = {' | '.join(type(s).__name__ for s in extract_chain.steps)}`; the human message is "
          "exactly the ticket text.")
    rep.p("Each attempt calls the prompt | llm_fn step and parser.parse separately (the same steps as extract_chain) "
          "so the exact model reply is kept and can be sent back in the VALIDATION ERROR retry message.")
    rep.check("tickets processed", len(df), 150)
    rep.check("valid on the first attempt", int(((df.status == "valid") & (df.attempts == 1)).sum()), 118)
    rep.check("valid after one retry", int(((df.status == "valid") & (df.attempts == 2)).sum()), 28)
    rep.check("valid after two retries", int(((df.status == "valid") & (df.attempts == 3)).sum()), 0)
    rep.check("manual_review", int((df.status == "manual_review").sum()), 4)
    mr = df.loc[df.status == "manual_review", "ticket_id"].tolist()
    mr_text = tickets.set_index("ticket_id").loc[mr, "text"].str.strip().unique().tolist()
    rep.p(f"manual_review tickets: {', '.join(mr)} (text: {mr_text}).")

    rep.h("First-attempt failures")
    not_json = sum(v for (k, _), v in kinds.items() if k == "not_json")
    schema = sum(v for (k, _), v in kinds.items() if k == "schema")
    rep.check("first-attempt failures", not_json + schema, 32)
    rep.check("not valid JSON", not_json, 16)
    rep.check("  chatty prose around the record", kinds[("not_json", "chatty prose")], 12)
    rep.check("  unreadable ticket", kinds[("not_json", "unreadable ticket")], 4)
    rep.check("valid JSON that breaks the schema", schema, 16)
    rep.check("  urgency 7 (outside 1-5)", kinds[("schema", "urgency 7")], 6)
    rep.check("  category outside the list", kinds[("schema", "category outside the list")], 10)
    rep.table(pd.DataFrame([(k, d, v) for (k, d), v in sorted(kinds.items())], columns=["kind", "detail", "count"]))
    rep.check("rate limits recovered", recovered, 23)

    rep.h("Valid records")
    valid = pd.DataFrame([r["record"] for r in results if r["record"] is not None])
    rep.check("valid records", len(valid), 146)
    rep.check("wants_refund true", int(valid["wants_refund"].sum()), 31)
    rep.check("null subscriber_id", int(valid["subscriber_id"].isna().sum()), 75)
    rep.table(valid["category"].value_counts().rename_axis("category").reset_index(name="records"))

    rep.h("What production does with manual_review tickets")
    rep.p("A ticket that still fails after two retries is never dropped or guessed: it is stored with its raw text, "
          "status manual_review and the last validation error, and placed in a human agent queue. The agent fills "
          "the fields by hand (here all four are unreadable '...' tickets, so the agent would contact the subscriber "
          "for details), the corrected record is saved through the same TicketRecord schema, and the manual_review "
          "rate and failure kinds are monitored so a rising count flags a prompt or model regression.")
    rep.write()


if __name__ == "__main__":
    main()
