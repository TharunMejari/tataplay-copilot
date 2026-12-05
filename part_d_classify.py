"""Part D task 2: prompt design and few-shot ticket classification with a LangChain pipe chain.

Three system prompts (weak, strong zero-shot, few-shot) classify the 146 readable tickets through
ChatPromptTemplate | llm_fn | StrOutputParser, where llm_fn calls llm_client.call_llm.

Run from the repo root (after llm_client.py exists):  python part_d_classify.py
"""
import os

import pandas as pd
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

import mock_llm
from llm_client import STATS, call_llm, reset_stats
from report_utils import Report

RAW = os.path.join("data", "raw")
OUT = "outputs"
LABELS = ["billing", "signal", "plan_change", "cancellation"]
ROLES = {"system": "system", "human": "user", "ai": "assistant"}

WEAK = "TICKET CLASSIFIER. Classify the ticket."
STRONG = ("TICKET CLASSIFIER. You are a customer-support triage specialist for a DTH television provider.\n"
          "Your task is to read one subscriber support ticket and assign it to exactly one category.\n"
          "Allowed labels: billing, signal, plan_change, cancellation.\n"
          "Respond with only the label, in lower case, with no other words or punctuation.\n"
          "Do not create new labels.")


def few_shot_prompt(examples):
    """Return the strong prompt followed by every example as 'Ticket: <text>' newline 'Label: <label>'."""
    shots = "\n\n".join(f"Ticket: {t}\nLabel: {l}" for t, l in zip(examples["text"], examples["label"]))
    return f"{STRONG}\n\nExamples:\n\n{shots}"


def llm_fn(prompt_value):
    """Turn a LangChain prompt value into chat messages (system/user/assistant) and return call_llm's reply text."""
    messages = [{"role": ROLES[m.type], "content": m.content} for m in prompt_value.to_messages()]
    return call_llm(messages)


def build_chain(system_text):
    """Build prompt | llm_fn | StrOutputParser() with braces in the system text escaped for the template."""
    safe = system_text.replace("{", "{{").replace("}", "}}")
    prompt = ChatPromptTemplate.from_messages([("system", safe), ("human", "{ticket}")])
    return prompt | llm_fn | StrOutputParser()


def run(system_text, tickets):
    """Classify every ticket after resetting the mock and the client counters; return (outputs, recovered 429s)."""
    mock_llm.reset()
    reset_stats()
    chain = build_chain(system_text)
    outputs = [chain.invoke({"ticket": t}).strip() for t in tickets["text"]]
    return outputs, STATS["rate_limited_recovered"]


def main():
    """Run the three prompts, report validity/accuracy/rate limits, write the CSV and reports/part_d_classify.md."""
    rep = Report("part_d_classify", "Part D task 2: prompt design and few-shot classification")
    tickets = pd.read_csv(os.path.join(RAW, "tickets.csv"))
    examples = pd.read_csv(os.path.join(RAW, "few_shot_examples.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].reset_index(drop=True)

    rep.h("Data")
    rep.check("readable tickets (four '...' tickets dropped)", len(readable), 146)
    rep.check("few-shot examples", len(examples), 13)

    prompts = {"weak": WEAK, "zero_shot": STRONG, "few_shot": few_shot_prompt(examples)}
    refs = {"weak": (0, None, 18), "zero_shot": (146, 123, 18), "few_shot": (146, 142, 18)}
    preds, rows = {}, []
    truth = readable["true_category"]
    for name, system_text in prompts.items():
        rep.h(f"Run: {name}")
        out, recovered = run(system_text, readable)
        preds[name] = out
        s = pd.Series(out)
        valid = int(s.isin(LABELS).sum())
        correct = int((s == truth).sum())
        acc = round(100 * correct / len(readable), 2)
        ref_valid, ref_correct, ref_rl = refs[name]
        rep.check(f"{name}: valid labels (of 146)", valid, ref_valid)
        if ref_correct is not None:
            rep.check(f"{name}: correct", correct, ref_correct)
            rep.check(f"{name}: accuracy %", acc, round(100 * ref_correct / 146, 2))
        rep.check(f"{name}: rate limits recovered", recovered, ref_rl)
        rows.append((name, valid, correct, f"{acc:.2f}%", recovered))
        if name == "weak":
            rep.p(f"Example weak output: `{out[0]}` (prose, not a label, so it cannot be scored).")

    rep.h("Summary")
    rep.table(pd.DataFrame(rows, columns=["prompt", "valid labels", "correct", "accuracy", "rate limits recovered"]))
    rep.p("The weak prompt never asks for a bare label, so every reply is a sentence and none is usable downstream. "
          "Naming the four labels and asking for only the label makes every reply valid; the 13 examples then add "
          "vocabulary the keyword rules miss and lift accuracy from 84.25% to 97.26%.")

    os.makedirs(OUT, exist_ok=True)
    result = pd.DataFrame({"ticket_id": readable["ticket_id"], "true_category": truth,
                           "zero_shot": preds["zero_shot"], "few_shot": preds["few_shot"]})
    result.to_csv(os.path.join(OUT, "ticket_classification.csv"), index=False)
    rep.check("rows in outputs/ticket_classification.csv", len(result), 146)

    rep.h("Tickets the few-shot prompt still gets wrong")
    wrong = result[result["few_shot"] != result["true_category"]].merge(readable[["ticket_id", "text"]], on="ticket_id")
    rep.check("few-shot errors", len(wrong), 4)
    rep.table(wrong[["ticket_id", "text", "true_category", "few_shot"]])
    rep.p("What they share: each ticket mentions two intents (a recharge plus a plan move, a cancellation caused by "
          "freezing, or \"I do not want to cancel\" plus a lost signal), and the classifier follows the intent whose "
          "words weigh more instead of the one the customer actually wants resolved; it also cannot read negation.")
    rep.p("Fix: add few-shot examples that deliberately contain two intents and are labelled by the customer's main "
          "request, and state the rule in the system prompt (\"if several issues are mentioned, label the action the "
          "customer is asking for\"). For tickets that still carry two strong intents, return both labels or route "
          "them to a human instead of forcing a single guess.")

    rep.h("When chain-of-thought is worth it")
    rep.p("Chain-of-thought pays for its extra tokens when the answer needs several reasoning steps, such as weighing "
          "conflicting intents, applying multi-condition policy rules or doing arithmetic, where writing the steps "
          "out measurably reduces errors. Here each ticket maps to one of four labels mostly by its key words, "
          "few-shot already reaches 97%, and at 146 or more calls per run the longer replies would multiply token "
          "cost and break the bare-label output format for almost no accuracy gain.")
    rep.write()


if __name__ == "__main__":
    main()
