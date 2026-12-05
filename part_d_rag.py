"""Part D task 4: evaluate the retrieval-augmented policy assistant built in rag.py.

Chunk counts, retrieval hits and similarity ranges, a keyword baseline, threshold calibration, grounded versus
ungrounded answers on the 16 questions of policy_eval.csv, and a 200/30 chunk-size comparison.

Run from the repo root:  python part_d_rag.py
"""
import os
import re

import pandas as pd

import mock_llm
import rag
from report_utils import Report

RAW = os.path.join("data", "raw")
OUT = "outputs"
SHORT = {"cancellation_policy.txt": "cancellation", "plan_change_policy.txt": "plan change",
         "recharge_and_refund_policy.txt": "recharge and refund", "retention_offers_policy.txt": "retention offers",
         "technical_support_policy.txt": "technical support"}
REF_CHUNKS = {"cancellation": 2, "plan change": 3, "recharge and refund": 3, "retention offers": 3, "technical support": 2}
REF_UNANSWERABLE = [0.069, -0.047, 0.295, 0.304]
SIM_TOL = 0.05


def norm(s):
    """Collapse every run of whitespace to one space (chunk boundaries can leave stray line breaks)."""
    return re.sub(r"\s+", " ", str(s)).strip()


def has_fact(text, fact):
    """Whitespace-normalised substring check."""
    return norm(fact) in norm(text)


def keyword_top1(question, policies):
    """File sharing the most non-stop words with the question; ties go to the alphabetically first file."""
    def words(t):
        return set(re.findall(r"[a-z]+", t.lower())) - mock_llm.STOP
    q = words(question)
    scores = {f: len(q & words(t)) for f, t in policies.items()}
    return min(scores, key=lambda f: (-scores[f], f))


def run_answers(questions, collection):
    """Grounded answers for every question, after resetting the mock's call counter."""
    mock_llm.reset()
    return [rag.answer(q, collection=collection) for q in questions]


def main():
    """Run every part of task 4, write outputs/rag_eval.csv and reports/part_d_rag.md."""
    rep = Report("part_d_rag", "Part D task 4: retrieval-augmented policy assistant")
    policies = rag.load_policies()
    ev = pd.read_csv(os.path.join(RAW, "policy_eval.csv"))
    ev["expected_file"] = ev["expected_file"].fillna("")
    ans_mask = ev["expected_file"] != ""
    rep.check("evaluation questions", len(ev), 16)
    rep.check("answerable questions", int(ans_mask.sum()), 12)

    # (a) chunking
    rep.h("(a) Chunking, size=400, overlap=60")
    counts = {SHORT[f]: len(rag.chunk_text(t)) for f, t in policies.items()}
    rep.check("total chunks", sum(counts.values()), 13)
    for k, v in counts.items():
        rep.check(f"chunks: {k}", v, REF_CHUNKS[k])
    starts = [i * 340 for i in range(len(rag.chunk_text(policies["recharge_and_refund_policy.txt"])))]
    rep.p(f"Chunk start positions for recharge_and_refund_policy.txt "
          f"({len(policies['recharge_and_refund_policy.txt'])} characters): {starts}.")

    # (b) embed and store
    rep.h("(b) Embedding store")
    col = rag.default_collection()
    rep.check("chunks stored in the collection", col.count(), 13)
    space = (col.metadata or {}).get("hnsw:space")
    rep.p(f"In-memory chromadb.Client(), collection `{col.name}`, distance space `{space}` "
          f"(similarity = 1 - distance). Embedding function used: **{rag.EMBEDDER_USED}**. "
          f"Chunk ids are `<file>::<i>`, metadata `{{source, chunk}}`.")

    # (c) retrieval evaluation
    rep.h("(c) Retrieval on policy_eval.csv")
    hits = [rag.retrieve(q, 3) for q in ev["question"]]
    ev["top1_source"] = [h[0]["source"] for h in hits]
    ev["top1_similarity"] = [round(h[0]["similarity"], 4) for h in hits]
    ev["hit_at_3"] = [f in [x["source"] for x in h] for f, h in zip(ev["expected_file"], hits)]
    ev["keyword_top1"] = [keyword_top1(q, policies) for q in ev["question"]]
    a, u = ev[ans_mask], ev[~ans_mask]
    rep.check("answerable: correct file in top 3 (of 12)", int(a["hit_at_3"].sum()), 12)
    rep.check("answerable: top-1 file correct (of 12)", int((a["top1_source"] == a["expected_file"]).sum()), 12)
    lo, hi = a["top1_similarity"].min(), a["top1_similarity"].max()
    rep.check("answerable top-1 similarity: min", float(lo), 0.334, SIM_TOL)
    rep.check("answerable top-1 similarity: max", float(hi), 0.637, SIM_TOL)
    rep.check("answerable top-1 similarity: mean", round(float(a["top1_similarity"].mean()), 4), 0.51, SIM_TOL)
    for i, (sim, ref) in enumerate(zip(u["top1_similarity"], REF_UNANSWERABLE), 1):
        rep.check(f"unanswerable #{i} top-1 similarity", float(sim), ref, SIM_TOL)
    kw_correct = int((a["keyword_top1"] == a["expected_file"]).sum())
    rep.check("keyword baseline: top-1 correct (of 12)", kw_correct, 9, 1)

    show = ev[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "keyword_top1"]].copy()
    show["expected_file"] = show["expected_file"].replace("", "(none)")
    rep.table(show)

    kw_miss = a[a["keyword_top1"] != a["expected_file"]]
    closest = u.loc[u["top1_similarity"].idxmax()]
    rep.p("Keyword baseline misses: " + "; ".join(
        f"\"{r.question}\" -> {r.keyword_top1} (expected {r.expected_file})" for r in kw_miss.itertuples()) + ".")
    rep.p("**Why semantic search wins.** The questions are written in customers' words (\"top-up\", \"cheaper pack\", "
          "\"picture keeps breaking up\", \"likely to leave\") while the policies use the company's terms "
          "(\"recharge\", \"downgrade\", \"pixelation\", \"High churn risk\"), so exact word overlap is small and often "
          "points at the wrong file, whereas the embedding model places paraphrases close together and ranks by meaning. "
          f"**Closest unanswerable question:** \"{closest.question}\" (top-1 similarity {closest.top1_similarity:.3f}, "
          f"nearest chunk from {closest.top1_source}) comes closest: it is phrased like a genuine service question "
          "about availability and the app, which the policies do discuss (plan availability, closure through the app, "
          "app buffering complaints), but nothing covers roaming. \"Does the company offer a student discount?\" is "
          "almost as close (0.295) because \"discount\" appears in the retention offers policy. Both sit just under "
          "the weakest answerable question, unlike the cricket and recipe questions near 0.")

    # (d) threshold calibration and grounded answers
    rep.h("(d) Threshold and grounded answers")
    threshold = round((lo + u["top1_similarity"].max()) / 2, 4)
    margin = round(lo - u["top1_similarity"].max(), 4)
    rep.check("threshold (midpoint, own numbers)", threshold, 0.32, SIM_TOL)
    rep.check("window between ranges (margin)", margin, 0.03, 0.02)
    assert abs(threshold - rag.THRESHOLD) < 1e-4, f"update rag.THRESHOLD to {threshold} (it is {rag.THRESHOLD})"
    flips = ev[(ans_mask & (ev["top1_similarity"] < threshold)) | (~ans_mask & (ev["top1_similarity"] >= threshold))]
    rep.check("questions on the wrong side of the threshold", len(flips), 0)
    rep.p(f"Threshold = ({lo:.4f} + {u['top1_similarity'].max():.4f}) / 2 = **{threshold:.4f}** (rag.THRESHOLD). "
          f"The gap between the weakest answerable question and the strongest unanswerable one is only "
          f"{margin:.4f}, so each side has about {margin / 2:.3f} of headroom: a different embedding build or a "
          "reworded question could move a borderline case across it. It is calibrated on the same 16 questions it "
          "is evaluated on, so this separation is optimistic.")

    grounded = run_answers(ev["question"], col)
    mock_llm.reset()
    ungrounded = [rag.answer_ungrounded(q) for q in ev["question"]]
    ev["grounded_answer"] = [g["answer"] for g in grounded]
    ev["ungrounded_answer"] = ungrounded
    ev["fact_in_answer"] = [has_fact(g, f) for g, f in zip(ev["grounded_answer"], ev["expected_fact"])]
    a, u = ev[ans_mask], ev[~ans_mask]
    rep.check("grounded answers containing the fact (of 12)", int(a["fact_in_answer"].sum()), 12)
    rep.check("unanswerable questions given the fallback (of 4)", int((u["grounded_answer"] == rag.FALLBACK).sum()), 4)
    rep.check("unanswerable questions answered without a model call",
              sum(not g["called_model"] for g, m in zip(grounded, ans_mask) if not m), 4)
    rep.check("distinct ungrounded answers (of 16)", len(set(ungrounded)), 1)
    rep.check("ungrounded answers containing the fact (of 12)",
              sum(has_fact(g, f) for g, f, m in zip(ungrounded, ev["expected_fact"], ans_mask) if m), 0)
    rep.p(f"Every ungrounded answer is the same invented sentence: \"{ungrounded[0]}\"")
    g_show = ev[["question", "expected_fact", "fact_in_answer", "grounded_answer"]].copy()
    g_show["grounded_answer"] = g_show["grounded_answer"].map(norm)
    rep.table(g_show)

    os.makedirs(OUT, exist_ok=True)
    cols = ["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3", "grounded_answer",
            "ungrounded_answer"]
    ev[cols].to_csv(os.path.join(OUT, "rag_eval.csv"), index=False)
    rep.p("Wrote outputs/rag_eval.csv (16 rows).")

    # (e) smaller chunks
    rep.h("(e) Chunk size 200 / overlap 30")
    small = rag.build_collection(size=200, overlap=30, name="policies_200_30")
    rep.check("chunks at 200/30", small.count(), 25)
    aq = ev[ans_mask]
    fact_big = [has_fact(" ".join(h["text"] for h in rag.retrieve(q, 3, col)), f)
                for q, f in zip(aq["question"], aq["expected_fact"])]
    fact_small = [has_fact(" ".join(h["text"] for h in rag.retrieve(q, 3, small)), f)
                  for q, f in zip(aq["question"], aq["expected_fact"])]
    rep.check("400/60: fact in top-3 chunks (of 12)", sum(fact_big), 12)
    rep.check("200/30: fact in top-3 chunks (of 12)", sum(fact_small), 11)
    small_ans = run_answers(aq["question"], small)
    small_ok = [has_fact(g["answer"], f) for g, f in zip(small_ans, aq["expected_fact"])]
    rep.check("400/60: grounded answers with the fact (of 12)", int(aq["fact_in_answer"].sum()), 12)
    rep.check("200/30: grounded answers with the fact (of 12)", sum(small_ok), 8)
    cmp_df = pd.DataFrame({"question": aq["question"].values, "expected_fact": aq["expected_fact"].values,
                           "fact_in_top3_400": fact_big, "fact_in_top3_200": fact_small,
                           "answer_ok_200": small_ok,
                           "answer_200": [norm(g["answer"]) for g in small_ans]})
    rep.table(cmp_df)
    rep.p("**Why smaller chunks lost information.** At 200 characters with only 30 characters of overlap, most "
          "policy sentences are cut at a chunk boundary, so the words that match the question and the number that "
          "answers it end up in different chunks: for the automatic-payment question the chunk holding \"twice\" "
          "no longer ranks in the top 3 at all. Even when the fact is retrieved, the mock answers from whichever "
          "sentence best matches the question, and here that is often a truncated fragment (\"after v the "
          "payment\", \"A ree add-on pack\", \"is eligibl instead of a discount\") that has lost its number, so 4 of "
          "12 answers miss the fact although 11 of 12 facts were in the context.")

    rep.write()


if __name__ == "__main__":
    main()
