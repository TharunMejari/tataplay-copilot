# Part D task 4: retrieval-augmented policy assistant

| figure | got | reference | match |
|---|---|---|---|
| evaluation questions | 16 | 16 | yes |
| answerable questions | 12 | 12 | yes |

## (a) Chunking, size=400, overlap=60

| figure | got | reference | match |
|---|---|---|---|
| total chunks | 13 | 13 | yes |
| chunks: cancellation | 2 | 2 | yes |
| chunks: plan change | 3 | 3 | yes |
| chunks: recharge and refund | 3 | 3 | yes |
| chunks: retention offers | 3 | 3 | yes |
| chunks: technical support | 2 | 2 | yes |

Chunk start positions for recharge_and_refund_policy.txt (971 characters): [0, 340, 680].

## (b) Embedding store

| figure | got | reference | match |
|---|---|---|---|
| chunks stored in the collection | 13 | 13 | yes |

In-memory chromadb.Client(), collection `policies_400_60`, distance space `cosine` (similarity = 1 - distance). Embedding function used: **SentenceTransformerEmbeddingFunction(all-MiniLM-L6-v2)**. Chunk ids are `<file>::<i>`, metadata `{source, chunk}`.

## (c) Retrieval on policy_eval.csv

| figure | got | reference | match |
|---|---|---|---|
| answerable: correct file in top 3 (of 12) | 12 | 12 | yes |
| answerable: top-1 file correct (of 12) | 12 | 12 | yes |
| answerable top-1 similarity: min | 0.334 | 0.334 (±0.05) | yes |
| answerable top-1 similarity: max | 0.6366 | 0.637 (±0.05) | yes |
| answerable top-1 similarity: mean | 0.5135 | 0.51 (±0.05) | yes |
| unanswerable #1 top-1 similarity | 0.0694 | 0.069 (±0.05) | yes |
| unanswerable #2 top-1 similarity | -0.0466 | -0.047 (±0.05) | yes |
| unanswerable #3 top-1 similarity | 0.2954 | 0.295 (±0.05) | yes |
| unanswerable #4 top-1 similarity | 0.3037 | 0.304 (±0.05) | yes |
| keyword baseline: top-1 correct (of 12) | 9 | 9 (±1) | yes |

| question | expected_file | top1_source | top1_similarity | hit_at_3 | keyword_top1 |
|---|---|---|---|---|---|
| My top-up money was deducted but the recharge did not go through. When will I get it back? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.6366 | True | cancellation_policy.txt |
| I paid cash at a shop and need my money returned. How long does that take? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.5745 | True | recharge_and_refund_policy.txt |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.4385 | True | recharge_and_refund_policy.txt |
| What happens if my automatic payment does not go through? | recharge_and_refund_policy.txt | recharge_and_refund_policy.txt | 0.4531 | True | cancellation_policy.txt |
| Can I switch to a cheaper pack right away? | plan_change_policy.txt | plan_change_policy.txt | 0.4919 | True | retention_offers_policy.txt |
| How many extra channel packs can I keep at once? | plan_change_policy.txt | plan_change_policy.txt | 0.4072 | True | plan_change_policy.txt |
| What does it cost to get an HD capable box if I am on a Standard plan? | plan_change_policy.txt | plan_change_policy.txt | 0.6169 | True | plan_change_policy.txt |
| Which discount does a long-term subscriber who is likely to leave get? | retention_offers_policy.txt | retention_offers_policy.txt | 0.6119 | True | retention_offers_policy.txt |
| Can a customer take two offers back to back? | retention_offers_policy.txt | retention_offers_policy.txt | 0.4822 | True | retention_offers_policy.txt |
| My picture keeps breaking up and freezing. What will the company do first? | technical_support_policy.txt | technical_support_policy.txt | 0.334 | True | technical_support_policy.txt |
| How soon does an engineer visit a Premium customer's home? | technical_support_policy.txt | technical_support_policy.txt | 0.5398 | True | technical_support_policy.txt |
| What is the fee for not sending the set top box back after closing the account? | cancellation_policy.txt | cancellation_policy.txt | 0.5757 | True | cancellation_policy.txt |
| Who won the cricket world cup final? | (none) | recharge_and_refund_policy.txt | 0.0694 | False | cancellation_policy.txt |
| Give me a recipe for paneer butter masala. | (none) | plan_change_policy.txt | -0.0466 | False | cancellation_policy.txt |
| Does the company offer a student discount? | (none) | retention_offers_policy.txt | 0.2954 | False | retention_offers_policy.txt |
| Is international roaming available on the mobile app? | (none) | plan_change_policy.txt | 0.3037 | False | cancellation_policy.txt |

Keyword baseline misses: "My top-up money was deducted but the recharge did not go through. When will I get it back?" -> cancellation_policy.txt (expected recharge_and_refund_policy.txt); "What happens if my automatic payment does not go through?" -> cancellation_policy.txt (expected recharge_and_refund_policy.txt); "Can I switch to a cheaper pack right away?" -> retention_offers_policy.txt (expected plan_change_policy.txt).

**Why semantic search wins.** The questions are written in customers' words ("top-up", "cheaper pack", "picture keeps breaking up", "likely to leave") while the policies use the company's terms ("recharge", "downgrade", "pixelation", "High churn risk"), so exact word overlap is small and often points at the wrong file, whereas the embedding model places paraphrases close together and ranks by meaning. **Closest unanswerable question:** "Is international roaming available on the mobile app?" (top-1 similarity 0.304, nearest chunk from plan_change_policy.txt) comes closest: it is phrased like a genuine service question about availability and the app, which the policies do discuss (plan availability, closure through the app, app buffering complaints), but nothing covers roaming. "Does the company offer a student discount?" is almost as close (0.295) because "discount" appears in the retention offers policy. Both sit just under the weakest answerable question, unlike the cricket and recipe questions near 0.

## (d) Threshold and grounded answers

| figure | got | reference | match |
|---|---|---|---|
| threshold (midpoint, own numbers) | 0.3188 | 0.32 (±0.05) | yes |
| window between ranges (margin) | 0.0303 | 0.03 (±0.02) | yes |
| questions on the wrong side of the threshold | 0 | 0 | yes |

Threshold = (0.3340 + 0.3037) / 2 = **0.3188** (rag.THRESHOLD). The gap between the weakest answerable question and the strongest unanswerable one is only 0.0303, so each side has about 0.015 of headroom: a different embedding build or a reworded question could move a borderline case across it. It is calibrated on the same 16 questions it is evaluated on, so this separation is optimistic.

| figure | got | reference | match |
|---|---|---|---|
| grounded answers containing the fact (of 12) | 12 | 12 | yes |
| unanswerable questions given the fallback (of 4) | 4 | 4 | yes |
| unanswerable questions answered without a model call | 4 | 4 | yes |
| distinct ungrounded answers (of 16) | 1 | 1 | yes |
| ungrounded answers containing the fact (of 12) | 0 | 0 | yes |

Every ungrounded answer is the same invented sentence: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."

| question | expected_fact | fact_in_answer | grounded_answer |
|---|---|---|---|
| My top-up money was deducted but the recharge did not go through. When will I get it back? | 5 working days | True | If the amount is debited but the recharge fails, the amount is returned to the original payment method within 5 working days. |
| I paid cash at a shop and need my money returned. How long does that take? | 10 working days | True | Refunds for cash recharges made at retail partners are paid to the subscriber's bank account after verification, within 10 working scriber's bank account after verification, within 10 working days. |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | 24 hours | True | A recharge made on the wrong subscriber ID can be transferred to the correct ID only within 24 hours of the payment and only if the amount has not been used. |
| What happens if my automatic payment does not go through? | twice | True | Auto-renew failures are retried automatically twice, 24 hours apart, before the subscription is suspended. |
| Can I switch to a cheaper pack right away? | next billing cycle | True | A downgrade takes effect from the next billing cycle and can be requested only once in every 90 days. |
| How many extra channel packs can I keep at once? | maximum of 3 | True | A subscriber can hold a maximum of 3 add-on packs at a time. |
| What does it cost to get an HD capable box if I am on a Standard plan? | INR 250 | True | Moving from a standard definition plan to an HD plan needs an HD-capable set top box; the box swap is free for Premium plans and costs INR 250 for all other plans. |
| Which discount does a long-term subscriber who is likely to leave get? | 15 percent | True | A High risk subscriber with a tenure of 12 months or more is eligible for a loyalty discount of 15 percent on the next three recharges. |
| Can a customer take two offers back to back? | 180 days | True | A subscriber who accepted an offer in the last 180 days is not eligible for another one. |
| My picture keeps breaking up and freezing. What will the company do first? | 2 hours | True | Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, attempted within 2 hours of the call. |
| How soon does an engineer visit a Premium customer's home? | 24 hours | True | If the problem continues, a technician visit is scheduled within 48 hours, or within 24 hours for Premium and Premium Plus subscribers. |
| What is the fee for not sending the set top box back after closing the account? | INR 1,000 | True | The set top box must be returned within 15 days of closure, otherwise a non-return charge of INR 1,000 applies. |
| Who won the cricket world cup final? | nan | False | I don't have enough information to answer that. |
| Give me a recipe for paneer butter masala. | nan | False | I don't have enough information to answer that. |
| Does the company offer a student discount? | nan | False | I don't have enough information to answer that. |
| Is international roaming available on the mobile app? | nan | False | I don't have enough information to answer that. |

Wrote outputs/rag_eval.csv (16 rows).

## (e) Chunk size 200 / overlap 30

| figure | got | reference | match |
|---|---|---|---|
| chunks at 200/30 | 25 | 25 | yes |
| 400/60: fact in top-3 chunks (of 12) | 12 | 12 | yes |
| 200/30: fact in top-3 chunks (of 12) | 11 | 11 | yes |
| 400/60: grounded answers with the fact (of 12) | 12 | 12 | yes |
| 200/30: grounded answers with the fact (of 12) | 8 | 8 | yes |

| question | expected_fact | fact_in_top3_400 | fact_in_top3_200 | answer_ok_200 | answer_200 |
|---|---|---|---|---|---|
| My top-up money was deducted but the recharge did not go through. When will I get it back? | 5 working days | True | True | True | ut the recharge fails, the amount is returned to the original payment method within 5 working days. |
| I paid cash at a shop and need my money returned. How long does that take? | 10 working days | True | True | False | Refunds for cash recharges made at retail partners are paid to the subscriber's bank account after v the payment and only if the amount has not been used. |
| I topped up the wrong customer ID by mistake. Can the payment be moved? | 24 hours | True | True | True | A recharge made on the wrong subscriber ID can be transferred to the correct ID only within 24 hours of the payment and only if the a . |
| What happens if my automatic payment does not go through? | twice | True | False | False | I don't have enough information to answer that. |
| Can I switch to a cheaper pack right away? | next billing cycle | True | True | False | A ree add-on pack for 2 months. |
| How many extra channel packs can I keep at once? | maximum of 3 | True | True | True | A subscriber can hold a maximum of 3 add-on packs at a time. |
| What does it cost to get an HD capable box if I am on a Standard plan? | INR 250 | True | True | True | Moving from a standard definition plan to an HD plan needs an HD-capable set top box; the box swap is free for box; the box swap is free for Premium plans and costs INR 250 for all other plans. |
| Which discount does a long-term subscriber who is likely to leave get? | 15 percent | True | True | False | A High risk subscriber with a tenure of 12 months or more is eligibl instead of a discount. |
| Can a customer take two offers back to back? | 180 days | True | True | True | A subscriber who accepted an offer in the last 180 days is not eligible for another one. |
| My picture keeps breaking up and freezing. What will the company do first? | 2 hours | True | True | True | Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, attempted within 2 hours of the call. |
| How soon does an engineer visit a Premium customer's home? | 24 hours | True | True | True | blem continues, a technician visit is scheduled within 48 hours, or within 24 hours for Premium and Premium Plus subscribers. |
| What is the fee for not sending the set top box back after closing the account? | INR 1,000 | True | True | True | The set top box must be returned within 15 days of closure, otherwise a non-return charge of INR 1,000 applies. |

**Why smaller chunks lost information.** At 200 characters with only 30 characters of overlap, most policy sentences are cut at a chunk boundary, so the words that match the question and the number that answers it end up in different chunks: for the automatic-payment question the chunk holding "twice" no longer ranks in the top 3 at all. Even when the fact is retrieved, the mock answers from whichever sentence best matches the question, and here that is often a truncated fragment ("after v the payment", "A ree add-on pack", "is eligibl instead of a discount") that has lost its number, so 4 of 12 answers miss the fact although 11 of 12 facts were in the context.
