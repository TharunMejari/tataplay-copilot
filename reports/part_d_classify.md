# Part D task 2: prompt design and few-shot classification

## Data

| figure | got | reference | match |
|---|---|---|---|
| readable tickets (four '...' tickets dropped) | 146 | 146 | yes |
| few-shot examples | 13 | 13 | yes |

## Run: weak

| figure | got | reference | match |
|---|---|---|---|
| weak: valid labels (of 146) | 0 | 0 | yes |
| weak: rate limits recovered | 18 | 18 | yes |

Example weak output: `This looks like a cancellation ticket because the customer mentions cancel.` (prose, not a label, so it cannot be scored).

## Run: zero_shot

| figure | got | reference | match |
|---|---|---|---|
| zero_shot: valid labels (of 146) | 146 | 146 | yes |
| zero_shot: correct | 123 | 123 | yes |
| zero_shot: accuracy % | 84.25 | 84.25 | yes |
| zero_shot: rate limits recovered | 18 | 18 | yes |

## Run: few_shot

| figure | got | reference | match |
|---|---|---|---|
| few_shot: valid labels (of 146) | 146 | 146 | yes |
| few_shot: correct | 142 | 142 | yes |
| few_shot: accuracy % | 97.26 | 97.26 | yes |
| few_shot: rate limits recovered | 18 | 18 | yes |

## Summary

| prompt | valid labels | correct | accuracy | rate limits recovered |
|---|---|---|---|---|
| weak | 0 | 0 | 0.00% | 18 |
| zero_shot | 146 | 123 | 84.25% | 18 |
| few_shot | 146 | 142 | 97.26% | 18 |

The weak prompt never asks for a bare label, so every reply is a sentence and none is usable downstream. Naming the four labels and asking for only the label makes every reply valid; the 13 examples then add vocabulary the keyword rules miss and lift accuracy from 84.25% to 97.26%.

| figure | got | reference | match |
|---|---|---|---|
| rows in outputs/ticket_classification.csv | 146 | 146 | yes |

## Tickets the few-shot prompt still gets wrong

| figure | got | reference | match |
|---|---|---|---|
| few-shot errors | 4 | 4 | yes |

| ticket_id | text | true_category | few_shot |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

What they share: each ticket mentions two intents (a recharge plus a plan move, a cancellation caused by freezing, or "I do not want to cancel" plus a lost signal), and the classifier follows the intent whose words weigh more instead of the one the customer actually wants resolved; it also cannot read negation.

Fix: add few-shot examples that deliberately contain two intents and are labelled by the customer's main request, and state the rule in the system prompt ("if several issues are mentioned, label the action the customer is asking for"). For tickets that still carry two strong intents, return both labels or route them to a human instead of forcing a single guess.

## When chain-of-thought is worth it

Chain-of-thought pays for its extra tokens when the answer needs several reasoning steps, such as weighing conflicting intents, applying multi-condition policy rules or doing arithmetic, where writing the steps out measurably reduces errors. Here each ticket maps to one of four labels mostly by its key words, few-shot already reaches 97%, and at 146 or more calls per run the longer replies would multiply token cost and break the bare-label output format for almost no accuracy gain.
