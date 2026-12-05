# Part D task 3: validated structured extraction

## What Pydantic does with three hand-made inputs

| figure | got | reference | match |
|---|---|---|---|
| urgency='3' is coerced to | 3 (int) | 3 (int) | yes |
| urgency=9 -> field / error type | urgency / less_than_equal | urgency / less_than_equal | yes |
| category='refund' -> field / error type | category / literal_error | category / literal_error | yes |

| input | result | field | error type / effect |
|---|---|---|---|
| urgency='3' | accepted | urgency | coerced to int 3 |
| urgency=9 | ValidationError | urgency | less_than_equal |
| category='refund' | ValidationError | category | literal_error |

## Outcomes over all 150 tickets

Chain: `extract_chain = ChatPromptTemplate | RunnableLambda | PydanticOutputParser`; the human message is exactly the ticket text.

Each attempt calls the prompt | llm_fn step and parser.parse separately (the same steps as extract_chain) so the exact model reply is kept and can be sent back in the VALIDATION ERROR retry message.

| figure | got | reference | match |
|---|---|---|---|
| tickets processed | 150 | 150 | yes |
| valid on the first attempt | 118 | 118 | yes |
| valid after one retry | 28 | 28 | yes |
| valid after two retries | 0 | 0 | yes |
| manual_review | 4 | 4 | yes |

manual_review tickets: T0018, T0059, T0104, T0141 (text: ['...']).

## First-attempt failures

| figure | got | reference | match |
|---|---|---|---|
| first-attempt failures | 32 | 32 | yes |
| not valid JSON | 16 | 16 | yes |
|   chatty prose around the record | 12 | 12 | yes |
|   unreadable ticket | 4 | 4 | yes |
| valid JSON that breaks the schema | 16 | 16 | yes |
|   urgency 7 (outside 1-5) | 6 | 6 | yes |
|   category outside the list | 10 | 10 | yes |

| kind | detail | count |
|---|---|---|
| not_json | chatty prose | 12 |
| not_json | unreadable ticket | 4 |
| schema | category outside the list | 10 |
| schema | urgency 7 | 6 |

| figure | got | reference | match |
|---|---|---|---|
| rate limits recovered | 23 | 23 | yes |

## Valid records

| figure | got | reference | match |
|---|---|---|---|
| valid records | 146 | 146 | yes |
| wants_refund true | 31 | 31 | yes |
| null subscriber_id | 75 | 75 | yes |

| category | records |
|---|---|
| billing | 51 |
| signal | 48 |
| plan_change | 28 |
| cancellation | 19 |

## What production does with manual_review tickets

A ticket that still fails after two retries is never dropped or guessed: it is stored with its raw text, status manual_review and the last validation error, and placed in a human agent queue. The agent fills the fields by hand (here all four are unreadable '...' tickets, so the agent would contact the subscriber for details), the corrected record is saved through the same TicketRecord schema, and the manual_review rate and failure kinds are monitored so a rising count flags a prompt or model regression.
