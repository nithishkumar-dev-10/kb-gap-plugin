# KB Gap Plugin: Overview

## The PoC (done and accepted)
A tax chatbot that answers only from its knowledge base. When it could not answer, a learning loop classified the question, researched it on the web, checked and scored the answer, added good entries to `kb.json` and asked the question again. Risky entries went to human review.

The team will adopt the useful parts into their system as a Claude plugin.

## What we are building now
A Claude plugin for Phase 2 (search and score):

1. Take unanswered questions (a sample file for now)
2. Drop off-topic and personal ones, merge repeats
3. Research on irs.gov
4. Write a short entry with its source
5. Score it and check for duplicates
6. Add it, send it for human review, or reject it

## Key info
- **Domain:** US tax. First scope: 1099 forms (proposed, to be confirmed)
- **Database:** Postgres with pgvector, no separate vector database
- **Embeddings:** OpenAI `text-embedding-3-small` (1536 numbers per vector)
- **Models:** Claude on @dhaya's account; OpenCode with a free model while developing
- **Scores:** 0.85+ auto-add, 0.60 to 0.85 review, below 0.60 reject
- **Human approval:** crucial entries only (amounts, limits, penalties, conflicts)
- **Deadlines:** left to the team's existing IRS scan and Slack alerts

## Dates and people
- **30 Dec, evening:** progress check with @dhaya
- **31 Dec:** plugin demo
- **@Abhi:** to share the vector DB sample

## Still open
- Table schema and chunking
- Where real unanswered questions come from
- Lower-cost approach (cheap classifier with daily batch learning)
- How sources are vetted beyond irs.gov
