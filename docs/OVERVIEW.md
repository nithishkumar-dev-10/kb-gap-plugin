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
- **Database:** Postgres with pgvector, no separate vector database. Currently a mock 4-table schema. Supports one or many collections, in one or several Postgres databases
- **Storage:** `KnowledgeStore` adapter (`STORAGE_ADAPTER=postgres_pgvector`), with collections, layouts, table and column names read from `schema.yaml`
- **Embeddings:** now local Ollama `nomic-embed-text` (768), since OpenAI returned `429` (no credits). Target: OpenAI `text-embedding-3-small` (1536)
- **Models:** Claude on @dhaya's account; OpenCode with a free model while developing
- **Scores:** 0.85+ auto-add, 0.60 to 0.85 review, below 0.60 reject
- **Human approval:** crucial entries only (amounts, limits, penalties, conflicts)
- **Deadlines:** left to the team's existing IRS scan and Slack alerts

## Progress
- **Phase 0** (skeleton, Docker pgvector): done
- **Phase 1** (schema, config, embeddings, reset and seed): done
- **Phase 2** (decision rules in `server/rules.py`): done, ready for pytest
- **Phase 3A** (MCP server, adapter for one or many flat tables, check command, tests): next
- **Phase 3B** (documents and chunks layout): after 3A

## Works on both machines
Same code everywhere. Only `.env` and `schema.yaml` differ, kept in `~/.kb-gap-plugin/` (or `KB_CONFIG_DIR`).

- **One or many flat tables:** edit `schema.yaml`, run the check command, test
- **Several Postgres databases:** edit `schema.yaml` and `.env`
- **Documents and chunks:** edit `schema.yaml`, once Phase 3B is built
- **Custom joins, triggers or API writes:** extra adapter code
- **Other databases:** a new adapter
- Pending entries and logs stay in the plugin's own tables

All collections must use the same embedding model. It is not "any schema", and it is not yet tested on the office layout.

## Handover
**Office database:** fill in `.env` and `schema.yaml`, run the check, test on their dev database. Never run the mock reset there.

**Back to OpenAI:** export entries to keep, set `EMBEDDING_PROVIDER=openai` and `EMBEDDING_DIM=1536`, reset and seed the mock database only, re-embed, re-tune thresholds and re-test.

Full steps: sections 14 and 15 of `BUILD_PLAN.md`.

## Dates and people
- **30 Dec, evening:** progress check with @dhaya
- **31 Dec:** plugin demo
- **@Abhi:** to share the vector DB sample

## Still open
- Office schema and chunking: how many collections, which layouts, one database or several?
- How a new entry is assigned to a collection
- Where real unanswered questions come from
- Lower-cost approach (cheap classifier with daily batch learning)
- How sources are vetted beyond irs.gov
