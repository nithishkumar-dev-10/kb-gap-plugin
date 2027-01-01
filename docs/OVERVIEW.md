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
- **Database:** Postgres with pgvector, no separate vector database. Mock 4-table schema for now; their collections have different schemas
- **Storage:** `KnowledgeStore` adapter; each collection's search and insert SQL is set in `schema.yaml`
- **Similarity:** cosine
- **Embeddings:** now local Ollama `nomic-embed-text` (768), since OpenAI returned `429` (no credits). Target: OpenAI `text-embedding-3-small` (1536)
- **Models:** Claude on @dhaya's account; OpenCode with a free model while developing
- **Scores:** 0.85+ auto-add, 0.60 to 0.85 review, below 0.60 reject
- **Human approval:** crucial entries only (amounts, limits, penalties, conflicts)
- **Deadlines:** left to the team's existing IRS scan and Slack alerts

## Progress
- **Phase 0** (skeleton, Docker pgvector): done
- **Phase 1** (schema, config, embeddings, reset and seed): done
- **Phase 2** (decision rules in `server/rules.py`, including the §6 collection rule): done
- **Phase 3** (MCP server, configurable `schema.yaml`, `kb_gap` tables, check command, tests): done offline; `check` and `check --write-test` still to run against a live pgvector DB

## Working with their database
Same code everywhere. Only `.env` and `schema.yaml` differ, kept in `~/.kb-gap-plugin/` (or `KB_CONFIG_DIR`).

For each data collection, add one block to `schema.yaml`: name, description, search SQL and insert SQL. Then run the check command and the write test on a dev database.

- **YAML only:** different names, documents and chunks (one chunk per entry), required fixed values
- **Extra code:** splitting text into many chunks, calculated values, saving through an API
- **Not supported yet:** databases without Postgres and pgvector
- Pending entries, gaps, pages and logs go in the plugin's own `kb_gap` schema

It is not "any schema". Each collection is confirmed only after testing.

## Handover
**Their database:** fill in `.env` and `schema.yaml`, create the `kb_gap` tables, run both checks, confirm the chatbot finds a test entry. Never run the mock reset there.

**Embeddings:** use OpenAI `text-embedding-3-small` (1536) there and re-tune thresholds.

Full steps: sections 5 and 14 of `BUILD_PLAN.md`.

## Dates and people
- **30 Dec, evening:** progress check with @dhaya
- **31 Dec:** plugin demo
- **@Abhi:** to share the vector DB sample

## Still open
- Schema, purpose and chunking of each collection (the team will send it)
- Permission to create the `kb_gap` schema
- Where real unanswered questions come from
- Lower-cost approach (cheap classifier with daily batch learning)
- How sources are vetted beyond irs.gov
