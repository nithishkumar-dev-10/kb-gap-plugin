# Rules for Coding Agents

- One phase at a time: follow docs/BUILD_PLAN.md in order and do not start the next phase until the current one is verified.
- Simple readable Python: prefer clear, straightforward code over clever abstractions.
- No secrets in code: keep credentials in `.env` (ignored by Git) and placeholders in `.env.example`.
- Ask before adding features: do not add anything beyond the current phase without checking first.
- Verify before committing: run the phase checks yourself before committing.
