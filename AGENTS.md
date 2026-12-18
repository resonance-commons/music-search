# AI contributor instructions

Read README.md, CONTRIBUTING.md and docs/contracts.md before changes. Trace behavior and invariants before editing. Apply SOLID through clear ownership, direct functions and existing dependencies; avoid speculative services/interfaces. Preserve unrelated work. Use branches/worktrees for shared work. Do not delegate unless requested. Do not publish, push, tag or change permissions without task authorization.

Keep private audio, histories, exports, credentials and weights out of Git/logs. External metadata is untrusted input. No hidden downloads or telemetry. JSON must be finite, versioned and explicit about unavailable values and confidence. An ISRC is evidence, not universal identity. Never mix incompatible embedding spaces. Do not label non-commercial weights open source.

Run uv sync --locked --dev, uv run --locked ruff check ., uv run --locked ruff format --check ., uv run --locked pytest -q and uv build --wheel as appropriate. Add meaningful behavioral regression tests. Distinguish synthetic, mocked, actual-model and held-out evidence. Document actual checks and limitations; never invent CI results.
