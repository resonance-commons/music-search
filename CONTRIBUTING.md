# Contributing

Contributions and issues are welcome in English or French. This independently versioned component is part of Resonance Commons. Code is AGPL-3.0-or-later; data and weights retain separate licenses.

Use Python 3.12 and uv. Run `uv sync --locked --dev`, `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, `uv run --locked pytest -q`, and `uv build --wheel`. Each repository must build/test without adjacent checkouts.

Own one responsibility; extend the responsible function/type/dependency first. SOLID means clear behavior, substitutable contracts, narrow interfaces and separated I/O/domain logic, not mandatory class hierarchies. Coordinate contract changes, preserve semantic units and namespace/version compatibility, and document migrations. Breaking pre-1.0 public changes need a minor bump.

Use focused branches and PRs; preserve other contributors' work. Explain the problem, final behavior and evidence. Synthetic fixtures are preferred and must be identified as such. Never commit private histories, account exports, authentication material, model weights or audio without redistribution rights.

AI contributors must read AGENTS.md. Disclose substantial AI assistance and verify generated changes. The initial implementation is AI-assisted; published test notes distinguish local verification from GitHub Actions and real-world recommendation quality.
