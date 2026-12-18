# Governance

Resonance Commons builds independently usable, open-source components for music discovery and recommendation. This repository owns version-aware audio-vector similarity search, with its documented versioned public contract. Repository decisions should keep that responsibility clear and permit each component to evolve independently.

## Roles and decisions

The initial maintainer is [@EdwinDayot](https://github.com/EdwinDayot). Contributors can propose issues, review changes, improve documentation, report defects and submit PRs. Maintainers review, merge, manage releases and administer this repository; contribution does not automatically grant repository or organization access.

We seek consensus through public issues and PRs. For ordinary fixes, the PR is sufficient. Discuss substantial architecture, schema, model/data, compatibility or license changes before investing in a large implementation. Record the agreed rationale and relevant evidence in the PR or project documentation. If consensus is blocked, a maintainer makes and explains the decision. No committee or voting process is required for routine work.

Maintainer changes are proposed publicly based on sustained contributions, constructive reviews and ownership of a component. Existing maintainers decide and document the scope of the role; actual access is granted separately with the least privileges needed. Revisit ownership and `CODEOWNERS` when domain maintainers join.

## Review and branch policy

Changes normally arrive through PRs. CI must pass and review conversations must be resolved. Contributors' changes require maintainer review. During the initial single-maintainer period, the maintainer may merge their own PR after checks and a documented self-review. The branch policy therefore does not require an independent approval until a second active reviewer exists; `CODEOWNERS` routes review without creating an impossible self-approval requirement.

`main` should reject force-pushes and deletion, require a PR, passing baseline checks, resolved conversations and linear history. PRs are squash-merged. Emergency administrative bypasses are exceptional and should be explained in a follow-up PR or issue, without disclosing vulnerability details publicly.

Each repository owns its releases. Maintainers tag validated versions, document changes and migration instructions, and verify artifact/model/data licenses. CI does not publish packages automatically. A cross-repository change needs linked work and a compatible rollout rather than a shared release lockstep.

## Conduct and security

Follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). Report vulnerabilities privately through [SECURITY.md](SECURITY.md); ordinary feature discussions remain public. Do not use issues or PRs to expose private recordings, credentials or personal listening data.

## License direction

This repository's code is AGPL-3.0-or-later, the chosen project code license. Different components may have their own compatible open-source licenses; verify interoperability rather than assuming a single license covers everything. The optional non-commercial MTG weights in audio-analysis do not satisfy the goal of fully open-source models. Track any replacement with explicit provenance, licensing and evaluation evidence.
