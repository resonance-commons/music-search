# Security policy

## Report privately

Use [GitHub's private vulnerability reporting](https://github.com/resonance-commons/music-search/security/advisories/new) for suspected vulnerabilities. **Do not disclose an unpatched vulnerability, exploit, credential, private recording or personal data in a public issue.** If the private form is unavailable, follow [GitHub's private reporting guidance](https://docs.github.com/en/code-security/security-advisories/working-with-repository-security-advisories/privately-reporting-a-security-vulnerability) rather than posting exploit details publicly.

Include the affected version/commit, platform, relevant configuration, impact and the smallest safe reproduction you can share. Prefer synthetic examples. Never include unrelated personal audio or real secrets. Reports are handled by the repository maintainer on a best-effort basis; this project does not promise a response deadline or a paid bug bounty.

## Supported versions and boundaries

Before the first tagged release, report against current `main`. After releases begin, fixes target the latest release and `main`; backports to older versions are not guaranteed. Committed dependency locks and documented contracts identify the tested stack, not an assurance that every upstream version is supported.

External JSON, metadata, file paths and model declarations are untrusted inputs. Validate schemas, finite values, embedding namespaces, output publication and private-data boundaries. A checksum identifies a pinned artifact; it does not certify upstream safety or license ownership.

See the README for this component's specific runtime boundaries. Local applications bind to loopback by default; local files and explicit configured credentials stay private. These initial components are not an authenticated multi-user hosting platform. Network-facing deployment needs its own authentication, isolation, quotas and data-retention design.
