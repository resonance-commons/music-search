# Security policy

## Report privately

Use [GitHub's private vulnerability reporting](https://github.com/resonance-commons/music-search/security/advisories/new) for suspected vulnerabilities. **Do not disclose an unpatched vulnerability, exploit, credential, private recording or personal data in a public issue.** If the private form is unavailable, follow [GitHub's private reporting guidance](https://docs.github.com/en/code-security/security-advisories/working-with-repository-security-advisories/privately-reporting-a-security-vulnerability) rather than posting exploit details publicly.

Include the affected version/commit, platform, relevant configuration, impact and the smallest safe reproduction you can share. Prefer synthetic audio. Never include unrelated personal audio or real secrets. Reports are handled by the repository maintainer on a best-effort basis; this project does not promise a response deadline or a paid bug bounty.

## Supported versions and boundaries

Before the first tagged release, report against current `main`. After releases begin, fixes target the latest release and `main`; backports to older versions are not guaranteed. The pinned dependencies/model manifest identify the tested stack, not an assurance that every upstream version is supported.

Audio files and metadata are untrusted input. Important boundaries include FFmpeg protocol/format restrictions, resource limits, finite decoded samples, explicit verified model downloads, offline inference and atomic no-overwrite output. A checksum verifies the identity of a pinned artifact; it does not certify that upstream code or a model is safe. Keep system FFmpeg and dependencies maintained and report relevant upstream problems as well.

This is a local analyzer, not a network service or sandbox for hostile files. Do not expose it as a multi-user upload endpoint without designing authentication, isolation, quotas and failure handling for that deployment. Adding such a service is outside the current component's responsibility.
