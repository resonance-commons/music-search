# Resonance Commons interoperability contract, initial version 1.0.0

Version 0.2.0 preserves the SQLite format and exact-query contract. `NativeIndex` adds explicitly identified FAISS float32 shortlisting with float64 rescoring; approximate retrieval does not guarantee global float64 neighbor order. Native filters enforce exclusions/availability before and after the C++ search. Exact fallbacks and native provenance are additive `retrieval` metadata within the 1.x envelope. See [native search contract and migration](native-search.md) and [historical exact-search evidence](performance.md).

This is the agreed work packet. Each repository must document and own the subset it consumes; no sibling imports or required adjacent checkouts. Exchange JSON artifacts or invoke installed CLIs, not private Python modules. All JSON rejects NaN/Infinity and duplicate/corrupt relevant values. Unknown optional fields are tolerated. Missing is null, never invented zero. Python >=3.12. All code AGPL-3.0-or-later; model/data licenses separate. All fixtures generated/synthetic, no private library/audio/accounts copied from the experiment.

## Provider observation
{"schema_version":"1.0.0","provider":"spotify","provider_id":"opaque","title":"Synthetic track","artists":["Synthetic artist"],"album":null,"duration_seconds":180.0,"isrc":null,"version":null,"available":true}
provider_id is opaque, provider has safe name. ISRC is supporting evidence, not a universal primary key. Version conflicts (live/remix/remixer/edit/acoustic/demo etc.) cannot be silently merged. Metadata inference must be labeled with evidence, not numeric probability.

## Collection
{"schema_version":"1.0.0","provider":"spotify","collection_id":"opaque","name":"Synthetic collection","expected_count":1,"items":[{"position":1,"track":OBSERVATION_OR_NULL}]}
Positions are 1-based. Null entries preserved; expected_count discrepancy reported, not success. Qobuz imports and Spotify CSV imports must preserve memberships. APIs read-only, explicit tokens/config only; no private credentials/session extraction in public components. No platform audio access is promised when its API does not authorize it.

## Enriched recording (catalog produces identity; pipeline enriches features/embedding)
{"schema_version":"1.0.0","recording_id":"rec:stable-id","title":"Synthetic track","artists":["Synthetic artist"],"album":null,"duration_seconds":180.0,"available":true,"genres":[],"provider_ids":{"qobuz":["123"]},"embedding":{"space_id":"synthetic:v1","dimensions":3,"values":[1,0,0]},"features":{"tempo_bpm":120},"analysis_provenance":{}}
recording_id is stable and opaque, never derived from ISRC alone. Multiple editions/providers may share a recording_id only via documented linking decisions. Optional recording_group_id enables evaluation grouping of known duplicates. An index/profile/run uses exactly one space_id and dimension; namespace includes model hash, preprocessing and aggregation, never just dimension. Zero/nonfinite/wrong-dimension vectors rejected. Normalization may be performed explicitly by search/profile owners. available=null is unknown, not confirmed playable. Runtime artifacts/histories stay private.

## Feedback
{"schema_version":"1.0.0","recording_id":"rec:id","event":"like","occurred_at":"2026-01-01T12:00:00Z","context":null}
Events: like, dislike, play, skip, impression, playlist_add, not_now. not_now is neutral and not a dislike. Optional listened_seconds, duration_seconds. Each event may have event_id for idempotency. Explicit likes stronger than passive membership; homepage suggestions do NOT become taste signals. Skip without playback context is not a dislike. Profiles must support as_of cutoff; future events excluded.

## Taste profile
{"schema_version":"1.0.0","space_id":"synthetic:v1","dimensions":3,"as_of":"2026-01-02T00:00:00Z","positive_centroids":[{"values":[1,0,0],"weight":1}],"negative_centroids":[],"seen_recording_ids":[],"excluded_recording_ids":[],"seed_recording_ids":["rec:id"]}
Zero/nonfinite centroids rejected. Other additive evidence/context fields allowed. No opaque pretrained personal model is necessary for the baseline.

## Search results
{"schema_version":"1.0.0","space_id":"synthetic:v1","dimensions":3,"results":[{"recording_id":"rec:id","similarity":0.9,"recording":ENRICHED_RECORDING}]}
Cosine similarity is not a probability. Stable tie order by recording_id. Exclusions, availability and namespaces enforced. Public functions can return Python lists but CLI emits this envelope.

## Recommendation result
{"schema_version":"1.0.0","space_id":"synthetic:v1","dimensions":3,"recommendations":[{"recording_id":"rec:id","rank":1,"score":0.8,"reasons":[{"code":"positive_similarity","value":0.9}],"recording":ENRICHED_RECORDING}]}
Engine consumes profile JSON plus candidate recordings (plain recording array or search-result envelope). Must exclude explicit dislikes/seeds/unavailable items and deduplicate recording IDs; document unknown availability policy. Diversity uses vectors/artist identity with deterministic ranking. Scores and reason contributions not probabilities. top_k default20. Pure package API recommend(profile,candidates,*,top_k=20,...). CLI: recommendation-engine recommend --profile PROFILE.json --candidates CANDIDATES.json --output RECOMMENDATIONS.json.

## Initial CLI integration commitments
music-catalog normalize/match/import/export may use own explicit subcommands; document them.
source-connectors spotify-csv INPUT --collection-id ID --name NAME --output FILE; qobuz-json INPUT --output FILE; clients optional.
library-pipeline imports collections/catalog and audio-analysis JSON 1.1.0 artifacts; owns analysis adaptation, job state/cache and retries. Document explicit CLI; no hard-coded executable from metadata or shell=True.
music-search build --input RECORDINGS.json --database INDEX.sqlite; music-search query --database INDEX.sqlite --vector VECTOR.json --top-k 20 --output RESULTS.json (VECTOR is embedding object).
taste-profile build --events EVENTS.jsonl --recordings RECORDINGS.json --as-of ISO --output PROFILE.json (recordings array or envelope documented).
recommendation-evaluation can consume per-user ranked/heldout arrays and event splits. Provide temporal holdout, duplicate-group protection, baselines, metrics. Never claim synthetic smoke tests validate user taste quality.
music-explorer serve --catalog RECORDINGS.json --recommendations RECOMMENDATIONS.json --feedback FEEDBACK.jsonl; localhost only. Recommendation API can optionally delegate to installed recommendation-engine using argument arrays with explicit configured file paths; never shell/request-supplied executables. No required sibling checkout. Synthetic demo must work without third-party accounts, copyrighted audio, downloads or restricted weights.
music-models must supply an open, explicitly hand-designed DSP embedding baseline from audio-analysis signal descriptors, not pretend trained/neural performance. Also license-aware model manifests/integrity checks; no NC weights distributed or renamed open source.
