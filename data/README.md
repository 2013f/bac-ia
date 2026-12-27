# Data management

This directory contains data-pipeline metadata and manifests. Raw, interim,
and processed corpus payloads are local artifacts and are excluded from Git.
Do not place training data in the source tree.

Every source must be entered in `sources/registry.json` with a version,
retrieval date, source URL, exact license identifier and URL, and attribution
requirements before records from that source can be accepted. This registry
does not assert that any source or license is approved for model training.
`sources/license_registry.json` is intentionally empty: an empty registry
rejects every real record until a human adds a license entry with a review
status, reference, reviewer, and date. A syntactically valid URL alone never
approves a license. For record-scoped licenses, each record's license ID,
license URL, and attribution are checked against this same catalog.
Set `license_scope` to `record` for sources whose license varies by record;
each record must then provide its own license URL and attribution fields.

Processed records retain their original text, cleaned text, language decision,
and source/license provenance. Manifests record input and output SHA-256 hashes
and split/language/token counts. Unknown Arabic register is kept explicitly as
`uncertain` for review; Unicode script detection is not a fusha classifier.

The configured target is 40% Arabic, 30% English, and 30% French by token
count. Splitting is 95% train and 5% validation by connected duplicate groups,
using a fixed seed. Whole-record token balancing may produce small deviations;
the observed token counts belong in the manifest.
