# License and publication audit

Checked on 2026-12-01. The public release covers user-authorized research source, records, and verified project-generated artifacts. The repository does not choose a blanket software or data license.

| Asset group | Evidence and treatment |
| --- | --- |
| MatterGPT and SLICES source | See the pinned commits and LGPL 2.1 license texts in [UPSTREAMS](manifests/UPSTREAMS.csv). Stage adapters are preserved, including source attribution where present. Full third-party checkout payloads are recovered from their upstream repositories. |
| SLICES-PLUS and MatGPT | Pinned upstream and local component license copies retained. MatGPT contains an MIT license. |
| Mamba CPU adapter | The copied adapter in P57 retains the original component license. |
| P115 MLE weights | Local training lineage, SHA256 and CPU weights-only deserialization were verified for all three seeds. The P93 run warm-starts from a P17 checkpoint tied to the v4.0.2 development dataset. Code licenses and dataset landing pages do not establish the redistribution contract for these exact derived checkpoints. See [CHECKPOINT_INDEX](manifests/CHECKPOINT_INDEX.csv) for all three sizes, hashes and recovery guidance. |
| Generated P115 CIFs | Existing P113/P115 output is tied to candidate IDs and hashes. Only generated candidate CIFs in the frozen allowlist are copied. They contain project-generated geometry with a pymatgen header. The corpus/reference CIFs remain separate. |
| P115 numeric replay | Includes frozen candidate scores, E3 labels, distance matrices and computed outcome indicators used in the published selection replay. Corpus coordinates, training sequences, weight tensors and raw model outputs are outside that bundle. |
| Author datasets | [MatterGPT Zenodo v1](https://zenodo.org/records/16879675) displays CC BY 4.0. The exact local development corpus and individual backend assets have distinct provenance. Links and hashes are recorded instead of mirroring the original archives. |
| Figures | The P109 panel is a project-generated plot from the archived plot code and trajectory audit. Paper figures and unreviewed image binaries are indexed separately. |
| Backend checkpoints and copied articles | NequIP/ALIGNN/evaluator binaries, downloaded paper material, and raw logs are withheld unless file-specific permission and sanitization are established. |

See [third-party notices](third_party/NOTICE.md) and [restricted assets](manifests/RESTRICTED_ASSETS_INDEX.csv). The public archive may be read and verified under applicable terms. Existing copyright and component license notices remain associated with their sources.
