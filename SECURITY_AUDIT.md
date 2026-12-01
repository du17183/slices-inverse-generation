# Public export security audit

The public export starts with a clean Git history. It contains separately staged, sanitized copies of eligible project artifacts. The original project, prompt attachments and research freeze remain the archival sources. Public manifests use logical names and staged SHA256 values.

The release gate scans all proposed text files, file names, archived data summaries and every reachable Git blob. It checks common GitHub, cloud, model-hub and API token signatures, private-key armor, password literals, embedded URL credentials, authorization headers, private IPs, host aliases, GPU identifiers and deployment paths. Binary release members are separately allowlisted and checked with member SHA256. The review covers these signatures and the enumerated assets. It has the normal limits of a pattern-based secret scan.

The source inventory identifies raw environments, caches, full logs, private or unresolved assets, raw checkpoint payloads and upstream trees that were omitted or referenced by provenance. Task messages recovered from the accessible work context are separately identified. The export publishes no raw conversation rolls, system instructions, authentication files or nested Git histories.

The approved visible account is `du17183`. Git tree and Release verification are independently carried out after uploading. The published [license audit](LICENSE_AUDIT.md), [asset manifest](manifests/PUBLIC_ASSET_INVENTORY.csv) and [release guide](docs/reproducibility.md) document the public boundary.
