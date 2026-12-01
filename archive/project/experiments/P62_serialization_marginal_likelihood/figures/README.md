# C2 yield at fixed exposure

Point estimates are absolute arm differences in the number of training-set-excluded reasonable unique structures per 500 requests, expressed in percentage points. Horizontal segments are 95% request-group percentile bootstrap intervals. Group resampling followed by repeated deduplication can shift the interval center relative to the full-cohort point, so they are plotted independently. One frozen training seed supplies the models.

The upper three rows are the prespecified primary family. TLS is compared with the development-selected simple baseline. Below the divider are the traversal and temperature ablations. The dashed line at three points marks the practical threshold. The release gate also uses the family-adjusted confidence bound and geometric, condition, and reconstruction guardrails.

[Main report](../reports/P62_generation_results.md) · [Machine statistics](../metrics/formal_statistics.json)
