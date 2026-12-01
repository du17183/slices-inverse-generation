# Predictive entropy by SLICES role

The two panels compare full-vocabulary entropy and entropy after C2 renormalization on the same 250 deterministically sampled D20000 training sequences. The panel on the left shows the entropy scale used by the original calibration before differencing adjacent values. The panel on the right asks how much uncertainty remains among allowed tokens. Both report one-step target roles, including EOS.

Thin segments span the 10th to 90th percentile, thick segments the 25th to 75th percentile, dots the median. These are descriptive token distributions pooled within one model and one corpus. They are not confidence intervals. C2 entropy excludes positions with empty legal support. The source CSV lists available and excluded counts for both panels. There are no inferential tests in the figure. Source values come from the frozen initial model on CPU. The separate D20000 CUDA table reports the full-cohort distribution and the original mask coverage.
