> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

## Cached writers

No clear improvement in sustained decode or accepted yield was established. Median first output for a single writer after a cached prefix was 28.7 ms earlier. The four cold response hashes and all three one-writer hashes were stable across all eight starts. Every one-writer group took 254 rounds and accepted 319 of 495 draft tokens. For sampled concurrent writers, 3/6 two-writer and 0/12 four-writer hashes stayed identical across all starts. Arrival order, output differences and shared scheduler state complicate these comparisons. The last column resamples whole batches within each selected restart. It is a sensitivity check.
