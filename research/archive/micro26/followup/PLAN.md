> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Four-setting prefill follow-up, 27 December 2026

Use the same two Sparks, six slots and [measurement gates](../overnight/PLAN.md) as the screening run. The new sample uses salt `factor27-cold4`. Keep the original screen separate. The isolated window began at 14:51:04 UTC after repeated idle checks. Its automatic cutoff is 16:23:53 UTC, followed by service restoration. Correctness tests with plain decoding precede all throughput measurements.

## Primary question

Does streamed nearest-neighbor search plus prefetching routed expert weights improve the baseline cold read rate? Take medians of uncached prompt tokens divided by client time to first output. W1 uses four cold prompts per launch at nominal 100k context, then three repetitions each at 1, 2 and 4 writers, requesting 192 output tokens. Use two independent launches per cell. Run order is A B S H H S B A. A uses the original search and GM_AHEAD=0. B uses both changes. S uses only streamed search. H uses only GM_AHEAD=1. Use a single image, separate checked search asset roots, the same fixed six-slot calibration on each rank and identical precision flags. Timed launches use DRAFTS=1.

* Evaluate A/B/B/A first. Require the observed improvement to exceed the larger absolute within-setting restart difference and the 95% interval from the existing hierarchical bootstrap to exclude zero. Resample starts then their requests, 4,000 replicates with seed 1. Show the per-start values and sample counts. Only two starts per cell limit inference.
* Use the nested A/S/S/A and A/H/H/A comparisons to attribute the result. Report both incremental effects with the other switch enabled. Treat the ratio B×A/(S×H) as an exploratory interaction. Do not add percentage savings or count the screen as another replicate.
* Inspect one-, two- and four-writer throughput, round time, draft yield, response hashes, memory, hardware state, clocks, fabric, pressure, cold cache counters, shutdown and unexpected traffic. Check validation, tool and needle results and all exact cases for A and B with both drafting modes. Check D1 output for each single change and repeat A and B. Keep hardware and correctness failures visible. Do not drop unfavorable runs. A timing report with unresolved parity can be a draft only. Nothing in this campaign changes service defaults.
* Separate diagnostic tests have no serving performance threshold. Compare 32- and 64-member expert pass caps using generated inputs on each device. Trace the latency of short uncached suffixes across all residues modulo 16 at a longer cached prefix. The time limit may defer these diagnostics.

See job descriptions, controller, per-start runner and watchdog.
