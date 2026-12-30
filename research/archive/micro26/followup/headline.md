> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Verified long-prompt search and weight prefetch on two DGX Sparks

Across eight six-slot launches on December 27, 2026 UTC, CUDA search increased median cold input throughput by **7.88%**. Expert weight prefetch added **2.68%** with that search enabled. Using both reduced median client time to first output from **32.87 to 29.67 seconds**. Every one of the eight matched prompt pairs was faster. The faster kernels come from #318 and #324. This follow-up changes installation safety and documents the interaction.

**Keep both features opt-in.** A repeated control changed some concurrent replies. Plain and speculative decoding also differ on sequential prompts in both settings. The first timed pair has incomplete worker counter coverage. The reverse-order pair confirmed the effect with both active network interfaces monitored on each rank.

## Installation and rollback tests

The original helper could report success after replacing only a subset of the requested files. Preparation also continued after a failed installer. The revised helper requires a nonempty, complete, successful comparison before changing the live cubins. It checks the backups and publishes a recovery manifest first. A failed write can leave a partial install. Preparation stops and the operator can restore the original kernels with `STREAM_SEARCH=0`. The manifest also covers entries that have since disappeared from the AOT index. Newly recompiled Triton files with different digests are left alone.

I tested the helper at `a181c51` in the separate `84df67098562` image on private asset copies on both GPUs. Installation matched all 20,516 single-split and 90,516 multi-split lists on each GPU. Rank 0 measured 77.1 → 23.3 ms and 589.6 → 169.1 ms for the two comparison sets. Rank 1 measured 77.2 → 23.4 ms and 591.2 → 169.5 ms. A second enable left the files unchanged. The six installed cubins and backup digests agreed with the serving experiment. Disabling restored all six files and the original asset checksums on both ranks. The timed integration used an earlier revision of the installer with the same CUDA source. These timing results measure inference with the verified files already installed.

## Cold reads

The primary comparison was A/B/B/A within the eight starts. The measured gain of 10.765% exceeded the 0.516% spread and the interval excluded zero. The independent baseline restarts were within 0.005% of one another. For the fully monitored reverse-order pair, rates were 2,915.77 for A2 and 3,222.65 for B2, a 10.52% gain. The earlier four-start weekly control moved +0.397% in cold input throughput. Its first one-writer pair showed a 0.89% round-time difference and the repeat showed 0.22%. The weekly series uses another image and is excluded here.
