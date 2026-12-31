What one exchange between two Sparks costs, from every measurement found (nobody has timed this engine's own decode exchanges).

| Where | Size a rank | us | What was timed |
|---|---|---|---|
| engine `docs/roce-gather.md:18` | 4 / 8 / 32 / 64 KiB | 10.4 / 11.6 / 17.4 / 17.4 | two GB10s, one cable, 2,000 calls back to back - with `roce_gather.cu`, the GLM path, not the kernel DSV4.1 launches |
| engine `CHANGELOG.md:5290` | 8 KiB | 10.7 (NCCL 26.3) | `fabric/tp` RoCE, the transport DSV4.1 uses (`fabric/tp/mailbox_ce.cuh:357`), three GB10s in a ring |
| jayleaton `docs/campaign/G14a-RESULTS.md` section 3 | 10 KiB | stage 1.9 + one way 5.7 + copy 5.1 = 12.7; 1.7 + 5.1 + 3.9 = 10.7 with no prefetch beside | trace ring in the kernel, both ranks, 1-row windows of this model, an ancestor of this engine |
| jayleaton `G9-RESULTS.md` section 1 | 10 KiB | 1.72 ms for 83 = 20.7: transfer 7.5 + wait for the other rank 13.3 | nsys on both ranks, two months older build |
| same, 1 to 6 rows | 10 to 60 KiB | transfer 0.62 to 0.68 ms for 83 | more rows hardly matter |
| christopherowen `TODO.md` item 11 | 10 / 60 KiB | 16 to 19 / 29 | another engine's one-shot all-reduce, four Sparks |
| old studies here (`tp2/...`, `...`) | 10 KiB | 20 to 45 | assumed, not measured |

How the wait works (G14a): both ranks do the same work (busy 38.89 / 38.87 ms, G9), so neither is the slow one. The rank that arrives
last leaves first; the other gets its data one way later, arrives last at the next exchange, and so on. The critical path therefore
pays stage + one way + copy at every exchange: 10.7 to 12.7 us. The model uses 12 and shows 8, 20 and 30.

What more exchanges add on top: with S segments of equal random jitter the total wait grows like sqrt(S): 85 -> 125 exchanges is
x1.21 of 1.1 to 1.4 ms = +0.23 to 0.29 ms (C from G9, if today's engine jitters like that build), or 6 to 7 us an added exchange.
So 12 us is the price of the transfer alone and 20 us a fair price with jitter.

The link itself: 196 Gb/s with both devices, 109 Gb/s with one (M, `2026-12-22_repo_review_and_experiment_plan.md:422`) = 24.5 GB/s.
The two devices are the two PCIe Gen5 x4 links of one network chip, and each link carries about 100 Gb/s. So one cable already
fills both links, and a second cable adds a port but no lanes.
  https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html ("connects to the SoC through two independent PCIe Gen 5 x4 links")
  https://www.servethehome.com/the-nvidia-gb10-connectx-7-200gbe-networking-is-really-different (160-198 Gb/s out of two ports)
  https://gpuwerk.com/blog/dgx-spark-cluster-slow-link (109 to 112 a half, 184.6 both; "a second cable ... does not increase performance")
`roce_guard.zig:12` ("dual-rail 400 Gbps") and an earlier TP2 report (50 GB/s) are wrong by a factor of two.
