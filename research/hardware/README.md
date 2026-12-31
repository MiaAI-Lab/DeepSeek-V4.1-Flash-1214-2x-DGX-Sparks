# The hardware: two DGX Sparks (GB10)

What we know about the machine itself: layout, speeds, delays, how it fails, and what misleads you when you measure. From one pair of Sparks, driver 580.159.03, kernel 6.17.0-1018-nvidia. Add your own values, above all if they differ: [rules](../AGENTS.md).

**How sure is it?** **V** read from the system on 30 December 2026. **M** measured by us earlier. **P** published by others, not checked. The [archive](../archive/README.md) has the notes behind M.

## CPU

20 cores in two groups. **The numbering is not "small cores first":**

| CPUs | Core | Top clock | L2 each | L3 of the group |
|---|---|---|---|---|
| 0 to 4 | Cortex-A725 | 2.81 GHz | 512 KiB | 8 MiB, shared by 0 to 9 |
| 5 to 9 | Cortex-X925 | 3.90 GHz | 2 MiB | the same 8 MiB |
| 10 to 14 | Cortex-A725 | 2.81 GHz | 512 KiB | 16 MiB, shared by 10 to 19 |
| 15 to 19 | Cortex-X925 | 3.90 GHz | 2 MiB | the same 16 MiB |

All **V**. One NUMA node, one thread per core, 4 KiB pages.

- **Put threads that others wait for on 5 to 9 or 15 to 19.** The engine's network thread uses CPU 15 (M).
- **Threads inherit their parent's CPU binding.** The engine thread was bound to one CPU, so a reader it started later had to share it. Moving that reader saved about 0.6 ms of a 38 ms round (M, [#368](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/368)).
- **CPU 19 also handled many NVMe and network interrupts** on our pair (M, 20 December). Look at `/proc/interrupts` before you bind something there.
- The CPU reads memory far more slowly than the GPU: 7.6 GB/s against 161 to 166 in one published test (P). Do not move work that reads a lot to the CPU.

## GPU

| | Value | |
|---|---|---|
| Cores | 48 SMs, architecture `sm_121` | M |
| Per SM | 1,536 threads, 65,536 registers, 101,376 bytes of shared memory for one block | M |
| L2 cache | 24 MB | M |
| Clock | 3,003 MHz allowed (V). Ours are capped at 2,400 and run at 2,360 to 2,390 under load (M) | |
| Power, GPU only | 11 to 12 W idle, 45 to 59 W while writing | M |
| Smallest part when you split the GPU | 8 SMs, in steps of 8 | M |

- **For writing, memory is the limit and not the cores:** a round took 35.0 ms on 32 SMs and 33.5 on all 48 (M).
- **Both Sparks must run at the same clock.** Each waits for the other several times per layer, so the slower one sets the speed.

## Memory

128 GB of LPDDR5X, shared by CPU and GPU. Linux shows 121.6 GiB (V).

| Read or write | GB/s | |
|---|---:|---|
| On paper | 273 | P |
| Reading one large block | 240 to 253 | M |
| Reading scattered weights | 231 to 236 | M |
| Copying a large block, both directions counted | 222 to 224 | M |
| Past the caches: read / write | 166 / 116 | M |
| From L2, repeated reads | 1,440 to 2,200 | M |
| Reading while a prefetch runs beside it | 13 to 30% less | M |

- **Plan with 231 to 236, never with 273.**
- **A prefetch does not make the bus faster.** It helps only by filling moments when the bus is free. How much and how early you prefetch decides: the wrong size costs 0.3 ms a round, the right one saved 0.9 (M, [findings](../decode-speed/FINDINGS.md)).

## Starting work on the GPU

| | Time | |
|---|---:|---|
| An empty kernel inside a CUDA graph | 0.46 us | M |
| The same with large grids | 0.5 to 7.2 us | M |
| Starting the main graph of a round, about 910 kernels, on the CPU | 0.95 ms | M |
| All gaps between the kernels of a round | 0.03 ms | M |

Fusing two tiny kernels saves about half a microsecond and nothing more. More in the [kernel guide](../archive/recipe-1017/gb10-hardware-performance-guide.md).

## Network between the Sparks

- **One ConnectX-7 chip, connected by two separate PCIe Gen5 x4 links.** So one cable shows up as **two** active devices, on ours `rocep1s0f0` and `roceP2p1s0f0`, each reported as 200 Gb/s (V).
- **Together they reach 196 Gb/s, one alone 109** (M). Use both.
- **A second cable adds nothing.** The first one already fills both PCIe links.
- **One small exchange costs about 12 us**, 10 to 60 KiB hardly differ (M and P, [table](../decode-speed/reports/link/exchange.md)). In 12 us a Spark reads 2.8 MB from memory. So send small results, never weights.
- **Most of the waiting is for the other Spark, not for the wire.** In a trace `tp_roce` took 2.2 to 2.8 ms a round, 1.2 of it for the exchange itself (M).
- **Do not hardcode ports.** Our cable sits in port 1 of one Spark and port 2 of the other, so the device names differ.

## SSD

1 TB, PCIe Gen4 x4 (V), a Phison E27T controller without its own memory (M).

- Healthy: 4.2 to 4.9 GB/s when writing for a long time (M).
- **After the disk had been completely full: 35 to 150 MB/s** (M). See below.

## How it fails

| What you see | Cause | What helps |
|---|---|---|
| Saving is 30 to 130 times slower, small requests take up to 9 s | The SSD was full and has no trimmed blocks left | Free at least 50 to 100 GiB, then `sudo fstrim -v /` on both. It took under a minute and restored full speed (M) |
| The disk fills although the cache has a limit | Session folders of older images stay behind after an upgrade | Remove folders of versions you no longer run (M) |
| The Spark stops answering, only the power switch helps | The GPU took all shared memory. There is no clean "out of memory" error | Keep a reserve and a watchdog that stops the server first, such as `scripts/memguard.sh` (M, once) |
| The server is killed during a large file copy | The copy fills the page cache and free memory drops below the watchdog's limit | Stop the server first, or copy with direct I/O (M) |
| `nvidia-smi` shows about 96% at 12 to 20 W, nothing is produced, `/health` is fine | The memory driver hangs after pages of the server were swapped out | Kill the containers and empty the swap. This needed no reboot. Seen with vLLM on four Sparks (P, [GLM recipe](https://github.com/MiaAI-Lab/GLM-5.3-Flash-2x-DGX-Sparks/blob/main/docs/uvm-livelock-gb10.md)) |
| Both Sparks hang, no error | They run different steps: another setting, or one left early after an error | Same settings on both. Every error must be agreed on by both (M, [#341](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/341)) |
| Results differ now and then, only in a test program | `cuMemcpyHtoD` of up to 64 KiB can still be running when a kernel on another stream starts | Copy with `cuMemcpyHtoDAsync` on the kernel's own stream and wait for it (M) |
| `/health` shows a prompt speed of 0 while power is high | One long prompt is being read. The value is set only when it ends | Nothing is broken, wait (M) |

## What misleads you when measuring

- **`nvidia-smi` shows `[N/A]`** for total memory, memory clock and power limit. Use `MemAvailable` in `/proc/meminfo`. Memory use in percent stays at 0 even at 253 GB/s (M).
- **There is no counter for DRAM traffic.** L2 read misses times 32 bytes came within 0.003% of the real value for a plain read (M).
- **`nsys` 2026.3.1 records the kernels inside CUDA graphs** when asked for each node (M). An older note says it does not attach to this engine; that is out of date.
- **`ncu` needs root**, and it repeats kernels, so its times are not comparable (M).
- **Two starts of the same build differ.** How much, and what to do about it, is in [TESTING.md](../decode-speed/TESTING.md).
- **Write down the state of the machine** with each result: driver, firmware, clocks, free disk space, last trim. The [benchmark registry](../archive/BENCHMARK_REGISTRY.md) has a script that collects it without serial numbers.

## Where our notes disagree

| Older notes say | Better |
|---|---|
| Two network cards, "dual 400 GbE", 50 GB/s | One chip, 196 Gb/s in all, 24.5 GB/s |
| 102,400 bytes of shared memory per SM | One block can use 101,376 |
| Kernels are built for `sm_121` | A later note found all 153 Triton kernels of this recipe built for `sm_121a`, where some FP4 instructions are 10 to 15% faster instead of slower. Check your build |
| About 90 GB/s for reads under load (published by others) | Our kernels reach 221 to 242 GB/s while serving |

## Not known

- How fast each kind of CPU core reads memory while the GPU is busy.
- Whether a lower GPU clock saves energy while writing, see [IDEAS.md](../decode-speed/IDEAS.md#6-future-follow-ups).
- Whether moving interrupts away from the busy cores helps.
- How other Sparks behave: other SSDs, firmware and drivers.
