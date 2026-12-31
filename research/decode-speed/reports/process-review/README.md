> **Review of the process, the patches and the test plan.** Written by an AI agent on 27 December 2026 and published with only paths and names changed. First pass, 27 December 2026. Paths that start with S/ or W/ are local test scripts that are not published; the lessons are in ../../TESTING.md. All script bugs in section 1 except item 4 were fixed before any test ran.
>
> [Overview](../../README.md) · [All ideas](../../IDEAS.md) · Notes named `docs/research/...` or `[unpublished notes]` are not part of this folder.

# Independent review, 27 December 2026 (state at about 17:15 PST)

**How this was done.** I read the campaign scripts myself. Four read-only sub-reviews read the patches, the caching reports and the search for other places. I then checked the claims marked ✔ in the code; the rest are theirs. Nothing was built or run on a GPU.

**Paths.**
- `S/` = `W/sparks/run/`
- `D/` = `zig/src/families/deepseek_v41/`, in the builder's tree named in the row, otherwise the baseline

**In short**
- Do not start the queue yet. The #344 exactness gate cannot pass, and most other exactness gates fail on an unchanged engine.
- A second campaign in the same folder can leave production down.
- `ENGRAM_X8=1` is the only proven gain for one writer. With it and the simulated EMC gain, I compute 67.7 tokens/s, not 70.

## 1. Fix before anything runs on the Sparks

| # | Severity | Where | What happens | Smallest fix |
|---|---|---|---|---|
| 1 | High | `S/validation-344/check344.py:58` with `S/leg344.sh:16` ✔ | The 23/23 check requires equal `meta.model`. Both references say `DeepSeek-V4.1-Flash-1214`; the leg exports `…-DERISKED`. Jobs 100 and 105 fail even with perfect output, and the plan then blocks #341 and #344. | Drop `model` from that key list. The references' health record shows the same served model, and prompt hashes match. |
| 2 | High | `S/campaign.sh:10` ✔ | It checks `owned` and `watching`, but not `restored`. With an old `state/restored`, production is stopped, every leg exits, `S/restore.sh:7` exits without restoring, and `S/watch.sh:8` ends at once. **Production stays down.** | Also refuse to start when `state/restored` or `state/finish` exists. |
| 3 | High | `S/leg.sh:58`, `S/leg.sh:60`, `S/leg.sh:62`, `S/leg344.sh:40` ✔ | `exact.py compare` counts all 39 cases plus the self-checks inside both files. `old-base-d0.json` has 5 failed self-checks, and both #344 references have 4. So job 205's `old` and #344's `compare` **can never pass**. The `same-*` gates are close to random: repeating the control matched 29/39 (measured, `followup/RESULTS.md`). | Gate on the 23 sequential cases. Report burst and solo cases separately. |
| 4 | High | `zig/src/sessions/store.zig:382` in the baseline ✔ | The recipe carries the old `0152`. A rank with an error outside `diskFault` returns before the vote on line 383, and the other rank waits. The p27 image has this, and so will any 07xx image built from `W/sparks/recipe`. | Put the `r341`/`r344` version into the recipe before the next image. |
| 5 | Medium | `S/leg.sh:70` ✔ | No gate checks that decode arms give the same text. X8 and `L2PF_X_MB=9` must be token-identical to `dctl`. In all earlier legs, equal prompts gave identical tokens and round counts across restarts (measured, receipts). | Compare the 50 `token_sha` values and round counts with job 310. Any difference is a failure. |
| 6 | Medium | `S/leg.sh:31`, `S/trace.py:82` ✔ | I found no evidence that `nsys` is in the image, and `dry.sh` never tries `PROFILE_WRAP`. The plan's pass rule, "decode launches on both ranks", is not checked; the script only counts reply chunks. | Run `nsys --version` in the image on both Sparks. After export, count kernels per rank and fail on zero. |
| 7 | Medium | `S/validation-344/evict.py:48` ✔ | Recovery uses only new chats. A file present on the head but missing on the worker is never resumed after the restart, which is the state the fault leaves behind. | In `recover`, also resume the seed chat and compare it with its baseline. |
| 8 | Medium | `W/sparks/recipe/tools/validate.py` via `S/leg.sh:64` | `validate` returned 1 in every gates run I found in the two earlier logs, controls included (measured, `progress.log`). It will fail in job 240 too, and tells nothing. | Record the known failures and gate on new ones only. |
| 9 | Low | `S/campaign.sh:54`, `S/lib.sh:21` ✔ | A nested `timeout` runs in its own process group. When a leg is killed at its limit, `start.sh` or the benchmark survives (reproduced in `/tmp`). A late `start.sh` could launch test containers during the restore. | Use `timeout --foreground` inside the legs, or kill leftovers before `stop_tests`. |
| 10 | Low | `S/campaign.sh:38` ✔ | `state/hold` keeps production down, and after 20 minutes it ends the campaign without saying so. `continue.md` calls it a pause. | Log it and correct the text. |
| 11 | Low | `S/campaign.sh:15` ✔ | The 15-minute quiet check looks only for `done chatcmpl`. `/v1/completions` ids start with `cmpl-` (`zig/src/server/openai.zig:252`). Running requests are still caught. | Match `\[tensorfold\] done `. |

**Open:** `stop.sh` removes the production containers. If the head reboots during the campaign, the campaign and its watcher both die. I could not see whether a system service brings production back. Check this before starting.

**Checked and sound**
- The restore lock and the retry loop.
- The image identity checks and the separate folders from `isolate.py`.
- The fault target checks.
- The fixed cost table: `D/draft/calib_env.zig:57` reads it without an identity check, so X8 cannot cause a silent re-measurement.

## 2. Patches

| Patch | Version | Verdict | Defects | Test it? |
|---|---|---|---|---|
| 0173 CED join | – | Sound as an experiment | The last 1–15 rows move from a piece under 128 rows to one that may use FP8 (`D/block_prefill.zig:199` ✔), **so output can change**. The whole-prompt path never joins served requests, because it needs `hints.cancel == null` (patch line 466 ✔); the piece path does join. | Yes. About −50 ms per cached turn is expected and easy to see. Judge text changes separately. |
| 0174 W2 combine | – | Sound code, weak evidence | If the kernel or the FP8 path is missing, it falls back silently. The arm would then show 0% without having run. | Yes, after adding one log line for "fused" and one for "not available". |
| 0175 mHC stores | – | Sound, low value | Its host test only checks that the default is 0. The real check is job 200, a separately compiled binary (`W/sparks/dev.sh:3` ✔), not the image's own code. | Job 200 only. The speed effect is too small to see (section 3). |
| 0176 GM32 | – | Sound | Launch records come from a standalone build. `PF_GM_HIST=1` synchronises every layer, so ignore job 215's times. | Self-test and histogram only. |
| 0700 EMC | A | Fix first; **better base** | An export older than 17:10 can read the wrong draft laws with two writers; the current one has the fix (`D/sampling_gpu.zig:215` ✔). The device rule uses the target's temperature and top-p for the draft law too (`sampling_emc.cuh:151` ✔), so `DRAFT_TOPP` or a draft temperature costs speed. No `REPORT.md` yet. | **Log mode only** (`TF_DSV41_EMC_LOG=1`). |
| 0700 EMC | B | Fix first | The shipped kernel is never compared with its host copy (`D/sampling_emc_topk.zig:212`). The depth-bias test feeds constant confidences, so it passes without the shipped rule. It adds one exchange per round. | No |
| 0710 rows | A | Sound; **better base** | `D/profile_windows.zig` keeps old times after a failed window. The report still has the placeholder `FAULTS` at line 119 ✔. | One short run, only to close the question. |
| 0710 rows | B | Drop | `TF_DSV41_ROW_PROFILE` decides graph or eager on each rank alone (`D/batch.zig:291` ✔) and is not agreed at start. If only one rank has it, they can hang. Three samples per row count cannot resolve 0.1–1 ms. | No |
| 0720 gap | A | Sound alone; **better base** | `D/batch_graph.zig:60` checks plain tensor arguments only, not lists or tables. | Only as an extra arm in another run. |
| 0720 gap | B | Drop | `D/draft/gap_overlap.zig:105` keeps the last commit time across requests ✔, so idle time enters the average. The counters print nothing when the switch is off, so there is no control. | No |

No `RECONCILE.md` existed yet, so I could not review final versions. The builders were still writing.

**Claims the code or data do not support**
- **EMC +0.10 tokens per round, +2.7 tokens/s.** It rests on invented distributions. Builder A's own replay gives +0.076 (computed, also on invented distributions).
- **Builder B gap, 0.25–0.55 ms.** All timed host work is 0.236 ms per round (measured, 20 December).
- **Builder B rows, "4-row stall".** The router took 14.34 µs at 3 rows and 14.35 µs at 4 (measured in an earlier probe).
- **Several "off by default" tests in Builder B's patches** compare off with off, so they cannot fail.

**The five caching ideas** (no patches yet)

| Idea | Verdict | Trap for the builder |
|---|---|---|
| 0750 split shared work | Build the probe first, then mHC and `wkv` | The brief's reason for the K split is wrong. The special rule needs 10 blocks (`D/block.zig:509` ✔); 7 blocks get another plan. Pin both K values. Halving the compressor may change bits. |
| 0751 skip lost drafts | Trace only | A flag read without a join can be seen at different layers on the two ranks. |
| 0752 warm layer 0 | Prefetch step only | The assumed 0.5 ms idle gap is a pricing setting; 0.081 ms was measured. Skip the token table: 139 MB per site. |
| 0753 one drafter matrix | Last, FP8 only | The gain is 0.085 ms (computed). The BF16 stage reads more than today. |
| 0754 keep rows in L2 | Stand-alone survival check first | At most 0.115 ms (computed). Entries past the row count are invalid addresses. |

**Conflicts between patches**
- **0710 with 0720, hidden:** Builder A's gap patch launches layer 0 early (`D/batch.zig:250` ✔). A profiled window in Builder A's 0710 then runs the whole program again ✔, so layer 0 runs twice. Git does not report this for Builder B's 0710. Make `headFirst` return false for timed windows.
- **0700, 0710 and 0720 from Builder A** all change the start message, `cuda_model.zig` and `session_protocol.zig`. Merge them by hand and check that the bit fields do not overlap.
- **Any two of 0700, 0710, 0720** collide on the settings count in `env_validate_test.zig`.
- **0173 with 0176:** no conflict, but the gains do not add up. The join removes a short pass that 0176 would speed up.
- **X8:** no conflict found.
- **#341 and #344:** no logical conflict with 0173, but see item 4 in section 1.

## 3. Process: what could make a result wrong

**The benchmark is one text, not 50 prompts.**
- `w50` asks one question 50 times about one text; only a number and the seed change (`tools/ab_bench.py:138` ✔).
- At six slots and about 96K, four different texts gave 2.01, 2.13, 2.22 and 2.26 tokens per round, or 58.4 to 64.1 tokens/s (measured, earlier receipts).
- The choice of text therefore moves the result by up to 5.7 tokens/s, almost the whole distance to 70.
- **Change:** use at least five texts with ten questions each, and state the target as an average over them.

**The drafter sweep cannot find the gains it looks for.**
- One reply varies by 3.2–6.6% in tokens/s (measured). For 50 against 50 replies, the 95% range is about ±1.3 to ±2.6% (computed).
- Nine settings are tried once each. With no real effect, the best still looks 0.7–1.4% better than the true control average (computed).
- **Change:** cut to three or four settings. Repeat the best on new texts, and accept it only from that second run.

**Kernel arms are measured well.**
- Tokens are identical, and restarts differ by 35.08–35.31 ms per round (measured, eight starts).
- X8's −0.87 ms is far outside that. Two starts per arm are enough for effects from about 0.15 ms (my estimate).

**Several prompt-reading arms cannot show a speed gain**

| Arm | Expected effect | Noise | Result |
|---|---|---|---|
| 0173 | about −50 ms per cached turn | small | Visible |
| 0174 | +0.6 to +1.3% cold (computed earlier) | up to 0.52% between restarts | Borderline |
| 0175 | about +0.3% cold (3% of a 10.3% share, computed) | same | Not visible |
| 0176 | about 0.1–0.25 ms of a 400 ms first token (computed) | two repetitions | Not visible |

**Pass rules nobody checks**
- "32 members at 127 and 128 rows, 64 at 129": the boundary prompts have 400–417 new tokens (`S/boundary.py:15` ✔). I found no job built to give 128 or 129 rows, and no script reads the histogram.
- "`SESSION_ASYNC=1` no slower than `0`": no script compares the four W8 runs.
- "X8 repeats its −0.87 ms": no script computes it.

**Order of the queue**
- The decode jobs, which serve the goal, come last. If time runs out they are dropped first.
- The 17 `w50` jobs need about 1.8 hours (computed: 160 s start, 33 s first read, 170 s of replies, plus stopping).
- X8 and the profile should run right after #344.

**The builders' pipeline**
- `handed_in` (`W/pipeline.py:33` ✔) only checks that a patch and a report exist. Placeholders pass.
- Builder B's model reviews a comparison that includes its own patch. Use another model, or have someone else confirm the choice.
- `FINDINGS.md` still shows conclusions its review rejected, such as B5, C1, C2 and E7. Mark them there.

**Is 70 reachable?** (computed)
- Today: 2.248 tokens in 35.19 ms, or 63.9 tokens/s.
- With X8: 65.5.
- With X8 and EMC at +0.076: 67.7. Another 1.1 ms per round would still be missing.
- EMC changes the text for a given seed. The owner has to accept that first.

## 4. Other places

None of these speeds up one writer's decoding. I found no new candidate there that passed the check.

| Rank | Approach | Place | Why it holds | Gain and basis | Cheapest test | Effort |
|---|---|---|---|---|---|---|
| 1 | Serial work at start-up | `D/prepared.zig:325` ✔ | Prepared weights are read one tensor at a time: 100.2 GiB in 101 s (measured, `boot.log`). | About 60 s per start. Upstream #327 reports 102 → 42 s on another pair. | Port #327; two starts, compare load line, hashes and lowest free memory. | Small |
| 2 | Drop useless work | Layer 39 of the prompt replay, `D/block_prefill.zig:333` ✔ | The drafter's input is taken on entry to layer 39 (`D/block_prefill_mhc.zig:29` ✔). After that only its KV rows are used. Keep the rest for `front_stage` and `trace`. | About 4 ms per prompt, 1.2% of a cached first token (computed from the profile). | Host test on the launch list, then compare taps and KV rows byte for byte. | Small |
| 3 | Split what both ranks compute | Prompt search by row, `D/block_prefill_select.zig:190` ✔ | Each row's top 512 is independent. TensorFold's GLM engine already does this (`TensorFold/zig/src/families/glm/cuda_sparse.zig:142` ✔). | About 1.6 s of a 33 s cold prompt, or 0.5 s with `STREAM_SEARCH=1` (computed). | Compare ids split and unsplit, then one cold A/B. | Medium |
| 4 | Same | Prompt router by row, `D/block_prefill_moe.zig:67` ✔ | It already loops over blocks of rows. Output is far smaller than input. | About 0.35 s, 1.1% of a cold prompt (computed; exchange cost guessed). | Byte-compare picks at 127, 512 and 2,048 rows. | Small to medium |
| 5 | Drop useless work | Rewind after an edited prompt, `D/forward_prefill.zig:444` ✔ | All 2,672 rows go through every layer, although each layer needs 127 fewer than the one below. | 0.3–0.45 s per rewind (computed). | Count rewinds in production logs first. | Medium |
| 6 | Reuse known results | Repeated images, `scripts/config.sh:298` ✔ | The cache exists but is off. Chats resend their images every turn. | About 0.15 s per image (computed). | Set 256 MiB, send a chat twice, check free memory. | Setting only |

**Dropped-ideas check.** None of the six was found among the dropped ideas. Rank 4 is an earlier lead that was never built.

**Sister recipes**
- **TensorFold:** `zig/src/sessions/store.zig` returns a failed write on one rank with no vote ✔. This is the #341 fault, and a correctness problem. The layer 39 and serial-read points also apply there ✔.
- **GLM-5.3:** `patches/0105-glm-prompt-scores-cuda.patch` still scores every row on both ranks. Moving to the newer engine should bring the split.
- **Inkling-2-Small:** nothing new found.

**Rejected after checking**
- X8 for 17–64 rows: at most 0.7 ms of a 61 ms round, and the summing order is unknown at each size.
- Splitting prompt mHC alone: the exchange costs more than it saves.
- Splitting decode search keys: under 0.09 ms, less four exchanges.
- Logits for prompt rows: already skipped.

## 5. Do next

1. Fix items 1, 2, 3 and 5 of section 1. They are small script changes. Test them offline on the saved JSON files.
2. Check `nsys` in the image, and find out what restarts production after a reboot.
3. Add the old-chat resume to `recover`, then run the #344 jobs.
4. Run X8 and `L2PF_X_MB=9` next, with the token-identity gate.
5. Run the decode profile. Record the number of distinct experts per layer, which has never been measured.
6. Put the #341 fix into `W/sparks/recipe` before building any other image.
7. Build one image with Builder A's 0700 (log mode), 0710 and 0720, after fixing the double layer 0. Leave out Builder B's versions.
8. Read the real EMC gain from the log. Ask the owner about changed text only if it is clearly positive.
9. Run the drafter sweep with fewer settings and more texts.
10. Run 0173 and 0174. Then build layer 39 and the parallel weight reads.

## 6. What I did not check

- **GPU behaviour:** bit equality, register counts and every speed figure for the new patches.
- **Tests:** no host tests were run. The builders' counts are their own claims.
- **Final versions:** `*-review` folders, 0730, 0740, 0750–0754 and the link report did not exist or were unfinished.
- **Earlier patches 0136–0172:** only where the new ones touch them.
- **The Sparks:** live state, production's `.env`, free disk, and whether the dry runs passed.
- **The scripts behind both caching reports:** some outputs were read; nothing was re-run.
- **How often** rewinds and repeated images occur in production, which decides ranks 5 and 6.
