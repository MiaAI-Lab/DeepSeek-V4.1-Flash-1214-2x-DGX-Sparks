> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Greedy output and repeatability

The same service settings can produce different answers after a restart. The two checks in the campaign use different prompts, order and cache state. Separating those effects is more useful for release decisions than a single match percentage.

## Sequential requests

The case table contains two plain and six drafted exact runs. All 23 sequential cases matched across starts within each draft mode, including the search-only and prefetch-only settings in drafted mode. Cross-mode matches fell to 9/23. The input for `conv_C2` changed because its conversation includes the changed response to `conv_C1`. Of the 22 cases with the same input, 13 had different outputs. Removing duplicate prompt hashes leaves 11 differences among 20 distinct matched inputs.

The shortest sequential differences are `len_2048` and `len_2049`. Both have 1,857 generated words and 2,051 prompt tokens, with different salt strings. They test two different inputs of the same length. The former generated 41 tokens under both modes, with different hashes. The latter generated 41 plain and 38 drafted tokens. In all eight runs, `repeat_2048` with 2,048 cached tokens matched that run's own cold `len_2048`. The same was true of `resume_1_again` after 7,952 cached tokens. Cache reuse alone cannot explain the sequential gap in this campaign.

## Burst order and cache reuse

| Check | Plain | Drafted |
|---|---|---|
| Exact, simultaneous cold requests first and cached solo replays second | 7/16 matched over two starts | 48/48 matched over six starts |
| Validation, short solo prompts first and concurrent requests second | 4/8 for A0 and B0 | 5/8 for A1, 4/8 for B1 |
| Same-setting restarts, all 39 records | One start for each plain setting | 29/39 matches for both A1/A2 and B1/B2 |

Each exact burst had zero cached tokens across eight requests. Its solo repeats had 21,504 cached tokens in total. In A1/A2 the five differing burst responses were cases 3, 4, 5, 6 and 8. In B1/B2 they were 3, 4, 5, 7 and 8. Every changed response showed up again in that run's cached repeat. Treating 10 changed records as 10 independent prompts would double count the effect. The validation workload has different inputs and a 160-token cap. It does not isolate request order either. Aggregate hashes cannot locate the first divergent token, logit or layer.

## Small reproduction set

Run `python3 -IB parity.py` from the kit root for the breakdown. Run `python3 -IB parity.py cases` to also create ten synthetic request bodies in a new directory. The script reconstructs two length cases and eight burst prompts from the same recipe generator and recorded seed, salt and shapes. It checks every prompt hash against all eight exact runs. It sends no requests.

1. Compare the same stock image with drafts off and on for `len_2048` alone, cold and repeated. Hold seed, pricing, writer count and slot count fixed. Require the expected cold or cached token counts. Repeat with the second 2,051-token input. Record token IDs, proposed and accepted depths, the verification row, and the top two target scores at the first different token. The logs here only have response hashes.
2. Repeat the unmodified control with the same eight burst prompts. Compare independent cold solo and cold concurrent runs in fresh session directories, then their cached repeats. Reverse the order on separate starts. Verify prompt hashes, cached counts, queue order, row buckets and draft depths. Include the four-prompt subset 3, 4, 5 and 8 as a screen, then recheck all eight because changing concurrency also changes the scheduler.
3. Once the control is characterized, repeat the same checks for each candidate. Retain the separate short-prompt validation and long needle. Keep performance and exactness results separate.
