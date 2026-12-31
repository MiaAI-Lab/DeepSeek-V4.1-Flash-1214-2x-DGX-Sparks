> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

## Correctness and hardware

All 200 W1 requests completed. No foreign requests were logged. Tool calling, the 194,871-token needle and the seven individual validation checks for text, thinking, tools, media and a long prompt passed on all four validation starts. Each validation then failed the concurrent versus solo comparison (4, 4, 5 and 4 matches of 8 for A0, B0, A1 and B1). Both drafted starts also differed from saved plain replies.

The table counts cases with matching prompt digest and length, output text and server token digests, completion length and finish reason. It includes sequential responses, eight concurrent requests and their solo replays. Within-start checks are separate. Both plain starts failed some internal concurrent checks, passing 7/12 and 8/12. All six drafted exact suites passed all 12 internal checks. The 39/39 match in the first drafted pair fell to 31/39 in the second. Repeating the identical control also produced differences. Across plain and drafted runs, 13 of 22 sequential cases with the same prompt differed in output. A changed response also changed the next prompt. This blocks an end-to-end bit-exactness claim.
