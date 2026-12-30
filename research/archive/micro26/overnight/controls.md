> **Archive note, not reviewed.** May be wrong or outdated, see [the archive's page](../../README.md). Host names, addresses and local paths were replaced.

# Six-slot controls

The original image was `44f5e7f96d3a`. The screening image was `ecd828a6cd0a` with all new switches off. Both used the pricing table measured on the original, SHA-256 `b1c7dfca2e65be131bb4d3ae61063785c7f8493c66bfe9c9c5d4279a01c8bcc0`. The exact.py prompts reuse the historical salt `4298c84e60d1`. All four restarts used the same explicit model name. Each brief W1 leg followed the same 39-case exact run and used the same 24K contexts and salt, four 224-token repetitions per stream count, and an initially empty session directory. Two independent starts of each image, ordered A/B/B/A. No foreign requests or failed W1 requests.

| Measurement | A | B | Change | Bootstrap 95% | Within-arm variation |
|---|---:|---:|---:|---:|---:|
| One writer, ms/round | 34.61 | 34.73 | +0.3% | −1.8 to +2.3% | 0.2% |
| Two writers, ms/round | 45.42 | 45.91 | +1.1% | −4.0 to +4.3% | 2.2% |
| Two writers, aggregate tokens/s | 96.50 | 95.97 | −0.5% | −15.2 to +14.4% | 2.2% |
| Cold 24K input tokens/s | 2,995 | 2,983 | −0.4% | −0.6 to +0.1% | 0.3% |

No clear gain or loss on these measures. See full comparison.

All four drafted controls matched all 23 sequential server token hashes. Each passed its own replay, resume and solo/concurrent checks. The two runs of B matched 39/39, as did the second start of A against each B. A's first start differed from all three others in the same eight cases, concurrent requests 3–6 and their cached solo replays. The separate eight short questions from validate.py had identical solo replies across images but only 5/8 matched their own concurrent replies on A and 3/8 on B. Both second starts passed toolcheck and retrieved the 194,871-token needle. Treat concurrency as an unresolved control issue.
