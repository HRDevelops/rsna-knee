## Engineering (per model x condition; 30 studies each)

| Model | Cond | Parse OK 1st pass | Parse OK final | Truncated | Images | Prompt tok (mean / max) | Output tok (mean) | Cited IDs valid |
|---|---|---|---|---|---|---|---|---|
| medgemma-1.5-4b | A | 100% | 100% | 0 | 0.0 | 1264 / 1773 | 368 | nan% (0 cited) |
| medgemma-1.5-4b | B | 100% | 100% | 0 | 11.7 | 4309 / 5528 | 834 | 96% (1440 cited) |
| medgemma-1.5-4b | C | 100% | 100% | 0 | 11.7 | 4608 / 6235 | 820 | 96% (1440 cited) |
| medgemma-1.5-4b | D | 100% | 100% | 0 | 11.7 | 4605 / 6235 | 759 | 95% (1440 cited) |
| medgemma-1.5-4b | E | 100% | 100% | 0 | 7.3 | 3398 / 4557 | 729 | 96% (1440 cited) |
| qwen3-vl-8b | A | 100% | 100% | 0 | 0.0 | 1403 / 1999 | 392 | nan% (0 cited) |
| qwen3-vl-8b | B | 100% | 100% | 0 | 11.7 | 11864 / 16395 | 771 | 100% (1328 cited) |
| qwen3-vl-8b | C | 100% | 100% | 0 | 11.7 | 12234 / 17326 | 677 | 100% (1061 cited) |
| qwen3-vl-8b | D | 100% | 100% | 0 | 11.7 | 12231 / 17326 | 659 | 100% (984 cited) |
| qwen3-vl-8b | E | 100% | 100% | 0 | 7.3 | 8186 / 11946 | 533 | 98% (559 cited) |

- **medgemma-1.5-4b**: init 36.1 s; A 0.18 s/study; B 0.83 s/study; C 0.82 s/study; D 0.81 s/study; E 0.64 s/study; peak GPU memory 77713 MiB; mean utilisation 44.1%; NVIDIA H100 80GB HBM3, 610.43.02

- **qwen3-vl-8b**: init 28.2 s; A 0.14 s/study; B 1.10 s/study; C 1.07 s/study; D 1.06 s/study; E 0.68 s/study; peak GPU memory 75391 MiB; mean utilisation 82.9%; NVIDIA H100 80GB HBM3, 610.43.02

## Status distribution (share of parsed cells)

status                      met  not_met  unassessable
model           condition                             
medgemma-1.5-4b A          0.09     0.91           NaN
                B          0.09     0.91           NaN
                C          0.18     0.82           NaN
                D          0.17     0.83           NaN
                E          0.14     0.86           NaN
qwen3-vl-8b     A          0.17     0.74          0.09
                B          0.15     0.85           NaN
                C          0.16     0.81          0.03
                D          0.17     0.80          0.03
                E          0.17     0.78          0.05

## Image dependence and report anchoring (paired cells)

| Model | C vs D flips (donor images) | C vs D mean abs dp | C vs E flips (no sagittal) | ACL C vs E flips | C equals A (report only) | B vs C flips (adding the report) |
|---|---|---|---|---|---|---|
| medgemma-1.5-4b | 3.3% | 0.149 | 5.6% | 40.0% | 85.6% | 10.8% |  (n = 360 cells)
| qwen3-vl-8b | 1.1% | 0.030 | 1.1% | 0.0% | 98.3% | 21.4% |  (n = 360 cells)

## Sanity against explicit report statements (labeller v1 states; not expert labels)

| Model | Cond | explicit+ called met | explicit- called not met | unmentioned called met | n explicit+ / - / unm |
|---|---|---|---|---|---|
| medgemma-1.5-4b | A | 40% | 99% | 0% | 82 / 172 / 90 |
| medgemma-1.5-4b | B | 7% | 90% | 2% | 82 / 172 / 90 |
| medgemma-1.5-4b | C | 43% | 87% | 3% | 82 / 172 / 90 |
| medgemma-1.5-4b | D | 40% | 88% | 3% | 82 / 172 / 90 |
| medgemma-1.5-4b | E | 39% | 93% | 2% | 82 / 172 / 90 |
| qwen3-vl-8b | A | 70% | 97% | 1% | 82 / 172 / 90 |
| qwen3-vl-8b | B | 26% | 94% | 21% | 82 / 172 / 90 |
| qwen3-vl-8b | C | 68% | 99% | 0% | 82 / 172 / 90 |
| qwen3-vl-8b | D | 71% | 99% | 2% | 82 / 172 / 90 |
| qwen3-vl-8b | E | 71% | 99% | 2% | 82 / 172 / 90 |
