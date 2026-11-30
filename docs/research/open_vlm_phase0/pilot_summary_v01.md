## Engineering (per model x condition; 30 studies each)

| Model | Cond | Parse OK 1st pass | Parse OK final | Truncated | Images | Prompt tok (mean / max) | Output tok (mean) | Cited IDs valid |
|---|---|---|---|---|---|---|---|---|
| medgemma-1.5-4b | A | 43% | 47% | 5 | 0.0 | 1255 / 1764 | 621 | 0% (2 cited) |
| medgemma-1.5-4b | B | 20% | 43% | 15 | 11.7 | 4300 / 5519 | 1246 | 96% (688 cited) |
| medgemma-1.5-4b | C | 13% | 27% | 13 | 11.7 | 4599 / 6226 | 1150 | 99% (384 cited) |
| medgemma-1.5-4b | D | 7% | 17% | 16 | 11.7 | 4596 / 6226 | 1149 | 98% (240 cited) |
| medgemma-1.5-4b | E | 10% | 17% | 22 | 7.3 | 3389 / 4548 | 1298 | 98% (317 cited) |
| qwen3-vl-8b | A | 100% | 100% | 0 | 0.0 | 1394 / 1990 | 386 | nan% (0 cited) |
| qwen3-vl-8b | B | 100% | 100% | 0 | 11.7 | 11855 / 16386 | 762 | 100% (1294 cited) |
| qwen3-vl-8b | C | 100% | 100% | 0 | 11.7 | 12225 / 17317 | 611 | 100% (828 cited) |
| qwen3-vl-8b | D | 100% | 100% | 0 | 11.7 | 12222 / 17317 | 566 | 100% (666 cited) |
| qwen3-vl-8b | E | 100% | 100% | 0 | 7.3 | 8177 / 11937 | 525 | 100% (510 cited) |

- **medgemma-1.5-4b**: init 189.0 s; A 0.84 s/study; B 2.14 s/study; C 2.04 s/study; D 2.14 s/study; E 1.73 s/study; peak GPU memory 80413 MiB; mean utilisation 27.8%; NVIDIA H100 80GB HBM3, 610.43.02

- **qwen3-vl-8b**: init 132.7 s; A 0.12 s/study; B 1.09 s/study; C 1.02 s/study; D 0.99 s/study; E 0.67 s/study; peak GPU memory 75587 MiB; mean utilisation 48.3%; NVIDIA H100 80GB HBM3, 610.43.02

## Status distribution (share of parsed cells)

status                      met  not_met  unassessable
model           condition                             
medgemma-1.5-4b A          0.05     0.88          0.07
                B          0.08     0.92           NaN
                C          0.29     0.71           NaN
                D          0.13     0.87           NaN
                E          0.40     0.60           NaN
qwen3-vl-8b     A          0.18     0.73          0.09
                B          0.15     0.85           NaN
                C          0.16     0.80          0.04
                D          0.18     0.79          0.03
                E          0.17     0.78          0.05

## Image dependence and report anchoring (paired cells)

| Model | C vs D flips (donor images) | C vs D mean abs dp | C vs E flips (no sagittal) | ACL C vs E flips | C equals A (report only) | B vs C flips (adding the report) |
|---|---|---|---|---|---|---|
| medgemma-1.5-4b | 0.0% | 0.173 | 2.1% | 25.0% | 71.7% | 12.5% |  (n = 12 cells)
| qwen3-vl-8b | 1.7% | 0.014 | 0.8% | 0.0% | 98.3% | 21.4% |  (n = 360 cells)

## Sanity against explicit report statements (labeller v1 states; not expert labels)

| Model | Cond | explicit+ called met | explicit- called not met | unmentioned called met | n explicit+ / - / unm |
|---|---|---|---|---|---|
| medgemma-1.5-4b | A | 24% | 100% | 0% | 34 / 79 / 47 |
| medgemma-1.5-4b | B | 7% | 91% | 0% | 27 / 89 / 31 |
| medgemma-1.5-4b | C | 52% | 76% | 7% | 27 / 37 / 28 |
| medgemma-1.5-4b | D | 38% | 92% | 0% | 13 / 26 / 15 |
| medgemma-1.5-4b | E | 67% | 74% | 11% | 21 / 27 / 9 |
| qwen3-vl-8b | A | 73% | 97% | 1% | 82 / 172 / 90 |
| qwen3-vl-8b | B | 27% | 91% | 17% | 82 / 172 / 90 |
| qwen3-vl-8b | C | 70% | 99% | 0% | 82 / 172 / 90 |
| qwen3-vl-8b | D | 72% | 99% | 2% | 82 / 172 / 90 |
| qwen3-vl-8b | E | 70% | 99% | 1% | 82 / 172 / 90 |

## Parse failures after retry

model            condition
medgemma-1.5-4b  A            {'missing_findings: ['ACL', 'MCL', 'Medial': 1...
                 B            {'no_json_object': 10, 'missing_findings: ['AC...
                 C            {'missing_findings: ['ACL', 'MCL', 'Medial': 1...
                 D            {'no_json_object': 15, 'missing_findings: ['AC...
                 E            {'no_json_object': 15, 'missing_findings: ['AC...
