# Exam Crunch - evaluation report

Generated 2026-09-30.

## sample_signals

### Priority validation (walk-forward, held-out exams)

| k | agent | slide-count baseline | random | oracle |
|---|---|---|---|---|
| top-3 of 15 | **55%** | 60% | 20% | 82% |
| top-5 of 15 | **70%** | 82% | 33% | 100% |
| top-8 of 15 | **70%** | 90% | 54% | 100% |

Per fold: final_2021_spring.pdf (trained on 2) top-8 60%; final_2022_spring.pdf (trained on 3) top-8 80%

### Topic tagging

Skipped: no labels - run eval/make_label_sheet.py and fill eval/labels/<course>.csv

### Quiz quality

- generated: 6
- rejected by independent key checker: 0%
- with a valid slide citation: 100%
- solution lexically grounded in cited slides: 100% (mean similarity 0.832)

- end-to-end study loop success: 100% of 1 runs, 16.86s each
- LLM: 6 calls, 4,081 in / 2,670 out tokens, $0.000

## 6.003_signals_systems

### Priority validation (walk-forward, held-out exams)

| k | agent | slide-count baseline | random | oracle |
|---|---|---|---|---|
| top-3 of 20 | **16%** | 1% | 15% | 78% |
| top-5 of 20 | **34%** | 26% | 25% | 97% |
| top-8 of 20 | **56%** | 41% | 40% | 100% |

Per fold: 2009_fall_q3.pdf (trained on 2) top-8 43%; 2009_fall_final.pdf (trained on 3) top-8 18%; 2010_spring_q1.pdf (trained on 4) top-8 100%; 2010_spring_q2.pdf (trained on 5) top-8 50%; 2010_spring_final.pdf (trained on 6) top-8 61%; 2011_fall_q1.pdf (trained on 7) top-8 75%; 2011_fall_q2.pdf (trained on 8) top-8 100%; 2011_fall_q3.pdf (trained on 9) top-8 0%; 2011_fall_final.pdf (trained on 10) top-8 58%

### Topic tagging

Skipped: no labels - run eval/make_label_sheet.py and fill eval/labels/<course>.csv

### Quiz quality

- generated: 6
- rejected by independent key checker: 0%
- with a valid slide citation: 100%
- solution lexically grounded in cited slides: 100% (mean similarity 0.479)

- end-to-end study loop success: 100% of 1 runs, 29.82s each
- LLM: 6 calls, 5,895 in / 2,349 out tokens, $0.000
