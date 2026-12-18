
### MATH 4,500, usual prompt
| model | runs | limit 1,024 | limit 2,048 | limit 4,096 | against untrained at 4,096 | cut off at 1,024 | cut off at 2,048 | cut off at 4,096 | mean tokens |
|---|---|---|---|---|---|---|---|---|---|
| untrained | 1 | 39.1 | 39.1 | 39.1 |  | 7.8% | 7.4% | 7.4% | 449 |
| after cycle 1 | 6 | 45.5 | 45.6 | 45.6 | +6.5 [+5.3, +7.7] | 8.0% | 7.3% | 7.1% | 521 |
| after cycle 2 | 6 | 55.3 | 56.3 | 56.3 | +17.1 [+15.2, +19.1] | 10.2% | 6.0% | 5.7% | 651 |

### MATH 4,500, step-by-step line in the prompt
| model | runs | limit 1,024 | limit 2,048 | limit 4,096 | against untrained at 4,096 | cut off at 1,024 | cut off at 2,048 | cut off at 4,096 | mean tokens |
|---|---|---|---|---|---|---|---|---|---|
| untrained | 1 | 43.5 | 43.6 | 43.6 |  | 8.5% | 7.8% | 7.7% | 526 |
| after cycle 1 | 6 | 54.5 | 55.4 | 55.4 | +11.8 [+10.1, +13.5] | 10.0% | 6.3% | 6.1% | 644 |
| after cycle 2 | 6 | 49.3 | 49.8 | 49.8 | +6.2 [+3.8, +8.6] | 10.9% | 7.8% | 7.6% | 694 |

### GSM8K test (1,319)
| model | runs | limit 1,024 | limit 2,048 | limit 4,096 | against untrained at 4,096 | cut off at 1,024 | cut off at 2,048 | cut off at 4,096 | mean tokens |
|---|---|---|---|---|---|---|---|---|---|
| untrained | 1 | 73.8 | 73.8 | 73.8 |  | 0.6% | 0.6% | 0.6% | 150 |
| after cycle 1 | 6 | 73.9 | 73.9 | 73.9 | +0.1 [-1.5, +1.7] | 0.2% | 0.2% | 0.2% | 152 |
| after cycle 2 | 6 | 75.1 | 75.1 | 75.1 | +1.4 [-0.8, +3.5] | 0.3% | 0.3% | 0.3% | 206 |

### MMLU, 1,000 questions (no answer is written; one score)
| model | runs | limit 4,096 | against untrained at 4,096 | 
|---|---|---|---|
| untrained | 1 | 64.4 |  |  |
| after cycle 1 | 6 | 63.4 | -1.0 [-1.9, -0.0] |  |
| after cycle 2 | 6 | 63.4 | -1.0 [-1.9, -0.0] |  |

### Differences (95% range)
untrained, test: limit 4,096 - limit 1,024: +0.0 [+nan, +nan]
untrained, test_line: limit 4,096 - limit 1,024: +0.1 [+0.0, +0.2]
untrained, gsm8k: limit 4,096 - limit 1,024: +0.0 [+nan, +nan]
untrained, MATH: with the line - without, limit 1,024: +4.4 [+3.1, +5.6]
untrained, MATH: with the line - without, limit 2,048: +4.5 [+3.2, +5.7]
untrained, MATH: with the line - without, limit 4,096: +4.5 [+3.2, +5.7]
after cycle 1, test: limit 4,096 - limit 1,024: +0.1 [+0.0, +0.2]
after cycle 1, test_line: limit 4,096 - limit 1,024: +0.9 [+0.7, +1.1]
after cycle 1, gsm8k: limit 4,096 - limit 1,024: +0.0 [+nan, +nan]
after cycle 1, MATH: with the line - without, limit 1,024: +9.0 [+7.7, +10.3]
after cycle 1, MATH: with the line - without, limit 2,048: +9.8 [+8.4, +11.2]
after cycle 1, MATH: with the line - without, limit 4,096: +9.8 [+8.4, +11.2]
after cycle 2, test: limit 4,096 - limit 1,024: +1.0 [+0.8, +1.2]
after cycle 2, test_line: limit 4,096 - limit 1,024: +0.5 [+0.3, +0.7]
after cycle 2, gsm8k: limit 4,096 - limit 1,024: +0.0 [-0.0, +0.0]
after cycle 2, MATH: with the line - without, limit 1,024: -6.0 [-8.5, -3.6]
after cycle 2, MATH: with the line - without, limit 2,048: -6.5 [-9.0, -4.0]
after cycle 2, MATH: with the line - without, limit 4,096: -6.5 [-9.0, -4.0]
cycle 2 - cycle 1, test, paired over 6 seeds: +10.7 [+9.3, +12.0]; per seed [9.1, 9.8, 10.6, 10.6, 11.4, 12.3]
cycle 2 - cycle 1, gsm8k, paired over 6 seeds: +1.3 [-0.5, +3.0]; per seed [3.3, 0.8, 0.5, 2.0, 0.1, 0.9]
cycle 2 - cycle 1, mmlu, paired over 6 seeds: -0.0 [-0.7, +0.7]; per seed [0.1, -0.6, 0.3, 0.1, 0.3, -0.2]
