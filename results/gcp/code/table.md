HumanEval, 164 problems, pass@1. Untrained: 1 run. After cycle 2: seeds [0, 1, 2, 3, 4, 5].

| prompt | untrained | after cycle 2 (mean) | per seed | cycle 2 - untrained | do not parse (untrained / cycle 2 per seed) | hit 1,024 tokens | timed out |
|---|---|---|---|---|---|---|---|
| plain | 50.0 | 48.9 | 47.6, 50.6, 47.6, 50.0, 48.8, 48.8 | -1.1 [-4.1, +1.9] | 4 / [3, 2, 3, 3, 4, 4] | 6 / [4, 4, 7, 5, 5, 6] | 0 / [0, 0, 0, 0, 0, 0] |
| steps | 15.9 | 18.7 | 20.7, 17.7, 13.4, 20.7, 18.3, 21.3 | +2.8 [-2.4, +8.1] | 0 / [2, 0, 0, 0, 0, 0] | 122 / [104, 112, 117, 108, 112, 102] | 0 / [0, 0, 0, 0, 0, 0] |

With the comment line - without, same model:
  untrained: -34.1 [-42.2, -26.1]
  after cycle 2: -30.2 [-37.8, -22.5]

Mean length of the kept function body in characters, and mean number of comment lines in it:
  plain: untrained 226 chars, 0.2 comment lines; after cycle 2 214 chars, 0.3 comment lines
  steps: untrained 2960 chars, 40.1 comment lines; after cycle 2 2688 chars, 38.0 comment lines
