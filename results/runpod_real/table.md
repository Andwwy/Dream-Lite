| seed | cycle-1 model (start) | real: chosen model | real quiz | real MATH 4,500 | dreamed: chosen model | dreamed quiz | dreamed MATH 4,500 (afternoon) | dreamed, same pod |
|---|---|---|---|---|---|---|---|---|
| 1 | cot_s1_c1_k40: quiz 39.87, 45.5 | real_s1_c2_k16 (no better quiz in 1000 problems) | 49.67 | 55.1 | cot_s1_c2_k16 | 48.13 | 54.1 | 54.0, quiz 47.67 |
| 2 | cot_s2_c1_k16: quiz 41.0, 44.8 | real_s2_c2_k8 (no better quiz in 1000 problems) | 50.2 | 55.4 | cot_s2_c2_k24 | 50.4 | 55.5 | 56.4, quiz 49.27 |

2 seeds, means: start 45.2, real 55.3, dreamed 54.8, dreamed on the same pod 55.2
real - cycle 1, paired:               +10.1 [+8.1, +12.0]
dreamed - cycle 1, paired:            +9.6 [+3.7, +15.6]
real - dreamed (afternoon), paired:   +0.4 [-2.2, +3.1]; per seed [1.0, -0.1]
real - dreamed (same pod), paired:    +0.1 [-9.3, +9.4]; per seed [1.1, -0.9]
dreamed model, same pod - afternoon:  per seed [-0.11, 0.84]

Each scoring run on the pod, MATH 4,500: [('real_s1_c2_k16_test', [54.98, 55.22]), ('cot_s1_c2_k16_rp', [53.82, 54.22]), ('real_s2_c2_k8_test', [55.76, 55.07]), ('cot_s2_c2_k24_rp', [56.87, 55.84])]

Curve of the control: quiz at each checkpoint
real_s1 [(256, 47.87), (512, 49.67), (768, 45.27), (1024, 46.13), (1280, 46.87), (1536, 45.07)]
real_s2 [(256, 50.2), (512, 49.93), (768, 48.8), (1024, 47.07), (1280, 49.47)]
