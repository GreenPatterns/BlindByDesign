# Two tests for every result

Written by `src/blindbydesign/analysis/two_tests.py` from the stored results. Traces are in mnat per edge, the success of an adversary is a probability or an AUC (null 0.5).
The permutation test shuffles the five models within every split. The t test uses one value per split.

## Decisions that change

For released models, the paper uses t tests, because these models are not exchangeable. With permutation tests, these decisions at 5% (after Holm's correction) would change:

- BitcoinOTC, observer, own request minus others, Gradient ascent: p = 0.067 in the t test, 0.047 in the permutation test
- BitcoinOTC, search for trust partners, own request minus others, acquaintance, Confidence push: p = 0.068 in the t test, 0.019 in the permutation test
- BitcoinOTC, search for distrust partners, own request minus others, stranger, Gradient ascent: p = 0.028 in the t test, 0.071 in the permutation test
- BitcoinAlpha, insider, own request minus others, GNNDelete: p = 0.002 in the t test, 0.103 in the permutation test
- BitcoinAlpha, search for trust partners, own request minus others, acquaintance, GNNDelete: p = 0.187 in the t test, 0.021 in the permutation test

For the removed trace by kind of edge, the paper prints intervals and marks no decision. There, this one would change:

- BitcoinAlpha, removed trace, later edges, Confidence push: p = 0.149 in the t test, 0.015 in the permutation test

## 1. Models trained from scratch

The paper uses the permutation test here. The p-values in this part have no correction for several tests.

### The planned tests, the second set of nodes and the search for distrust partners: BitcoinOTC

| Test | Estimate | Permutation: interval | p | t test: interval | p |
| --- | --- | --- | --- | --- | --- |
| All trained edges (primary test) | 9.7 | [8.1,11.3] | <0.001 | [8.1,11.2] | <0.001 |
| All trained edges (primary test), second set | 2.5 | [-0.3,5.2] | 0.079 | [-0.3,5.2] | 0.079 |
| Trust edges | 10.3 | [7.8,12.8] | <0.001 | [7.7,12.9] | <0.001 |
| Trust edges, second set | 0.1 | [-4.4,4.5] | 0.970 | [-4.6,4.8] | 0.971 |
| Distrust edges | 54.7 | [46.1,63.3] | <0.001 | [45.7,63.6] | <0.001 |
| Distrust edges, second set | 63.9 | [45.9,81.9] | <0.001 | [44.7,83.1] | <0.001 |
| Distrust edges, trained without class weights | 87.6 | [69.1,106.0] | <0.001 | [66.6,108.6] | <0.001 |
| Edges in the loss minus edges withheld from the loss | 10.4 | [7.2,13.5] | <0.001 | [7.0,13.7] | <0.001 |
| Trained edges minus later edges (never trained on) | 7.5 | [4.5,10.5] | <0.001 | [4.2,10.7] | <0.001 |
| Trained edges minus later edges (never trained on), second set | 4.1 | [-1.4,9.7] | 0.150 | [-1.5,9.7] | 0.140 |
| Stranger finds trust partners | 0.499 | [0.497,0.501] | 0.382 | [0.497,0.501] | 0.357 |
| Acquaintance finds trust partners | 0.500 | [0.498,0.503] | 0.797 | [0.497,0.503] | 0.808 |
| Observer reads labels | 0.512 | [0.508,0.516] | <0.001 | [0.507,0.516] | <0.001 |
| Observer reads labels, second set | 0.504 | [0.496,0.511] | 0.356 | [0.496,0.512] | 0.369 |
| Insider detects training | 0.517 | [0.514,0.521] | <0.001 | [0.515,0.520] | <0.001 |
| Insider detects training, second set | 0.509 | [0.501,0.517] | 0.024 | [0.501,0.516] | 0.022 |
| stranger, search for distrust partners | 0.502 | [0.498,0.506] | 0.296 | [0.498,0.506] | 0.275 |
| stranger, search for distrust partners, second set | 0.496 | [0.487,0.504] | 0.301 | [0.484,0.507] | 0.441 |
| acquaintance, search for distrust partners | 0.504 | [0.499,0.508] | 0.105 | [0.500,0.507] | 0.084 |
| acquaintance, search for distrust partners, second set | 0.498 | [0.488,0.508] | 0.729 | [0.486,0.510] | 0.755 |

### The planned tests, the second set of nodes and the search for distrust partners: BitcoinAlpha

| Test | Estimate | Permutation: interval | p | t test: interval | p |
| --- | --- | --- | --- | --- | --- |
| All trained edges (primary test) | 18.3 | [15.4,21.2] | <0.001 | [14.9,21.6] | <0.001 |
| All trained edges (primary test), second set | 1.3 | [-3.3,6.0] | 0.566 | [-3.5,6.1] | 0.568 |
| Trust edges | 17.9 | [13.3,22.6] | <0.001 | [12.6,23.3] | <0.001 |
| Trust edges, second set | -4.1 | [-11.4,3.3] | 0.279 | [-12.2,4.0] | 0.309 |
| Distrust edges | 159.4 | [136.4,182.4] | <0.001 | [133.5,185.3] | <0.001 |
| Distrust edges, second set | 83.5 | [45.1,121.9] | <0.001 | [33.3,133.6] | 0.002 |
| Distrust edges, trained without class weights | 178.0 | [141.7,214.2] | <0.001 | [134.4,221.5] | <0.001 |
| Edges in the loss minus edges withheld from the loss | 23.1 | [17.2,29.0] | <0.001 | [16.9,29.4] | <0.001 |
| Trained edges minus later edges (never trained on) | 22.9 | [14.6,31.2] | <0.001 | [14.0,31.8] | <0.001 |
| Trained edges minus later edges (never trained on), second set | 0.2 | [-9.3,9.6] | 0.973 | [-9.1,9.4] | 0.971 |
| Stranger finds trust partners | 0.503 | [0.499,0.506] | 0.131 | [0.499,0.506] | 0.111 |
| Acquaintance finds trust partners | 0.499 | [0.495,0.504] | 0.706 | [0.495,0.504] | 0.689 |
| Observer reads labels | 0.522 | [0.516,0.529] | <0.001 | [0.516,0.529] | <0.001 |
| Observer reads labels, second set | 0.511 | [0.497,0.525] | 0.125 | [0.499,0.523] | 0.067 |
| Insider detects training | 0.516 | [0.510,0.521] | <0.001 | [0.511,0.521] | <0.001 |
| Insider detects training, second set | 0.508 | [0.496,0.521] | 0.176 | [0.495,0.522] | 0.195 |
| stranger, search for distrust partners | 0.516 | [0.509,0.524] | <0.001 | [0.510,0.523] | <0.001 |
| stranger, search for distrust partners, second set | 0.514 | [0.500,0.528] | 0.050 | [0.495,0.534] | 0.140 |
| acquaintance, search for distrust partners | 0.509 | [0.500,0.518] | 0.058 | [0.501,0.518] | 0.037 |
| acquaintance, search for distrust partners, second set | 0.504 | [0.486,0.522] | 0.641 | [0.485,0.525] | 0.624 |

### The trace under other statistics and other training: BitcoinOTC

| Test | Estimate | Permutation: interval | p | t test: interval | p |
| --- | --- | --- | --- | --- | --- |
| Without class centering: all edges | 9.7 | [8.1,11.3] | <0.001 | [8.2,11.2] | <0.001 |
| Without class centering: trust edges | 10.3 | [7.8,12.8] | <0.001 | [7.7,12.9] | <0.001 |
| Without class centering: distrust edges | 55.3 | [46.7,64.0] | <0.001 | [46.5,64.2] | <0.001 |
| Without class centering: later edges | 3.1 | [0.7,5.4] | 0.011 | [0.6,5.5] | 0.014 |
| Centered by class and degree: all edges | 9.7 | [8.1,11.4] | <0.001 | [8.1,11.3] | <0.001 |
| Centered by class and degree: trust edges | 10.2 | [7.7,12.7] | <0.001 | [7.6,12.8] | <0.001 |
| Centered by class and degree: distrust edges | 53.9 | [45.4,62.5] | <0.001 | [45.1,62.7] | <0.001 |
| Logits aligned per class: all edges | 11.7 | [9.6,13.8] | <0.001 | [9.7,13.7] | <0.001 |
| Logits aligned per class: trust edges | 12.1 | [8.8,15.4] | <0.001 | [8.8,15.4] | <0.001 |
| Logits aligned per class: distrust edges | 52.5 | [43.9,61.2] | <0.001 | [43.6,61.4] | <0.001 |
| Logits aligned per class: later edges | 5.7 | [1.9,9.6] | 0.004 | [1.7,9.7] | 0.005 |
| Margin instead of the loss: all edges | 27.2 | [3.4,50.9] | 0.025 | [5.1,49.3] | 0.016 |
| Margin instead of the loss: trust edges | 28.5 | [3.2,53.9] | 0.027 | [5.4,51.6] | 0.016 |
| Margin instead of the loss: distrust edges | 69.2 | [43.7,94.7] | <0.001 | [43.6,94.8] | <0.001 |
| Margin instead of the loss: later edges | -9.4 | [-52.2,33.5] | 0.669 | [-50.5,31.8] | 0.653 |
| Without class weights (48 splits): all edges | 7.7 | [6.3,9.0] | <0.001 | [6.1,9.2] | <0.001 |
| Without class weights (48 splits): trust edges | 4.9 | [3.0,6.9] | <0.001 | [2.8,7.1] | <0.001 |
| Without class weights (48 splits): distrust edges | 87.6 | [69.1,106.0] | <0.001 | [66.6,108.6] | <0.001 |
| Without class weights (48 splits): later edges | 1.2 | [-1.8,4.2] | 0.439 | [-2.1,4.5] | 0.471 |
| 150 rounds instead of 50 (16 splits): all edges | 20.9 | [15.0,26.8] | <0.001 | [14.5,27.3] | <0.001 |
| 150 rounds instead of 50 (16 splits): trust edges | 23.0 | [14.6,31.3] | <0.001 | [13.8,32.1] | <0.001 |
| 150 rounds instead of 50 (16 splits): distrust edges | 92.6 | [61.7,123.4] | <0.001 | [60.0,125.2] | <0.001 |
| 150 rounds instead of 50 (16 splits): later edges | 2.1 | [-7.1,11.3] | 0.652 | [-6.9,11.1] | 0.626 |

### The trace under other statistics and other training: BitcoinAlpha

| Test | Estimate | Permutation: interval | p | t test: interval | p |
| --- | --- | --- | --- | --- | --- |
| Without class centering: all edges | 18.5 | [15.7,21.4] | <0.001 | [15.2,21.9] | <0.001 |
| Without class centering: trust edges | 17.9 | [13.2,22.5] | <0.001 | [12.5,23.2] | <0.001 |
| Without class centering: distrust edges | 165.3 | [142.2,188.5] | <0.001 | [139.3,191.3] | <0.001 |
| Without class centering: later edges | -0.8 | [-6.6,4.9] | 0.786 | [-6.5,4.9] | 0.776 |
| Centered by class and degree: all edges | 16.6 | [13.6,19.5] | <0.001 | [13.3,19.9] | <0.001 |
| Centered by class and degree: trust edges | 17.7 | [13.2,22.3] | <0.001 | [12.5,23.0] | <0.001 |
| Centered by class and degree: distrust edges | 143.5 | [121.2,165.8] | <0.001 | [117.6,169.4] | <0.001 |
| Logits aligned per class: all edges | 20.0 | [16.6,23.4] | <0.001 | [15.9,24.2] | <0.001 |
| Logits aligned per class: trust edges | 21.7 | [15.8,27.5] | <0.001 | [14.8,28.6] | <0.001 |
| Logits aligned per class: distrust edges | 156.8 | [134.6,179.0] | <0.001 | [131.8,181.8] | <0.001 |
| Logits aligned per class: later edges | -6.9 | [-13.8,0.0] | 0.047 | [-13.8,0.0] | 0.051 |
| Margin instead of the loss: all edges | 3.8 | [-40.5,48.2] | 0.862 | [-34.6,42.3] | 0.844 |
| Margin instead of the loss: trust edges | 17.7 | [-28.9,64.3] | 0.456 | [-20.4,55.9] | 0.359 |
| Margin instead of the loss: distrust edges | 255.3 | [208.4,302.1] | <0.001 | [207.9,302.7] | <0.001 |
| Margin instead of the loss: later edges | -143.7 | [-228.8,-58.7] | 0.001 | [-226.6,-60.9] | <0.001 |
| Without class weights (48 splits): all edges | 20.8 | [17.4,24.2] | <0.001 | [17.2,24.4] | <0.001 |
| Without class weights (48 splits): trust edges | 20.8 | [16.9,24.7] | <0.001 | [16.7,24.8] | <0.001 |
| Without class weights (48 splits): distrust edges | 178.0 | [141.7,214.2] | <0.001 | [134.4,221.5] | <0.001 |
| Without class weights (48 splits): later edges | 0.2 | [-3.5,3.8] | 0.926 | [-4.1,4.5] | 0.938 |
| 150 rounds instead of 50 (16 splits): all edges | 31.6 | [22.8,40.5] | <0.001 | [23.5,39.8] | <0.001 |
| 150 rounds instead of 50 (16 splits): trust edges | 41.8 | [27.6,55.9] | <0.001 | [29.1,54.5] | <0.001 |
| 150 rounds instead of 50 (16 splits): distrust edges | 235.3 | [148.1,322.6] | <0.001 | [135.2,335.5] | <0.001 |
| 150 rounds instead of 50 (16 splits): later edges | -3.1 | [-16.1,9.9] | 0.639 | [-18.7,12.6] | 0.681 |

### The adversaries with other inputs and scores: BitcoinOTC

| Test | Estimate | Permutation: interval | p | t test: interval | p |
| --- | --- | --- | --- | --- | --- |
| stranger, search for trust partners, edge of a node that never existed | 0.500 | [0.498,0.502] | 0.685 | [0.498,0.502] | 0.687 |
| acquaintance, search for trust partners, edge of a node that never existed | 0.500 | [0.497,0.503] | 0.835 | [0.498,0.503] | 0.825 |
| stranger, search for distrust partners, edge of a node that never existed | 0.502 | [0.498,0.506] | 0.270 | [0.499,0.506] | 0.247 |
| acquaintance, search for distrust partners, edge of a node that never existed | 0.504 | [0.499,0.508] | 0.099 | [0.500,0.507] | 0.085 |
| stranger, search for trust partners, planted in three snapshots | 0.500 | [0.498,0.502] | 0.985 | [0.498,0.502] | 0.982 |
| stranger, search for distrust partners, planted in three snapshots | 0.502 | [0.498,0.505] | 0.273 | [0.499,0.505] | 0.245 |
| stranger, search for trust partners, gradient norm | 0.499 | [0.497,0.501] | 0.413 | [0.497,0.501] | 0.375 |
| acquaintance, search for trust partners, gradient norm | 0.500 | [0.497,0.503] | 0.942 | [0.497,0.503] | 0.943 |
| stranger, search for distrust partners, gradient norm | 0.502 | [0.498,0.506] | 0.323 | [0.498,0.506] | 0.303 |
| acquaintance, search for distrust partners, gradient norm | 0.503 | [0.499,0.507] | 0.124 | [0.499,0.507] | 0.102 |
| observer with class centering, as planned | 0.512 | [0.508,0.516] | <0.001 | [0.508,0.517] | <0.001 |
| insider without class centering | 0.521 | [0.516,0.525] | <0.001 | [0.516,0.525] | <0.001 |
| stranger, exact current graph | 0.505 | [0.503,0.508] | <0.001 | [0.503,0.508] | <0.001 |
| acquaintance, exact current graph | 0.505 | [0.502,0.508] | <0.001 | [0.503,0.508] | <0.001 |
| observer, exact current graph | 0.530 | [0.524,0.536] | <0.001 | [0.524,0.535] | <0.001 |
| insider, exact current graph | 0.522 | [0.517,0.528] | <0.001 | [0.517,0.527] | <0.001 |

### The adversaries with other inputs and scores: BitcoinAlpha

| Test | Estimate | Permutation: interval | p | t test: interval | p |
| --- | --- | --- | --- | --- | --- |
| stranger, search for trust partners, edge of a node that never existed | 0.502 | [0.499,0.505] | 0.198 | [0.499,0.505] | 0.167 |
| acquaintance, search for trust partners, edge of a node that never existed | 0.499 | [0.495,0.504] | 0.801 | [0.495,0.504] | 0.796 |
| stranger, search for distrust partners, edge of a node that never existed | 0.516 | [0.509,0.523] | <0.001 | [0.509,0.523] | <0.001 |
| acquaintance, search for distrust partners, edge of a node that never existed | 0.508 | [0.499,0.517] | 0.089 | [0.500,0.517] | 0.054 |
| stranger, search for trust partners, planted in three snapshots | 0.502 | [0.498,0.505] | 0.320 | [0.499,0.505] | 0.287 |
| stranger, search for distrust partners, planted in three snapshots | 0.515 | [0.508,0.523] | <0.001 | [0.508,0.522] | <0.001 |
| stranger, search for trust partners, gradient norm | 0.503 | [0.499,0.506] | 0.103 | [0.500,0.506] | 0.080 |
| acquaintance, search for trust partners, gradient norm | 0.498 | [0.494,0.503] | 0.496 | [0.494,0.503] | 0.471 |
| stranger, search for distrust partners, gradient norm | 0.511 | [0.503,0.518] | 0.004 | [0.504,0.518] | 0.002 |
| acquaintance, search for distrust partners, gradient norm | 0.507 | [0.498,0.516] | 0.104 | [0.499,0.516] | 0.077 |
| observer with class centering, as planned | 0.522 | [0.516,0.529] | <0.001 | [0.516,0.529] | <0.001 |
| insider without class centering | 0.517 | [0.510,0.524] | <0.001 | [0.511,0.523] | <0.001 |
| stranger, exact current graph | 0.505 | [0.502,0.509] | 0.003 | [0.502,0.509] | 0.002 |
| acquaintance, exact current graph | 0.503 | [0.498,0.507] | 0.201 | [0.498,0.507] | 0.192 |
| observer, exact current graph | 0.534 | [0.524,0.543] | <0.001 | [0.525,0.543] | <0.001 |
| insider, exact current graph | 0.529 | [0.521,0.537] | <0.001 | [0.522,0.536] | <0.001 |

## 2. Released models

All p-values in this part are corrected with Holm's method within one table.

**BitcoinOTC, removed trace, all trained edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 3.9 | [2.8,5.1] | <0.001 | [2.8,5.1] | <0.001 | same |
| Label flipping | 2.7 | [1.3,4.2] | 0.002 | [1.3,4.2] | <0.001 | same |
| Gradient ascent | 32.6 | [26.6,38.6] | <0.001 | [26.5,38.7] | <0.001 | same |
| Confidence push | 79.3 | [72.5,86.2] | <0.001 | [70.5,88.2] | <0.001 | same |
| GNNDelete | -0.5 | [-1.0,0.0] | 0.040 | [-0.9,-0.1] | 0.008 | same |
| Influence (GIF) | 2.6 | [1.6,3.7] | <0.001 | [1.7,3.6] | <0.001 | same |

**BitcoinOTC, removed trace, trust edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 4.3 | [2.4,6.3] | <0.001 | [2.2,6.5] | <0.001 | same |
| Label flipping | 3.1 | [0.2,6.0] | 0.038 | [0.0,6.3] | 0.049 | same |
| Gradient ascent | 42.5 | [32.9,52.0] | <0.001 | [33.3,51.7] | <0.001 | same |
| Confidence push | 30.4 | [26.1,34.6] | <0.001 | [26.1,34.7] | <0.001 | same |
| GNNDelete | -1.3 | [-2.2,-0.4] | 0.013 | [-2.0,-0.6] | 0.002 | same |
| Influence (GIF) | 3.8 | [1.8,5.9] | 0.002 | [2.1,5.6] | <0.001 | same |

**BitcoinOTC, removed trace, distrust edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 18.5 | [11.5,25.6] | <0.001 | [13.3,23.8] | <0.001 | same |
| Label flipping | 13.3 | [5.5,21.1] | 0.005 | [7.7,19.0] | <0.001 | same |
| Gradient ascent | 74.2 | [55.9,92.5] | <0.001 | [61.5,87.0] | <0.001 | same |
| Confidence push | 1338.1 | [1245.9,1430.3] | <0.001 | [1192.5,1483.7] | <0.001 | same |
| GNNDelete | 0.4 | [-1.1,1.9] | 0.605 | [-1.1,1.9] | 0.605 | same |
| Influence (GIF) | 1.7 | [0.6,2.8] | 0.007 | [0.6,2.8] | 0.002 | same |

**BitcoinOTC, removed trace, later edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 1.9 | [-1.1,4.8] | 1.000 | [-1.4,5.1] | 1.000 | same |
| Label flipping | -0.9 | [-5.0,3.3] | 1.000 | [-4.3,2.6] | 1.000 | same |
| Gradient ascent | 1.6 | [-3.6,6.8] | 1.000 | [-4.5,7.7] | 1.000 | same |
| Confidence push | 26.5 | [21.1,31.8] | <0.001 | [20.8,32.1] | <0.001 | same |
| GNNDelete | 0.2 | [-0.6,0.9] | 1.000 | [-0.5,0.8] | 1.000 | same |
| Influence (GIF) | 0.3 | [-1.2,1.8] | 1.000 | [-1.0,1.6] | 1.000 | same |

**BitcoinOTC, observer, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | -0.003 | [-0.008,0.002] | 1.000 | [-0.007,0.001] | 0.843 | same |
| Label flipping | -0.002 | [-0.007,0.003] | 1.000 | [-0.006,0.003] | 1.000 | same |
| Gradient ascent | -0.009 | [-0.015,-0.002] | 0.067 | [-0.015,-0.002] | 0.047 | **changes** |
| Confidence push | 0.002 | [-0.004,0.009] | 1.000 | [-0.003,0.008] | 1.000 | same |
| GNNDelete | 0.000 | [-0.002,0.001] | 1.000 | [-0.002,0.001] | 1.000 | same |
| Influence (GIF) | -0.002 | [-0.004,0.001] | 1.000 | [-0.004,0.001] | 0.843 | same |

**BitcoinOTC, insider, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | -0.004 | [-0.007,-0.001] | 0.104 | [-0.008,0.000] | 0.227 | same |
| Label flipping | -0.004 | [-0.008,-0.001] | 0.089 | [-0.009,0.000] | 0.227 | same |
| Gradient ascent | -0.034 | [-0.065,-0.004] | 0.104 | [-0.065,-0.003] | 0.138 | same |
| Confidence push | -0.055 | [-0.060,-0.050] | <0.001 | [-0.063,-0.048] | <0.001 | same |
| GNNDelete | -0.004 | [-0.011,0.004] | 0.602 | [-0.015,0.008] | 1.000 | same |
| Influence (GIF) | 0.000 | [-0.016,0.016] | 0.975 | [-0.025,0.026] | 1.000 | same |

**BitcoinOTC, search for trust partners, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| stranger, Fine-tuning | 0.000 | [-0.001,0.001] | 1.000 | [-0.001,0.001] | 1.000 | same |
| stranger, Label flipping | 0.001 | [-0.001,0.002] | 1.000 | [-0.001,0.002] | 1.000 | same |
| stranger, Gradient ascent | -0.002 | [-0.004,0.000] | 0.541 | [-0.004,0.000] | 0.380 | same |
| stranger, Confidence push | 0.000 | [-0.002,0.002] | 1.000 | [-0.002,0.002] | 1.000 | same |
| stranger, GNNDelete | 0.000 | [-0.001,0.000] | 0.810 | [-0.001,0.000] | 0.687 | same |
| stranger, Influence (GIF) | -0.001 | [-0.001,0.000] | 0.175 | [-0.001,0.000] | 0.195 | same |
| acquaintance, Fine-tuning | 0.001 | [-0.001,0.002] | 1.000 | [-0.001,0.002] | 1.000 | same |
| acquaintance, Label flipping | 0.001 | [-0.001,0.002] | 1.000 | [-0.001,0.002] | 1.000 | same |
| acquaintance, Gradient ascent | -0.002 | [-0.004,0.000] | 0.810 | [-0.004,0.000] | 0.538 | same |
| acquaintance, Confidence push | 0.004 | [0.001,0.006] | 0.068 | [0.001,0.006] | 0.019 | **changes** |
| acquaintance, GNNDelete | -0.001 | [-0.001,0.000] | 0.068 | [-0.001,0.000] | 0.176 | same |
| acquaintance, Influence (GIF) | 0.001 | [0.000,0.001] | 0.533 | [0.000,0.001] | 0.454 | same |

**BitcoinOTC, search for distrust partners, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| stranger, Fine-tuning | 0.003 | [0.000,0.006] | 0.892 | [0.000,0.006] | 0.760 | same |
| stranger, Label flipping | -0.002 | [-0.005,0.002] | 1.000 | [-0.006,0.003] | 1.000 | same |
| stranger, Gradient ascent | -0.008 | [-0.012,-0.003] | 0.028 | [-0.013,-0.002] | 0.071 | **changes** |
| stranger, Confidence push | 0.002 | [-0.002,0.006] | 1.000 | [-0.002,0.006] | 1.000 | same |
| stranger, GNNDelete | 0.001 | [0.000,0.002] | 1.000 | [0.000,0.002] | 1.000 | same |
| stranger, Influence (GIF) | -0.001 | [-0.003,0.002] | 1.000 | [-0.003,0.002] | 1.000 | same |
| acquaintance, Fine-tuning | 0.002 | [-0.003,0.006] | 1.000 | [-0.003,0.006] | 1.000 | same |
| acquaintance, Label flipping | -0.002 | [-0.008,0.004] | 1.000 | [-0.007,0.003] | 1.000 | same |
| acquaintance, Gradient ascent | -0.004 | [-0.011,0.003] | 1.000 | [-0.010,0.002] | 1.000 | same |
| acquaintance, Confidence push | -0.004 | [-0.010,0.002] | 1.000 | [-0.009,0.002] | 1.000 | same |
| acquaintance, GNNDelete | 0.000 | [-0.001,0.002] | 1.000 | [-0.001,0.002] | 1.000 | same |
| acquaintance, Influence (GIF) | 0.001 | [-0.001,0.003] | 1.000 | [-0.001,0.004] | 1.000 | same |

**BitcoinAlpha, removed trace, all trained edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 28.1 | [23.3,32.9] | <0.001 | [21.9,34.3] | <0.001 | same |
| Label flipping | 3.8 | [1.2,6.3] | 0.016 | [1.3,6.2] | 0.010 | same |
| Gradient ascent | 50.8 | [40.3,61.3] | <0.001 | [40.6,61.0] | <0.001 | same |
| Confidence push | 84.2 | [71.4,97.1] | <0.001 | [72.7,95.8] | <0.001 | same |
| GNNDelete | -0.5 | [-2.5,1.5] | 1.000 | [-2.8,1.8] | 1.000 | same |
| Influence (GIF) | 0.2 | [-0.6,1.1] | 1.000 | [-0.5,1.0] | 1.000 | same |

**BitcoinAlpha, removed trace, trust edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 44.9 | [35.6,54.2] | <0.001 | [33.2,56.6] | <0.001 | same |
| Label flipping | 7.1 | [2.0,12.2] | 0.026 | [2.3,11.9] | 0.012 | same |
| Gradient ascent | 61.1 | [45.4,76.8] | <0.001 | [44.7,77.4] | <0.001 | same |
| Confidence push | 55.3 | [49.9,60.7] | <0.001 | [44.5,66.1] | <0.001 | same |
| GNNDelete | 0.0 | [-3.1,3.0] | 1.000 | [-3.6,3.6] | 1.000 | same |
| Influence (GIF) | 0.1 | [-1.6,1.9] | 1.000 | [-1.4,1.7] | 1.000 | same |

**BitcoinAlpha, removed trace, distrust edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 136.3 | [97.3,175.4] | <0.001 | [103.1,169.6] | <0.001 | same |
| Label flipping | 31.8 | [24.4,39.2] | <0.001 | [26.3,37.4] | <0.001 | same |
| Gradient ascent | 370.1 | [251.3,488.9] | <0.001 | [299.7,440.5] | <0.001 | same |
| Confidence push | 2414.8 | [2242.1,2587.4] | <0.001 | [2142.2,2687.3] | <0.001 | same |
| GNNDelete | 6.5 | [-17.5,30.4] | 0.582 | [-10.9,23.8] | 0.465 | same |
| Influence (GIF) | 2.4 | [0.4,4.5] | 0.039 | [0.9,4.0] | 0.005 | same |

**BitcoinAlpha, removed trace, later edges**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | -8.2 | [-20.7,4.4] | 0.762 | [-19.9,3.6] | 0.519 | same |
| Label flipping | 0.9 | [-2.1,4.0] | 0.861 | [-1.9,3.7] | 0.883 | same |
| Gradient ascent | 6.7 | [-10.6,24.0] | 0.861 | [-10.3,23.7] | 0.883 | same |
| Confidence push | 11.8 | [1.6,22.0] | 0.149 | [4.1,19.5] | 0.015 | **changes** |
| GNNDelete | 3.6 | [-0.3,7.6] | 0.354 | [-0.7,8.0] | 0.497 | same |
| Influence (GIF) | 3.0 | [-2.6,8.5] | 0.848 | [-0.5,6.5] | 0.497 | same |

**BitcoinAlpha, observer, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | 0.000 | [-0.008,0.007] | 1.000 | [-0.007,0.007] | 1.000 | same |
| Label flipping | -0.025 | [-0.033,-0.018] | <0.001 | [-0.034,-0.017] | <0.001 | same |
| Gradient ascent | -0.021 | [-0.034,-0.008] | 0.013 | [-0.034,-0.008] | 0.010 | same |
| Confidence push | -0.008 | [-0.017,0.001] | 0.215 | [-0.018,0.002] | 0.386 | same |
| GNNDelete | -0.005 | [-0.010,0.000] | 0.161 | [-0.011,0.001] | 0.386 | same |
| Influence (GIF) | 0.000 | [-0.003,0.003] | 1.000 | [-0.003,0.003] | 1.000 | same |

**BitcoinAlpha, insider, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| Fine-tuning | -0.048 | [-0.078,-0.018] | 0.009 | [-0.083,-0.012] | 0.034 | same |
| Label flipping | 0.001 | [-0.004,0.006] | 1.000 | [-0.005,0.007] | 1.000 | same |
| Gradient ascent | -0.076 | [-0.102,-0.049] | <0.001 | [-0.109,-0.043] | <0.001 | same |
| Confidence push | -0.059 | [-0.065,-0.053] | <0.001 | [-0.068,-0.050] | <0.001 | same |
| GNNDelete | -0.025 | [-0.038,-0.013] | 0.002 | [-0.049,-0.002] | 0.103 | **changes** |
| Influence (GIF) | 0.005 | [-0.020,0.029] | 1.000 | [-0.028,0.037] | 1.000 | same |

**BitcoinAlpha, search for trust partners, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| stranger, Fine-tuning | 0.002 | [-0.001,0.006] | 1.000 | [-0.001,0.005] | 1.000 | same |
| stranger, Label flipping | -0.001 | [-0.003,0.001] | 1.000 | [-0.002,0.001] | 1.000 | same |
| stranger, Gradient ascent | 0.000 | [-0.003,0.003] | 1.000 | [-0.003,0.003] | 1.000 | same |
| stranger, Confidence push | 0.004 | [0.001,0.006] | 0.033 | [0.002,0.006] | 0.007 | same |
| stranger, GNNDelete | -0.003 | [-0.005,-0.001] | 0.037 | [-0.005,-0.001] | 0.010 | same |
| stranger, Influence (GIF) | 0.000 | [-0.001,0.002] | 1.000 | [0.000,0.001] | 1.000 | same |
| acquaintance, Fine-tuning | 0.002 | [-0.002,0.006] | 1.000 | [-0.002,0.006] | 1.000 | same |
| acquaintance, Label flipping | -0.003 | [-0.006,-0.001] | 0.109 | [-0.006,-0.001] | 0.150 | same |
| acquaintance, Gradient ascent | 0.001 | [-0.004,0.005] | 1.000 | [-0.003,0.005] | 1.000 | same |
| acquaintance, Confidence push | 0.010 | [0.007,0.014] | <0.001 | [0.007,0.014] | 0.001 | same |
| acquaintance, GNNDelete | -0.004 | [-0.008,-0.001] | 0.187 | [-0.007,-0.002] | 0.021 | **changes** |
| acquaintance, Influence (GIF) | 0.000 | [-0.001,0.001] | 1.000 | [-0.001,0.001] | 1.000 | same |

**BitcoinAlpha, search for distrust partners, own request minus others**

| Method | Estimate | t test: interval | p | Permutation: interval | p | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| stranger, Fine-tuning | -0.011 | [-0.020,-0.003] | 0.170 | [-0.020,-0.002] | 0.175 | same |
| stranger, Label flipping | -0.006 | [-0.014,0.002] | 1.000 | [-0.013,0.001] | 0.960 | same |
| stranger, Gradient ascent | -0.001 | [-0.019,0.017] | 1.000 | [-0.017,0.015] | 1.000 | same |
| stranger, Confidence push | 0.001 | [-0.008,0.009] | 1.000 | [-0.008,0.009] | 1.000 | same |
| stranger, GNNDelete | 0.001 | [-0.008,0.011] | 1.000 | [-0.007,0.010] | 1.000 | same |
| stranger, Influence (GIF) | -0.002 | [-0.005,0.001] | 1.000 | [-0.005,0.001] | 1.000 | same |
| acquaintance, Fine-tuning | 0.003 | [-0.009,0.015] | 1.000 | [-0.009,0.014] | 1.000 | same |
| acquaintance, Label flipping | -0.003 | [-0.011,0.005] | 1.000 | [-0.012,0.005] | 1.000 | same |
| acquaintance, Gradient ascent | -0.007 | [-0.025,0.011] | 1.000 | [-0.025,0.011] | 1.000 | same |
| acquaintance, Confidence push | -0.001 | [-0.014,0.012] | 1.000 | [-0.010,0.009] | 1.000 | same |
| acquaintance, GNNDelete | -0.003 | [-0.014,0.008] | 1.000 | [-0.013,0.006] | 1.000 | same |
| acquaintance, Influence (GIF) | 0.000 | [-0.003,0.003] | 1.000 | [-0.003,0.003] | 1.000 | same |
