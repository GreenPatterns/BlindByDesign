# Table 8

| Attack or method | OTC stranger trust | OTC stranger distrust | OTC acquaint. trust | OTC acquaint. distrust | OTC observer | OTC insider | Alpha stranger trust | Alpha stranger distrust | Alpha acquaint. trust | Alpha acquaint. distrust | Alpha observer | Alpha insider |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Without unlearning: success of the adversary (chance: 0.5)** | | | | | | | | | | | | |
| Main analysis (Table 4) | 0.499 | 0.502 | 0.500 | 0.504 | 0.512 ^ | 0.517 ^ | 0.503 | 0.516 ^ | 0.499 | 0.509 | 0.522 ^ | 0.516 ^ |
| Placebo: node that never existed | 0.500 | 0.502 | 0.500 | 0.504 | -- | -- | 0.502 | 0.516 ^ | 0.499 | 0.508 | -- | -- |
| Edge planted in three snapshots | 0.500 | 0.502 | -- | -- | -- | -- | 0.502 | 0.515 ^ | -- | -- | -- | -- |
| Gradient norm instead of logit | 0.499 | 0.502 | 0.500 | 0.503 | -- | -- | 0.503 | 0.511 ^ | 0.498 | 0.507 | -- | -- |
| Class centering switched | -- | -- | -- | -- | 0.512 ^ | 0.521 ^ | -- | -- | -- | -- | 0.522 ^ | 0.517 ^ |
| Exact current graph: whole group deleted | 0.505 ^ | 0.504 | 0.505 ^ | 0.502 | 0.530 ^ | 0.522 ^ | 0.505 ^ | 0.515 ^ | 0.503 | 0.520 ^ | 0.534 ^ | 0.529 ^ |
| Graph with another group deleted | 0.506 ^ | 0.505 ^ | 0.505 ^ | 0.504 | 0.498 | 0.509 ^ | 0.506 ^ | 0.498 | 0.507 ^ | 0.492 | 0.502 | 0.501 |
| Difference of these two (no evidence: 0) | -0.001 | -0.001 | 0.000 | -0.002 | 0.032 ^ | 0.014 ^ | -0.001 | 0.017 ^ | -0.004 | 0.028 ^ | 0.032 ^ | 0.027 ^ |
| Widest 95% interval | ±0.003 | ±0.007 | ±0.004 | ±0.009 | ±0.008 | ±0.009 | ±0.004 | ±0.015 | ±0.006 | ±0.016 | ±0.012 | ±0.012 |
| **After unlearning: success when the node was deleted minus success when others were deleted (no change: 0)** | | | | | | | | | | | | |
| Exact retraining (ideal) | 0.000 | 0.000 | -0.002 | 0.000 | -0.015 | -0.019 | -0.002 | -0.021 | 0.002 | -0.018 | -0.015 | -0.008 |
| Fine-tuning | 0.000 | 0.003 | 0.001 | 0.002 | -0.003 | -0.004 | 0.002 | -0.011 | 0.002 | 0.003 | 0.000 | -0.048 |
| Label flipping | 0.001 | -0.002 | 0.001 | -0.002 | -0.002 | -0.004 | -0.001 | -0.006 | -0.003 | -0.003 | -0.025 | 0.001 |
| Gradient ascent | -0.002 | -0.008 | -0.002 | -0.004 | -0.009 | -0.034 | 0.000 | -0.001 | 0.001 | -0.007 | -0.021 | -0.076 |
| GNNDelete | 0.000 | 0.001 | -0.001 | 0.000 | 0.000 | -0.004 | -0.003 | 0.001 | -0.004 | -0.003 | -0.005 | -0.025 |
| Influence (GIF) | -0.001 | -0.001 | 0.001 | 0.001 | -0.002 | 0.000 | 0.000 | -0.002 | 0.000 | 0.000 | 0.000 | 0.005 |
| Confidence push | 0.000 | 0.002 | 0.004 | -0.004 | 0.002 | -0.055 | 0.004 | 0.001 | 0.010 | -0.001 | -0.008 | -0.059 |
| Widest 95% interval | ±0.003 | ±0.008 | ±0.004 | ±0.007 | ±0.008 | ±0.030 | ±0.005 | ±0.018 | ±0.008 | ±0.018 | ±0.013 | ±0.030 |

^ significantly above chance or 0, ~ significantly changed by the deletion
