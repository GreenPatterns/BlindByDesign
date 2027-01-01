# Table 6

| Statistic or training | OTC all | OTC trust | OTC distrust | OTC later | Alpha all | Alpha trust | Alpha distrust | Alpha later |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Main analysis (tests 1 to 3 in Table 4) | 9.7±1.6 ^ | 10.3±2.5 ^ | 54.7±8.6 ^ | 4.4±2.6 ^ | 18.3±2.9 ^ | 17.9±4.6 ^ | 159.4±23.0 ^ | -2.3±5.7 |
| **Other statistics** | | | | | | | | |
| Without class centering | 9.7±1.6 ^ | 10.3±2.5 ^ | 55.3±8.6 ^ | 3.1±2.3 ^ | 18.5±2.8 ^ | 17.9±4.6 ^ | 165.3±23.1 ^ | -0.8±5.8 |
| Centered by class and degree | 9.7±1.7 ^ | 10.2±2.5 ^ | 53.9±8.6 ^ | -- | 16.6±2.9 ^ | 17.7±4.6 ^ | 143.5±22.3 ^ | -- |
| Logits aligned per class | 11.7±2.1 ^ | 12.1±3.3 ^ | 52.5±8.7 ^ | 5.7±3.8 ^ | 20.0±3.4 ^ | 21.7±5.9 ^ | 156.8±22.2 ^ | -6.9±6.9 v |
| Margin instead of the loss | 27.2±23.8 ^ | 28.5±25.3 ^ | 69.2±25.5 ^ | -9.4±42.8 | 3.8±44.3 | 17.7±46.6 | 255.3±46.8 ^ | -143.7±85.1 v |
| **Other training** | | | | | | | | |
| Without class weights (48 splits) | 7.7±1.4 ^ | 4.9±2.0 ^ | 87.6±18.5 ^ | 1.2±3.0 | 20.8±3.4 ^ | 20.8±3.9 ^ | 178.0±36.3 ^ | 0.2±3.7 |
| 150 rounds instead of 50 (16 splits) | 20.9±5.9 ^ | 23.0±8.4 ^ | 92.6±30.8 ^ | 2.1±9.2 | 31.6±8.8 ^ | 41.8±14.1 ^ | 235.3±87.2 ^ | -3.1±13.0 |
| For scale: loss without training on the node | 175 | 269 | 184 | 191 | 114 | 167 | 353 | 63 |

^ significantly above 0, v significantly below 0
