# Table 4

| No. | Test | OTC first set | OTC p (Holm) | OTC second set | Alpha first set | Alpha p (Holm) | Alpha second set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Trace: how much better models fit the edges of a node that they were trained on, in mnat (thousandths of a nat) per edge (no trace: 0)** | | | | | | | |
| 1 | All trained edges (primary test) | 9.7±1.6 ^ | <0.001 | 2.5±2.7 | 18.3±2.9 ^ | <0.001 | 1.3±4.6 |
| 2 | Trust edges | 10.3±2.5 ^ | <0.001 | 0.1±4.4 | 17.9±4.6 ^ | <0.001 | -4.1±7.4 |
| 3 | Distrust edges | 54.7±8.6 ^ | <0.001 | 63.9±18.0 ^ | 159.4±23.0 ^ | <0.001 | 83.5±38.4 ^ |
| 4 | Distrust edges, trained without class weights | 87.6±18.5 ^ | <0.001 | -- | 178.0±36.3 ^ | <0.001 | -- |
| 5 | Edges in the loss minus edges withheld from the loss | 10.4±3.1 ^ | <0.001 | -- | 23.1±5.9 ^ | <0.001 | -- |
| 6 | Trained edges minus later edges (never trained on) | 7.5±3.0 ^ | <0.001 | 4.1±5.6 | 22.9±8.3 ^ | <0.001 | 0.2±9.5 |
| **Success of an adversary with only the node deleted from the graph: how often it picks the right one of two (chance: 0.5)** | | | | | | | |
| 7 | Stranger finds trust partners | 0.499±0.002 | 0.76 | -- | 0.503±0.003 | 0.26 | -- |
| 8 | Acquaintance finds trust partners | 0.500±0.003 | 0.80 | -- | 0.499±0.004 | 0.71 | -- |
| 9 | Observer reads labels | 0.512±0.004 ^ | <0.001 | 0.504±0.008 | 0.522±0.007 ^ | <0.001 | 0.511±0.014 |
| 10 | Insider detects training | 0.517±0.004 ^ | <0.001 | 0.509±0.008 | 0.516±0.006 ^ | <0.001 | 0.508±0.012 |
| + | Stranger finds distrust partners | 0.502±0.004 | 0.30 | 0.496±0.009 | 0.516±0.007 ^ | <0.001 | 0.514±0.014 |
| + | the same with a node that never existed (placebo) | 0.502±0.004 | (0.27) | 0.497±0.009 | 0.516±0.007 ^ | (<0.001) | 0.514±0.014 |
| + | Acquaintance finds distrust partners | 0.504±0.004 | 0.21 | 0.498±0.010 | 0.509±0.009 | 0.17 | 0.504±0.018 |
| **Evidence about the node: success with its whole group deleted minus success with another group deleted (no evidence: 0; stranger and acquaintance: Table 8)** | | | | | | | |
| + | Observer reads labels | 0.032±0.008 ^ | (<0.001) | -- | 0.032±0.012 ^ | (<0.001) | -- |
| + | Insider detects training | 0.014±0.009 ^ | (0.004) | -- | 0.027±0.012 ^ | (<0.001) | -- |

^ significant at 5% (colored in the paper)
