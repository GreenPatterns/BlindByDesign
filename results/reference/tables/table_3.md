# Table 3

| Data | Original | Retrain | Range | Own method (printed) | Single edges (null 0.5) |
| --- | --- | --- | --- | --- | --- |
| **IDEA: AUC of link stealing (lower is better)** | | | | | |
| Cora | 0.881 | 0.886 | -0.0057±0.0013 | 0.876 (0.501) | 0.444±0.007 |
| CiteSeer | 0.831 | 0.835 | -0.0044±0.0037 | 0.816 | 0.463±0.007 |
| PubMed | 0.736 | 0.738 | -0.0019±0.0028 | 0.724 | 0.499±0.002 |
| **GNNDelete: AUC of remaining against deleted edges (higher is better)** | | | | | |
| DBLP | 0.497 | 0.508 | 0.0110±0.0025 | -- (0.748) | 0.565±0.008 |
| PubMed | 0.490 | 0.506 | 0.0167±0.0019 | -- (0.739) | 0.568±0.008 |
| **GNNDelete: membership ratio (higher is better)** | | | | | |
| DBLP | 1.000 | 1.065 | 0.0652±0.0098 | -- (1.266) | -- |
| PubMed | 1.000 | 1.029 | 0.0285±0.0073 | -- | -- |
| **Lethe: AUC of link stealing (lower is better)** | | | | | |
| Photo, easy | 0.913 | 0.913 | -0.0007±0.0010 | -- | 0.499±0.002 |
| Photo, hard | 0.645 | 0.649 | -0.0035±0.0096 | -- | 0.499±0.002 |
| **Usual link attack on our own models: AUC (lower is better)** | | | | | |
| BitcoinOTC | 0.590 | 0.567 | 0.0227±0.0063 | -- | -- |
| BitcoinAlpha | 0.604 | 0.580 | 0.0240±0.0061 | -- | -- |
