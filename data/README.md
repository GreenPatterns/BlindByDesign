# Data

The repository contains both trust graphs. You do not have to download anything.

| | BitcoinOTC | BitcoinAlpha |
| --- | --- | --- |
| Content | who rated whom on a platform for trading Bitcoin, from -10 (total distrust) to 10 (total trust) | the same for another platform |
| Nodes | 5,881 | 3,783 |
| Edges | 35,592 | 24,186 |
| Distrust edges | 10.0% | 6.4% |
| Period | 2010-11-08 to 2016-01-25 | 2010-11-08 to 2016-01-22 |
| Edges in the loss | 29,679 | 20,955 |
| Later edges, never in the loss | 5,913 | 3,231 |
| Audited nodes, first and second set | 265 and 265 | 94 and 94 |
| Size | 1.3 MB | 0.8 MB |

**Source.** `soc-sign-bitcoin-otc` and `soc-sign-bitcoin-alpha` of the Stanford Network Analysis Project (SNAP), https://snap.stanford.edu/data. The original terms of SNAP apply. Please cite S. Kumar, F. Spezzano,
V. S. Subrahmanian and C. Faloutsos, *Edge Weight Prediction in Weighted Signed Networks*, ICDM 2016.

**People.** The ratings come from real people under platform accounts. The files contain numbers only and no account names. Do not try to find out who is behind a number. See "Security, privacy and ethics" in the [README](../README.md#10-security-privacy-and-ethics).

## Files

| File | Content |
| --- | --- |
| `graphs/<graph>.csv` | `source,target,rating,time` in the order of time, with the numbers of SNAP and the time in seconds since 1970 |
| `graphs/<graph>-rating.txt` | the same edges in the same order, separated by tabs: source, target, `1 0` for trust or `0 1` for distrust. Nodes are numbered from 0 in the order of their SNAP numbers |
| `audited_nodes/<graph>.json` | the first set of audited nodes, with the numbers of `-rating.txt` |

Every other file addresses an edge by its row in `-rating.txt`, counted from 0.

## Preprocessing

`scripts/prepare_data.py` makes the files from the original downloads in three steps:

1. Sort the ratings by time. Ratings with the same time keep the order of SNAP.
2. Call an edge *trust* if its rating is positive, and *distrust* otherwise.
3. Number the nodes from 0.

Nothing is filtered out. The code then does the rest when it loads a graph (`src/blindbydesign/core/world.py`):

- It cuts the time span into 22 snapshots of equal length and gives them to four clients in the order of time (6, 6, 5 and 5 snapshots).
- The last snapshot of each client never enters the loss. Its edges serve as a control and measure the utility. There is no other split into training and test data.
- In each split, it divides the audited nodes at random into five groups. The seeds are in `configs/design.yaml`.
- It draws the second set of audited nodes by the same rule from all other nodes: half of them have more than 20 edges, the others 4 to 20, and each has at least one trust edge.

The first set was drawn by the same rule for our earlier exploratory runs. The script of that draw is not part of this repository, so the file `audited_nodes/<graph>.json` is the record of it.

## Check the files

```bash
python scripts/prepare_data.py               # checksums and statistics; needs no internet
python scripts/prepare_data.py --download    # makes the files again from the SNAP downloads and compares them
```

## Data of other authors

The published evaluations use Cora, CiteSeer, PubMed, DBLP and Amazon Photo. PyTorch Geometric downloads them into `third_party/datasets/` when a run needs them (about 120 MB). `scripts/fetch_third_party.py` downloads the trust
network of Advogato with the code of Guardian. We do not redistribute any of these files.

## Your own graph

`python scripts/add_graph.py <name> <edges.csv>` adds a graph with the same kind of edges. See [EXTENDING.md](../docs/EXTENDING.md#a-graph-of-your-own).
