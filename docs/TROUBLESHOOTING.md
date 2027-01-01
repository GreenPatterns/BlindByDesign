# Troubleshooting

Start with `python scripts/smoke_test.py`. It names the part that does not work. Every script explains its options with `--help`.

## Installation

| Problem | Solution |
| --- | --- |
| `No matching distribution found for torch==2.4.0+cpu` | Use Python 3.10, 3.11 or 3.12 on Linux with an x86-64 processor. There are no such packages for other systems. `requirements.txt` must be read as a whole, because its third line names the address of the packages |
| `python3.10: command not found` in `make setup` | Name another Python: `make setup BASE=python3.11` |
| `pip` downloads several gigabytes of `nvidia-...` packages | The line `--extra-index-url` of `requirements.txt` was left out. Delete `.venv` and install with `pip install -r requirements.txt -c constraints.txt` |
| `pip` reports a conflict with packages that you have already | Use an empty environment: `make setup` creates one in `.venv` |
| No internet on the compute machine | Run `pip download -r requirements.txt -c constraints.txt -d wheels` on a machine with internet, copy `wheels/`, and install with `pip install --no-index --find-links wheels -r requirements.txt` |
| CUDA errors, or a GPU that is not used | Nothing here uses a GPU. Hide it with `export CUDA_VISIBLE_DEVICES=` if another PyTorch in your environment complains |
| `smoke test: files ... missing` | The download is not complete. Clone again, or unpack the ZIP again. `sha256sum --quiet -c SHA256SUMS` names every file that differs |

## Recomputing the numbers

| Problem | Solution |
| --- | --- |
| `numbers: ... differ` | Compare your package versions with `constraints.txt`. We know no case with these versions. If you changed `configs/`, run `git checkout configs`, and check that `BBD_CONFIGS`, `BBD_OUT` and `BBD_RESULTS` are not set |
| The command was interrupted | Add `--resume`. Finished steps are not computed again |
| Too little memory (`Killed`, exit code 137) | Use fewer processes, for example `--workers 2`. One process needs up to 3 GB |
| A step fails | Its error is on the screen and in `results/reproduced/log.txt`. Run the step alone: `python scripts/analyze.py <graph> <section>` |
| `pdflatex is not on the PATH` | Leave out `--latex`. Only the fonts of the plots change |

## Training

| Problem | Solution |
| --- | --- |
| The scores of a retrained model differ from the archive | Small differences are normal on another type of processor. [REPRODUCIBILITY.md](REPRODUCIBILITY.md#what-repeats-exactly) says how large they may be |
| Runs fail | Their errors are in `runs/<name>/failed/`. Move a file back to `queue/` to repeat the run |
| The computer or the job was stopped | Start `scripts/run_queue.py` again with the same `--output`. Open runs go back to the queue, finished ones are not repeated |
| The workers do not stop | They wait for new runs as many minutes as `--idle` says. `touch runs/<name>/queue/STOP` ends them after their current run |
| `... exists. Delete this file to start again` | Delete `runs/<name>/queue/STOP` |
| Training is slow | One run uses one core. More workers than cores slow all of them down. Inside a container or a batch job, count the cores that you really have with `nproc` |
| `This command trains or attacks models and needs a folder of its own` | Add `--output runs/<name>`. The archive in `results/scores` is never overwritten |
| `Permission denied` when writing | The repository lies in a folder that you cannot write to. Name another folder with `--output` |

## Published evaluations

| Problem | Solution |
| --- | --- |
| `third_party/... is missing` | Run `python scripts/fetch_third_party.py` |
| `the file differs from the one that the paper used` | The authors changed or moved a file. `third_party/FILES.txt` names repository, version and hash. All stored results are in the archive, so levels 1 to 3 work without these files |
| The download of Cora, CiteSeer, PubMed, DBLP or Amazon Photo fails | PyTorch Geometric loads them from the servers of their authors. Delete the folder of the graph in `third_party/datasets/` and try again later |
