# The steps of an artifact evaluation. `make` or `make help` lists them. Every target is a thin layer over a script in scripts/.
VENV    ?= .venv
BASE    ?= python3.10
# the virtual environment if `make setup` has made one, otherwise the python of the active environment
PYTHON  ?= $(shell [ -x $(VENV)/bin/python ] && echo $(VENV)/bin/python || echo python)
WORKERS ?= 8
OUTPUT  ?= runs/full
# training and tests have their own defaults; WORKERS changes them only if you set it, as in `make test WORKERS=4`
IF_SET   = $(if $(filter-out file,$(origin WORKERS)),--workers $(WORKERS))
S        = scripts

.DEFAULT_GOAL := help
.PHONY: help setup third-party prepare-data smoke-test quick reproduce-main reproduce-ablations reproduce-all full generate-tables generate-figures verify-results independent-check test test-quick experiment queue-full run-full checksums clean

help:  ## list the targets
	@grep -hE '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-20s %s\n", $$1, $$2}'

setup:  ## create .venv and install the pinned packages (1 minute)
	$(BASE) -m venv $(VENV)
	$(VENV)/bin/pip install --quiet --disable-pip-version-check -r requirements.txt -c constraints.txt
	@echo "installed in $(VENV); next: make smoke-test"

prepare-data:  ## check both graphs and print their statistics (10 seconds)
	$(PYTHON) $(S)/prepare_data.py

third-party:  ## download the code of other authors, needed only for the published evaluations (10 seconds)
	$(PYTHON) $(S)/fetch_third_party.py

smoke-test:  ## check the installation (10 to 30 seconds)
	$(PYTHON) $(S)/smoke_test.py

quick: smoke-test  ## LEVEL 1: installation, and the main table from the archived scores (1 minute)
	$(PYTHON) $(S)/reproduce.py "Table 4" "Figure 4" --workers $(WORKERS)
	$(PYTHON) $(S)/show.py "Table 4" --from reproduced

experiment:  ## train ten models from scratch and test them for a trace (4 to 8 minutes on ten cores)
	$(PYTHON) $(S)/quick_experiment.py $(IF_SET)

reproduce-main:  ## LEVEL 2: the central claims: Tables 2 to 4, Figures 1 to 3, and an independent check (2 minutes)
	$(PYTHON) $(S)/reproduce.py --group main --workers $(WORKERS)
	$(MAKE) --no-print-directory independent-check

reproduce-ablations:  ## controls, robustness and settings: Tables 6 to 9, Figures 2 and 4 (1 minute)
	$(PYTHON) $(S)/reproduce.py --group ablations --workers $(WORKERS)

reproduce-all:  ## all 4,180 numbers, all tables and plots (1 to 2 minutes)
	$(PYTHON) $(S)/reproduce.py --workers $(WORKERS)

full: reproduce-all independent-check test experiment  ## LEVEL 3: everything above, all tests, and eleven models from scratch (20 minutes)
	$(PYTHON) $(S)/retrain_model.py bitcoinalpha 0 0

generate-tables:  ## print all tables of the paper from your own results
	@for t in 2 3 4 5 6 7 8 9; do $(PYTHON) $(S)/show.py "Table $$t" --from reproduced; echo; done

generate-figures:  ## draw Figures 2 to 4 from your own results (5 seconds)
	$(PYTHON) $(S)/make_figures.py

verify-results:  ## compare the results that are there with the paper, without computing them again
	$(PYTHON) $(S)/reproduce.py --compare

independent-check:  ## the two main traces with 30 lines of NumPy that use none of our code (20 seconds)
	$(PYTHON) $(S)/export_scores.py bitcoinotc results/reproduced/plain/bitcoinotc
	$(PYTHON) $(S)/independent_check.py results/reproduced/plain/bitcoinotc
	$(PYTHON) $(S)/export_scores.py bitcoinalpha results/reproduced/plain/bitcoinalpha
	$(PYTHON) $(S)/independent_check.py results/reproduced/plain/bitcoinalpha

test:  ## all known-answer tests (8 to 12 minutes)
	$(PYTHON) $(S)/run_tests.py $(IF_SET)

test-quick:  ## the tests that take less than a minute each (2 minutes)
	$(PYTHON) $(S)/run_tests.py --quick $(IF_SET)

queue-full:  ## list all runs of the paper in OUTPUT (default runs/full)
	$(PYTHON) $(S)/queue_runs.py --output $(OUTPUT)

run-full:  ## work off that list with WORKERS cores; about 1,395 core-hours in total, can be stopped and continued
	$(PYTHON) $(S)/run_queue.py --output $(OUTPUT) --workers $(WORKERS)

checksums:  ## write SHA256SUMS again after you changed files
	git ls-files | grep -vE '^(SHA256SUMS|\.git.*)$$' | LC_ALL=C sort | xargs -d '\n' sha256sum > SHA256SUMS

clean:  ## delete results/reproduced and the small experiment; keeps runs/full and the downloads
	rm -rf results/reproduced runs/quick
