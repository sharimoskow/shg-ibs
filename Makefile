.PHONY: help install test reduced full figures

help:
	@echo "install   Install the package and test dependencies"
	@echo "test      Run the unit tests"
	@echo "reduced   Reduced model experiments (Section 5 of the paper)"
	@echo "full      Full model experiments (Section 6)"
	@echo "figures   Figures for the paper, from the saved results"

install:
	python3 -m pip install -e ".[test]"

test:
	python3 -m pytest -q

reduced:
	python3 run_fine_2d.py --example gaussian --gamma 0.35 --order 11 --output output/hc_gaussian_g0.35
	python3 run_fine_2d.py --example gaussian --gamma 0.5 --order 11 --output output/hc_gaussian_g0.5
	python3 run_fine_2d.py --example gaussian --gamma 0.6 --order 11 --output output/hc_gaussian_g0.6
	python3 run_fine_2d.py --example piecewise --gamma 0.3 --order 11 --output output/hc_piecewise_g0.3

full:
	python3 run_full_shg_2d.py --eta1-amplitude 0.02 --gamma 1.0 --output output/full_shg_g1_a002
	python3 run_full_shg_2d.py --eta1-amplitude 0.06 --gamma 1.0 --output output/full_shg_g1_a006
	python3 run_full_shg_2d.py --eta1-amplitude 0.06 --gamma 0.5 --output output/full_shg_g05_a006

figures:
	python3 make_paper_figures.py
	cp output/full_shg_g1_a006/full_shg.png output/paper_figures/full_shg.png
