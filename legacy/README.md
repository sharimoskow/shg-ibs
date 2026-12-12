# Earlier experiments

These scripts and modules are from earlier stages of the project. They are
not used for the results in the paper. They use Neumann boundary
conditions, dense solvers and smaller grids.

- `src/shg_ibs.py`, `src/shg_ibs_2d.py`: one- and two-dimensional dense solvers
- `shg_ibs/`: package that collects their public functions
- `run_demo.py`, `run_demo_2d.py`, `run_refined_2d.py`, `run_piecewise_2d.py`,
  `run_piecewise_refined_2d.py`, `run_piecewise_samegrid_validation.py`,
  `run_gaussian_twogrid_2d.py`, `run_born_twogrid_debug.py`: experiments
- `tests/`: their unit tests

They are self-contained. Run them from inside this folder, for example

    cd legacy
    python3 -m unittest discover tests
    python3 run_demo.py
