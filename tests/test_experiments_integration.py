"""End-to-end smoke tests of each experiment's scenario function at a tiny
Monte Carlo scale, writing into a temporary results directory."""

import os

import numpy as np
import pytest

from src import config


@pytest.fixture(autouse=True)
def _tiny_scale(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "N_MC_RUN", 500)
    monkeypatch.setattr(config, "EXP2_N_MC_RUN_HEAVY", 200)
    monkeypatch.setattr(config, "PP_QQ_GRID_POINTS", 19)
    monkeypatch.chdir(tmp_path)
    os.makedirs("results", exist_ok=True)
    yield


def test_exp1_run_scenario():
    from exp.exp1 import run_scenario
    rng = np.random.default_rng(0)
    result = run_scenario(15, "erdos_renyi", rng)
    assert result["n_mc"] == 500
    assert np.isfinite(result["max_abs_pp_diff"])
    assert np.isfinite(result["max_abs_qq_diff"])


def test_exp2_run_scenario():
    from exp.exp2 import run_scenario
    rng = np.random.default_rng(0)
    result = run_scenario(15, 15, "contagion", 500, rng)
    assert result["n_mc"] == 500
    assert np.isfinite(result["max_abs_pp_diff"])


def test_exp3_run_scenario():
    from exp.exp3 import run_scenario
    rng = np.random.default_rng(0)
    result = run_scenario(15, "erdos_renyi", rng)
    assert result["n"] == config.EXP3_N
    assert np.isfinite(result["max_abs_qq_diff"])


def test_exp4_simulate_case_all_cases_run():
    from exp.exp4 import simulate_case
    rng = np.random.default_rng(0)
    for case in config.EXP4_CASES:
        s = simulate_case("erdos_renyi", case, 10, rng)
        assert s.shape == (config.N_MC_RUN,)
        assert np.all(s >= 0.0)


def test_exp4_main_writes_result_files(tmp_path):
    monkeypatch_cases = config.EXP4_CASES
    import importlib
    import exp.exp4 as exp4_module
    old_n_values = config.EXP4_N_VALUES
    config.EXP4_N_VALUES = (10,)
    try:
        exp4_module.main()
    finally:
        config.EXP4_N_VALUES = old_n_values
    assert os.path.exists("results/exp4_quantiles_all.csv")
    assert os.path.exists("results/exp4_summary.json")
