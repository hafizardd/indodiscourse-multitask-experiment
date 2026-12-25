"""Configuration and 75-run matrix checks."""

from __future__ import annotations

from indodiscourse_mtl.config import build_run_matrix, get_condition_specs, load_config


def test_load_config_matches_revised_proposal() -> None:
    cfg = load_config()
    assert cfg.experiment["proposal_date"] == "2026-12-23"
    assert cfg.experiment["planned_training_runs"] == 75
    assert cfg.dataset["main_rows"] == 28448
    assert cfg.dataset["expected_final_rows"] == 24855
    assert cfg.dataset["expected_unique_clusters"] == 23040
    assert cfg.dataset["revision"] == "8af8c0f00b05633c05cc41fbd7650178ababc892"
    assert cfg.model["repo_id"] == "indolem/indobertweet-base-uncased"
    assert cfg.model["revision"] == "32e28c05b47e33b6675d2670a1745c50a65e987a"
    assert cfg.model["add_pooling_layer"] is False
    assert cfg.model["pass_token_type_ids"] is False
    assert cfg.training["total_training_steps"] == 2799
    assert cfg.training["steps_per_epoch"] == 933
    assert cfg.training["microbatch_size"] == 2
    assert cfg.training["gradient_accumulation_steps"] == 8
    assert cfg.training["effective_batch_size"] == 16
    assert cfg.training["prediction_tie_class"] == 0
    assert cfg.evaluation["lambda_tie_break"] == [0.5, 0.7, 0.3]
    assert cfg.evaluation["bootstrap_resamples"] == 10000
    assert cfg.evaluation["bootstrap_seed"] == 42


def test_condition_specs_and_run_matrix() -> None:
    cfg = load_config()
    specs = get_condition_specs(cfg)
    assert [s.name for s in specs] == [
        "stl_toxicity",
        "stl_polarization",
        "mtl_lambda_03",
        "mtl_lambda_05",
        "mtl_lambda_07",
    ]
    mtl_lambdas = [(s.lambda_tox, s.lambda_pol) for s in specs if s.kind == "mtl"]
    assert mtl_lambdas == [(0.3, 0.7), (0.5, 0.5), (0.7, 0.3)]

    all_runs = build_run_matrix(cfg)
    assert len(all_runs) == 75
    assert len({r.run_id for r in all_runs}) == 75
    assert len(build_run_matrix(cfg, fold=1)) == 15
    assert len(build_run_matrix(cfg, fold=3, seeds=[42, 44])) == 10
    assert len(build_run_matrix(cfg, conditions=["stl_toxicity"])) == 15
