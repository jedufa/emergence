"""Scientific pairing and deadline regressions for the budgeted Duet route."""

from itertools import count
from unittest.mock import patch

from budget_campaign import STUDIES, analyze, choose_count, make_rows


def test_manifest_and_measured_cost():
    assert choose_count(3600, 0.1, 8192) == 8192
    assert choose_count(200, 1, 8192) == 32
    assert choose_count(110, 0.01, 8192) == 0
    assert choose_count(2000, 0.1, 128) == 128
    for study in STUDIES:
        assert sum(study.weights) == 0
        assert len(study.weights) == len(set(study.arms)) == len(study.arms)


def test_paired_contrast_and_key_counts():
    for study in STUDIES:
        keys = count(1000)
        data = []
        genomes = set()
        for row in make_rows(study, 8, keys):
            seed, mode, law, action, field, *_ = row.split()
            arm = tuple(map(int, (mode, law, action)))
            genomes.add(seed)
            data.append(
                dict(
                    seed=seed,
                    mode=mode,
                    law=law,
                    intervention=action,
                    field=field,
                    entry_hash=seed + mode,
                    active=int(study.weights[study.arms.index(arm)] > 0),
                )
            )
        assert len(genomes) == (1 if study.fixed_origin else 8)
        assert next(keys) == 1000 + (8 if study.fixed_origin else 40)
        with patch("budget_campaign.result_rows", return_value=iter(data)):
            result = analyze(None, study, 8)
        assert result["positive"] == 8
        assert result["score_sum"] == 8 * sum(max(0, w) for w in study.weights)
