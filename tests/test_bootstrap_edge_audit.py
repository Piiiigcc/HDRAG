"""Independent edge checks for the fixed-run, paired review bootstrap."""
import numpy as np
import pandas as pd
import pytest

from hdrag.bootstrap import paired_stratified_bootstrap


def records():
    rows = []
    labels = ['none', 'none', 'functional', 'functional', 'non-functional', 'non-functional']
    for run in [1, 2, 3]:
        for i, label in enumerate(labels):
            flag = 'no' if label == 'none' else 'yes'
            rows.append(dict(review_id=f'r{i}', run=run, iteration=1, gt_label=label,
                             gt_has_requirement=flag, pred_label=label,
                             pred_has_requirement=flag, pred_schema_valid=True,
                             what_similarity_e2e=.8 if flag == 'yes' else 0.))
    return pd.DataFrame(rows)


def test_invalid_binary_output_does_not_trigger_multiclass_failure():
    left = records(); right = left.copy()
    mask = right.gt_has_requirement.eq('yes')
    right.loc[mask, 'pred_has_requirement'] = 'invalid'
    right.loc[mask, 'pred_label'] = 'invalid'
    right.loc[mask, 'pred_schema_valid'] = False
    result = paired_stratified_bootstrap(left, right, 'identification_f1', 19, 7)
    assert result['observed_difference'] == 1.
    assert result['ci95_lower'] == result['ci95_upper'] == 1.


@pytest.mark.parametrize('score', [np.nan, np.inf, -np.inf, 1.01, -1.01, 'unscored'])
def test_valid_what_requires_finite_scored_cosine(score):
    left = records(); right = left.copy()
    right['what_similarity_e2e'] = right['what_similarity_e2e'].astype(object)
    right.loc[right.gt_has_requirement.eq('yes'), 'what_similarity_e2e'] = score
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(left, right, 'what_similarity', 9, 11)


@pytest.mark.parametrize('raw', [np.nan, .9, np.inf])
def test_schema_invalid_what_is_zero_even_with_stale_score(raw):
    left = records(); right = left.copy()
    positive = right.gt_has_requirement.eq('yes')
    right.loc[positive, 'pred_schema_valid'] = False
    right.loc[positive, 'what_similarity_e2e'] = raw
    result = paired_stratified_bootstrap(left, right, 'what_similarity', 19, 7)
    assert np.isclose(result['observed_difference'], .8)
    assert np.isclose(result['ci95_lower'], .8)


@pytest.mark.parametrize('change', ['unknown_label', 'inconsistent_flag'])
def test_ground_truth_contract_rejects_invalid_strata(change):
    left = records(); right = left.copy()
    for frame in [left, right]:
        mask = frame.review_id.eq('r2')
        if change == 'unknown_label': frame.loc[mask, 'gt_label'] = 'unknown'
        else: frame.loc[mask, 'gt_has_requirement'] = 'no'
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(left, right, 'identification_f1', 9, 11)


def test_roundoff_does_not_make_fixed_run_cancellation_significant():
    left = records(); right = records()
    right.loc[right.gt_has_requirement.eq('yes'), 'what_similarity_e2e'] = .4
    for run, score in [(1, .2), (2, .6), (3, .4)]:
        left.loc[left.run.eq(run) & left.gt_has_requirement.eq('yes'), 'what_similarity_e2e'] = score
    result = paired_stratified_bootstrap(left, right, 'what_similarity', 99, 31)
    assert result['observed_difference'] == 0.
    assert result['ci95_lower'] == result['ci95_upper'] == 0.
    assert result['p_value_two_sided'] == 1.


def test_what_without_requirement_reviews_is_rejected():
    left = records(); left = left.loc[left.gt_label.eq('none')].copy()
    with pytest.raises(ValueError):
        paired_stratified_bootstrap(left, left, 'what_similarity', 9, 11)


def test_nonlinear_metric_matches_independent_explicit_resampling():
    left = records(); right = records()
    for frame, patterns in [(left, [(1, ['r0','r2']), (2, ['r1','r3','r4']), (3, ['r2','r5'])]),
                            (right, [(1, ['r1','r3','r4']), (2, ['r0','r2']), (3, ['r0','r4','r5'])])]:
        for run, ids in patterns:
            mask = frame.run.eq(run) & frame.review_id.isin(ids)
            frame.loc[mask, 'pred_has_requirement'] = frame.loc[mask, 'pred_has_requirement'].map({'yes':'no','no':'yes'})
    def f1(frame):
        truth = frame.gt_has_requirement.eq('yes').to_numpy()
        pred = frame.pred_has_requirement.eq('yes').to_numpy()
        tp = np.count_nonzero(truth & pred)
        return 2*tp/(2*tp + np.count_nonzero(~truth & pred) + np.count_nonzero(truth & ~pred))
    a = [left.loc[left.run.eq(r)].sort_values('review_id').reset_index(drop=True) for r in [1,2,3]]
    b = [right.loc[right.run.eq(r)].sort_values('review_id').reset_index(drop=True) for r in [1,2,3]]
    strata = [np.flatnonzero(a[0].gt_label.eq(label)) for label in ['none','functional','non-functional']]
    rng = np.random.default_rng(27); differences = []
    for _ in range(37):
        indices = np.concatenate([s[rng.integers(0,len(s),size=len(s))] for s in strata])
        differences.append(np.mean([f1(x.iloc[indices])-f1(y.iloc[indices]) for x,y in zip(a,b)]))
    differences = np.array(differences)
    differences[np.abs(differences) <= 100*np.finfo(float).eps] = 0.
    expected_p = min(1., 2*min((1+(differences<=0).sum())/38, (1+(differences>=0).sum())/38))
    result = paired_stratified_bootstrap(left.sample(frac=1,random_state=3), right.sample(frac=1,random_state=9), 'identification_f1', 37, 27)
    assert np.isclose(result['observed_difference'], np.mean([f1(x)-f1(y) for x,y in zip(a,b)]))
    assert np.allclose([result['ci95_lower'],result['ci95_upper']], np.percentile(differences,[2.5,97.5]))
    assert result['p_value_two_sided'] == expected_p
