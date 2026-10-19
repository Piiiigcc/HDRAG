from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from hdrag.bootstrap import paired_stratified_bootstrap
from hdrag.config import Config
from hdrag.embeddings import HashingEmbedder
from hdrag.knowledge import KnowledgeBase
from hdrag.retrieval import HDRAGRetriever
from hdrag.types import Entity
from hdrag.raptor import _soft_gmm, raptor_clusters
from hdrag.revision_analysis import interval_labels, human_sample_ids, human_rating_tables, DIMENSIONS


def fixed_predictions(score=.8):
    rows=[]
    for run in [1,2,3]:
        for i in range(12):
            truth="yes" if i%2 else "no"; label="functional" if i%2 else "none"
            rows.append(dict(review_id=f"r{i:02}",run=run,iteration=i//4+1,gt_label=label,
                             gt_has_requirement=truth,pred_has_requirement=truth,pred_label=label,
                             what_similarity_e2e=score))
    return pd.DataFrame(rows)


def test_identical_bootstrap_outputs_have_zero_ci_p_one():
    frame=fixed_predictions()
    result=paired_stratified_bootstrap(frame,frame,"identification_f1",100,42)
    assert result["observed_difference"]==0
    assert result["ci95_lower"]==result["ci95_upper"]==0
    assert result["p_value_two_sided"]==1


def test_shared_reviews_keep_runs_as_fixed_cluster():
    left=fixed_predictions();right=fixed_predictions()
    # All three run-level contrasts cancel for every shared review sample.
    left.loc[left.run.eq(1),"what_similarity_e2e"]=[.2 if i%2 else .7 for i in range(12)]
    left.loc[left.run.eq(2),"what_similarity_e2e"]=[.6 if i%2 else .1 for i in range(12)]
    left.loc[left.run.eq(3),"what_similarity_e2e"]=.4
    right["what_similarity_e2e"]=.4
    result=paired_stratified_bootstrap(left,right,"what_similarity",50,42)
    assert abs(result["ci95_lower"])<1e-12 and abs(result["ci95_upper"])<1e-12
    with pytest.raises(ValueError,match="run resampling"):
        paired_stratified_bootstrap(left,right,"what_similarity",5,42,resample_runs=True)


def test_add_one_tail_floor_and_reversal():
    a=fixed_predictions(.9);b=fixed_predictions(.4)
    forward=paired_stratified_bootstrap(a,b,"what_similarity",99,42)
    reverse=paired_stratified_bootstrap(b,a,"what_similarity",99,42)
    assert forward["p_value_two_sided"]==.02
    assert reverse["p_value_two_sided"]==.02
    assert np.isclose(forward["ci95_lower"],-reverse["ci95_upper"])


@pytest.mark.parametrize("change",["duplicate","missing_run","iteration","truth"])
def test_pairing_rejects_invalid_clustered_data(change):
    a=fixed_predictions();b=a.copy()
    if change=="duplicate":b=pd.concat([b,b.iloc[[0]]])
    if change=="missing_run":b=b.loc[b.run.ne(3)]
    if change=="iteration":b.loc[0,"iteration"]=99
    if change=="truth":b.loc[0,"gt_label"]="functional"
    with pytest.raises(ValueError):paired_stratified_bootstrap(a,b,"identification_f1",5,42)


def test_half_open_similarity_intervals_are_mutually_exclusive():
    result=interval_labels(pd.Series([-.1,.799999,.8,.85,.9,.95,1.0])).tolist()
    assert result==["<0.80","<0.80","[0.80,0.85)","[0.85,0.90)","[0.90,0.95)",">=0.95",">=0.95"]
    with pytest.raises(ValueError):interval_labels(pd.Series([float("nan")]))


def test_static_excludes_hierarchy_raptor_can_select_summaries():
    embedder=HashingEmbedder(32)
    config=Config({"retrieval":{"static_similarity_threshold":.7,"static_top_k":5,"context_token_budget":1500},
                   "raptor":{"top_k":1}},Path.cwd(),Path(__file__))
    entities=[Entity("leaf","review","different text"),Entity("summary","raptor_summary","target query",layer=1)]
    kb=KnowledgeBase(entities,[],np.asarray([[0.,1.],[1.,0.]],dtype=np.float32),embedder.name,{})
    retriever=HDRAGRetriever(config,kb,embedder)
    static,_=retriever.retrieve("static_rag","target query",pd.Timestamp("2030-01-01"),1,query_vector=np.asarray([1.,0.]))
    raptor,_=retriever.retrieve("raptor","target query",pd.Timestamp("2030-01-01"),1,query_vector=np.asarray([1.,0.]))
    assert static==[]
    assert [item.entity_id for item in raptor]==["summary"]
    assert retriever.dynamic.record_order==[]


def test_raptor_soft_membership_allows_multiple_components(monkeypatch):
    class GMM:
        converged_=True
        def __init__(self,**kwargs):self.k=kwargs["n_components"]
        def fit(self,matrix):return self
        def bic(self,matrix):return -self.k
        def predict_proba(self,matrix):return np.tile([.45,.55],(len(matrix),1))
    monkeypatch.setattr("hdrag.raptor.GaussianMixture",GMM)
    memberships=_soft_gmm(np.ones((3,2)),{"soft_membership_threshold":.1,"max_components":3},42)
    assert all(values.tolist()==[0,1] for values in memberships)
    assert raptor_clusters(np.ones((2,2)),{"reduction_dimension":10},42)==[[0,1]]


def test_human_sample_has_exact_size_reproducible_ids():
    frame=pd.DataFrame([dict(review_id=f"r{i:03}",has_requirement="yes",iteration=i%8+1,
                             final_label="functional" if i%3 else "non-functional") for i in range(150)])
    sample=human_sample_ids(frame)
    assert len(set(sample))==100
    assert sample==human_sample_ids(frame.sample(frac=1,random_state=9))


def test_human_summary_uses_paired_outputs_for_kappa():
    key=pd.DataFrame([dict(output_id=f"o{i}",method="hdrag") for i in range(3)])
    ratings=pd.DataFrame([dict(output_id=f"o{i}",dimension=dim,evaluator=evaluator,score=i)
                          for i in range(3) for dim in DIMENSIONS for evaluator in ["E1","E2"]])
    summary,kappa=human_rating_tables(ratings,key)
    assert summary["mean"].eq(1).all()
    assert kappa["linear_weighted_cohen_kappa"].eq(1).all()
    with pytest.raises(ValueError):human_rating_tables(ratings.iloc[:-1],key)


def test_human_sd_is_over_two_rater_review_means_and_missing_stays_missing():
    key=pd.DataFrame([dict(output_id=f"o{i}",method="hdrag") for i in range(3)])
    ratings=pd.DataFrame([dict(output_id=f"o{i}",dimension=dim,evaluator=evaluator,
                              score=[0,0,2][i] if evaluator=="E1" else [2,0,2][i])
                          for i in range(3) for dim in DIMENSIONS for evaluator in ["E1","E2"]])
    summary,_=human_rating_tables(ratings,key)
    assert summary["mean"].eq(1).all() and summary["sd"].eq(1).all()
    ratings.loc[0,"score"]=np.nan
    summary,agreement=human_rating_tables(ratings,key)
    row=summary.loc[summary.dimension.eq(DIMENSIONS[0])].iloc[0]
    assert row.missing_ratings==1 and row.complete_review_scores==2
    assert agreement.loc[agreement.dimension.eq(DIMENSIONS[0]),"paired_outputs"].iloc[0]==2


def test_correction_summary_keeps_identification_category_and_denominator():
    from hdrag.revision_analysis import correction_resource_tables
    frame=fixed_predictions()
    frame.loc[frame.review_id.eq("r01"),"pred_has_requirement"]="no"
    frame.loc[frame.review_id.eq("r03"),"pred_label"]="non-functional"
    frame["prompt_tokens"]=10;frame["completion_tokens"]=2;frame["total_elapsed_seconds"]=.5
    frame["model"]="qwen3_32b";frame["method"]="hdrag"
    summary,resources=correction_resource_tables(frame)
    row=summary.loc[summary.iteration.eq("all")].iloc[0]
    assert row.n==12 and row.identification_errors_mean==1 and row.category_errors_mean==1
    assert row.corrected_mean==2 and row.corrected_sd==0
    assert resources.input_tokens_per_1000.iloc[0]==10000


def test_context_budget_counts_serialization_overhead():
    from hdrag.retrieval import _deduplicate_and_budget
    from hdrag.prompts import _context_block
    from hdrag.types import RetrievalItem
    from hdrag.utils import token_estimate
    item=RetrievalItem("r1","review","retrieved content "*200,.8,"static_direct")
    selected,decisions=_deduplicate_and_budget([item],15,100)
    assert token_estimate(_context_block(selected))<=100
    assert selected and len(selected[0].text)<len(item.text)
    assert decisions[0]["decision"]=="selected_truncated"
