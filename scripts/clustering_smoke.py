"""Run actual UMAP/GMM clustering on a generated numeric test fixture, without LLMs."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json
import numpy as np
from hdrag.config import load_config
from hdrag.knowledge import _reduce_embeddings, _gmm_labels
from hdrag.raptor import raptor_clusters

config=load_config("configs/manuscript_public.yaml")
rng=np.random.default_rng(42)
x=np.vstack([rng.normal(-2,.1,(25,12)),rng.normal(2,.1,(25,12))]).astype("float32")
x/=np.linalg.norm(x,axis=1,keepdims=True)
z,reducer=_reduce_embeddings(x,config,142)
labels,stats=_gmm_labels(z,config,142)
raptor=raptor_clusters(x,config["raptor"],142)
assert reducer=="umap" and z.shape==(50,2)
assert len({i for cluster in raptor for i in cluster})==len(x)
assert stats["components"]==1 or np.bincount(labels).min()>=10
print(json.dumps({"fixture":"generated numeric algorithm test only; not manuscript observations",
                  "hdrag":stats,"shape":list(z.shape),"raptor_clusters":len(raptor),
                  "covered_inputs":len({i for cluster in raptor for i in cluster}),"llm_calls":0},indent=2))
