#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from hdrag.config import load_config
from hdrag.knowledge import KnowledgeBase, knowledge_directory
from hdrag.utils import ensure_dir, write_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    knowledge = KnowledgeBase.load(knowledge_directory(config))
    layer_counts: dict[str, int] = {}
    for entity in knowledge.entities:
        key = f"entity_layer_{entity.layer}"
        layer_counts[key] = layer_counts.get(key, 0) + 1
    for relation in knowledge.relations:
        key = f"relation_layer_{relation.layer}"
        layer_counts[key] = layer_counts.get(key, 0) + 1
    output = ensure_dir(config.path("project", "output_root") / "analysis") / "knowledge_base_counts.json"
    write_json(output, {"counts": layer_counts, "metadata": knowledge.metadata})
    print(output)
