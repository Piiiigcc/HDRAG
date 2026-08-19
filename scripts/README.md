# Command wrappers

These wrappers invoke commands implemented by `hdrag.cli`. They contain no dataset bindings or experiment settings and require an explicit private configuration path.

```bash
python scripts/run_hdrag_experiments.py --config "$HDRAG_PRIVATE_CONFIG"
python scripts/run_supervised_baselines.py --config "$HDRAG_PRIVATE_CONFIG" --baseline svm
python scripts/run_paired_stratified_bootstrap.py --config "$HDRAG_PRIVATE_CONFIG"
```

The `hdrag` entry point exposes the same procedures and is the recommended interface for new workflows.
