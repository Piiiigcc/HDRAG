# Command helpers

Wrappers dispatch to `hdrag.cli`. The installed command also exposes interval
analysis, blinded assessment preparation, human-rating summaries, label corrections,
and per-review inference-resource summaries.

`create_local_config.py` builds an ignored private template from public method
defaults. It does not read credentials, environment-selected private inputs, or
existing experiments, and refuses to overwrite an existing output.

`audit_public_tree.py --staged` audits publication paths and secret signatures
without printing matched values. `verify_release.py` verifies the source inventory.
