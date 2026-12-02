"""Read and check a pipeline-v2 config (TOML).

Only settings that are actually implemented are accepted. A config that asks for anything else
stops with an error, so a run can never silently fall back to a default and be reported as a
variant that did not really run.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

# section -> key -> allowed values (a type means "any value of this type")
ALLOWED = {
    "model": {"base_model": str},
    "data": {"preprocess": {"raw"}, "normalize": {"cellpose_default"}},
    "train": {
        "n_epochs": int, "learning_rate": float, "lr_schedule": {"cellpose"},
        "weight_decay": float, "batch_size": int, "bsize": int, "crops_per_image": {1},
        "min_train_masks": int, "precision": {"fp32"},
    },
    "augment": {"engine": {"cellpose"}, "scale_range": float},
    "val_loss": {"epochs": {"cellpose"}},
}


def load_config(path: Path) -> dict:
    """Load the TOML file and check every section and key against ALLOWED."""
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    errors = []
    for section, keys in ALLOWED.items():
        if section not in cfg:
            errors.append(f"missing section [{section}]")
            continue
        for key, rule in keys.items():
            if key not in cfg[section]:
                errors.append(f"missing [{section}] {key}")
                continue
            value = cfg[section][key]
            if isinstance(rule, type):
                ok = isinstance(value, rule) or (rule is float and isinstance(value, int))
            else:
                ok = value in rule
            if not ok:
                errors.append(f"[{section}] {key} = {value!r} is not implemented (allowed: {rule})")
        for key in cfg[section]:
            if key not in keys:
                errors.append(f"unknown key [{section}] {key}")
    for section in cfg:
        if section not in ALLOWED:
            errors.append(f"unknown section [{section}]")
    if errors:
        raise SystemExit(f"{path}: config not valid:\n  - " + "\n  - ".join(errors))
    cfg["train"]["learning_rate"] = float(cfg["train"]["learning_rate"])
    cfg["augment"]["scale_range"] = float(cfg["augment"]["scale_range"])
    return cfg
