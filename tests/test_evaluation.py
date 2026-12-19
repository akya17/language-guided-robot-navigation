"""Choosing the validation episodes of a trained policy."""
import json
from types import SimpleNamespace

import pytest

from magni_il.config import EnvConfig
from magni_il.eval import selection


def test_validation_episodes_come_from_the_given_dataset(tmp_path, monkeypatch):
    """A downloaded SmolVLA checkpoint names a dataset folder that does not exist on this computer."""
    used = {}
    monkeypatch.setattr(selection, "validation_scenarios",
                        lambda root, episodes, **kw: used.update(root=root, episodes=episodes) or ["scenario"])
    loaded = SimpleNamespace(val_root=tmp_path / "missing", val_episodes=None, val_splits=None,
                             env_cfg=EnvConfig.from_yaml())
    with pytest.raises(ValueError, match="--root"):
        selection.validation_group(loaded)
    (tmp_path / "splits.json").write_text(json.dumps({"train": [0, 1], "val": [2, 3]}), encoding="utf-8")
    selection.validation_group(loaded, root=tmp_path)
    assert used == {"root": tmp_path, "episodes": [2, 3]}
