import pytest

from sfs.config_schema import SfsConfigModel, validate_config
from sfs.pipeline import STAGE_ORDER


def test_steps_bitmap_length_enforced():
    with pytest.raises(ValueError):
        SfsConfigModel(site="a", tileid="b", sel=0, steps_to_run="1" * (len(STAGE_ORDER) - 1))


def test_steps_bitmap_content():
    with pytest.raises(ValueError):
        SfsConfigModel(site="a", tileid="b", sel=0, steps_to_run="x" * len(STAGE_ORDER))


def test_absolute_root_rejected():
    with pytest.raises(ValueError):
        validate_config({"site": "a", "tileid": "b", "sel": 0, "rootroot": "/tmp/work"})


def test_validation_passthrough_with_extras():
    model = validate_config({"site": "test", "tileid": "0", "sel": 0, "custom": 123})
    assert model.site == "test"
    assert model.tileid == "0"
    assert model.sel == 0
