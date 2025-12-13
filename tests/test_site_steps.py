from sfs.pipeline import STAGE_ORDER, parse_steps_to_bitmap


def test_configure_steps_accepts_named_list():
    bitmap, steps = parse_steps_to_bitmap("rough_selection,preprocess")
    assert bitmap == "101" + "0" * (len(STAGE_ORDER) - 3)
    assert steps["rough_selection"] is True
    assert steps["preprocess"] is True
    assert steps["postpro"] is False
