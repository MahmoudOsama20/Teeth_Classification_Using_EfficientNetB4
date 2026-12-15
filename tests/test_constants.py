from oralcls.constants import CLASS_INFO, CLASS_NAMES, CODE_TO_INDEX, MALIGNANT_INDICES, NUM_CLASSES


def test_seven_classes_in_folder_order():
    # Must match the alphabetical folder order used by ImageFolder / the legacy Keras models.
    assert CLASS_NAMES == ("CaS", "CoS", "Gum", "MC", "OC", "OLP", "OT")
    assert NUM_CLASSES == 7
    assert list(CLASS_NAMES) == sorted(CLASS_NAMES)


def test_label_meanings_follow_mod_paper():
    names = {c.code: c.name.lower() for c in CLASS_INFO}
    assert "canker" in names["CaS"]
    assert "cold" in names["CoS"]
    assert "gingivostomatitis" in names["Gum"]
    assert "thrush" in names["OT"]


def test_malignant_classes_are_mc_and_oc():
    assert {CLASS_NAMES[i] for i in MALIGNANT_INDICES} == {"MC", "OC"}


def test_code_to_index_roundtrip():
    for i, code in enumerate(CLASS_NAMES):
        assert CODE_TO_INDEX[code] == i
