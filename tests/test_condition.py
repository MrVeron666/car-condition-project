from src.condition import Detection, assess

BOX = (0.0, 0.0, 10.0, 10.0)


def det(label: str, confidence: float = 0.9) -> Detection:
    return Detection(label=label, confidence=confidence, box=BOX)


def test_no_detections_means_no_damage_and_no_dirt():
    condition = assess([])
    assert not condition.damaged
    assert not condition.dirty
    assert condition.summary() == "повреждений и грязи не найдено"


def test_dent_and_scratch_count_as_damage():
    condition = assess([det("dent"), det("scratch"), det("scratch")])
    assert condition.damaged
    assert not condition.dirty
    assert condition.counts == {"dent": 1, "scratch": 2}
    assert "вмятина: 1" in condition.summary()
    assert "царапина: 2" in condition.summary()


def test_dirt_is_not_damage():
    condition = assess([det("dirt")])
    assert condition.dirty
    assert not condition.damaged
    assert condition.summary() == "машина грязная"


def test_low_confidence_detections_are_ignored():
    condition = assess([det("dent", 0.1), det("dirt", 0.2)], min_confidence=0.25)
    assert not condition.damaged
    assert not condition.dirty
    assert condition.counts == {}


def test_damage_and_dirt_together():
    summary = assess([det("dent"), det("dirt")]).summary()
    assert summary.startswith("найдены повреждения")
    assert summary.endswith("машина грязная")
