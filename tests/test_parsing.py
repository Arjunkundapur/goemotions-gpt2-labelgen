from data.ontology import LabelOntology
from inference.parsing import parse_generated_labels


def test_parse_after_delimiter_filters_unknown_and_dedupes():
    ont = LabelOntology(version="v", labels=["joy", "sadness", "anger"])
    gen = "Task... Emotions: joy, unknown_label, joy, sadness\nExtra text"
    parsed = parse_generated_labels(gen, "Emotions:", ont)
    assert parsed.labels == ["joy", "sadness"]
    assert parsed.unknown_count == 1
    assert parsed.total_parsed == 4
    assert any(w.startswith("unknown_label:") for w in parsed.warnings)


def test_parse_missing_delimiter_returns_empty_with_warning():
    ont = LabelOntology(version="v", labels=["joy"])
    parsed = parse_generated_labels("no delimiter here", "Emotions:", ont)
    assert parsed.labels == []
    assert "empty_or_missing_delimiter" in parsed.warnings
