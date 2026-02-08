from data.prompting import DELIMITER, build_training_example, get_prompt_template


def test_prompt_contains_delimiter_and_text():
    tmpl = get_prompt_template("v1")
    p = tmpl.format("hello world")
    assert "Text:" in p
    assert DELIMITER in p
    assert p.endswith(f"{DELIMITER} ")


def test_training_example_has_leading_space_target():
    ex = build_training_example("hello", "joy, gratitude", "v1")
    assert f"{DELIMITER}  joy, gratitude" in ex
