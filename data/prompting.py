from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


DELIMITER = "Emotions:"


@dataclass(frozen=True)
class PromptTemplate:
    """
    Centralized prompt template definition.
    Must remain stable + versioned as a "living feature".
    """
    version: str = "v1"

    def format(self, text: str) -> str:
        # Keep prompt minimal to avoid leaking target pattern too strongly.
        # Eval/parsing will only consider text after DELIMITER.
        text = (text or "").strip().replace("\n", " ").strip()
        return (
            "Task: Identify the emotions expressed in the text.\n"
            "Return a comma-separated list of emotion labels from the provided ontology.\n\n"
            f"Text: {text}\n"
            f"{DELIMITER} "
        )


def get_prompt_template(version: str) -> PromptTemplate:
    if version != "v1":
        raise ValueError(f"Unknown prompt_template_version={version!r}")
    return PromptTemplate(version=version)


def build_training_example(text: str, target_labels_csv: str, template_version: str) -> str:
    """
    Training text must be: prompt + target labels
    where target labels begin with a leading space.
    """
    tmpl = get_prompt_template(template_version)
    prompt = tmpl.format(text)
    target = " " + (target_labels_csv or "").strip()
    return prompt + target


def telemetry_template_info(template_version: str) -> Dict[str, str]:
    tmpl = get_prompt_template(template_version)
    return {"prompt_template_version": tmpl.version, "delimiter": DELIMITER}
