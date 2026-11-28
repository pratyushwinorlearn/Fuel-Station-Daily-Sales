"""Write machine-readable evidence while preserving the supplied YAML template."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from yaml.nodes import MappingNode, ScalarNode


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def write_data_findings(path: Path, issues: dict[str, dict[str, object]]) -> None:
    write_findings(path, {"data_issues": issues})


def write_findings(path: Path, updates: dict) -> None:
    """Replace scalars in the selected sections and verify key and value types."""
    with path.open(encoding="utf-8", newline="") as stream:
        original = stream.read()
    report = yaml.safe_load(original)
    document = yaml.compose(original, Loader=yaml.SafeLoader)
    sections = {key.value: node for key, node in document.value}
    edits = []

    def check_and_edit(old, new, node, label):
        if isinstance(node, MappingNode):
            if not isinstance(new, dict) or old.keys() != new.keys():
                raise ValueError(f"Fields in {label} differ from the findings template")
            for key, child in node.value:
                check_and_edit(old[key.value], new[key.value], child, f"{label}.{key.value}")
            return
        if not isinstance(node, ScalarNode) or type(new) not in (type(None), bool, int, float, str):
            raise ValueError(f"Expected a scalar in {label}")
        if label.endswith(".present") and type(new) is not bool:
            raise ValueError(f"Expected a boolean in {label}")
        if type(new) is not type(old) or new != old:
            edits.append((node.start_mark.index, node.end_mark.index, json.dumps(new, allow_nan=False)))

    for name, new in updates.items():
        check_and_edit(report[name], new, sections[name], name)
    if not edits:
        return
    updated = original
    for start, end, value in sorted(edits, reverse=True):
        updated = updated[:start] + value + updated[end:]
    report.update(updates)
    if yaml.safe_load(updated) != report:
        raise ValueError("The findings update would change unrelated values or the template")

    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(updated, encoding="utf-8", newline="")
        with path.open(encoding="utf-8", newline="") as stream:
            if stream.read() != original:
                raise RuntimeError("The findings report changed during the run. Retry the command.")
        temporary.replace(path)
