"""The same filename policy must reach extraction, identity and inventories."""

import csv

import pytest

from src.preprocessing.csv_header.inventory import write_csv_header_descriptions
from src.preprocessing.parameters.config import load_config
from src.preprocessing.parameters.extractor import extract_parameters


def sources(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    for suffix, start, end in [(13, 160, 220), (14, 280, 340)]:
        path = root / f"ref_{suffix}.csv"
        path.write_text(
            f"unixtime,event,reading\n100,admission start,\n{start},operation start,20\n{end},operation end,30\n400,admission end,\n",
            encoding="utf8",
        )
    return root


def config(tmp_path, grouping):
    path = tmp_path / "parameters.ini"
    path.write_text(
        f"""[settings]
file_grouping = {grouping}
[timestamps]
fields = unixtime
[boundary.operation_start]
fields = event
phrases = operation start
[boundary.operation_end]
fields = event
phrases = operation end
[boundary.admission_start]
fields = event
phrases = admission start
[boundary.admission_end]
fields = event
phrases = admission end
[parameter.reading]
phase = intraoperative
source_fields = reading
type = numeric
timed = true
""",
        encoding="utf8",
    )
    return path


@pytest.mark.parametrize("sharded", [False, True])
def test_grouping_selection_is_consistent_across_extraction_and_inventory(
    tmp_path, sharded
):
    root = sources(tmp_path)
    if sharded:
        (root / "ref_14.csv").rename(root / "ref_13_part1.csv")
    grouping = "ref"
    expected = 1 if sharded else 2
    ini = config(tmp_path, grouping)
    assert load_config(ini).file_grouping == grouping
    result = extract_parameters([root], tmp_path / "extracted", ini)
    assert result["patients"] == expected
    with (tmp_path / "extracted/summary.csv").open(
        encoding="utf8", newline=""
    ) as stream:
        identities = {row["patient_id"] for row in csv.DictReader(stream)}
    assert identities == ({"ref_13", "ref_14"} if expected == 2 else {"ref_13"})
    output = tmp_path / "headers"
    stats = write_csv_header_descriptions(
        [root], output, output / "headers.csv", output / "summary.md", grouping=grouping
    )
    assert stats["families"] == expected


def test_invalid_grouping_is_rejected_before_outputs(tmp_path):
    ini = config(tmp_path, "guess")
    output = tmp_path / "reports"
    with pytest.raises(ValueError, match="file_grouping"):
        extract_parameters([sources(tmp_path)], output, ini)
    assert not output.exists()
