"""Discovery and validation contracts retained after retiring legacy inference."""

import pytest

from src.utils.patient_files import (
    discover_csv_files,
    group_patient_files,
    patient_family,
)


@pytest.mark.parametrize('grouping', ['', 'legacy', 'Ref', None, 1, []])
def test_invalid_grouping_is_rejected_even_without_files(tmp_path, grouping):
    with pytest.raises(ValueError, match='grouping'):
        patient_family(tmp_path / 'ref_13.csv', grouping=grouping)
    with pytest.raises(ValueError, match='grouping'):
        group_patient_files([], grouping=grouping)


def test_empty_ref_input_is_valid():
    assert group_patient_files(iter([])) == []


def test_discovery_excludes_reports_and_tool_directories(tmp_path):
    source = tmp_path / 'raw'
    source.mkdir()
    valid = source / 'ref_001.csv'
    valid.write_text('column\n', encoding='utf8')
    report = source / 'reports'
    report.mkdir()
    (report / 'private.csv').write_text('column\n', encoding='utf8')
    ignored = source / '.venv'
    ignored.mkdir()
    (ignored / 'unrelated.csv').write_text('column\n', encoding='utf8')
    assert discover_csv_files([source, valid], report) == [valid.resolve()]


def test_missing_source_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_csv_files([tmp_path / 'missing'], tmp_path / 'out')
