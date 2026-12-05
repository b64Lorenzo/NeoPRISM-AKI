"""Regression tests for the declared ref-only filename convention."""
from pathlib import Path

import pytest

from src.utils.patient_files import (
    group_patient_files,
    parse_ref_filename,
    patient_family,
)


@pytest.mark.parametrize('grouping', ['conservative', 'numbered'])
def test_legacy_grouping_modes_are_rejected(grouping, tmp_path):
    """Legacy inference cannot silently merge independently identified patients."""
    with pytest.raises(ValueError, match='ref'):
        group_patient_files([], grouping=grouping)
    with pytest.raises(ValueError, match='ref'):
        patient_family(tmp_path / 'ref_13.csv', grouping=grouping)


@pytest.mark.parametrize(('name', 'family', 'part'), [
    ('ref_13.csv', 'ref_13', '0'),
    ('ref_14.csv', 'ref_14', '0'),
    ('ref_13_part1.csv', 'ref_13', '1'),
    ('ref_13_part_100.CSV', 'ref_13', '100'),
    ('ref_001_part_2.CSV', 'ref_001', '2'),
    ('ref_A-b_part_3.csv', 'ref_A-b', '3'),
    ('ref_13_1.csv', 'ref_13', '1'),
    ('ref_13_100.csv', 'ref_13', '100'),
    ('ref_13_1_2.csv', 'ref_13_1', '2'),
])
def test_ref_identity_preserves_id_and_parses_final_numeric_part(name, family, part):
    """A final numeric suffix marks a part while preserving the patient prefix."""
    assert parse_ref_filename(name) == (family, part)
    assert patient_family(Path(name), {'ref_13', 'ref_14', 'ref_13_1'}) == (family, part)


def test_ref_base_and_shards_group_numerically_without_cross_patient_merge(tmp_path):
    """A base and its shards form one family; another patient remains separate."""
    paths = [tmp_path / name for name in [
        'ref_13_part_10.csv', 'ref_14.csv', 'ref_13_part_2.csv', 'ref_13.csv'
    ]]
    result = group_patient_files(reversed(paths))
    assert result == [
        (tmp_path / 'ref_13.csv', tmp_path / 'ref_13_part_2.csv',
         tmp_path / 'ref_13_part_10.csv'),
        (tmp_path / 'ref_14.csv',),
    ]


def test_single_shard_needs_neither_base_nor_sibling(tmp_path):
    """The declared grammar identifies a lone shard deterministically."""
    path = tmp_path / 'ref_001_part_42.csv'
    assert group_patient_files([path, path]) == [(path,)]
    assert patient_family(path) == ('ref_001', '42')


def test_numeric_suffix_parts_group_with_base_and_explicit_parts(tmp_path):
    base = tmp_path / 'ref_13.csv'
    numeric_part = tmp_path / 'ref_13_1.csv'
    explicit_part = tmp_path / 'ref_13_part2.csv'
    other_patient = tmp_path / 'ref_14.csv'

    assert parse_ref_filename(numeric_part) == ('ref_13', '1')
    assert group_patient_files([base, numeric_part, explicit_part, other_patient]) == [
        (base.resolve(), numeric_part.resolve(), explicit_part.resolve()),
        (other_patient.resolve(),),
    ]


def test_numeric_part_is_deterministic_without_base_or_sibling(tmp_path):
    numeric_part = tmp_path / 'ref_001_42.csv'
    assert group_patient_files([numeric_part]) == [(numeric_part,)]
    assert patient_family(numeric_part) == ('ref_001', '42')


def test_numeric_and_explicit_alias_for_same_part_is_rejected(tmp_path):
    with pytest.raises(ValueError, match='Duplicate ref file part 1'):
        group_patient_files([
            tmp_path / 'ref_13_1.csv',
            tmp_path / 'ref_13_part1.csv',
        ])


def test_same_ref_names_in_different_directories_remain_separate(tmp_path):
    """Directory identity is part of the grouping key."""
    first = tmp_path / 'a' / 'ref_13_part_1.csv'
    second = tmp_path / 'b' / 'ref_13_part_2.csv'
    assert group_patient_files([second, first]) == [(first,), (second,)]


@pytest.mark.skipif(__import__('sys').platform == 'win32',
                    reason='case-sensitive duplicate extension paths require POSIX')
def test_duplicate_numeric_ref_part_is_rejected_across_extension_case(tmp_path):
    paths = [tmp_path / 'ref_13_part_1.csv', tmp_path / 'ref_13_part_1.CSV']

    with pytest.raises(ValueError, match='Duplicate ref file part'):
        group_patient_files(paths)


@pytest.mark.parametrize('name', [
    'ref.csv', 'ref_13_part0.csv', 'ref_13_part01.csv', 'ref_13_part_0.csv',
    'ref_13_part_01.csv',
    'ref_13_0.csv', 'ref_13_01.csv',
    'ref__1.csv', 'ref_13__1.csv', 'Ref_13.csv', 'ref 13.csv',
    'ref_13.txt', 'other_13_1.csv', 'ref_١.csv',
])
def test_invalid_ref_names_fail_instead_of_guessing(name):
    """Unsupported spelling is rejected rather than inferred as patient identity."""
    with pytest.raises(ValueError, match='filename'):
        parse_ref_filename(name)
