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
    ('ref_13_1.csv', 'ref_13_1', '0'),
    ('ref_13_100.csv', 'ref_13_100', '0'),
])
def test_ref_identity_preserves_id_and_parses_only_explicit_part(name, family, part):
    """Patient spelling and explicit file-part identity do not depend on siblings."""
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


def test_bare_numeric_suffix_is_identity_unless_explicit_part_marker(tmp_path):
    base = tmp_path / 'ref_13.csv'
    ambiguous = tmp_path / 'ref_13_1.csv'
    shard = tmp_path / 'ref_13_part1.csv'

    assert parse_ref_filename(ambiguous) == ('ref_13_1', '0')
    assert parse_ref_filename(shard) == ('ref_13', '1')
    assert group_patient_files([base, ambiguous, shard]) == [
        (base.resolve(), shard.resolve()),
        (ambiguous.resolve(),),
    ]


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
    'ref__1.csv', 'ref_13__1.csv', 'Ref_13.csv', 'ref 13.csv',
    'ref_13.txt', 'other_13_1.csv', 'ref_١.csv',
])
def test_invalid_ref_names_fail_instead_of_guessing(name):
    """Unsupported spelling is rejected rather than inferred as patient identity."""
    with pytest.raises(ValueError, match='filename'):
        parse_ref_filename(name)
