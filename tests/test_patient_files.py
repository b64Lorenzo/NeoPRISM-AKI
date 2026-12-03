"""Synthetic filename-family contracts; no source files are opened."""

from itertools import combinations

import pytest

from src.utils.patient_files import group_patient_files, patient_family


@pytest.mark.parametrize("include_base", [False, True])
def test_bare_numeric_suffixes_remain_separate_by_default(tmp_path, include_base):
    paths = [tmp_path / "ref_13.csv", tmp_path / "ref_14.csv"]
    if include_base:
        paths.insert(0, tmp_path / "ref.csv")

    expected = [(path,) for path in paths]
    assert group_patient_files(reversed(paths)) == expected

    siblings = {path.stem for path in paths}
    for path in paths:
        assert patient_family(path, siblings) == (path.stem, "")


@pytest.mark.parametrize("include_base", [False, True])
def test_numbered_mode_explicitly_opts_into_bare_numeric_grouping(
    tmp_path, include_base
):
    paths = [tmp_path / "ref_13.csv", tmp_path / "ref_14.csv"]
    if include_base:
        paths.insert(0, tmp_path / "ref.csv")

    assert group_patient_files(paths, grouping="numbered") == [tuple(paths)]
    assert group_patient_files(paths, grouping="conservative") == [
        (path,) for path in paths
    ]
    siblings = {path.stem for path in paths}
    for path in paths:
        expected_part = path.stem.removeprefix("ref_") if path.stem != "ref" else ""
        assert patient_family(path, siblings, grouping="numbered") == (
            "ref",
            expected_part,
        )


@pytest.mark.parametrize("grouping", ["", "legacy", "Numbered", None, 1, []])
def test_invalid_grouping_is_rejected_even_without_files(tmp_path, grouping):
    with pytest.raises(ValueError, match="grouping"):
        patient_family(tmp_path / "ref.csv", grouping=grouping)
    with pytest.raises(ValueError, match="grouping"):
        group_patient_files([], grouping=grouping)


@pytest.mark.parametrize(
    ("stem", "siblings", "expected"),
    [
        ("ref_1", None, ("ref_1", "")),
        ("ref_1", {"ref_1"}, ("ref_1", "")),
        ("ref_1", {"ref", "ref_1"}, ("ref", "1")),
        ("ref_1", {"ref_1", "ref_99"}, ("ref", "1")),
        ("ref_99", {"ref_1", "ref_99"}, ("ref", "99")),
        ("ref_1", {"ref_1", "ref_01"}, ("ref_1", "")),
        ("ref_1", {"ref_1", "ref_100"}, ("ref_1", "")),
        ("ref_1", {"ref_1", "ref_0"}, ("ref_1", "")),
        ("ref_0", {"ref", "ref_0"}, ("ref_0", "")),
        ("ref_01", {"ref", "ref_01", "ref_02"}, ("ref_01", "")),
        ("ref_100", {"ref", "ref_100"}, ("ref_100", "")),
        ("ref_١", {"ref", "ref_١"}, ("ref_١", "")),
    ],
)
def test_numbered_mode_preserves_bounded_unpadded_sibling_rule(
    tmp_path, stem, siblings, expected
):
    assert (
        patient_family(tmp_path / f"{stem}.csv", siblings, grouping="numbered")
        == expected
    )


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
@pytest.mark.parametrize(
    ("stem", "family", "part"),
    [
        ("ref_part1", "ref", "1"),
        ("ref_part_2", "ref", "2"),
        ("ref_001_part0003", "ref_001", "0003"),
        ("ref_001_part_0004", "ref_001", "0004"),
        ("ref_part12345", "ref", "12345"),
    ],
)
def test_explicit_parts_preserve_literal_family_and_part(
    tmp_path, grouping, stem, family, part
):
    path = tmp_path / f"{stem}.csv"
    assert patient_family(path, grouping=grouping) == (family, part)
    assert patient_family(path, {stem}, grouping=grouping) == (family, part)


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
@pytest.mark.parametrize("include_base", [False, True])
def test_explicit_parts_group_without_bare_suffix_evidence(
    tmp_path, grouping, include_base
):
    parts = [tmp_path / "ref_001_part0001.csv", tmp_path / "ref_001_part_2.csv"]
    members = [tmp_path / "ref_001.csv", *parts] if include_base else parts
    unrelated = tmp_path / "ref_002.csv"

    groups = group_patient_files([unrelated, *reversed(members)], grouping=grouping)
    assert groups == [tuple(members), (unrelated,)]
    siblings = {path.stem for path in members}
    assert {
        patient_family(path, siblings, grouping=grouping)[0] for path in members
    } == {"ref_001"}


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
@pytest.mark.parametrize(
    "stem",
    [
        "ref_part0",
        "ref_part_000",
        "ref_part-1",
        "ref_part_+1",
        "ref_part١",
        "ref_part_１",
        "ref_part1extra",
        "ref_Part1",
        "ref_part",
        "ref_part_",
        "_part1",
    ],
)
def test_nonpositive_or_nonsyntactic_part_suffixes_stay_literal(
    tmp_path, grouping, stem
):
    path = tmp_path / f"{stem}.csv"
    assert patient_family(path, {"ref", stem}, grouping=grouping) == (stem, "")


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_explicit_child_keeps_its_literal_base_out_of_another_family(
    tmp_path, grouping
):
    root = tmp_path / "ref.csv"
    base = tmp_path / "ref_part1.csv"
    outer_part = tmp_path / "ref_part2.csv"
    child = tmp_path / "ref_part1_part_001.csv"
    paths = [root, base, child, outer_part]

    groups = group_patient_files(reversed(paths), grouping=grouping)
    assert groups == [(root, outer_part), (base, child)]
    assert patient_family(base, {path.stem for path in paths}, grouping=grouping) == (
        "ref_part1",
        "",
    )
    for group in groups:
        siblings = {path.stem for path in group}
        assert (
            len(
                {patient_family(path, siblings, grouping=grouping)[0] for path in group}
            )
            == 1
        )


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_nested_chain_claims_innermost_base_once_without_transitive_merging(
    tmp_path, grouping
):
    root = tmp_path / "ref.csv"
    outer = tmp_path / "ref_part1.csv"
    inner = tmp_path / "ref_part1_part2.csv"
    leaf = tmp_path / "ref_part1_part2_part3.csv"
    paths = [root, outer, inner, leaf]

    groups = group_patient_files(reversed(paths), grouping=grouping)
    assert groups == [(root, outer), (inner, leaf)]
    all_siblings = {path.stem for path in paths}
    group_ids = []
    for group in groups:
        siblings = {path.stem for path in group}
        ids = {patient_family(path, siblings, grouping=grouping)[0] for path in group}
        assert ids == {
            patient_family(path, all_siblings, grouping=grouping)[0] for path in group
        }
        assert len(ids) == 1
        group_ids.extend(ids)
    assert len(set(group_ids)) == len(groups)


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_explicit_child_protects_a_bare_numbered_base(tmp_path, grouping):
    root = tmp_path / "ref.csv"
    base = tmp_path / "ref_1.csv"
    child = tmp_path / "ref_1_part1.csv"
    other = tmp_path / "ref_2.csv"
    paths = [root, base, child, other]

    expected = (
        [(root, other), (base, child)]
        if grouping == "numbered"
        else [(root,), (base, child), (other,)]
    )
    assert group_patient_files(reversed(paths), grouping=grouping) == expected


def test_reserved_explicit_base_is_not_numbered_sibling_evidence(tmp_path):
    base = tmp_path / "ref_1.csv"
    child = tmp_path / "ref_1_part1.csv"
    other = tmp_path / "ref_2.csv"
    paths = [base, child, other]

    assert group_patient_files(paths, grouping="numbered") == [(base, child), (other,)]
    assert patient_family(
        other, {path.stem for path in paths}, grouping="numbered"
    ) == ("ref_2", "")


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_identical_basenames_in_different_directories_never_merge(tmp_path, grouping):
    first = (tmp_path / "first" / "ref.csv", tmp_path / "first" / "ref_part1.csv")
    second = (tmp_path / "second" / "ref.csv", tmp_path / "second" / "ref_part1.csv")
    assert group_patient_files(
        [*reversed(second), *reversed(first)], grouping=grouping
    ) == [first, second]


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_sibling_evidence_is_limited_to_the_source_directory(tmp_path, grouping):
    paths = [
        tmp_path / "first" / "ref_1.csv",
        tmp_path / "second" / "ref_2.csv",
        tmp_path / "third" / "ref.csv",
    ]
    assert group_patient_files(reversed(paths), grouping=grouping) == [
        (path,) for path in paths
    ]


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_padded_patient_identifiers_stay_distinct_even_with_base_present(
    tmp_path, grouping
):
    paths = [
        tmp_path / f"{stem}.csv" for stem in ["ref", "ref_001", "ref_01", "ref_02"]
    ]
    assert group_patient_files(reversed(paths), grouping=grouping) == [
        (path,) for path in paths
    ]


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("ref", ("ref", "")),
        ("ref_13", ("ref_13", "")),
        ("ref_001", ("ref_001", "")),
        ("ref_part001", ("ref", "001")),
        ("ref_part_02", ("ref", "02")),
        ("ref_part1_part2", ("ref_part1", "2")),
    ],
)
def test_lone_files_use_only_one_explicit_suffix(tmp_path, grouping, stem, expected):
    path = tmp_path / f"{stem}.csv"
    assert group_patient_files(iter([path]), grouping=grouping) == [(path,)]
    assert patient_family(path, grouping=grouping) == expected
    assert patient_family(path, {stem}, grouping=grouping) == expected


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_empty_input_is_valid_in_supported_modes(grouping):
    assert group_patient_files(iter([]), grouping=grouping) == []


@pytest.mark.parametrize("grouping", ["conservative", "numbered"])
def test_group_order_retains_casefolded_path_order_not_numeric_part_order(
    tmp_path, grouping
):
    names = [
        "zeta_part2",
        "alpha_part_01",
        "Beta",
        "zeta_part10",
        "alpha",
        "alpha_part2",
    ]
    groups = group_patient_files(
        (tmp_path / f"{name}.csv" for name in names), grouping=grouping
    )
    assert [[path.stem for path in group] for group in groups] == [
        ["alpha", "alpha_part2", "alpha_part_01"],
        ["Beta"],
        ["zeta_part10", "zeta_part2"],
    ]


def test_conservative_group_ids_are_stable_with_group_local_siblings(tmp_path):
    stems = [
        "ref",
        "ref_13",
        "ref_01",
        "ref_part1",
        "ref_part_2",
        "ref_part1_part2",
        "ref_part1_part2_part3",
        "ref_13_part01",
    ]
    paths = [tmp_path / f"{stem}.csv" for stem in stems]
    for size in range(len(paths) + 1):
        for subset in combinations(paths, size):
            groups = group_patient_files(reversed(subset))
            all_siblings = {path.stem for path in subset}
            group_ids = []
            for group in groups:
                siblings = {path.stem for path in group}
                ids = {patient_family(path, siblings)[0] for path in group}
                assert len(ids) == 1, subset
                assert ids == {
                    patient_family(path, all_siblings)[0] for path in group
                }, subset
                group_ids.extend(ids)
            assert len(set(group_ids)) == len(groups), subset
            assert sorted(path for group in groups for path in group) == sorted(subset)
