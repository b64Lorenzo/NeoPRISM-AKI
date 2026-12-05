from copy import deepcopy
from dataclasses import FrozenInstanceError, is_dataclass
from itertools import permutations
from types import MappingProxyType

import pytest

from src.preprocessing.parameters import timeline


def test_empty_timeline_has_no_inferred_phases_or_origin():
    result = timeline.build_timeline([])

    assert result.operations == ()
    assert result.operation_count == 0
    assert result.admission_start is None
    assert result.admission_end is None
    assert result.admission_status == "unverified"
    assert result.time_origin is None
    assert result.time_origin_kind == "unavailable"
    assert result.phase_at(-100) is None
    assert result.phase_at(100) is None


def test_single_operation_uses_half_open_phases_and_first_start_origin():
    result = timeline.build_timeline(
        [{"operation_start": [100], "operation_end": [200]}],
        first_observation=20,
    )

    assert result.operations == (timeline.Operation(1, 100, 200, None),)
    assert result.operation_count == 1
    assert result.time_origin == 100
    assert result.time_origin_kind == "first_operation"
    assert result.phase_at(-100) == ("preoperative", None)
    assert result.phase_at(99) == ("preoperative", None)
    assert result.phase_at(100) == ("intraoperative", 1)
    assert result.phase_at(199) == ("intraoperative", 1)
    assert result.phase_at(200) == ("postoperative", 1)
    assert result.phase_at(1000) == ("postoperative", 1)


def test_aliases_coalesce_into_chronological_operations_under_permutations():
    documents = [
        {"operation_start": [300, 100, 110, 100], "operation_end": [210, 400]},
        {"operation_start": [320, 100], "operation_end": [200, 200, 410]},
        {"operation_start": [600, 610], "operation_end": [700]},
    ]
    for order in permutations(documents):
        for reverse in (False, True):
            shuffled = [
                {
                    key: values[::-1] if reverse else values
                    for key, values in document.items()
                }
                for document in order
            ]
            result = timeline.build_timeline(shuffled)

            assert result.operations == (
                timeline.Operation(1, 100, 200, 300, transition_status="next_operation_start"),
                timeline.Operation(2, 300, 400, 600, preoperative_start=300, transition_status="next_operation_start"),
                timeline.Operation(3, 600, 700, None, preoperative_start=600),
            )
            assert result.operation_count == 3
            assert result.phase_at(250) == ("postoperative", 1)
            assert result.phase_at(300) == ("intraoperative", 2)
            assert result.phase_at(400) == ("postoperative", 2)
            assert result.phase_at(599) == ("postoperative", 2)
            assert result.phase_at(600) == ("intraoperative", 3)
            assert result.phase_at(700) == ("postoperative", 3)


def test_incomplete_last_operation_is_counted_and_caps_previous_postoperative():
    result = timeline.build_timeline(
        [
            {
                "operation_start": [100, 300, 310],
                "operation_end": [200],
            }
        ]
    )

    assert result.operations == (
        timeline.Operation(1, 100, 200, 300, transition_status="next_operation_start"),
        timeline.Operation(2, 300, None, None, preoperative_start=300),
    )
    assert result.operation_count == 2
    assert result.phase_at(299) == ("postoperative", 1)
    assert result.phase_at(300) is None
    assert result.phase_at(1000) is None


@pytest.mark.parametrize(
    "starts,ends",
    [
        ([], [50]),
        ([100], [99, 200]),
        ([100], [100]),
        ([100, 200], [200, 300]),
        ([100, 150], [150, 200]),
    ],
)
def test_orphan_ends_and_same_time_start_end_collisions_are_rejected(starts, ends):
    with pytest.raises(ValueError):
        timeline.build_timeline([{"operation_start": starts, "operation_end": ends}])


@pytest.mark.parametrize("mode", ["if_present", "strict"])
def test_matching_admissions_are_verified_and_discharge_caps_postoperative(mode):
    documents = [
        {
            "operation_start": [100],
            "operation_end": [200],
            "admission_start": [50, 50.0],
            "admission_end": [500],
        },
        {
            "operation_start": [300],
            "operation_end": [400],
            "admission_start": [50],
            "admission_end": [500.0, 500],
        },
    ]
    for order in permutations(documents):
        result = timeline.build_timeline(order, admission_consistency=mode)

        assert result.admission_start == 50
        assert result.admission_end == 500
        assert result.admission_status == "verified"
        assert result.operations == (
            timeline.Operation(1, 100, 200, 300, transition_status="next_operation_start"),
            timeline.Operation(2, 300, 400, 500, preoperative_start=300, transition_status="admission_end"),
        )
        assert result.phase_at(-1000) == ("preoperative", None)
        assert result.phase_at(499) == ("postoperative", 2)
        assert result.phase_at(500) is None
        assert result.phase_at(1000) is None


@pytest.mark.parametrize(
    "documents",
    [
        [{}],
        [{"admission_start": [0]}],
        [{"admission_end": [500]}],
        [{"admission_start": [0], "admission_end": [500]}, {}],
        [{"admission_start": [0]}, {"admission_end": [500]}],
        [{"admission_start": [], "admission_end": [500]}],
    ],
)
def test_missing_admission_evidence_is_unverified_or_strictly_rejected(documents):
    compatible = timeline.build_timeline(documents)
    assert compatible.admission_status == "unverified"
    assert compatible.phase_at(100) is None
    with pytest.raises(ValueError, match="admission"):
        timeline.build_timeline(documents, admission_consistency="strict")


@pytest.mark.parametrize("mode", ["if_present", "strict"])
@pytest.mark.parametrize("field", ["admission_start", "admission_end"])
@pytest.mark.parametrize("within_document", [False, True])
def test_conflicting_known_admission_markers_always_raise(mode, field, within_document):
    first = {"admission_start": [0], "admission_end": [500]}
    second = {"admission_start": [0], "admission_end": [500]}
    if within_document:
        first[field].append(first[field][0] + 1)
    else:
        second[field][0] += 1
    for order in permutations([first, second]):
        with pytest.raises(ValueError, match="admission"):
            timeline.build_timeline(order, admission_consistency=mode)


@pytest.mark.parametrize(
    "document",
    [
        {"admission_start": [500], "admission_end": [0]},
        {"admission_start": [100], "admission_end": [100]},
        {
            "admission_start": [50],
            "admission_end": [500],
            "operation_start": [40],
            "operation_end": [200],
        },
        {
            "admission_start": [0],
            "admission_end": [500],
            "operation_start": [600],
            "operation_end": [700],
        },
        {
            "admission_start": [0],
            "admission_end": [500],
            "operation_start": [100],
            "operation_end": [600],
        },
        {"admission_end": [500], "operation_start": [500]},
        {"admission_start": [150], "operation_start": [100], "operation_end": [200]},
        {"admission_end": [150], "operation_start": [100], "operation_end": [200]},
    ],
)
def test_reversed_admission_or_operations_outside_known_admission_are_rejected(
    document,
):
    with pytest.raises(ValueError, match="admission"):
        timeline.build_timeline([document])


@pytest.mark.parametrize(
    "post_ends,caps",
    [
        ([250, 260, 450, 460], (250, 450)),
        ([200, 400], (200, 400)),
        ([300, 500], (300, 500)),
        ([450], (300, 450)),
        ([550, 550], (300, 500)),
    ],
)
def test_postoperative_windows_use_earliest_applicable_cap(post_ends, caps):
    documents = [
        {
            "operation_start": [300, 100],
            "operation_end": [400, 200],
            "admission_end": [500],
        },
        {"postoperative_end": post_ends},
    ]
    for order in permutations(documents):
        result = timeline.build_timeline(order)

        assert tuple(op.postoperative_end for op in result.operations) == caps
        for op, cap in zip(result.operations, caps):
            assert op.end is not None
            if op.end < cap:
                assert result.phase_at(op.end) == ("postoperative", op.operation_id)
                assert result.phase_at(cap - 0.5) == ("postoperative", op.operation_id)
            if cap == 300:
                assert result.phase_at(cap) == ("intraoperative", 2)
            else:
                assert result.phase_at(cap) != ("postoperative", op.operation_id)


@pytest.mark.parametrize(
    "starts,ends,post_ends",
    [
        ([], [], [50]),
        ([100], [200], [50]),
        ([100], [200], [100]),
        ([100], [200], [150]),
        ([100], [], [200]),
        ([100, 110], [200], [110]),
        ([100, 300], [200, 400], [250, 350]),
        ([100, 300], [200], [301]),
    ],
)
def test_orphan_or_intraoperative_postoperative_end_markers_are_rejected(
    starts, ends, post_ends
):
    with pytest.raises(ValueError, match="Postoperative"):
        timeline.build_timeline(
            [
                {
                    "operation_start": starts,
                    "operation_end": ends,
                    "postoperative_end": post_ends,
                }
            ]
        )


@pytest.mark.parametrize(
    "field",
    [
        "operation_start",
        "operation_end",
        "postoperative_end",
        "admission_start",
        "admission_end",
    ],
)
@pytest.mark.parametrize(
    "bad_value",
    [
        float("nan"),
        float("inf"),
        -float("inf"),
        "200",
        "2031-02-03T04:05:06Z",
        None,
        True,
        1j,
        10**400,
        object(),
    ],
    ids=[
        "nan",
        "inf",
        "negative_inf",
        "numeric_text",
        "iso_text",
        "none",
        "bool",
        "complex",
        "overflow",
        "object",
    ],
)
def test_every_matching_marker_must_be_a_normalized_finite_number(field, bad_value):
    document = {
        "operation_start": [100],
        "operation_end": [200],
        "postoperative_end": [250],
        "admission_start": [0],
        "admission_end": [500],
    }
    document[field].append(bad_value)

    with pytest.raises(ValueError, match="finite") as error:
        timeline.build_timeline([document])
    assert str(error.value) == "Timeline timestamps must be finite numbers"


@pytest.mark.parametrize("first_observation", [None, 0, -50.5, 75.25])
def test_no_operations_uses_only_declared_first_observation_as_origin(
    first_observation,
):
    result = timeline.build_timeline(
        [{"admission_start": [50], "admission_end": [500]}],
        first_observation=first_observation,
    )

    assert result.operation_count == 0
    assert result.time_origin == first_observation
    assert result.time_origin_kind == (
        "unavailable" if first_observation is None else "first_observation"
    )
    assert result.admission_status == "verified"
    assert all(result.phase_at(t) is None for t in (-1000, 50, 100, 500, 1000))


@pytest.mark.parametrize(
    "documents", [[], [{"operation_start": [100], "operation_end": [200]}]]
)
@pytest.mark.parametrize(
    "bad_time", [float("nan"), float("inf"), -float("inf"), "200", True, 1j]
)
def test_public_time_arguments_reject_non_normalized_or_nonfinite_values(
    documents, bad_time
):
    with pytest.raises(ValueError, match="finite"):
        timeline.build_timeline(documents, first_observation=bad_time)

    result = timeline.build_timeline(documents)
    with pytest.raises(ValueError, match="finite"):
        result.phase_at(bad_time)


@pytest.mark.parametrize(
    "field",
    [
        "operation_start",
        "operation_end",
        "postoperative_end",
        "admission_start",
        "admission_end",
    ],
)
@pytest.mark.parametrize(
    "bad_collection",
    [None, 100, object(), "", "100", b"100"],
    ids=["none", "scalar", "object", "empty_text", "text", "bytes"],
)
def test_marker_values_must_be_iterables_of_normalized_numbers(field, bad_collection):
    with pytest.raises(ValueError, match="finite"):
        timeline.build_timeline([{field: bad_collection}])


@pytest.mark.parametrize("mode", ["required", "STRICT", "", None, True, 1, []])
def test_unknown_admission_consistency_mode_is_rejected_without_echoing_it(mode):
    with pytest.raises(ValueError) as error:
        timeline.build_timeline([], admission_consistency=mode)
    assert str(error.value) == "Unknown admission consistency mode"


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("timeline", "time_origin", 0),
        ("operation", "end", 300),
    ],
)
def test_timeline_and_operations_are_frozen_dataclasses_with_tuple_storage(
    target, field, value
):
    result = timeline.build_timeline(
        [{"operation_start": [100], "operation_end": [200]}]
    )

    assert is_dataclass(result)
    assert is_dataclass(result.operations[0])
    assert isinstance(result.operations, tuple)
    frozen_target = result if target == "timeline" else result.operations[0]
    with pytest.raises(FrozenInstanceError):
        setattr(frozen_target, field, value)
    assert hash(result) == hash(
        timeline.build_timeline(
            [
                {"operation_start": [100], "operation_end": [200]},
            ]
        )
    )


def test_building_and_querying_are_pure_and_detached_from_mutable_inputs(capsys):
    documents = [
        {"operation_start": [300, 100, 100], "operation_end": [400, 200]},
        {"postoperative_end": [450], "admission_start": [50], "admission_end": [500]},
    ]
    original = deepcopy(documents)
    first = timeline.build_timeline(documents, first_observation=0)
    second = timeline.build_timeline(documents, first_observation=0)
    before_queries = deepcopy(first)

    for t in (-1000, 100, 200, 300, 400, 450, 500):
        first.phase_at(t)
    assert documents == original
    assert first == second == before_queries

    documents[0]["operation_start"].append(600)
    documents[0]["operation_end"].clear()
    documents[1]["postoperative_end"][0] = 499
    assert first == before_queries
    assert first.phase_at(450) is None
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("start,alias,end", [(0, 25, 100), (-20.5, -15, -10.25)])
def test_zero_and_negative_seconds_preserve_earliest_start_and_exact_end(
    start, alias, end
):
    result = timeline.build_timeline(
        [
            {
                "operation_start": [alias, start],
                "operation_end": [end],
                "admission_start": [start],
                "admission_end": [end],
            }
        ]
    )

    assert result.operations == (timeline.Operation(1, start, end, end, transition_status="admission_end"),)
    assert result.time_origin == start
    assert result.phase_at(start) == ("intraoperative", 1)
    assert result.phase_at(end) is None


@pytest.mark.parametrize("start", [0, 100])
def test_a_lone_incomplete_operation_has_no_inferred_during_or_post_phase(start):
    result = timeline.build_timeline(
        [{"operation_start": [start]}], first_observation=-20
    )

    assert result.operations == (timeline.Operation(1, start, None, None),)
    assert result.operation_count == 1
    assert result.time_origin == start
    assert result.time_origin_kind == "first_operation"
    assert result.phase_at(-100) == ("preoperative", None)
    assert result.phase_at(start) is None
    assert result.phase_at(1000) is None


def test_single_pass_marker_iterables_in_read_only_document_mappings():
    values = {
        "admission_start": [0, 0],
        "admission_end": [500, 500],
        "operation_start": [300, 100, 110],
        "operation_end": [400, 200, 210],
        "postoperative_end": [450, 250],
    }
    document = MappingProxyType({key: iter(items) for key, items in values.items()})

    result = timeline.build_timeline([document], admission_consistency="strict")

    assert result.admission_status == "verified"
    assert result.operations == (
        timeline.Operation(1, 100, 200, 250, postoperative_transition=250, transition_status="explicit"),
        timeline.Operation(2, 300, 400, 450, preoperative_start=250, postoperative_transition=450, transition_status="explicit"),
    )


def test_per_document_admission_checks_precede_global_operation_collection():
    documents = [
        {"admission_start": [0], "admission_end": [500], "operation_start": [None]},
        {"admission_start": [1], "admission_end": [500]},
    ]

    with pytest.raises(ValueError, match="Conflicting admission"):
        timeline.build_timeline(documents)
