import json


def test_cohort_summary_is_aggregate_and_grouped_by_both_targets():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = []
    for index in range(10):
        rows.append(
            {
                "patient_id": f"private_patient_{index}",
                "aki_label": "-1" if index < 5 else "1",
                "aki_stage": str(0 if index < 5 else 2),
                "age": str(20 + index),
                "sex": "F" if index < 5 else "M",
                "medical_record_number": f"MRN-{index}",
            }
        )
    rows.append(
        {
            "patient_id": "private_unknown_patient",
            "aki_label": "",
            "aki_stage": "unknown",
            "age": "",
            "sex": "",
            "medical_record_number": "MRN-unknown",
        }
    )

    summary = summarize_cohort(rows, ["age", "sex", "medical_record_number"])
    serialized = json.dumps(summary)

    assert summary["aki_label"]["known_label_patients"] is None
    assert summary["aki_label"]["unknown_label_patients"] is None
    no_aki = summary["aki_label"]["groups"][0]
    assert (no_aki["label"], no_aki["name"], no_aki["patients"]) == (-1, "No AKI", None)
    assert no_aki["features"]["age"]["mean"] == 22
    assert no_aki["features"]["age"]["median"] == 22
    assert no_aki["features"]["age"]["iqr"] == 2
    assert no_aki["features"]["age"]["sd"] is not None
    assert no_aki["features"]["sex"]["categories"] == [
        {"category": "F", "count": None, "percent": None}
    ]
    assert "medical_record_number" not in no_aki["features"]
    assert summary["aki_stage"]["known_label_patients"] is None
    assert [group["label"] for group in summary["aki_stage"]["groups"]] == [0, 2]
    assert "private_patient_" not in serialized
    assert "MRN-" not in serialized
    assert "patient_id" not in serialized
    assert summary["privacy"]["aggregate_only"] is True
    assert summary["privacy"]["exact_counts_included"] is False
    assert summary["schema_version"] == 2


def test_cohort_summary_suppresses_exact_outcome_and_missingness_counts():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = [
        {
            "aki_label": "-1" if index < 5 else "1",
            "mortality_label": "1" if index == 0 else "-1",
            "favourable_label": "-1" if index < 5 else "1",
            "aki_stage": "0" if index < 5 else "1",
            "measure": "" if index == 0 else str(index),
            "category": f"bucket-{index}",
        }
        for index in range(10)
    ]

    summary = summarize_cohort(rows, ["measure", "category"])

    for target_summary in summary["aki_label"], summary["mortality_label"], summary["favourable_label"], summary["aki_stage"]:
        assert target_summary["known_label_patients"] is None
        assert target_summary["unknown_label_patients"] is None
        assert all(group["patients"] is None for group in target_summary["groups"])
    assert all(group["label"] != 1 for group in summary["mortality_label"]["groups"])

    no_aki = next(group for group in summary["aki_label"]["groups"] if group["label"] == -1)
    measure = no_aki["features"]["measure"]
    assert measure["observed_count"] is None
    assert measure["missing_count"] is None
    assert measure["missing_percent"] is None
    assert measure["statistics_suppressed"] is True
    category = no_aki["features"]["category"]
    assert category["categories"] == []
    assert category["categories_suppressed"] is True
    assert category["observed_count"] is None
    assert category["missing_count"] is None
    assert category["missing_percent"] is None


def test_cohort_summary_preserves_zero_stage_and_treats_none_or_absent_targets_as_unknown():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = ([{"aki_label": "-1", "aki_stage": 0, "x": index} for index in range(5)]
            + [{"aki_label": None, "aki_stage": None, "x": 5}, {"x": 6}])

    summary = summarize_cohort(rows, ["x"])

    assert summary["aki_stage"]["known_label_patients"] is None
    assert summary["aki_stage"]["unknown_label_patients"] is None
    assert summary["aki_stage"]["groups"][0]["label"] == 0
    assert summary["aki_label"]["known_label_patients"] is None
    assert summary["aki_label"]["unknown_label_patients"] is None
    assert [group["label"] for group in summary["aki_label"]["groups"]] == [-1]


def test_cohort_summary_suppresses_small_categorical_cells_and_counts_missingness():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = [
        {
            "patient_id": f"p{index}",
            "aki_label": "-1" if index < 5 else "1",
            "aki_stage": "0" if index < 5 else "1",
            "measure": "" if index == 0 else str(index),
            "group": f"rare-{index}",
        }
        for index in range(10)
    ]

    summary = summarize_cohort(rows, ["measure", "group"])
    no_aki = summary["aki_label"]["groups"][0]

    assert no_aki["features"]["measure"]["missing_count"] is None
    assert no_aki["features"]["measure"]["observed_count"] is None
    assert no_aki["features"]["measure"]["missing_percent"] is None
    assert no_aki["features"]["measure"]["statistics_suppressed"] is True
    assert no_aki["features"]["measure"]["mean"] is None
    assert no_aki["features"]["group"]["categories"] == []
    assert no_aki["features"]["group"]["categories_suppressed"] is True


def test_cohort_summary_suppresses_numeric_statistics_for_small_subgroups():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = [
        {
            "patient_id": f"private_{index}",
            "aki_label": "1",
            "aki_stage": "3",
            "measurement": "" if index == 0 else str(100 + index),
        }
        for index in range(5)
    ]
    summary = summarize_cohort(rows, ["measurement"])
    feature = summary["aki_stage"]["groups"][0]["features"]["measurement"]

    assert feature["statistics_suppressed"] is True
    assert feature["statistics_suppression_reason"] == "small_cell"
    assert feature["observed_count"] is None
    assert feature["missing_count"] is None
    assert feature["missing_percent"] is None
    assert feature["mean"] is None
    assert feature["median"] is None
    assert feature["minimum"] is None
    assert feature["maximum"] is None


def test_cohort_summary_suppresses_high_cardinality_categories():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = [
        {
            "patient_id": f"private_{category}_{repeat}",
            "aki_label": "-1",
            "aki_stage": "0",
            "code": f"category_{category}",
        }
        for category in range(21)
        for repeat in range(5)
    ]
    summary = summarize_cohort(rows, ["code"])
    feature = summary["aki_label"]["groups"][0]["features"]["code"]

    assert feature["categories"] == []
    assert feature["categories_suppressed"] is True
    assert feature["category_suppression_reason"] == "too_many_categories"


def test_cohort_summary_excludes_camel_case_identifier_aliases():
    from src.models.evaluation.cohort_summary import summarize_cohort

    identifiers = [
        "preoperative/patientName",
        "preoperative/patientID",
        "preoperative/patientId",
        "preoperative/PatientID",
        "preoperative/medicalRecordNumber",
        "preoperative/patientNumber",
    ]
    age = "preoperative/ageMonths"
    rows = [
        {
            "patient_id": f"synthetic_{index}",
            "aki_label": "-1",
            "aki_stage": "0",
            age: str(20 + index),
            **{name: "private_identifier_sentinel" for name in identifiers},
        }
        for index in range(5)
    ]

    summary = summarize_cohort(rows, [age, *identifiers])

    for target in ("aki_label", "aki_stage"):
        features = summary[target]["groups"][0]["features"]
        assert set(features) == {age}
        assert features[age]["mean"] == 22
    assert "private_identifier_sentinel" not in json.dumps(summary)
