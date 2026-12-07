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

    assert summary["aki_label"]["known_label_patients"] == 10
    assert summary["aki_label"]["unknown_label_patients"] == 1
    no_aki = summary["aki_label"]["groups"][0]
    assert (no_aki["label"], no_aki["name"], no_aki["patients"]) == (-1, "No AKI", 5)
    assert no_aki["features"]["age"]["observed_count"] == 5
    assert no_aki["features"]["age"]["missing_count"] == 0
    assert no_aki["features"]["age"]["mean"] == 22
    assert no_aki["features"]["age"]["median"] == 22
    assert no_aki["features"]["age"]["iqr"] == 2
    assert no_aki["features"]["age"]["sd"] is not None
    assert no_aki["features"]["sex"]["categories"] == [
        {"category": "F", "count": 5, "percent": 100.0}
    ]
    assert "medical_record_number" not in no_aki["features"]
    assert summary["aki_stage"]["known_label_patients"] == 10
    assert [group["label"] for group in summary["aki_stage"]["groups"]] == [0, 2]
    assert "private_patient_" not in serialized
    assert "MRN-" not in serialized
    assert "patient_id" not in serialized
    assert "privacy" not in summary
    assert summary["schema_version"] == 3


def test_cohort_summary_reports_exact_outcome_and_missingness_counts():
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

    for target_summary in (
        summary["aki_label"], summary["mortality_label"],
        summary["favourable_label"], summary["aki_stage"],
    ):
        assert target_summary["known_label_patients"] == 10
        assert target_summary["unknown_label_patients"] == 0
        assert all(group["patients"] > 0 for group in target_summary["groups"])
    mortality = {group["label"]: group["patients"] for group in summary["mortality_label"]["groups"]}
    assert mortality == {-1: 9, 1: 1}

    no_aki = next(group for group in summary["aki_label"]["groups"] if group["label"] == -1)
    measure = no_aki["features"]["measure"]
    assert measure["observed_count"] == 4
    assert measure["missing_count"] == 1
    assert measure["missing_percent"] == 20.0
    assert measure["mean"] == 2.5
    category = no_aki["features"]["category"]
    assert len(category["categories"]) == 5
    assert category["categories"][0] == {"category": "bucket-0", "count": 1, "percent": 20.0}
    assert category["observed_count"] == 5
    assert category["missing_count"] == 0
    assert category["missing_percent"] == 0.0


def test_cohort_summary_preserves_zero_stage_and_treats_none_or_absent_targets_as_unknown():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = ([{"aki_label": "-1", "aki_stage": 0, "x": index} for index in range(5)]
            + [{"aki_label": None, "aki_stage": None, "x": 5}, {"x": 6}])

    summary = summarize_cohort(rows, ["x"])

    assert summary["aki_stage"]["known_label_patients"] == 5
    assert summary["aki_stage"]["unknown_label_patients"] == 2
    assert summary["aki_stage"]["groups"][0]["label"] == 0
    assert summary["aki_stage"]["groups"][0]["patients"] == 5
    assert summary["aki_label"]["known_label_patients"] == 5
    assert summary["aki_label"]["unknown_label_patients"] == 2
    assert [group["label"] for group in summary["aki_label"]["groups"]] == [-1]


def test_cohort_summary_reports_small_categorical_cells_and_missingness():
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

    assert no_aki["features"]["measure"]["missing_count"] == 1
    assert no_aki["features"]["measure"]["observed_count"] == 4
    assert no_aki["features"]["measure"]["missing_percent"] == 20.0
    assert no_aki["features"]["measure"]["mean"] == 2.5
    assert len(no_aki["features"]["group"]["categories"]) == 5
    assert all(category["count"] == 1 for category in no_aki["features"]["group"]["categories"])


def test_cohort_summary_reports_numeric_statistics_for_small_subgroups():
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

    assert feature["observed_count"] == 4
    assert feature["missing_count"] == 1
    assert feature["missing_percent"] == 20.0
    assert feature["mean"] == 102.5
    assert feature["median"] == 102.5
    assert feature["minimum"] == 101.0
    assert feature["maximum"] == 104.0


def test_cohort_summary_reports_high_cardinality_categories():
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

    assert len(feature["categories"]) == 21
    assert all(category["count"] == 5 for category in feature["categories"])
    assert feature["observed_count"] == 105
    assert feature["missing_count"] == 0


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
