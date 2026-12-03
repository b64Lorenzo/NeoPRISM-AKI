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
    assert summary["privacy"]["aggregate_only"] is True


def test_cohort_summary_suppresses_small_categorical_cells_and_counts_missingness():
    from src.models.evaluation.cohort_summary import summarize_cohort

    rows = [
        {
            "patient_id": "p0",
            "aki_label": "-1",
            "aki_stage": "0",
            "measure": "1",
            "group": "rare-a",
        },
        {
            "patient_id": "p1",
            "aki_label": "-1",
            "aki_stage": "0",
            "measure": "",
            "group": "rare-b",
        },
        {
            "patient_id": "p2",
            "aki_label": "1",
            "aki_stage": "1",
            "measure": "3",
            "group": "rare-a",
        },
        {
            "patient_id": "p3",
            "aki_label": "1",
            "aki_stage": "1",
            "measure": "unknown",
            "group": "rare-c",
        },
    ]

    summary = summarize_cohort(rows, ["measure", "group"])
    no_aki = summary["aki_label"]["groups"][0]

    assert no_aki["features"]["measure"]["missing_count"] == 1
    assert no_aki["features"]["measure"]["observed_count"] == 1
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
            "measurement": str(100 + index),
        }
        for index in range(4)
    ]
    summary = summarize_cohort(rows, ["measurement"])
    feature = summary["aki_stage"]["groups"][0]["features"]["measurement"]

    assert feature["statistics_suppressed"] is True
    assert feature["statistics_suppression_reason"] == "small_cell"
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
