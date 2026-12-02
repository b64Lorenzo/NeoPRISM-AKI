from src.preprocessing.operation_metadata import OperationWindow
from src.preprocessing.plotting.data import Observation
from src.preprocessing.plotting.patient_dashboard import generate_patient_dashboards
from src.preprocessing.plotting.selection import ParameterInfo


def test_dashboard_separates_operation_traces_and_renders_all_boundaries(tmp_path):
    catalog = {
        'intraoperative/kreatinine': ParameterInfo(
            'kreatinine', 'intraoperative', 'numeric', 'mg/dL', (), (), ()
        )
    }
    observations = [
        Observation('p1', 'intraoperative', 'kreatinine', 0, '1', 1, 'synthetic', operation_id=1),
        Observation('p1', 'intraoperative', 'kreatinine', 1, '2', 2, 'synthetic', operation_id=1),
        Observation('p1', 'intraoperative', 'kreatinine', 2, '1', 1, 'synthetic', operation_id=2),
        Observation('p1', 'intraoperative', 'kreatinine', 3, '3', 3, 'synthetic', operation_id=2),
    ]
    windows = {
        'p1': (
            OperationWindow(1, 0, 1, 2),
            OperationWindow(2, 2, 3, 4),
        )
    }

    generate_patient_dashboards(
        observations,
        catalog,
        ['p1'],
        tmp_path,
        operation_windows=windows,
    )
    html = (tmp_path / 'p1.html').read_text(encoding='utf-8').replace(r'\u00b7', '·')

    assert 'kreatinine · Intraoperative · Operation 1' in html
    assert 'kreatinine · Intraoperative · Operation 2' in html
    assert 'Operation 2 start · 2 min' in html
    assert 'Total operation duration' in html


def test_unassigned_mult_operation_rows_are_markers_not_a_cross_operation_line(tmp_path):
    catalog = {
        'intraoperative/kreatinine': ParameterInfo(
            'kreatinine', 'intraoperative', 'numeric', 'mg/dL', (), (), ()
        )
    }
    observations = [
        Observation('p1', 'intraoperative', 'kreatinine', 0, '1', 1, 'synthetic'),
        Observation('p1', 'intraoperative', 'kreatinine', 3, '2', 2, 'synthetic'),
    ]
    windows = {
        'p1': (
            OperationWindow(1, 0, 1, 2),
            OperationWindow(2, 2, 3, 4),
        )
    }

    generate_patient_dashboards(observations, catalog, ['p1'], tmp_path, operation_windows=windows)
    html = (tmp_path / 'p1.html').read_text(encoding='utf-8').replace(r'\u00b7', '·')
    start = html.index('Operation unknown')
    mode_start = html.rfind('mode', 0, start)
    trace = html[mode_start:start]

    assert 'markers' in trace
    assert 'lines+markers' not in trace