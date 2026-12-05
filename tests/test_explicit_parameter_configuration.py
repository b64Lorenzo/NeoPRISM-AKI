"""Clinical derivations must obtain their inputs from explicit configuration."""
from dataclasses import fields

import pytest

from src.preprocessing.parameters.config import Parameter, load_config
from src.preprocessing.parameters.derivation import DerivationContext, get_derivation


def test_generic_parameter_has_no_weight_or_height_schema(tmp_path):
    """Keep BMI-specific roles in configured derivation options, not Parameter."""
    path = tmp_path / 'parameters.ini'
    path.write_text('''[settings]
[timestamps]
fields = recorded_at
[boundary.operation_start]
fields = facility.EVENT
phrases = begin
[boundary.operation_end]
fields = facility.EVENT
phrases = finish
[parameter.body_mass]
phase = preoperative
source_fields = facility.MASS
type = numeric
unit = g
timed = false
[parameter.stature]
phase = preoperative
source_fields = facility.HEIGHT
type = numeric
unit = m
timed = false
[parameter.body_index]
phase = preoperative
source_fields =
type = numeric
unit = kg/m^2
timed = false
derive = bmi
weight_parameter_id = body_mass
height_parameter_id = stature
weight_unit = g
height_unit = m
''', encoding='utf8')
    parameters = load_config(path).parameters
    forbidden = {'weight_parameter_id', 'height_parameter_id', 'weight_unit', 'height_unit'}
    assert not forbidden.intersection(field.name for field in fields(parameters[0]))
    assert dict(parameters[-1].derive_options) == {
        'weight_parameter_id': 'body_mass', 'height_parameter_id': 'stature',
        'weight_unit': 'g', 'height_unit': 'm',
    }


@pytest.mark.parametrize('missing', [
    'weight_parameter_id', 'height_parameter_id', 'weight_unit', 'height_unit', 'unit',
])
def test_bmi_requires_explicit_inputs_and_output_unit(missing):
    """An enabled BMI rule must not guess any source or output declaration."""
    options = {
        'weight_parameter_id': 'body_mass', 'height_parameter_id': 'stature',
        'weight_unit': 'g', 'height_unit': 'm',
    }
    if missing != 'unit':
        options.pop(missing)
    parameter = Parameter(
        'body_index', ('preoperative',), (), 'numeric',
        '' if missing == 'unit' else 'kg/m^2', False,
        derive='bmi', derive_options=tuple(options.items()),
    )
    rows = {'preoperative': [
        {'parameter_id': 'body_mass', 'value': '50000', 'time_minutes': ''},
        {'parameter_id': 'stature', 'value': '1.5', 'time_minutes': ''},
    ]}
    with pytest.raises(ValueError, match='explicit'):
        get_derivation('bmi')(DerivationContext(rows, {}), parameter)


def test_local_preoperative_derivation_uses_selected_clock_bounds():
    """Later operation baselines use their local period on the common clock."""
    rows = {'preoperative': [
        {'parameter_id': 'arbitrary_mass', 'value': str(value), 'time_minutes': str(time)}
        for time, value in [(-2, 1), (20, 2), (30, 3), (59, 4), (60, 99)]
    ]}
    context = DerivationContext(rows, {
        'preoperative_start_minutes': 30, 'operation_start_minutes': 60,
        'selected_operation_id': 2,
    })
    assert context.last_preoperative('arbitrary_mass') == 4


def test_missing_admission_mapping_does_not_invent_vendor_fields(tmp_path):
    """An omitted clinical role remains unconfigured, not implicitly Epic-specific."""
    path = tmp_path / 'parameters.ini'
    path.write_text('''[settings]
[parameter.description]
phase = none
source_fields = facility.TEXT
type = str
timed = false
''', encoding='utf8')
    config = load_config(path)
    assert config.boundaries['admission_start'].fields == ()
    assert config.boundaries['admission_end'].fields == ()


def test_derived_observation_keeps_selected_operation_identity():
    """Derived rows in an independent view remain keyed to the selected episode."""
    from src.preprocessing.parameters.config import ExtractionConfig
    from src.preprocessing.parameters.derivation import derive_patient_parameters

    parameter = Parameter('elapsed', ('intraoperative',), (), 'numeric', 'min', False,
                          derive='operation_duration')
    config = ExtractionConfig((parameter,), frozenset({''}), False, (), {})
    rows = {'preoperative': [], 'intraoperative': [], 'postoperative': []}
    derive_patient_parameters(rows, config, {
        'operation_duration_minutes': 5, 'selected_operation_id': 2,
    })
    assert rows['intraoperative'][0]['operation_id'] == '2'


def test_bmi_input_units_must_match_declared_source_parameter_units(tmp_path):
    """Reject contradictory explicit source and derivation unit declarations."""
    path = tmp_path / 'parameters.ini'
    path.write_text('''[settings]
[timestamps]
fields = recorded_at
[boundary.operation_start]
fields = facility.EVENT
phrases = begin
[boundary.operation_end]
fields = facility.EVENT
phrases = finish
[parameter.mass]
phase = preoperative
source_fields = facility.MASS
type = numeric
unit = kg
timed = false
[parameter.stature]
phase = preoperative
source_fields = facility.HEIGHT
type = numeric
unit = m
timed = false
[parameter.body_index]
phase = preoperative
source_fields =
type = numeric
unit = kg/m^2
timed = false
derive = bmi
weight_parameter_id = mass
height_parameter_id = stature
weight_unit = g
height_unit = m
''', encoding='utf8')
    with pytest.raises(ValueError, match='unit'):
        load_config(path)


def test_operation_duration_requires_explicit_supported_output_unit(tmp_path):
    """Reject an enabled duration derivation before extraction if its unit is absent."""
    path = tmp_path / 'parameters.ini'
    path.write_text('''[settings]
[timestamps]
fields = recorded_at
[boundary.operation_start]
fields = facility.EVENT
phrases = begin
[boundary.operation_end]
fields = facility.EVENT
phrases = finish
[parameter.elapsed]
phase = intraoperative
source_fields =
type = numeric
timed = false
derive = operation_duration
''', encoding='utf8')
    with pytest.raises(ValueError, match='unit'):
        load_config(path)
