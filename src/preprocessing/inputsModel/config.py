"""Configuration for patient/operation model inputs and independent outcomes."""
from __future__ import annotations

import configparser
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.preprocessing.inputsModel.label_strategy import LabelSettings

PHASES = ('preoperative', 'intraoperative', 'postoperative')
AGGREGATIONS = ('patient_mean', 'patient_median', 'patient_min', 'patient_max', 'patient_first', 'patient_last')


@dataclass(frozen=True)
class InputConfig:
    """Keep feature selection separate from the configured outcome evidence."""

    extracted_dir: Path
    parameters_ini: Path
    labels_csv: Path
    output_dir: Path
    features: tuple[str, ...]
    aggregation: str
    label_column: str
    label_kind: str
    cutoff_minutes: float | None
    label_settings: LabelSettings | None = None


def load_config(path: str | Path) -> InputConfig:
    """Read an INI, requiring clinical assumptions only for enabled derivation."""
    from src.preprocessing.inputsModel.clinical_labels import ClinicalLabelConfig
    from src.preprocessing.inputsModel.label_strategy import LabelSettings
    from src.preprocessing.inputsModel.outcomes import OutcomeConfig

    path = Path(path).resolve()
    parser = configparser.ConfigParser(interpolation=None)
    if not parser.read(path, encoding='utf8'):
        raise FileNotFoundError(path)
    root = path.parent.parent

    def resolved(section: str, key: str, default: str) -> Path:
        """Resolve existing project-relative INI paths against the project root."""
        value = Path(parser.get(section, key, fallback=default))
        return value if value.is_absolute() else (root / value).resolve()

    def optional_clinical(key: str) -> str | None:
        """Leave absent clinical options unset instead of guessing mappings."""
        return parser.get('clinical_aki', key, fallback='').strip() or None

    raw = parser.get('features', 'parameter_ids', fallback='').strip()
    features = tuple(value.strip() for value in raw.split(',') if value.strip())
    if not features or len(set(features)) != len(features):
        raise ValueError('features.parameter_ids requires distinct phase/parameter_id names')
    for feature in features:
        phase, separator, parameter = feature.partition('/')
        if not separator or phase not in PHASES or not parameter:
            raise ValueError(f'Feature must be phase/parameter_id: {feature}')
    aggregation = parser.get('features', 'aggregation', fallback='patient_mean')
    if aggregation not in AGGREGATIONS:
        raise ValueError(f'Unsupported aggregation: {aggregation}')
    kind = parser.get('labels', 'kind', fallback='binary').lower()
    if kind not in {'binary', 'kdigo_stage'}:
        raise ValueError('labels.kind must be binary or kdigo_stage')
    source = parser.get('labels', 'source', fallback='external').strip().lower()
    if source not in {'external', 'creatinine', 'external_override', 'consensus'}:
        raise ValueError('labels.source must be external, creatinine, external_override, or consensus')
    mode = parser.get('labels', 'postoperative_mode', fallback=parser.get(
        'clinical_aki', 'postoperative_mode', fallback='last')).strip().lower()
    if mode not in {'first', 'last', 'each', 'combined'}:
        raise ValueError('labels.postoperative_mode must be first, last, each, or combined')
    assessment = parser.get('labels', 'assessment', fallback='provisional').strip().lower()
    if assessment not in {'provisional', 'strict'}:
        raise ValueError('labels.assessment must be provisional or strict')
    raw_cutoff = parser.get('features', 'cutoff_minutes', fallback='').strip()
    cutoff = float(raw_cutoff) if raw_cutoff else None
    if cutoff is not None and (cutoff < 0 or not math.isfinite(cutoff)):
        raise ValueError('cutoff_minutes must be finite and nonnegative')
    raw_window = optional_clinical('window_hours')
    try:
        renal_horizon = float(raw_window) if raw_window else None
    except ValueError as exc:
        raise ValueError('clinical_aki.window_hours must be positive and finite') from exc
    raw_lookback = optional_clinical('baseline_lookback_hours')
    try:
        lookback_hours = float(raw_lookback) if raw_lookback else None
    except ValueError as exc:
        raise ValueError(
            'clinical_aki.baseline_lookback_hours must be positive and finite'
        ) from exc
    clinical = ClinicalLabelConfig(
        creatinine_parameter_id=optional_clinical('creatinine_parameter_id'),
        creatinine_unit=optional_clinical('creatinine_unit'),
        baseline_strategy=optional_clinical('baseline_strategy'),
        window_hours=renal_horizon,
        threshold_profile=optional_clinical('threshold_profile'),
        include_intraoperative_baseline=parser.getboolean(
            'clinical_aki', 'include_intraoperative_baseline', fallback=False),
        postoperative_mode=mode,
        require_pre_post_creatinine=parser.getboolean(
            'clinical_aki', 'require_pre_post_creatinine', fallback=False),
        baseline_scope=parser.get('clinical_aki', 'baseline_scope',
                                  fallback='local_preoperative').strip().lower(),
        baseline_lookback_hours=lookback_hours,
        allow_previous_postoperative_reference=parser.getboolean(
            'clinical_aki', 'allow_previous_postoperative_reference', fallback=False),
        assessment=assessment,
    )
    if source == 'external' and clinical.require_pre_post_creatinine:
        raise ValueError('require_pre_post_creatinine needs a creatinine-derived label source')
    if source != 'external':
        clinical.validate(require_window=(assessment == 'strict' or kind != 'binary'))
    if clinical.creatinine_parameter_id and f'postoperative/{clinical.creatinine_parameter_id}' in features:
        raise ValueError('postoperative AKI creatinine cannot be a predictor because it defines the outcome')
    if any(feature.startswith('postoperative/') for feature in features):
        raise ValueError('Postoperative features cannot be predictors')
    mortality_horizon = None
    if parser.has_option('outcomes', 'mortality_window_hours'):
        try:
            mortality_horizon = float(parser.get('outcomes', 'mortality_window_hours'))
        except ValueError as exc:
            raise ValueError('outcomes.mortality_window_hours must be positive and finite') from exc
    evidence_csv = (resolved('outcomes', 'evidence_csv', '')
                    if parser.get('outcomes', 'evidence_csv', fallback='').strip() else None)
    outcomes = OutcomeConfig(mortality_horizon, evidence_csv)
    labels_csv = resolved('paths', 'labels_csv', 'data/labels/aki_labels.csv')
    column = parser.get('labels', 'column', fallback='aki_label')
    settings = LabelSettings(source, labels_csv, column, kind, clinical, outcomes)
    return InputConfig(
        resolved('paths', 'input_directory', 'results/parameters'),
        resolved('paths', 'parameter_config', 'config/parameters.ini'),
        labels_csv, resolved('paths', 'output_directory', 'results/inputsModel'),
        features, aggregation, column, kind, cutoff, settings,
    )
