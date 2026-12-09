"""Load frozen Rosenblatt artifacts and write predictions for novel patient rows."""

import csv
import json
from pathlib import Path

from src.models.contracts import (
    TARGETS,
    artifact_target,
    is_binary_target,
    is_forbidden_predictor,
)
from src.models.rosenblatt_perceptron.core import Perceptron
from src.models.rosenblatt_perceptron.ovr import RosenblattOneVsRest
from src.models.rosenblatt_perceptron.transform import Transformer


def load_artifact(
    path: str | Path,
) -> tuple[Perceptron | RosenblattOneVsRest, Transformer]:
    """Validate a JSON model artifact's type, transformer and dimensions; return its perceptron and fitted transformer."""
    data=json.loads(Path(path).read_text(encoding='utf8'))
    if not isinstance(data, dict) or data.get('schema_version')!=1:
        raise ValueError('Unsupported model artifact')
    model_type=data.get('model_type')
    target=artifact_target(data, legacy_binary=model_type=='binary_rosenblatt_perceptron')
    transform=Transformer.from_dict(data['transformer'])
    if any(is_forbidden_predictor(feature) for feature in transform.features):
        raise ValueError('Artifact contains outcome or metadata predictors')
    expected=len(transform.transform_one({}))
    if model_type=='binary_rosenblatt_perceptron':
        weights=data['weights'];bias=data['bias']
        if not isinstance(weights,list) or len(weights)!=expected:
            raise ValueError('Model weights/transform dimension mismatch')
        model=Perceptron([float(w) for w in weights],float(bias),float(data['threshold']))
    elif model_type=='multiclass_rosenblatt_perceptron':
        if is_binary_target(target):
            raise ValueError('Multiclass Rosenblatt artifact requires an ordinal target')
        model=RosenblattOneVsRest.from_dict(data)
        if model.classes != tuple(TARGETS[target]) or any(
            len(item.weights) != expected for item in model.models
        ):
            raise ValueError('Model classes/transform dimensions do not match target')
    else:
        raise ValueError('Unsupported model artifact')
    return model,transform

def predict_csv(artifact,input_csv,output_csv):
    """Transform unique patient rows, write labels and raw scores, and return row count."""
    model,transform=load_artifact(artifact)
    with Path(input_csv).open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not {'patient_id',*transform.features}.issubset(reader.fieldnames or ()):
            raise ValueError('Novel data schema does not match saved model')
        rows=list(reader)
    if len({r['patient_id'] for r in rows})!=len(rows):
        raise ValueError('Duplicate patient IDs in novel data')
    output=Path(output_csv);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf8') as f:
        if isinstance(model, RosenblattOneVsRest):
            labels = model.classes
            writer=csv.DictWriter(
                f,
                fieldnames=[
                    'patient_id',
                    'predicted_label',
                    *[f'decision_score_{label}' for label in labels],
                ],
            )
            writer.writeheader()
            features = [transform.transform_one(row) for row in rows]
            predictions = model.predict(features)
            score_rows = model.decision_function(features)
            for row, prediction, scores in zip(rows, predictions, score_rows):
                writer.writerow({
                    'patient_id': row['patient_id'],
                    'predicted_label': prediction,
                    **{
                        f'decision_score_{label}': score
                        for label, score in zip(labels, scores)
                    },
                })
        else:
            writer=csv.DictWriter(f,fieldnames=['patient_id','predicted_label','decision_score'])
            writer.writeheader()
            for row in rows:
                score=model.score(transform.transform_one(row))
                writer.writerow({'patient_id':row['patient_id'],'predicted_label':1 if score>=0 else -1,'decision_score':score})
    return len(rows)
