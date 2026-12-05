"""CLI registration for model-input generation."""
from src.preprocessing.inputsModel.config import load_config
from src.preprocessing.inputsModel.builder import build

def run(args):
    """Build configured model-input tables and print their generated paths."""
    result=build(load_config(args.config),require_labels=not args.unlabeled)
    if result.get('input_files'):
        print(f"Wrote {result['patients']} patient-operation rows across {len(result['input_files'])} tables")
        for path in result['input_files']:
            print(path)
    else:
        print(f"Wrote {result['patients']} patient rows to {result['input_file']}")
    if result.get('operation_labels_file'):
        print(result['operation_labels_file'])
    return 0

def register_parser(subparsers):
    """Register the inputs-model command and its configuration options."""
    parser=subparsers.add_parser('inputs-model',help='Create patient-level model input CSV')
    parser.add_argument('--config',default='config/inputsModel.ini')
    parser.add_argument('--unlabeled',action='store_true',help='Create feature rows for novel patients without labels')
    parser.set_defaults(handler=run)
