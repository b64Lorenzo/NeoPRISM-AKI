"""Require descriptions for every authored runtime function and method."""
import ast
from pathlib import Path


def test_runtime_functions_and_methods_have_descriptions():
    """Keep private, nested and public runtime definitions documented."""
    source = Path(__file__).resolve().parents[1] / 'src'
    missing = []
    for path in sorted(source.rglob('*.py')):
        if 'tests' in path.relative_to(source).parts:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not ast.get_docstring(node):
                missing.append(f'{path.relative_to(source)}:{node.lineno}:{node.name}')
    assert not missing, 'Missing runtime descriptions:\n' + '\n'.join(missing)
