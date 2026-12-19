"""Evaluate one self-contained list/number function in an isolated Python process."""
import ast
import json
from pathlib import Path
import subprocess
import sys


def evaluate(source, name, tests, preserve_input=False):
    result = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).resolve())],
                            input=json.dumps([source, name, tests, preserve_input]), text=True,
                            capture_output=True, timeout=5)
    if result.returncode:
        raise ValueError("function worker stopped, code %d" % result.returncode)
    return json.loads(result.stdout)


def worker(source, name, tests, preserve_input):
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (128 << 20, 128 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    tree = ast.parse(source)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("expected one function definition")
    fn = tree.body[0]
    if fn.name != name or fn.decorator_list or fn.args.defaults or fn.args.kwonlyargs:
        raise ValueError("unsupported function signature")
    allowed = {x.__name__: x for x in (abs, all, any, bool, dict, enumerate, float, int, len,
                                       list, max, min, range, reversed, set, sorted, str, sum,
                                       tuple, zip, ValueError)}
    allowed_names = {"List": list, "Optional": list, "Tuple": tuple, "Dict": dict}
    attrs = {"append", "add", "count", "discard", "extend", "get", "index", "items",
             "keys", "pop", "remove", "reverse", "sort", "values", "copy"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef,
                             ast.AsyncFunctionDef, ast.Lambda, ast.With, ast.AsyncWith)):
            raise ValueError("unsupported syntax: " + type(node).__name__)
        if isinstance(node, ast.Attribute) and node.attr not in attrs:
            raise ValueError("unsupported attribute: " + node.attr)
        if isinstance(node, ast.Name) and node.id.startswith("_") and node.id != "_":
            raise ValueError("unsupported name")
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in allowed:
                continue
            if isinstance(node.func, ast.Attribute) and node.func.attr in attrs:
                continue
            raise ValueError("unsupported call")
    space = dict(allowed_names, __builtins__=allowed)
    exec(compile(tree, "<function>", "exec"), space)
    passed = 0
    errors = []
    for i, (values, expected) in enumerate(tests):
        try:
            before = list(values)
            value = space[name](values)
            if preserve_input and before != values:
                errors.append("case %d modified input" % i)
            elif type(value) == type(expected) and value == expected:
                passed += 1
            else:
                errors.append("case %d mismatch" % i)
        except Exception as exc:
            errors.append("case %d: %s" % (i, type(exc).__name__))
    return dict(passed=passed, total=len(tests), error=", ".join(errors), evaluated=True)


if __name__ == "__main__":
    source, name, tests, preserve_input = json.load(sys.stdin)
    try:
        result = worker(source, name, tests, preserve_input)
    except Exception as exc:
        result = dict(evaluated=False, passed=0, total=len(tests), error=str(exc))
    print(json.dumps(result))
