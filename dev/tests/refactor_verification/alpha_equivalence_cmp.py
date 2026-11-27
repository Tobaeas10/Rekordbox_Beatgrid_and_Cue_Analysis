"""usage: python alpha_equivalence_cmp.py OLD_ROOT NEW_ROOT [subfolder ...]
For every changed .py file: the two ASTs must be identical after renaming every identifier (variables, arguments, function/class names) to a
number by order of first appearance inside its top-level statement (a global defined in one statement and used in another is covered by check_section2.py's undefined-name check). That proves the change is a pure, consistent (one-to-one) rename: two different old names that got
merged into one new name, or one name renamed only in part of its uses, are reported. String constants, attributes and keyword names are
compared exactly and any difference is printed (path fixes show up here on purpose)."""

import ast, sys, pathlib

old, new = map(pathlib.Path, sys.argv[1:3])
subs = sys.argv[3:]
bad = 0


def normalised(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    dumps = []
    for statement in tree.body:  # numbering restarts per top-level statement: one old short name may be split into several new names in DIFFERENT functions
        table = {}

        def number(name):
            return table.setdefault(name, len(table))

        for node in ast.walk(statement):  # ast.walk order is deterministic and identical for identical structure
            if isinstance(node, ast.Name):
                node.id = number(node.id)
            elif isinstance(node, ast.arg):
                node.arg = number(node.arg)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                node.name = number(node.name)
            elif isinstance(node, ast.ExceptHandler) and node.name:
                node.name = number(node.name)
        dumps.append(ast.dump(statement))
    return dumps


for path in sorted(new.rglob("*.py")):
    rel = path.relative_to(new)
    if subs and not any(str(rel).startswith(s) for s in subs):
        continue
    other = old / rel
    if not other.exists() or path.read_text(encoding="utf-8") == other.read_text(encoding="utf-8"):
        continue
    if normalised(path) != normalised(other):
        print("NOT A PURE RENAME", rel)
        bad += 1
print("files that are not pure renames:", bad)
