import py_compile
from pathlib import Path
import sys

root = Path('src')
errors = []
for path in root.rglob('*.py'):
    try:
        py_compile.compile(str(path), doraise=True)
    except py_compile.PyCompileError as exc:
        errors.append((path, exc))

if errors:
    for path, exc in errors:
        print(path)
        print(exc)
    sys.exit(1)

print('All files compiled successfully')
