"""The folder the agents work in, with path checks and a test runner."""
import subprocess
import sys
from pathlib import Path


class WorkspaceError(Exception):
    pass


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name):
        p = (self.root / name).resolve()
        if not p.is_relative_to(self.root) or p.suffix != ".py":
            raise WorkspaceError(f"'{name}' rejected: only .py files inside the workspace")
        return p

    def files(self, tests=None):
        """{path: content}; tests=True only test_*.py, False only solution files, None all."""
        out = {}
        for p in sorted(self.root.rglob("*.py")):
            if tests is None or p.name.startswith("test_") == tests:
                out[str(p.relative_to(self.root))] = p.read_text(encoding="utf-8")
        return out

    def write(self, path, content, tests):
        """Write one file; the coder may not write tests and the tester only tests."""
        if Path(path).name.startswith("test_") != tests:
            raise WorkspaceError(f"'{path}' rejected: " + ("tests must be test_*.py" if tests else "the coder may not write test files"))
        p = self._path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    def run_tests(self, timeout=60):
        """(passed, output). -B: no .pyc cache, a same-size rewrite within one second would run stale bytecode."""
        # shortcut: runs model-written code with only a timeout, no sandbox; use a container for untrusted tasks.
        try:
            r = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", ".", "-p", "test_*.py", "-v"],
                               cwd=self.root, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return False, f"Tests did not finish within {timeout} s (endless loop?)."
        out = (r.stdout + r.stderr)[-6000:]
        return r.returncode == 0 and "Ran 0 tests" not in out, out


def dump(files):
    return "\n\n".join(f"### {path}\n```python\n{content}\n```" for path, content in files.items()) or "(no files yet)"
