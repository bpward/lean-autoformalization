"""Compile a snippet of Lean 4 code against Mathlib and report the result."""

import re          
import subprocess  
import tempfile    
from pathlib import Path  

LEAN_PROJECT_DIR = Path(__file__).resolve().parent.parent / "lean_project"

_MESSAGE_START = re.compile(
    r"^.+?:(?P<line>\d+):(?P<col>\d+): (?P<severity>error|warning|info): ",
    re.MULTILINE,
)

def _parse_messages(output):
    """Split Lean's output into (severity, line, text) tuples."""
    matches = list(_MESSAGE_START.finditer(output))
    messages = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(output)
        text = output[m.end():end].strip() 
        messages.append((m.group("severity"), int(m.group("line")), text))
    return messages


def check(lean_code, timeout=120, project_dir=LEAN_PROJECT_DIR, allow_sorry=False):
    """Compile `lean_code` and return (success, errors).

    success is True only if Lean reports no errors and the code does not
    rely on `sorry` (except in the case allow_sorry=True, used for benchmark Lean code). errors is a list of human-readable strings.
    """
    if not lean_code.strip():
        return False, ["empty code"]
    
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Snippet.lean"
        path.write_text(lean_code, encoding="utf-8")  
        try:
            result = subprocess.run(
                ["lake", "env", "lean", str(path)],
                cwd=project_dir,       
                capture_output=True,   
                text=True,            
                timeout=timeout,       
            )
        except subprocess.TimeoutExpired:
            return False, [f"timeout: Lean did not finish within {timeout} seconds"]
        except FileNotFoundError:
            return False, ["lake not found: is Lean installed and on your PATH?"]

    output = result.stdout + result.stderr
    errors = []
    for severity, line, text in _parse_messages(output):
        if severity == "error":
            errors.append(f"line {line}: {text}")
        elif not allow_sorry and "sorry" in text:
            errors.append(f"line {line}: proof is incomplete (uses sorry)")

    if result.returncode != 0 and not errors:
        errors.append(output.strip() or "Lean exited with an unknown error")

    return len(errors) == 0, errors