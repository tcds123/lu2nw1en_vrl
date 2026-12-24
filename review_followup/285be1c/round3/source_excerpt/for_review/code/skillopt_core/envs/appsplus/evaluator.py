# Exact evaluator definitions extracted by export_fixture_sources.py; not a runnable optimizer.

TIMEOUT_SECONDS = 6.0

def extract_code(text: str) -> str:
    """Extract a python code block from the model response."""
    if not text:
        return ""
    match = re.search(r"```python\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    match_s = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
    if match_s:
        return match_s.group(1).strip()
    return text.strip()

def _normalize_stdout(s: str) -> str:
    """Competitive-programming comparison: strip trailing whitespace per line
    and trailing newlines. This is the APPS / Codeforces convention."""
    return "\n".join(line.rstrip() for line in s.splitlines()).strip()

def parse_test_pairs(test_code: str) -> list[tuple[str, str]]:
    """The dataloader stores stdin/stdout pairs as a JSON blob in test_code."""
    if not test_code:
        return []
    try:
        obj = json.loads(test_code)
    except json.JSONDecodeError:
        return []
    stdins = obj.get("stdin") or []
    stdouts = obj.get("stdout") or []
    n = min(len(stdins), len(stdouts))
    return [(str(stdins[i]), str(stdouts[i])) for i in range(n)]
