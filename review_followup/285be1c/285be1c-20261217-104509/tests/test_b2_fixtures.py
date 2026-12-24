"""Regression test: the B2 fixture suite must pass (0 mismatches) in the Stage 5 jail.

Run: python3 -I tests/test_b2_fixtures.py
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.dirname(HERE)


def main():
    p = subprocess.run([sys.executable, "-I", os.path.join(RUN, "scripts/b2_fixtures.py")],
                       capture_output=True, text=True, timeout=900)
    assert p.returncode == 0, p.stderr[-500:]
    d = json.loads(p.stdout)
    assert d["n_fixtures"] >= 25, d["n_fixtures"]
    assert d["mismatches"] == [], d["mismatches"]
    # spot-check key invariants
    fx = {f["id"]: f for f in d["fixtures"]}
    assert fx["stdin_correct"]["results"]["native"]["hard"] == 1
    assert fx["cls_stdin_program_no_class"]["results"]["d5"]["hard"] == 0
    assert fx["cls_wrong_method_name"]["results"]["runner_oracle"]["hard"] == 0
    assert fx["def_wrong_algorithm"]["results"]["d5"]["hard"] == 0
    assert fx["stdin_single_list_literal"]["results"]["d5"]["hard"] == 0  # D5 misroute
    assert fx["stdin_single_list_literal"]["results"]["runner_oracle"]["hard"] == 1
    assert fx["cls_bool_vs_int"]["results"]["d5"]["hard"] == 0
    assert fx["cls_bool_vs_int"]["results"]["v2"]["hard"] == 1
    print("test_b2_fixtures: OK (%d fixtures, 0 mismatches)" % d["n_fixtures"])


if __name__ == "__main__":
    main()
