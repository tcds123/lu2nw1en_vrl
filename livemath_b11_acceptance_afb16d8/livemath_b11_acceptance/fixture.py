"""Offline model fixtures and passive observation for the repository's real LiveMath entry points."""
from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
import importlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
import threading
import types

AX_A = "Option Comparison"
AX_B = "Theorem-Level Precision"
AX_C = "Hypotheses"
FROZEN = "Final Answer"
MODULE = "Iff Audit"
TITLE = "# LiveMath audit fixture\n"
BODY = {
    AX_A: "Compare each option against the theorem and check the required conditions.",
    AX_B: "Check every hypothesis and rule out claims that need extra assumptions.",
    AX_C: "Verify the domain and the assumptions used in the proof.",
    FROZEN: "State the selected option label as the final answer.",
}
S0 = "-/-/-/-"
SCORE_TAG = re.compile(r"\[audit:(\w+)\]")
QID = re.compile(r"(?:Probe|Diagnostic) q(\d+)\b")
AXIS = re.compile(r"Only edit the section named `([^`]+)`")
ACTUAL_SECTIONS = (*BODY, MODULE)


class UnexpectedCall(BaseException):
    """Bypass production's expected per-rollout Exception handling for fixture mistakes."""


def forbidden(*args, **kwargs):
    raise UnexpectedCall("Unexpected online transport or unused SkillOpt execution path")


def _module(name, path=None, **fields):
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [str(path)]
    module.__dict__.update(fields)
    sys.modules[name] = module
    container, _, basename = name.rpartition(".")
    if container:
        setattr(sys.modules[container], basename, module)
    return module


def load_repo(root):
    """Use real repository files and a minimal offline SkillOpt dependency shim."""
    source = root / "rl/train/verl1/skill_evolution"
    vendored = root / "baselines/skillopt/skillopt"
    if not source.is_dir() or not (vendored / "prompts").is_dir():
        raise ValueError("Expected a LiveMath repository checkout with baselines/skillopt.")
    sys.path[:0] = [str(source), str(root)]
    _module("skillopt", vendored)
    _module("skillopt.envs", vendored / "envs")
    _module("skillopt.envs.livemathematicianbench", vendored / "envs/livemathematicianbench")
    _module("skillopt.model", vendored / "model", chat_target=forbidden,
            get_target_backend=forbidden, is_target_exec_backend=forbidden)
    _module("skillopt.model.qwen_backend", TARGET_CONFIG=types.SimpleNamespace(temperature=0.0),
            _post_chat_completion=forbidden, _update_config=forbidden)
    _module("skillopt.model.codex_harness", prepare_workspace=forbidden,
            render_skill_md=forbidden, run_target_exec=forbidden)
    _module("skillopt.datasets", vendored / "datasets")
    _module("skillopt.datasets.base", BatchSpec=forbidden, SplitDataLoader=object)

    def deny_network(event, _args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"}:
            raise UnexpectedCall(f"Network blocked by offline audit: {event}")

    sys.addaudithook(deny_network)
    return {
        "backend": importlib.import_module("tf_global_v2_math"),
        "classic": importlib.import_module("skill_evolver_math"),
        "e": importlib.import_module("skill_evolver_math_e"),
        "l2": importlib.import_module("eval_L2_L3_test"),
        "skillopt": importlib.import_module("eval_skillopt_baseline"),
    }


def tag(a="-", b="-", c="-", m="-"):
    return "/".join((a, b, c, m))


def tagged_body(section, marker="-"):
    suffix = "" if marker == "-" else f" [audit:{marker}]"
    return f"- {BODY.get(section, 'Verify both directions with separate derivations.')}{suffix}"


def materialize(module, identity):
    a, b, c, extra = identity.split("/")
    slots = {key: f"\n{tagged_body(key, val)}\n"
             for key, val in zip(BODY, (a, b, c, "-"))}
    if extra != "-":
        slots[MODULE] = f"\n{tagged_body(MODULE, extra)}\n"
    return module.facet_compose(TITLE, slots)


def identify(module, materialized):
    slots = module.facet_decompose(materialized)[1]
    return "/".join(
        match.group(1) if (match := SCORE_TAG.search(slots.get(key, ""))) else "-"
        for key in (AX_A, AX_B, AX_C, MODULE)
    )


def make_items(count, diagnostic=False):
    prefix = "Diagnostic" if diagnostic else "Probe"
    return [{
        "id": f"q{i}",
        "question": f"{prefix} q{i}: prove the equivalence if and only if both implications hold.",
        "choices": [{"label": "A", "text": "Fixture correct option"},
                    {"label": "B", "text": "Fixture incorrect option"}],
        "correct_choice": {"label": "A", "text": "Fixture correct option"},
        "answer": "A",
    } for i in (range(90, 90 + count) if diagnostic else range(count))]


class OfflineModel:
    def __init__(self, module, scores, plan=(), axes=(AX_A,), width=1, k=1,
                 errors=None, overrides=None, expansions=()):
        self.module = module
        self.scores = {key: frozenset(range(val) if isinstance(val, int) else val)
                       for key, val in scores.items()}
        self.plan = [(axis, choice) for round_plan in plan
                     for axis, group in zip(axes, round_plan) for choice in group]
        if len(self.plan) != len(plan) * len(axes) * width:
            raise ValueError("Each round must specify exactly width returns for every active axis")
        self.k = k
        self.errors = errors or (lambda skill, stage, index: 0)
        self.overrides = overrides or {}
        self.expansions = list(expansions)
        self.generated = []
        self.rollouts = defaultdict(int)
        self.transport_errors = defaultdict(int)
        self._sample_calls = defaultdict(int)
        self._lock = threading.Lock()

    def generate(self, system="", user="", *, stage="", **kwargs):
        if "## ASSEMBLED SKILL " in user:
            self.generated.append([stage, "coherence echo"])
            return user.split("## ASSEMBLED SKILL ", 1)[1].split("\n", 1)[1].strip(), None
        if stage == "evolver_expand":
            if not self.expansions:
                raise UnexpectedCall("Unplanned Expand request")
            marker = self.expansions.pop(0)
            self.generated.append([stage, marker])
            return ("" if marker is None else f"## {MODULE}\n\n{tagged_body(MODULE, marker)}"), None
        match = AXIS.search(user)
        if not match or not self.plan:
            raise UnexpectedCall(f"Unplanned generation stage {stage!r}")
        axis, marker = self.plan.pop(0)
        if axis != match.group(1):
            raise UnexpectedCall(f"Fixture planned {axis!r} but got {match.group(1)!r}")
        self.generated.append([stage, axis, marker])
        if marker is None:
            body = user.split(f"## CURRENT SECTION `{axis}`", 1)[1].split("## DIAGNOSTIC FAILURES", 1)[0]
            return body.strip(), None
        return tagged_body(axis, marker), None

    def rollout(self, system="", user="", *, stage="", **kwargs):
        match = QID.search(user)
        if match is None or "## Skill\n" not in system or "## Task Format" not in system:
            raise UnexpectedCall(f"Unrecognized rollout prompt for {stage!r}")
        idx = int(match.group(1))
        skill = system.split("## Skill\n", 1)[1].split("## Task Format", 1)[0].strip()
        skill_id = identify(self.module, skill)
        if skill_id not in self.scores:
            raise UnexpectedCall(f"Unscored Skill {skill_id!r} for {stage!r}")
        key = (stage, skill_id, idx)
        with self._lock:
            sample = self._sample_calls[key] % self.k
            self._sample_calls[key] += 1
            self.rollouts[(stage, skill_id)] += 1
            missing = self.errors(skill_id, stage, idx)
            if sample < missing:
                self.transport_errors[(stage, skill_id)] += 1
        if sample < missing:
            raise ConnectionError("fixture transport failure")
        passing = self.overrides.get((stage, skill_id), self.scores[skill_id])
        return ("<answer>A</answer>" if idx in passing else "<answer>B</answer>"), None


@contextmanager
def observe(module):
    """Observe call arguments and real return values without wrapping any production functions."""
    records = []
    pending = {}
    prior = sys.getprofile()

    def profile(frame, event, arg):
        if event not in ("call", "return"):
            return
        name = frame.f_code.co_name
        if name not in {"eval_paired", "eval_on", "admission_filter", "_op_eval_report"}:
            return
        if event == "return" and id(frame) in pending:
            row = pending.pop(id(frame))
            if row["entry"] == "admission":
                row["returned"] = arg
            elif isinstance(arg, (tuple, list)) and len(arg) >= 3:
                row["n"] = arg[2]
                row["delta"] = round(arg[1], 6)
            return
        if event != "call" or frame.f_globals.get("__name__") not in {
            "tf_global_v2_math", "skill_evolver_math", "skill_evolver_math_e",
        }:
            return
        loc = frame.f_locals
        row = None
        if name == "eval_paired":
            row = {"entry": "paired", "stage": loc["stage"],
                   "candidate": identify(module, loc["cand_skill"]),
                   "reference": identify(module, loc["base_skill"])}
        elif name == "eval_on":
            row = {"entry": "cache", "stage": loc["stage"],
                   "candidate": identify(module, loc["skill_content"])}
        elif name == "_op_eval_report":
            row = {"entry": "operator_report",
                   "candidate": identify(module, loc["child_skill"]),
                   "reference": identify(module, loc["locked_skill"])}
        elif name == "admission_filter":
            row = {"entry": "admission", "candidate": identify(module, loc["child_skill"]),
                   "reference": identify(module, loc["parent_skill"]),
                   "delta": round(loc["child_delta"], 6),
                   "n": len(loc["per_item"])}
        if row is not None:
            records.append(row)
            pending[id(frame)] = row

    sys.setprofile(profile)
    try:
        yield records
    finally:
        sys.setprofile(prior)


def _ledger(d):
    return [{"stage": stage, "skill": skill, "count": v}
            for (stage, skill), v in sorted(d.items())]


def _tree_args(axes, rounds, width, k, **switches):
    return types.SimpleNamespace(**{
        "facet_axes": ", ".join((*axes, FROZEN)), "freeze_facet": FROZEN,
        "iters": rounds, "n_parallel": width, "eval_k": k, "n_diag": 8,
        "probe_seed": 7, "bootstrap": False, "parallel_diversity": "auto",
        "crossover": False, "overlay": False, "expand": False,
        "expand_every": 1, "expand_candidates": 1, "merge_prune": False,
        "paired_rescore": True, "global_inherit": False, "dynamic_registry": False,
        "no_emergence": True, "pool_filter": False, "pool_eps": 0.02,
        "select_lcb": False, "subset_admit": False, "facet_group_admit": False,
        **switches,
    })


def run_tree(env, variant, scores, plan, *, axes=(AX_A,), start=S0, width=1,
             k=1, diagnostic=0, errors=None, overrides=None, expansions=(), **switches):
    module = env[variant]
    model = OfflineModel(module, scores, plan, axes, width, k, errors, overrides, expansions)
    old_generation, old_rollout = module.chat_target, env["backend"].chat_target
    module.chat_target = model.generate
    env["backend"].chat_target = model.rollout
    cache = {f"q{i}": {"pass_rate": float(i in model.scores[S0])} for i in range(100)}
    log = {"iters": []}
    try:
        with tempfile.TemporaryDirectory(prefix="livemath-audit-") as tmp, redirect_stdout(io.StringIO()):
            module.gate_trace.init(tmp)
            try:
                with observe(module) as calls:
                    best, _, _ = module._run_facet_tree(
                        _tree_args(axes, len(plan), width, k, **switches),
                        materialize(module, start), cache, make_items(100),
                        make_items(diagnostic, diagnostic=True),
                        0.40, 0.0, 0.0, tmp, log,
                    )
            finally:
                module.gate_trace.close()
            root = Path(tmp)
            final_tree = json.loads((root / f"tree_iter{len(plan)}.json").read_text(encoding="utf-8"))
            archive = json.loads((root / "archive_final.json").read_text(encoding="utf-8"))
            rounds = [identify(module, (root / f"best_skill_iter{i}.md").read_text(encoding="utf-8"))
                      for i in range(1, len(plan)+1)]
    finally:
        module.chat_target = old_generation
        env["backend"].chat_target = old_rollout
    if model.plan or any(marker is not None for marker in model.expansions):
        raise ValueError(f"Unconsumed fixture returns: {model.plan!r}, {model.expansions!r}")
    return {
        "winner": identify(module, best),
        "rounds": rounds,
        "leaves": {leaf["facet"]: identify(module, leaf["skill"]) for leaf in final_tree},
        "promotions": {op: data["promoted"] for op, data in log["operator_counts"].items()},
        "archive": [identify(module, node["skill"]) for node in archive],
        "calls": calls,
        "model_returns": model.generated,
        "rollouts": _ledger(model.rollouts),
        "transport_errors": _ledger(model.transport_errors),
    }


def run_l2(env, variant, scores, winner, errors=None):
    module, backend, classic = env[variant], env["backend"], env["classic"]
    offline = OfflineModel(classic, scores, k=3, errors=errors)
    old = backend.chat_target
    backend.chat_target = offline.rollout
    try:
        with tempfile.TemporaryDirectory(prefix="livemath-audit-l2-") as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            (root / "test").mkdir()
            (root / "test/items.json").write_text(json.dumps(make_items(106)), encoding="utf-8")
            (root / "s0.md").write_text(materialize(classic, S0), encoding="utf-8")
            (root / "best_skill_evolved.md").write_text(materialize(classic, winner), encoding="utf-8")
            module.S0_DEFAULT = str(root / "s0.md")
            module.SPLIT_DEFAULT = tmp
            module.SHUFFLE_SEED = None
            module.K = 3
            if variant == "l2":
                module.RUN_DIR = tmp
                result_name = "L2_L3_test_results.json"
            else:
                module.OUT_BASE = tmp
                module.CAND_SKILL = str(root / "best_skill_evolved.md")
                result_name = "skillopt_L2_L3_test_results.json"
            try:
                with observe(classic) as calls:
                    module.main()
                result = json.loads((root / result_name).read_text(encoding="utf-8"))
            finally:
                module.gate_trace.close()
                module.budget_guard.uninstall()
    finally:
        backend.chat_target = old
    return {"L2": result["L2"], "calls": calls,
            "rollouts": _ledger(offline.rollouts), "transport_errors": _ledger(offline.transport_errors)}
