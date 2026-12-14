"""Run F — Evolution Tree 持久化记录器 (2026-12-09).

旁路记录：不改变搜索逻辑。每次产生/评估/晋升新 Skill 都写一个不可变节点。
- 文本按 skill_hash 去重存 blobs/，但节点独立（不丢搜索历史）。
- 主树关系 = 实际生成父本 (parent_id)；附加血缘 (Global Inherit / 多父) = extra_parent_ids。
- 事件 append-only 到 evolution_tree.jsonl。
- 所有写入原子 (tmp + os.replace)；目录可长期持久化。

用法:
    et = EvolutionTree(root_dir, run_id, branch_id, source_sha, config_hash)
    nid = et.add_node(skill_text, parent_id=..., iteration=1, facet="OC",
                      operator="facet_edit", extra_parent_ids=[...], cumulative_calls=...)
    et.record_event(nid, "EVALUATED", evidence={...})
    et.record_event(nid, "GLOBAL_PROMOTED", note="TREE-BEST")
    et.rollback_to(nid, new_branch_id)
    et.export_mermaid(path)
"""
from __future__ import annotations
import json
import os
import time
import hashlib
import threading
from datetime import datetime, timezone

EVENTS = ("GENERATED", "EVALUATED", "LEAF_UPDATED", "GLOBAL_PROMOTED",
          "REJECTED", "INCOMPLETE")

_LOCK = threading.RLock()


def skill_hash(text: str) -> str:
    # 10 位 raw md5, 与 v2/v3 的 md5()`= hashlib.md5(s.encode())[:10]` 完全同口径
    # (注意: v2 不 strip; 带尾随空白的候选 hash 因此与 .strip() 版不同 — 必须保持 raw 才可对照)
    return hashlib.md5((text or "").encode("utf-8")).hexdigest()[:10]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: str, content: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    os.replace(tmp, path)


class EvolutionTree:
    def __init__(self, root_dir, run_id, branch_id=None, source_sha=None, config_hash=None):
        self.root = os.path.abspath(root_dir)
        self.nodes_dir = os.path.join(self.root, "nodes")
        self.blobs_dir = os.path.join(self.root, "blobs")
        os.makedirs(self.nodes_dir, exist_ok=True)
        os.makedirs(self.blobs_dir, exist_ok=True)
        self.log_path = os.path.join(self.root, "evolution_tree.jsonl")
        self.run_id = run_id
        self.branch_id = branch_id or run_id
        self.source_sha = source_sha
        self.config_hash = config_hash
        self._seq = self._load_max_seq()

    # ---- internal ----
    def _load_max_seq(self) -> int:
        mx = 0
        for fn in os.listdir(self.nodes_dir):
            if fn.startswith("n") and "_" in fn:
                try:
                    mx = max(mx, int(fn[1:fn.index("_")]))
                except ValueError:
                    pass
        return mx

    def _node_path(self, node_id: str) -> str:
        return os.path.join(self.nodes_dir, f"{node_id}.json")

    def _load_node(self, node_id: str) -> dict:
        with open(self._node_path(node_id), encoding="utf-8") as f:
            return json.load(f)

    def _save_node(self, node: dict) -> None:
        _atomic_write(self._node_path(node["node_id"]),
                      json.dumps(node, ensure_ascii=False, indent=2))

    def _append_event(self, evt: dict) -> None:
        with _LOCK:
            with open(self.log_path, "a", encoding="utf-8", buffering=1) as f:
                f.write(json.dumps(evt, ensure_ascii=False) + "\n")

    # ---- public ----
    def add_node(self, skill_text: str, parent_id=None, iteration=None, facet=None,
                 operator=None, extra_parent_ids=None, cumulative_calls=None,
                 status="GENERATED", node_id=None, branch_id=None) -> str:
        """创建不可变节点。返回 node_id。（文本相同也建独立节点，共享 blob 不丢历史。）"""
        with _LOCK:
            h = skill_hash(skill_text)
            blob = os.path.join(self.blobs_dir, f"{h}.md")
            if not os.path.exists(blob):
                _atomic_write(blob, skill_text)
            self._seq += 1
            nid = node_id or f"n{self._seq:05d}_{h[:10]}"
            node = {
                "node_id": nid,
                "skill_hash": h,
                "skill_chars": len((skill_text or "").strip()),
                "parent_id": parent_id,
                "extra_parent_ids": list(extra_parent_ids or []),
                "run_id": self.run_id,
                "branch_id": branch_id or self.branch_id,
                "iteration": iteration,
                "facet": facet,
                "operator": operator,
                "source_sha": self.source_sha,
                "config_hash": self.config_hash,
                "status": status,
                "events": [{"event": "GENERATED", "ts": _now()}],
                "evidence": None,
                "created_at": _now(),
                "cumulative_calls": cumulative_calls,
            }
            self._save_node(node)
            self._append_event({"ts": node["created_at"], "node_id": nid,
                                "event": "GENERATED", "skill_hash": h,
                                "parent_id": parent_id, "run_id": self.run_id,
                                "branch_id": node["branch_id"]})
            return nid

    def record_event(self, node_id: str, event: str, evidence=None, note=None,
                     status=None, cumulative_calls=None) -> None:
        if event not in EVENTS:
            raise ValueError(f"unknown event {event!r}; allowed {EVENTS}")
        with _LOCK:
            node = self._load_node(node_id)
            node["events"].append({"event": event, "ts": _now(), "note": note})
            if evidence is not None:
                node["evidence"] = evidence
            if status is not None:
                node["status"] = status
            if cumulative_calls is not None:
                node["cumulative_calls"] = cumulative_calls
            self._save_node(node)
            self._append_event({"ts": node["events"][-1]["ts"], "node_id": node_id,
                                "event": event, "note": note,
                                "run_id": self.run_id, "branch_id": node["branch_id"]})

    def get_node(self, node_id: str) -> dict:
        return self._load_node(node_id)

    def get_skill(self, node_id: str) -> str:
        nd = self._load_node(node_id)
        with open(os.path.join(self.blobs_dir, f"{nd['skill_hash']}.md"), encoding="utf-8") as f:
            return f.read()

    def find_by_hash(self, h: str):
        """返回该 skill_hash 的节点列表 (可能有多个血缘节点)。"""
        out = []
        for fn in os.listdir(self.nodes_dir):
            if fn.endswith(".json"):
                nd = json.load(open(os.path.join(self.nodes_dir, fn), encoding="utf-8"))
                if nd["skill_hash"] == h or nd["skill_hash"][:10] == h:
                    out.append(nd["node_id"])
        return sorted(out)

    def resolve(self, ref: str) -> str:
        """把 NODE_ID / skill_hash / 'skill:<hash>' / 'nNNNNN' 前缀 解析为 node_id。
        若多个节点共享 hash，取最早 (最小 seq) 作代表。"""
        if ref.startswith("skill:"):
            ref = ref.split(":", 1)[1]
        # 1) 精确 node_id
        if os.path.exists(self._node_path(ref)):
            return ref
        # 2) skill_hash -> 节点列表 (取最早)
        cands = self.find_by_hash(ref)
        if cands:
            return cands[0]
        # 3) node_id 前缀
        for fn in sorted(os.listdir(self.nodes_dir)):
            if fn.startswith(ref) and fn.endswith(".json"):
                return fn[:-5]
        raise KeyError(f"node not found: {ref}")

    def rollback_to(self, node_id_or_best: str, new_branch_id: str, best_node_id=None) -> dict:
        """从目标节点开新分支。不覆盖任何历史节点。
        'best' → 需调用方传入已按合法选择集确定的 best_node_id。"""
        if node_id_or_best == "best":
            if not best_node_id:
                raise ValueError("rollback_to('best') requires best_node_id from a legal (select-set) selection")
            target = best_node_id
        else:
            target = self.resolve(node_id_or_best)
        nd = self.get_node(target)
        skill = self.get_skill(target)
        # 新分支头节点: 同文本, 新 branch_id, parent = target (分支从目标节点继续)
        new_id = self.add_node(skill, parent_id=target, iteration=nd.get("iteration"),
                               facet=nd.get("facet"), operator="rollback",
                               status="GENERATED", branch_id=new_branch_id)
        self.record_event(new_id, "GENERATED", note=f"rollback from {target} -> branch {new_branch_id}")
        return {"target": target, "new_branch_head": new_id, "branch_id": new_branch_id}

    def best_checkpoint(self, legal_node_ids, get_mean_pass):
        """按合法选择集 (select) 平均 pass 选 best。
        get_mean_pass(node_id)->float。平局→优先 last_global_id, 再按 legal_node_ids 顺序。"""
        scored = [(nid, get_mean_pass(nid)) for nid in legal_node_ids]
        # 固定顺序打破平局: Last Global 优先, 其余按给定顺序
        idx = {nid: i for i, nid in enumerate(legal_node_ids)}
        lg = getattr(self, "_last_global_id", None)
        scored.sort(key=lambda x: (-x[1], 0 if x[0] == lg else 1, idx[x[0]]))
        return scored[0][0], dict(scored)

    def export_mermaid(self, path: str) -> None:
        lines = ["graph TD"]
        nodes = {}
        for fn in sorted(os.listdir(self.nodes_dir)):
            if fn.endswith(".json"):
                nd = json.load(open(os.path.join(self.nodes_dir, fn), encoding="utf-8"))
                nodes[nd["node_id"]] = nd
        for nid, nd in nodes.items():
            lbl = f"{nid}\\n{nd['skill_hash']}"
            if nd.get("facet"):
                lbl += f"\\n{nd['facet']}"
            status = nd.get("status", "")
            shape_l = "([" if "GLOBAL_PROMOTED" in [e["event"] for e in nd["events"]] else "["
            shape_r = "])" if shape_l == "([" else "]"
            lines.append(f'  {nid}{shape_l}"{lbl}"{shape_r}')
            if nd.get("parent_id"):
                lines.append(f"  {nd['parent_id']} --> {nid}")
            for xp in nd.get("extra_parent_ids") or []:
                lines.append(f"  {xp} -.->|inherit| {nid}")
        _atomic_write(path, "\n".join(lines) + "\n")
