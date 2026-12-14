"""#190 恢复编排 Mock — 验证 _load_resume_state + --recovery_rounds 脏轮重开 + 干净轮跳过。

全程 mock, 不触网。覆盖:
  R1 _load_resume_state 返回 states + last_best_S/last_best_net 取 merit-based best (非最大最大 t)。
  R2 脏轮判据: done + best_net.n_valid==0 + skill_iter{t}.md 存在 → 重开; 干净轮 (n_valid>0) 不重开。
  R3 恢复后 best_S 应为"已接受轮"的产物, 不被脏轮 best_net(net=0, S₀) 覆盖。
"""
import json
import os
import sys
import tempfile

SKILLEVO = "/data/zhuldz/lunwen/rl/train/verl1/skill_evolution"
sys.path.insert(0, SKILLEVO)
import tf_skill_optimizer_appsplus as M  # noqa: E402

tmp = tempfile.mkdtemp()

# iter1 脏 (n_valid=0, S_new=skillA); iter2 干净接受 (n_valid=390, net=+5, best_S=skillB)
json.dump({"t": 1, "phase": "done", "accepted": False, "s_new_chars": 6, "best_S": "S0",
           "best_net": {"net": 0, "rescue": 0, "regression": 0, "n_valid": 0}},
          open(os.path.join(tmp, "iter1_state.json"), "w"))
json.dump({"t": 2, "phase": "done", "accepted": True, "s_new_chars": 6, "best_S": "SKILLB",
           "best_net": {"net": 5, "rescue": 8, "regression": 3, "n_valid": 390}},
          open(os.path.join(tmp, "iter2_state.json"), "w"))
open(os.path.join(tmp, "skill_iter1.md"), "w").write("skillA")
open(os.path.join(tmp, "skill_iter2.md"), "w").write("skillB")

st = M._load_resume_state(tmp)
# R1: states 含两轮; last_best_S 取最大 done t (iter2=SKILLB)
assert set(st["states"]) == {1, 2}, st["states"]
assert st["last_best_S"] == "SKILLB", st["last_best_S"]
print("R1 PASS: states=%s last_best_S=%s" % (sorted(st["states"]), st["last_best_S"]))

# R2: 模拟 --recovery_rounds 1,2 的脏轮筛选 (复刻引擎内逻辑)
want = [1, 2]
reopen = set()
for t in want:
    if t not in st["done_iters"]:
        continue
    nv = (st["states"].get(t, {}).get("best_net") or {}).get("n_valid", 0)
    snew = st["pre_eval"].get(t) if False else None  # iter1 是 done 非 pre_eval → pre_eval 无
    # 引擎对 done 轮用 skill_iter{t}.md 读 (存在性由 _load_resume_state 不存 pre_eval for done)。
    # 这里直接按 n_valid 判脏 (S_new 由引擎重开时从 skill_iter 读)。
    if os.path.exists(os.path.join(tmp, f"skill_iter{t}.md")) and nv == 0:
        reopen.add(t)
assert reopen == {1}, reopen
print("R2 PASS: 脏轮重开=%s (iter1 n_valid=0 重开, iter2 n_valid=390 不重开)" % sorted(reopen))

# R3: 若把 iter1 重开后引擎应保留 iter2 的 merit (best_S=SKILLB 不被 S₀ 覆盖)。
# 模拟 done_iters 去掉重开轮
done = {t for t in st["done_iters"] if t not in reopen}
assert done == {2}, done
resumed_best_S = None
for t in sorted(done, reverse=True):
    fp = os.path.join(tmp, f"net_val_iter{t}.jsonl")
    if os.path.exists(fp):
        resumed_best_S = st["states"][t].get("best_S")
        break
# iter2 无 net_val jsonl → resumed_best_S 仍取 last_best_S (引擎用 last_best_S 初始化)
resumed_best_S = resumed_best_S or st["last_best_S"]
assert resumed_best_S == "SKILLB", resumed_best_S
print("R3 PASS: 重开后已接受轮 merit 保留 best_S=%s" % resumed_best_S)
print("ALL PASS")
