#!/usr/bin/env python3
"""Derive exact skill bytes, true-parent text diffs, and source diagnostics from frozen Val training artifacts."""
import argparse,difflib,hashlib,json
from pathlib import Path

MODELS={'pro':('pro',[0,2,3,8,14,18]),'glm-5.2':('glm',[15,18])}

def main(root,out):
    out.mkdir(exist_ok=True,parents=True)
    d=['# 冻结技能原文与真实父本逐段 diff','','文件保留原字节。Step 3 和 Step 8 是从同一父本 Step 2 分叉，不能叙述为先加后删。每步父本来自上一历史事件的 `current_origin`，对照当前 `step_record.json` 与技能版本。规则来源按 `ranked_edits.json` / `edit_apply_report.json`；失败模式由 `trajectory_digest.json` 标注，是训练反思诊断（不是验证题因果）。','']
    index={}
    for m,(tag,steps) in MODELS.items():
        p=root/'for_review/results/crossmodel_appsplus'/m/'skillopt_train';h=json.loads((p/'history.json').read_text())
        def src(s):return p/f'steps/step_{s:04}/candidate_skill.md' if s else p/'skills/skill_v0000.md'
        for s in steps:
            fn=f'{tag}_step{s:02}' if s else f'{tag}_s0'
            source=src(s); raw=source.read_bytes()
            if not s and not raw:
                # Preserve the effective baseline system text, not a different, unused configured initializer.
                (out/'pro_s0_skill_component.txt').write_bytes(raw)
                template=root/'rl/train/verl1/skill_evolution/code/skillopt/envs/appsplus/prompts/rollout_system.md'
                effective=template.read_text().format(skill_section='')
                (out/(fn+'.md')).write_text(effective)
                initializer=template.parent.parent/'skills/initial.md'
                (out/'pro_s0_configured_initializer_not_run.md').write_bytes(initializer.read_bytes())
            else:
                (out/(fn+'.md')).write_bytes(raw)
            meta={'source':str(source.relative_to(root)),'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}
            index[fn]=meta
            d.extend([f'## {fn}',f'- 原文：[{fn}.md]({fn}.md)；源 `{meta["source"]}`；SHA-256 `{meta["sha256"]}`。'])
            if not s:
                meta['effective_template']=str(template.relative_to(root)); meta['effective_sha256']=hashlib.sha256(effective.encode()).hexdigest()
                d[-1]=f'- 初始技能组件：`{meta["source"]}`（**0 字节**，原件 [pro_s0_skill_component.txt](pro_s0_skill_component.txt)）。原文 `pro_s0.md` 是该空组件经原生 `_build_system` 产生的完整 system prompt，模板 `{meta["effective_template"]}`，SHA-256 `{meta["effective_sha256"]}`。'
                d.extend(['- 配置虽写 `skillopt/envs/appsplus/skills/initial.md`，trainer 只有该相对路径在运行 CWD 存在才会加载；实际归档 v0000 是空，且 Step 1 对初始化启发规则的锚点执行了 `fallback_append`。不能把 1797 字符的初始化模板（也被其他 S0 线使用）当成 Pro SkillOpt baseline prompt。','']);continue
            rec=h[s-1]; parent_key=h[s-2]['current_origin']; parent=int(parent_key.split('_')[-1]); prev=src(parent)
            st=source.parent
            applied=json.loads((st/'edit_apply_report.json').read_text()); ranked=json.loads((st/'ranked_edits.json').read_text())['edits']
            digest=json.loads((st/'trajectory_digest.json').read_text())
            meta.update(parent=parent,parent_source=str(prev.relative_to(root)),parent_sha256=hashlib.sha256(prev.read_bytes()).hexdigest(),action=rec['action'],stored_correct=round(rec['selection_hard']*99))
            d += [f'- 父本：Step {parent} `{meta["parent_source"]}`；历史动作 `{rec["action"]}`；候选 {meta["stored_correct"]}/99，对父本选优 {round(h[s-2]["current_score"]*99)}/99。', '- 入选编辑（按实际应用表次序，替换表示删除旧文本后改写）：']
            assert len(applied)==len(ranked), (m,s)
            for rank,edit in zip(ranked,applied):
                label=rank.get('content','').strip().splitlines()[0]
                d.append(f'  - `{edit["op"]}` / `{edit["status"]}` / `{rank.get("source_type","?")}` / support={rank.get("support_count","?")}：{label}')
            d.append('- 生成时的训练失败诊断摘要（不是逐题比较，也不是已确认根因）：')
            for f in digest['failure_patterns']:
                d.append(f'  - {f["count"]} 条标注：{f["pattern"]}')
            delta='\n'.join(difflib.unified_diff(prev.read_text().splitlines(),source.read_text().splitlines(),fromfile=f'{m}/step_{parent:04}',tofile=f'{m}/step_{s:04}',lineterm=''))+'\n'
            (out/(fn+'.diff')).write_text(delta)
            d+=['',f'[完整 unified diff]({fn}.diff)','', '```diff',delta.rstrip(),'```','']
    (out/'skill_diffs.md').write_text('\n'.join(d)+'\n')
    (out/'skill_sources.json').write_text(json.dumps(index,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'skills');a=p.parse_args();main(a.repo,a.out)
