"""Bridge to the genuine ReflACTTrainer; retains reflection, aggregation and native selection.

Import of the separately authorized, fingerprinted SkillOpt checkout is deferred to run().
No edits to that checkout and no use of its split loader or network transport.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys

import skill_appsplus_contract as C
from skill_local_night import dump

CHECKOUT=Path('/data/zhuldz/skillopt')


class ContractRollouts:
    """Native result/trajectory schema, shared by training, selection and dev."""
    def __init__(self,E,solver):
        self.E=E;self.solver=solver

    def grade(self,item,response):
        return C.grade_native(self.E,item,response)

    def batch(self,items,text,out_dir,stage):
        folder=Path(out_dir); folder.mkdir(parents=True,exist_ok=True)
        def one(item):
            q=str(item['id'])
            if not q.isdecimal():raise C.P.R.StopRun('unsafe task ID')
            sysmsg,user=C.messages(item,text)
            rr=self.solver(stage,q,sysmsg,user)
            r=C.grade(self.E,item,rr)
            pred=folder/'predictions'/q; pred.mkdir(parents=True,exist_ok=True)
            (pred/'target_system_prompt.txt').write_text(sysmsg)
            (pred/'target_user_prompt.txt').write_text(user)
            feedback={k:r[k] for k in ('hard','pass_rate','error_type','case_status','n_expected','n_dispatched')}
            dump(pred/'conversation.json',[{'type':'message','turn':1,'content':r['response']},
                                         {'role':'system','content':f'[EVALUATION RESULT]\n{feedback}'}])
            return {**r,'task_description':item['question'],'predicted_answer':('PASS' if r['hard']==1 else 'FAIL' if r['hard']==0 else None),
                    'usage':rr.get('usage')}
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows=list(pool.map(one,items))
        dump(folder/'results.json',rows)
        if any(not r['agent_ok'] for r in rows):
            raise C.P.R.StopRun(f'{stage}: infrastructure/contract failure saved; scores not given to optimizer')
        return rows


def config(folder,empty,n_train,batch,n_select):
    return {'out_root':str(folder),'skill_init':str(empty),'env':'appsplus',
            'target_model':'glm-5.2','optimizer_model':'glm-5.2','target_backend':'qwen_chat','optimizer_backend':'qwen_chat',
            'qwen_chat_enable_thinking':False,'qwen_chat_temperature':0.,'optimizer_qwen_chat_temperature':0.,
            'eval_test':False,'num_epochs':1,'batch_size':batch,'accumulation':1,'train_size':n_train,
            'seed':42,'sel_env_num':n_select,'edit_budget':4,'min_edit_budget':2,'minibatch_size':4,
            'analyst_workers':1,'merge_batch_size':8,'failure_only':False,'gate_metric':'hard',
            'skill_update_mode':'patch','lr_control_mode':'fixed','lr_scheduler':'constant',
            'use_slow_update':False,'use_meta_skill':False,'use_skill_aware_appendix':False,'use_semantic_density':False}


@contextmanager
def transport_bridge(backend, call_editor):
    saved=backend._chat_messages_impl
    def intercepted(messages, max_completion_tokens, retries, stage, *, role, **kwargs):
        if role!='optimizer' or kwargs.get('tools') or kwargs.get('return_message'):
            raise C.P.R.StopRun('unexpected native model path outside the plan')
        return call_editor(stage,messages,max_completion_tokens)
    backend._chat_messages_impl=intercepted
    try: yield
    finally: backend._chat_messages_impl=saved


def run(folder,train_batches,selection,empty,rollouts,call_editor):
    round_scope={'stage':None}
    sys.path.insert(0,str(CHECKOUT))
    base=importlib.import_module('skillopt.envs.base')
    ds=importlib.import_module('skillopt.datasets.base')
    trainer=importlib.import_module('skillopt.engine.trainer')
    backend=importlib.import_module('skillopt.model.qwen_backend')
    for m in (base,ds,trainer,backend):
        if not Path(m.__file__).resolve().is_relative_to(CHECKOUT.resolve()):
            raise C.P.R.StopRun('unexpected SkillOpt module origin')

    class Loader(ds.BaseDataLoader):
        def get_train_size(self):return sum(map(len,train_batches))
        def plan_train_epoch(self,*,epoch,steps_per_epoch,accumulation,batch_size,seed,**kw):
            if (epoch,steps_per_epoch,accumulation)!=(1,len(train_batches),1):
                raise C.P.R.StopRun('native plan drift')
            return [ds.BatchSpec('train','train',seed+i+1,len(items),items) for i,items in enumerate(train_batches)]
        def build_train_batch(self,batch_size,seed,**kw):
            raise C.P.R.StopRun('unplanned native train sampling')
        def build_eval_batch(self,env_num,split,seed,**kw):
            if split!='valid_seen' or env_num!=len(selection):
                raise C.P.R.StopRun('unexpected native eval split')
            return ds.BatchSpec('eval',split,seed,env_num,selection)

    class Adapter(base.EnvAdapter):
        _env_name='appsplus'
        analyst_workers=1;failure_only=False;minibatch_size=4;edit_budget=4
        def get_dataloader(self):return Loader()
        def build_env_from_batch(self,batch,**kw):return batch.payload
        def build_train_env(self,*a,**kw):raise C.P.R.StopRun('unplanned native train loader')
        def build_eval_env(self,*a,**kw):raise C.P.R.StopRun('unplanned native eval loader')
        def get_task_types(self):return list(C.ROUTES)
        def rollout(self,env_manager,skill_content,out_dir,**kw):
            stage=str(Path(out_dir).relative_to(folder))
            if kw.get('use_eval_feedback'): round_scope['stage']=stage
            return rollouts.batch(env_manager,skill_content,out_dir,stage)

    cfg=config(folder,empty,sum(map(len,train_batches)),len(train_batches[0]),len(selection))
    def scoped(stage,messages,cap):
        if not round_scope['stage']:raise C.P.R.StopRun('optimizer called outside a train round')
        return call_editor(f"{round_scope['stage']}/{stage}",messages,cap)
    with transport_bridge(backend,scoped):
        summary=trainer.ReflACTTrainer(cfg,Adapter()).train()
    best=folder/'best_skill.md'
    if not best.is_file():raise C.P.R.StopRun('native final artifact missing')
    return best.read_text(),summary
