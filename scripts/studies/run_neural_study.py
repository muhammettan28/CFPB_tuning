#!/usr/bin/env python3
"""Serial, restartable execution of the frozen neural classifier study."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/revision'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from revision_gpu_common import sha_file
from run_neural_experiments import cases, finished


def now():return datetime.now(timezone.utc).isoformat()


def jobs(plan,output,smoke):
    result=[]
    def add(action,case,model,seed=42):
        base=output/case/model
        path=smoke/model if action=='smoke' else base/'search' if action=='encoder-search' else base/f'evaluation_seed_{seed}' if action=='evaluate' else base/f'seed_{seed}'
        result.append(dict(key=f'{action}__{case}__{model}__{seed}',action=action,case=case,model=model,seed=seed,output=str(path)))
    encoders=['bert','distilbert','roberta']
    for model in encoders+['qwen','llama']:add('smoke','budget_1000',model)
    for case in cases(plan):
        for model in encoders:add('encoder-search',case['id'],model)
    for case in cases(plan):
        if case['comparison']=='input_length':
            for model in encoders:
                for seed in [43,44]:add('encoder-refit',case['id'],model,seed)
    # All encoder selections are frozen before their final-test inference.
    for case in cases(plan):
        for model in encoders:
            for seed in ([42,43,44] if case['comparison']=='input_length' else [42]):
                add('evaluate',case['id'],model,seed)
    # QLoRA settings were fixed before any of these results; no subsequent
    # configuration search or outcome-dependent stopping is performed.
    for case in cases(plan):
        if case['chars']==500:
            for model in ['qwen','llama']:
                add('qlora',case['id'],model)
                add('evaluate',case['id'],model)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/classifier_study_v2.json')
    p.add_argument('--registry',type=Path,default=ROOT/'configs/model_registry.local.json')
    p.add_argument('--audits',type=Path,default=ROOT/'analysis/classifier_study_v2/pinned_input_audits')
    p.add_argument('--output',type=Path,default=ROOT/'experiments/classifier_study_v2/neural')
    p.add_argument('--work',type=Path,default=ROOT/'.build/round2/neural_execution')
    p.add_argument('--smoke-output',type=Path,default=ROOT/'.build/round2/neural_smoke')
    p.add_argument('--execute-gpu',action='store_true')
    args=p.parse_args();plan=json.loads(args.config.read_text());queue=jobs(plan,args.output,args.smoke_output)
    if not args.execute_gpu:
        print(json.dumps(dict(jobs=len(queue),queue=queue,gpu_started=False),indent=2));return
    args.work.mkdir(parents=True,exist_ok=True)
    lock=(args.work/'coordinator.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    (args.work/'coordinator.pid').write_text(str(os.getpid())+'\n')
    logs=args.work/'logs';logs.mkdir(exist_ok=True)
    signature=sha_file(args.config)
    code=sha_file(Path(__file__))
    def status(**extra):
        state=dict(updated_utc=now(),pid=os.getpid(),plan_sha256=signature,
            coordinator_code_sha256=code,total_jobs=len(queue),
            completed_jobs=sum((Path(j['output'])/'COMPLETE.json').exists() for j in queue),**extra)
        temp=args.work/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(args.work/'status.json')
    status(state='starting',current_job=None)
    for index,job in enumerate(queue):
        if sha_file(args.config)!=signature:raise RuntimeError('Plan changed during execution')
        if finished(Path(job['output'])):
            print(now()+' VERIFIED '+job['key'],flush=True);continue
        command=[sys.executable,str(Path(__file__).with_name('run_neural_experiments.py')),job['action'],
            '--case',job['case'],'--model',job['model'],'--seed',str(job['seed']),
            '--config',str(args.config),'--registry',str(args.registry),'--audits',str(args.audits),
            '--output',str(args.output),'--smoke-output',str(args.smoke_output),'--execute-gpu']
        log=logs/(job['key']+'.log')
        status(state='running',current_job=job,index=index+1,log=str(log))
        print(now()+' START '+job['key'],flush=True)
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','TOKENIZERS_PARALLELISM':'false',
            'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OMP_NUM_THREADS':'4'}
        with log.open('a') as stream:
            run=subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        if run.returncode:
            status(state='failed',current_job=job,index=index+1,returncode=run.returncode,log=str(log))
            raise SystemExit('Stopped on first failure: '+job['key']+'; '+str(log))
        if not finished(Path(job['output'])):
            status(state='failed',current_job=job,error='Missing completion receipt')
            raise RuntimeError('Job exited without verified completion')
        print(now()+' COMPLETE '+job['key'],flush=True)
    status(state='complete',current_job=None)

if __name__=='__main__':main()
