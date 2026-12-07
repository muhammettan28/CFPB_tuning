#!/usr/bin/env python3
"""Train and evaluate pinned neural classifiers on frozen budget/input conditions."""
from __future__ import annotations
from pathlib import Path
import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/revision'))
import pandas as pd
from revision_gpu_common import (LABELS, artifact_entry, load_plan, metrics, parse_label,
    prompt, sha_file, sha_text, sft_record, snapshot_hashes, versions, write_new)


def cases(plan):
    return [c for c in plan['sparse_cases'] if c['selection']!='full'
            and c['comparison'] in ['learning_curve','training_selection','input_length']]


def read(path):return json.loads(Path(path).read_text())
def now():return datetime.now(timezone.utc).isoformat()


def finished(path):
    complete=path/'COMPLETE.json'
    if not complete.exists():return False
    done=read(complete)
    for name,expected in done['files_sha256'].items():
        if sha_file(path/name)!=expected:raise RuntimeError('Completed artifact changed: '+str(path/name))
    return True


def complete(out, identity, files):
    write_new(out/'COMPLETE.json',dict(completed=True,identity=identity,
        completed_utc=now(),files_sha256={name:sha_file(out/name) for name in files}))


def tokenizer_at(snapshot):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True)
    tok.truncation_side='right'
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    return tok


def check_gpu_background(out):
    """Reject competing compute, allowing bounded, observed desktop contexts.

    These are fitting/inference jobs, not controlled latency measurements. The
    desktop context is recorded, without claiming exclusive timing conditions.
    """
    import csv
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory',
        '--format=csv,noheader,nounits'],text=True)
    desktop_limits={'/usr/bin/warp-terminal':512,'/usr/bin/transmission-gtk':64,
        '/usr/bin/wordcraft':512}
    rows=[]
    for values in csv.reader(raw.splitlines()):
        if len(values)!=3:continue
        pid,name,memory=[x.strip() for x in values]
        if int(pid)==os.getpid():continue
        entry=dict(pid=int(pid),process=name,used_memory_mib=memory)
        allowed=(name in desktop_limits and memory.isdigit() and int(memory)<=desktop_limits[name])
        entry['permitted_desktop_context']=allowed
        rows.append(entry)
    write_new(out/'gpu_background.json',dict(processes=rows,controlled_latency=False,
        desktop_memory_limits_mib=desktop_limits))
    if any(not row['permitted_desktop_context'] for row in rows):
        raise RuntimeError('Competing GPU process detected; fitting stopped without terminating it')


def guard(args,plan,case):
    signature=sha_file(args.config)
    assert signature==args.config.with_suffix('.sha256').read_text().split()[0]
    for rel,expected in plan['protected_sources'].items():assert sha_file(ROOT/rel)==expected,rel
    selection=plan['selections'][case['selection']]
    assert sha_file(ROOT/selection['path'])==selection['sha256']
    audit_path=args.audits/args.model/'AUDIT.json'
    audit=read(audit_path)
    assert audit['passed'] and audit['plan_sha256']==signature
    assert audit['audit_code_sha256']==sha_file(Path(__file__).with_name('audit_classifier_inputs.py'))
    assert audit['prompt_code_sha256']==sha_file(ROOT/'scripts/revision/revision_gpu_common.py')
    artifact,snapshot=artifact_entry(args.registry,args.model)
    assert artifact==audit['artifact']
    for name,expected in audit['tokenizer_files_sha256'].items():assert sha_file(snapshot/name)==expected
    for name,expected in audit['output_sha256'].items():assert sha_file(audit_path.parent/name)==expected
    if args.model in ['qwen','llama']:
        assert case['chars']==500 and audit['sft_completion_boundaries_checked']
    else:
        condition=f'chars{case["chars"] if case["chars"] is not None else "full"}_tokens512'
        assert condition in {c['condition'] for c in audit['conditions']}
    return artifact,snapshot,sha_file(audit_path)


def text_values(frame,chars):
    values=frame.narrative.astype(str)
    return (values if chars is None else values.str[:chars]).tolist()


def encoder_dataset(frame,tok,chars):
    from datasets import Dataset
    encoded=tok(text_values(frame,chars),truncation=True,max_length=512)
    encoded['labels']=[LABELS.index(x) for x in frame['product']]
    return Dataset.from_dict(encoded)


def fit_encoder(args,plan,case,snapshot,out,candidate,train,valid):
    from transformers import (AutoModelForSequenceClassification,DataCollatorWithPadding,
        Trainer,TrainingArguments,set_seed)
    import torch
    set_seed(args.seed)
    tok=tokenizer_at(snapshot)
    model=AutoModelForSequenceClassification.from_pretrained(snapshot,local_files_only=True,
        num_labels=len(LABELS),id2label=dict(enumerate(LABELS)),label2id={v:k for k,v in enumerate(LABELS)})
    cfg=load_plan()['encoder']
    training=TrainingArguments(output_dir=str(out/'checkpoints'),num_train_epochs=candidate['epochs'],
        learning_rate=candidate['learning_rate'],per_device_train_batch_size=cfg['batch_size'],
        gradient_accumulation_steps=cfg['gradient_accumulation_steps'],per_device_eval_batch_size=cfg['eval_batch_size'],
        weight_decay=cfg['weight_decay'],warmup_ratio=cfg['warmup_ratio'],optim='adamw_torch',lr_scheduler_type='linear',
        eval_strategy='no',save_strategy='no',logging_steps=50,report_to='none',fp16=True,bf16=False,
        seed=args.seed,data_seed=args.seed,max_steps=2 if args.action=='smoke' else -1)
    trainer=Trainer(model=model,args=training,train_dataset=encoder_dataset(train,tok,case['chars']),
        processing_class=tok,data_collator=DataCollatorWithPadding(tok,pad_to_multiple_of=8))
    start=time.monotonic();trained=trainer.train();elapsed=time.monotonic()-start
    assert math.isfinite(trained.metrics['train_loss']),'Non-finite encoder training loss'
    logits=trainer.predict(encoder_dataset(valid,tok,case['chars'])).predictions
    if isinstance(logits,tuple):logits=logits[0]
    import numpy as np
    assert np.isfinite(logits).all(),'Non-finite encoder validation logits'
    predictions=[LABELS[int(i)] for i in logits.argmax(axis=-1)]
    valid[['record_id','product']].rename(columns={'product':'true_label'}).assign(prediction=predictions).to_csv(out/'validation_predictions.csv.gz',index=False)
    trainer.save_model(str(out/'model'));tok.save_pretrained(out/'model')
    trainer.state.save_to_json(str(out/'trainer_state.json'))
    result=dict(candidate=candidate,validation_metrics=metrics(valid['product'].tolist(),predictions),
        optimization_seed=args.seed,training_seconds=elapsed,actual_train_rows=len(train),actual_validation_rows=len(valid))
    result['training_metrics']=trained.metrics
    write_new(out/'FIT.json',result)
    del trainer,model;gc.collect();torch.cuda.empty_cache()
    return result


def fit_qlora(args,plan,case,snapshot,out,train,valid):
    from datasets import Dataset
    from peft import LoraConfig,prepare_model_for_kbit_training
    from transformers import set_seed
    from trl import SFTConfig,SFTTrainer
    import torch
    from run_revision_gpu import llm_at
    set_seed(args.seed)
    tok=tokenizer_at(snapshot)
    training=Dataset.from_list([sft_record(tok,r.narrative,r.product) for r in train.itertuples(index=False)])
    validation=Dataset.from_list([sft_record(tok,r.narrative,r.product) for r in valid.itertuples(index=False)])
    model=llm_at(snapshot);model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False})
    cfg=load_plan()['qlora']
    options=SFTConfig(output_dir=str(out/'checkpoints'),num_train_epochs=cfg['epochs'],
        learning_rate=cfg['learning_rate'],per_device_train_batch_size=cfg['batch_size'],
        per_device_eval_batch_size=cfg['eval_batch_size'],gradient_accumulation_steps=cfg['gradient_accumulation_steps'],
        gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},fp16=True,bf16=False,
        max_length=512,completion_only_loss=True,packing=False,dataset_kwargs={'skip_prepare_dataset':True},
        max_steps=2 if args.action=='smoke' else -1,
        eval_strategy='steps',eval_steps=1 if args.action=='smoke' else 100,
        save_strategy='steps',save_steps=1 if args.action=='smoke' else 100,save_total_limit=2,
        load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,
        logging_steps=10,report_to='none',optim='paged_adamw_8bit',warmup_ratio=.03,
        lr_scheduler_type='cosine',seed=args.seed,data_seed=args.seed)
    lora=LoraConfig(r=cfg['lora_r'],lora_alpha=cfg['lora_alpha'],lora_dropout=cfg['lora_dropout'],
        target_modules='all-linear',bias='none',task_type='CAUSAL_LM')
    trainer=SFTTrainer(model=model,args=options,train_dataset=training,eval_dataset=validation,
        processing_class=tok,peft_config=lora)
    start=time.monotonic();trained=trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    assert math.isfinite(trained.metrics['train_loss']),'Non-finite QLoRA training loss'
    elapsed=time.monotonic()-start
    trainer.save_model(str(out/'best_adapter'));tok.save_pretrained(out/'best_adapter')
    trainer.state.save_to_json(str(out/'trainer_state.json'))
    result=dict(validation_metrics=trainer.evaluate(),best_checkpoint=trainer.state.best_model_checkpoint,
        optimization_seed=args.seed,training_seconds=elapsed,actual_train_rows=len(train),actual_validation_rows=len(valid))
    assert math.isfinite(result['validation_metrics']['eval_loss']),'Non-finite QLoRA validation loss'
    result['training_metrics']=trained.metrics
    write_new(out/'FIT.json',result)
    return result


def encoder_search(args,plan,case,snapshot,out,train,valid,identity):
    rows=[]
    for candidate in load_plan()['encoder']['grid']:
        directory=out/f'candidate_{candidate["candidate_id"]:02d}'
        if (directory/'FIT.json').exists():
            result=read(directory/'FIT.json')
            assert result['candidate']==candidate
        else:
            directory.mkdir(exist_ok=True)
            result=fit_encoder(args,plan,case,snapshot,directory,candidate,train,valid)
        rows.append(dict(**candidate,validation_macro_f1=result['validation_metrics']['macro_f1'],
            training_seconds=result['training_seconds']))
    from revision_gpu_common import pick_candidate
    winner=pick_candidate(rows)
    selected=dict(candidate={k:winner[k] for k in ['candidate_id','epochs','learning_rate']},
        validation_macro_f1=winner['validation_macro_f1'],plan_sha256=identity['plan_sha256'],
        optimization_seed=42,selected_model=f'candidate_{winner["candidate_id"]:02d}/model',
        selected_validation_predictions=f'candidate_{winner["candidate_id"]:02d}/validation_predictions.csv.gz',
        test_read_during_selection=False,search_rows=rows)
    write_new(out/'selected_config.json',selected)
    write_new(out/'selected_config.sha256',sha_file(out/'selected_config.json')+'\n')
    # Keep validation evidence for all candidates, and weights only for the winner.
    for candidate in load_plan()['encoder']['grid']:
        if candidate['candidate_id']!=winner['candidate_id']:
            directory=out/f'candidate_{candidate["candidate_id"]:02d}'/'model'
            if directory.exists():shutil.rmtree(directory)
    return selected


def evaluate_encoder(args,plan,case,out,train_source):
    from transformers import AutoModelForSequenceClassification
    import torch
    cfg=load_plan()['encoder'];batch=cfg['eval_batch_size']
    if (train_source/'selected_config.json').exists():
        selected=read(train_source/'selected_config.json')
        weights=train_source/selected['selected_model'];reference=train_source/selected['selected_validation_predictions']
    else:
        weights=train_source/'model';reference=train_source/'validation_predictions.csv.gz'
    tok=tokenizer_at(weights)
    model=AutoModelForSequenceClassification.from_pretrained(weights,local_files_only=True).to('cuda').eval()
    def predict(frame):
        result=[]
        values=text_values(frame,case['chars'])
        for start in range(0,len(values),batch):
            encoded=tok(values[start:start+batch],truncation=True,max_length=512,padding=False)
            inputs=tok.pad(encoded,padding=True,pad_to_multiple_of=8,return_tensors='pt').to('cuda')
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                pred=model(**inputs).logits.float().argmax(dim=-1).cpu().tolist()
            result.extend(LABELS[int(i)] for i in pred)
        return result
    validation=pd.read_csv(ROOT/plan['validation_path'],keep_default_na=False)
    saved=pd.read_csv(reference,keep_default_na=False,dtype={'record_id':str})
    assert saved.record_id.tolist()==validation.record_id.astype(str).tolist()
    assert saved.true_label.tolist()==validation['product'].tolist()
    actual=predict(validation)
    differences=sum(a!=b for a,b in zip(actual,saved.prediction.tolist()))
    write_new(out/'validation_inference_parity.json',dict(passed=differences==0,prediction_differences=differences,
        validation_rows=len(validation),reference=str(reference.relative_to(ROOT)),reference_sha256=sha_file(reference),
        final_test_read_before_check=False,batch_size=batch,pad_to_multiple_of=8,fp16_autocast=True))
    assert differences==0,'Reloaded validation predictions differ; test inference blocked'
    test=pd.read_csv(ROOT/plan['internal_test_path'],keep_default_na=False)
    predicted=predict(test)
    test[['record_id','product']].rename(columns={'product':'true_label'}).assign(prediction=predicted).to_csv(out/'internal_test_predictions.csv.gz',index=False)
    result=metrics(test['product'].tolist(),predicted)
    write_new(out/'metrics.json',result)
    return result


def evaluate_qlora(args,plan,case,snapshot,out,train_source):
    import torch
    from run_revision_gpu import llm_at
    tok=tokenizer_at(snapshot)
    model=llm_at(snapshot,train_source/'best_adapter');model.eval()
    frame=pd.read_csv(ROOT/plan['internal_test_path'],keep_default_na=False)
    rows=[];cache={}
    for index,row in enumerate(frame.itertuples(index=False)):
        rendered=prompt(tok,row.narrative,500)
        encoded=tok(rendered,add_special_tokens=False,truncation=True,max_length=512,return_tensors='pt')
        key=tuple(encoded['input_ids'][0].tolist())
        if key not in cache:
            with torch.inference_mode():
                output=model.generate(**encoded.to('cuda'),max_new_tokens=32,do_sample=False,num_beams=1,
                    pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id)
            response=tok.decode(output[0,len(key):],skip_special_tokens=True)
            cache[key]=(parse_label(response),response)
        predicted,response=cache[key]
        rows.append(dict(record_id=row.record_id,true_label=row.product,prediction=predicted,response=response))
        if (index+1)%1000==0:print(f'{args.model}/{case["id"]}: {index+1}/{len(frame)} evaluated',flush=True)
    result=metrics(frame['product'].tolist(),[r['prediction'] for r in rows])
    pd.DataFrame(rows).to_csv(out/'internal_test_predictions.csv.gz',index=False)
    write_new(out/'metrics.json',result)
    write_new(out/'prediction_cache_scope.json',dict(scope='Within this fitted-checkpoint job only; exact token-input tuples.',
        rows=len(rows),unique_input_calls=len(cache),timing_benchmark=False))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['smoke','encoder-search','encoder-refit','qlora','evaluate'])
    p.add_argument('--case',default='budget_1000')
    p.add_argument('--model',required=True,choices=['bert','distilbert','roberta','qwen','llama'])
    p.add_argument('--seed',type=int,choices=[42,43,44],default=42)
    p.add_argument('--config',type=Path,default=ROOT/'configs/classifier_study_v2.json')
    p.add_argument('--registry',type=Path,default=ROOT/'configs/model_registry.local.json')
    p.add_argument('--audits',type=Path,default=ROOT/'analysis/classifier_study_v2/pinned_input_audits')
    p.add_argument('--output',type=Path,default=ROOT/'experiments/classifier_study_v2/neural')
    p.add_argument('--smoke-output',type=Path,default=ROOT/'.build/round2/neural_smoke')
    p.add_argument('--execute-gpu',action='store_true')
    p.add_argument('--resume-from-checkpoint',type=Path)
    args=p.parse_args();plan=read(args.config)
    matches=[c for c in cases(plan) if c['id']==args.case]
    if len(matches)!=1:p.error('Unknown neural condition')
    case=matches[0];llm=args.model in ['qwen','llama']
    if llm and case['chars']!=500:p.error('Additional LLM fits use the primary 500-character condition')
    if args.action=='qlora' and not llm:p.error('QLoRA requires an LLM')
    if args.action.startswith('encoder') and llm:p.error('Encoder action requires an encoder')
    base=args.output/args.case/args.model
    train_source=base/'search' if not llm and args.seed==42 else base/f'seed_{args.seed}'
    out=args.smoke_output/args.model if args.action=='smoke' else base/'search' if args.action=='encoder-search' else base/f'evaluation_seed_{args.seed}' if args.action=='evaluate' else base/f'seed_{args.seed}'
    identity=dict(action=args.action,case=case,model=args.model,optimization_seed=args.seed,
        plan_sha256=sha_file(args.config))
    if not args.execute_gpu:print(json.dumps(dict(identity=identity,output=str(out),gpu_started=False),indent=2));return
    if finished(out):
        assert read(out/'COMPLETE.json')['identity']==identity
        print('Verified completed job: '+str(out));return
    artifact,snapshot,audit_sha=guard(args,plan,case)
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    out.mkdir(parents=True,exist_ok=True)
    if not (out/'run_metadata.json').exists():check_gpu_background(out)
    code=[Path(__file__),ROOT/'scripts/revision/revision_gpu_common.py',ROOT/'scripts/revision/run_revision_gpu.py']
    code_hash={str(path.relative_to(ROOT)):sha_file(path) for path in code}
    if (out/'run_metadata.json').exists():
        old=read(out/'run_metadata.json')
        assert old['identity']==identity and old['code_sha256']==code_hash
        if args.action=='qlora' and not args.resume_from_checkpoint:
            from transformers.trainer_utils import get_last_checkpoint
            last=get_last_checkpoint(str(out/'checkpoints')) if (out/'checkpoints').exists() else None
            if last:args.resume_from_checkpoint=Path(last)
            else:raise RuntimeError('Incomplete QLoRA run without a resumable checkpoint; inspect before restarting')
    else:
        write_new(out/'run_metadata.json',dict(identity=identity,artifact=artifact,input_audit_sha256=audit_sha,
            started_utc=now(),gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,versions=versions(),
            gpu_state=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True),
            code_sha256=code_hash,train_csv_sha256=plan['selections'][case['selection']]['sha256'],
            validation_csv_sha256=plan['protected_sources'][plan['validation_path']]))
        snap=out/'code_snapshot';snap.mkdir()
        for path in code:shutil.copy2(path,snap/path.name)
        (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
        hashes=snapshot_hashes(snapshot)
        recorded=ROOT/'experiments/gpu_revision_v1'/('qlora' if llm else 'encoder')/args.model/'seed_42/base_snapshot_files.sha256.json'
        assert hashes==read(recorded),'Pinned snapshot differs from primary fitted artifact'
        write_new(out/'base_snapshot_files.sha256.json',hashes)
    common=['run_metadata.json','pip_freeze.txt','base_snapshot_files.sha256.json','gpu_background.json']
    start=time.monotonic()
    if args.action=='evaluate':
        assert finished(train_source),'Training/search must be completed before inference'
        assert read(out/'base_snapshot_files.sha256.json')==read(train_source/'base_snapshot_files.sha256.json')
        result=evaluate_qlora(args,plan,case,snapshot,out,train_source) if llm else evaluate_encoder(args,plan,case,out,train_source)
        files=common+['metrics.json','internal_test_predictions.csv.gz']+(['prediction_cache_scope.json'] if llm else ['validation_inference_parity.json'])
    else:
        train=pd.read_csv(ROOT/plan['selections'][case['selection']]['path'],keep_default_na=False)
        valid=pd.read_csv(ROOT/plan['validation_path'],keep_default_na=False)
        if args.action=='smoke':train,valid=train.head(32),valid.head(8)
        for frame,name in [(train,'train'),(valid,'validation')]:
            target=out/f'{name}_selection_manifest.csv'
            value=frame[['record_id','product','narrative_hash']].to_csv(index=False)
            write_new(target,value)
        common+=['train_selection_manifest.csv','validation_selection_manifest.csv']
        if args.action=='encoder-search':
            result=encoder_search(args,plan,case,snapshot,out,train,valid,identity)
            files=common+['selected_config.json','selected_config.sha256']
            files += [str(f.relative_to(out)) for f in out.glob('candidate_*/FIT.json')]
            files += [str(f.relative_to(out)) for f in out.glob('candidate_*/validation_predictions.csv.gz')]
            files += [str(f.relative_to(out)) for f in (out/result['selected_model']).rglob('*') if f.is_file()]
        elif llm:
            result=fit_qlora(args,plan,case,snapshot,out,train,valid)
            files=common+['FIT.json','trainer_state.json']+[str(f.relative_to(out)) for f in (out/'best_adapter').rglob('*') if f.is_file()]
        else:
            candidate=load_plan()['encoder']['grid'][0] if args.action=='smoke' else read(base/'search/selected_config.json')['candidate']
            result=fit_encoder(args,plan,case,snapshot,out,candidate,train,valid)
            files=common+['FIT.json','trainer_state.json','validation_predictions.csv.gz']+[str(f.relative_to(out)) for f in (out/'model').rglob('*') if f.is_file()]
    write_new(out/'runtime.json',dict(elapsed_seconds=time.monotonic()-start,finished_utc=now()))
    files.append('runtime.json')
    complete(out,identity,files)
    print(json.dumps(dict(completed=True,identity=identity,result=result),indent=2),flush=True)

if __name__=='__main__':main()
