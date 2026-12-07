#!/usr/bin/env python3
"""Fit validation-tuned sparse classifiers for label budgets and text lengths."""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time

for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ.setdefault(key,'4')
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/revision'))
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.metrics import classification_report
from tune_revision_tfidf import vectorizer, fit_classifier, score
from revision_gpu_common import sha_file, write_new


def check_sources(plan):
    for rel, expected in plan['protected_sources'].items():
        if sha_file(ROOT/rel)!=expected:
            raise RuntimeError('Frozen source changed: '+rel)
    for selection in plan['selections'].values():
        if sha_file(ROOT/selection['path'])!=selection['sha256']:
            raise RuntimeError('Training selection changed: '+selection['path'])


def text_of(frame, chars):
    values=frame.narrative.astype(str)
    return values if chars is None else values.str[:chars]


def search(case, plan, destination, signature):
    selected=destination/'selected_config.json'
    if selected.exists():
        result=json.loads(selected.read_text())
        if result['plan_sha256']!=signature or result['case']!=case:
            raise RuntimeError('Existing selection has different identity: '+str(destination))
        if sha_file(selected)!=selected.with_suffix('.sha256').read_text().split()[0]:
            raise RuntimeError('Selection signature changed')
        return result
    if destination.exists() and any(destination.iterdir()):
        raise RuntimeError('Incomplete search exists; inspect before restarting: '+str(destination))
    destination.mkdir(parents=True,exist_ok=True)
    frame=pd.read_csv(ROOT/plan['selections'][case['selection']]['path'],keep_default_na=False)
    valid=pd.read_csv(ROOT/plan['validation_path'],keep_default_na=False)
    columns=['record_id','product','narrative_hash']
    frame[columns].to_csv(destination/'train_selection_manifest.csv',index=False)
    valid[columns].to_csv(destination/'validation_selection_manifest.csv',index=False)
    grid=plan['sparse_search']['grid']
    reused=None
    if case.get('existing_selected_config'):
        path=ROOT/case['existing_selected_config']
        reused=dict(path=case['existing_selected_config'],sha256=sha_file(path))
        grid=[json.loads(path.read_text())['config']]
    rows=[]; best=None; previous=None; vec=None; train_x=valid_x=None
    started=time.monotonic()
    with threadpool_limits(limits=4):
        for i, config in enumerate(grid):
            features=tuple(config[k] for k in ['ngram_max','max_features','min_df'])
            if features!=previous:
                del vec,train_x,valid_x
                gc.collect()
                vec=vectorizer(config)
                train_x=vec.fit_transform(text_of(frame,case['chars']))
                valid_x=vec.transform(text_of(valid,case['chars']))
                previous=features
            then=time.monotonic()
            model=fit_classifier(train_x,frame['product'],config,plan['sparse_search'],plan['optimization_seed'])
            predicted=model.predict(valid_x)
            result=score(valid['product'],predicted)
            row=dict(candidate_id=i,**config,**result,vocabulary_size=len(vec.vocabulary_),
                iterations=int(model.n_iter_.max()),fit_predict_seconds=time.monotonic()-then)
            rows.append(row)
            if best is None or result['macro_f1']>best['validation_metrics']['macro_f1']+1e-12:
                best=dict(case=case,plan_sha256=signature,candidate_id=i,config=config,
                    train_rows=len(frame),validation_rows=len(valid),validation_metrics=result,
                    fitting_input_chars=case['chars'],evaluation_input_chars=case['chars'],
                    vocabulary_fit_on_training_only=True,test_opened_during_search=False,
                    reused_control_configuration=reused)
                valid[['record_id','product']].rename(columns={'product':'true_label'}).assign(prediction=predicted).to_csv(destination/'validation_predictions.csv.gz',index=False)
            pd.DataFrame(rows).to_csv(destination/'validation_search.csv',index=False)
            print(f'{case["id"]} {i+1}/{len(grid)} validation_macro_f1={result["macro_f1"]:.6f}',flush=True)
            del model
    best['search_elapsed_seconds']=time.monotonic()-started
    best['validation_search_sha256']=sha_file(destination/'validation_search.csv')
    best['validation_predictions_sha256']=sha_file(destination/'validation_predictions.csv.gz')
    write_new(selected,best)
    write_new(selected.with_suffix('.sha256'),sha_file(selected)+'\n')
    return best


def evaluate(case,plan,destination,signature):
    complete=destination/'COMPLETE.json'
    if complete.exists():
        done=json.loads(complete.read_text())
        if done['plan_sha256']!=signature or done['case_id']!=case['id']:
            raise RuntimeError('Completed result identity differs')
        for rel,expected in done['files_sha256'].items():
            if sha_file(destination/rel)!=expected:
                raise RuntimeError('Completed result changed: '+str(destination/rel))
        return
    selected=json.loads((destination/'selected_config.json').read_text())
    assert selected['plan_sha256']==signature
    assert sha_file(destination/'selected_config.json')==(destination/'selected_config.sha256').read_text().split()[0]
    train=pd.read_csv(ROOT/plan['selections'][case['selection']]['path'],keep_default_na=False)
    valid=pd.read_csv(ROOT/plan['validation_path'],keep_default_na=False)
    with threadpool_limits(limits=4):
        started=time.monotonic()
        vec=vectorizer(selected['config'])
        train_x=vec.fit_transform(text_of(train,case['chars']))
        model=fit_classifier(train_x,train['product'],selected['config'],plan['sparse_search'],plan['optimization_seed'])
        fit_seconds=time.monotonic()-started
        validation=model.predict(vec.transform(text_of(valid,case['chars'])))
        saved=pd.read_csv(destination/'validation_predictions.csv.gz',keep_default_na=False,dtype={'record_id':str})
        assert valid.record_id.astype(str).tolist()==saved.record_id.tolist()
        assert validation.tolist()==saved.prediction.tolist(),'Refit validation prediction parity failed'
        assert score(valid['product'],validation)==selected['validation_metrics']
        test=pd.read_csv(ROOT/plan['internal_test_path'],keep_default_na=False)
        prediction=model.predict(vec.transform(text_of(test,case['chars'])))
    results=score(test['product'],prediction)
    results.update(case_id=case['id'],train_rows=len(train),validation_rows=len(valid),
        chars=case['chars'],optimization_seed=plan['optimization_seed'],fit_seconds=fit_seconds,
        classification_report=classification_report(test['product'],prediction,labels=plan['labels'],output_dict=True,zero_division=0))
    parity=None
    if case.get('existing_selected_config'):
        directory=(ROOT/case['existing_selected_config']).parent
        source=directory/'seed_42/internal_test_predictions.csv.gz'
        old=pd.read_csv(source,keep_default_na=False,dtype={'record_id':str})
        assert old.record_id.tolist()==test.record_id.astype(str).tolist()
        assert old.true_label.tolist()==test['product'].tolist()
        parity=dict(source=str(source.relative_to(ROOT)),source_sha256=sha_file(source),
            differing_predictions=int(np.sum(old.prediction.to_numpy()!=prediction)))
    test[['record_id','product']].rename(columns={'product':'true_label'}).assign(prediction=prediction).to_csv(destination/'internal_test_predictions.csv.gz',index=False)
    write_new(destination/'metrics.json',results)
    write_new(destination/'validation_parity.json',dict(passed=True,rows=len(valid),prediction_differences=0))
    if parity is not None:
        write_new(destination/'environment_control.json',parity)
    files=['selected_config.json','selected_config.sha256','validation_search.csv','validation_predictions.csv.gz',
        'train_selection_manifest.csv','validation_selection_manifest.csv','internal_test_predictions.csv.gz','metrics.json','validation_parity.json']
    if parity is not None: files.append('environment_control.json')
    write_new(complete,dict(completed=True,case_id=case['id'],plan_sha256=signature,
        files_sha256={name:sha_file(destination/name) for name in files}))
    print(f'COMPLETE {case["id"]} internal_macro_f1={results["macro_f1"]:.6f}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/classifier_study_v2.json')
    p.add_argument('--output',type=Path,default=ROOT/'experiments/classifier_study_v2/sparse')
    p.add_argument('--case',action='append',help='Run only specified case IDs; repeatable.')
    p.add_argument('--stage',choices=['search','evaluate','all'],default='all')
    args=p.parse_args()
    signature=sha_file(args.config)
    assert signature==args.config.with_suffix('.sha256').read_text().split()[0]
    plan=json.loads(args.config.read_text());check_sources(plan)
    cases=[c for c in plan['sparse_cases'] if not args.case or c['id'] in args.case]
    if not cases or (args.case and set(args.case)-{c['id'] for c in cases}):
        p.error('Unknown or empty case selection')
    args.output.mkdir(parents=True,exist_ok=True)
    environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        sklearn=sklearn.__version__,gpu_used=False,cpu_threads=4,plan_sha256=signature,
        code_sha256={str(path.relative_to(ROOT)):sha_file(path) for path in [Path(__file__),ROOT/'scripts/revision/tune_revision_tfidf.py']})
    write_new(args.output/'environment.json',environment)
    if args.stage in ['search','all']:
        for case in cases:search(case,plan,args.output/case['id'],signature)
    if args.stage in ['evaluate','all']:
        assert all((args.output/case['id']/'selected_config.sha256').exists() for case in cases),'All selected searches must finish before final evaluation'
        for case in cases:evaluate(case,plan,args.output/case['id'],signature)

if __name__=='__main__':
    main()
