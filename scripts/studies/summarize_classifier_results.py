#!/usr/bin/env python3
"""Recompute budget, training-selection and input-length evidence from predictions."""
from pathlib import Path
import argparse
import json
import platform
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/revision'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits
import analyze_corrected_gpu_results as core
from analyze_archived_predictions import encode,group_confusions,paired_cluster_bootstrap,METRICS
from revision_gpu_common import LABELS,sha_file,metrics
from run_neural_experiments import finished


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/classifier_study_v2.json')
    p.add_argument('--output',type=Path,default=ROOT/'analysis/classifier_study_v2/results')
    args=p.parse_args()
    if args.output.exists():p.error('Output must be a new directory; existing results are never overwritten')
    plan=json.loads(args.config.read_text())
    assert sha_file(args.config)==args.config.with_suffix('.sha256').read_text().split()[0]
    for rel,expected in plan['protected_sources'].items():assert sha_file(ROOT/rel)==expected
    target,_=core.targets()
    old,old_specs,old_names=core.systems_and_predictions(target,'internal')
    sources=[]
    neural=ROOT/'experiments/classifier_study_v2/neural'
    sparse=ROOT/'experiments/classifier_study_v2/sparse'
    def load(path):
        assert finished(path),'Incomplete source: '+str(path)
        file=path/'internal_test_predictions.csv.gz'
        frame=core.align_predictions(pd.read_csv(file,keep_default_na=False,dtype={'record_id':str}),target,'internal')
        saved=json.loads((path/'metrics.json').read_text())
        core.check_metrics(target.true_label,frame.prediction,saved)
        sources.append(dict(path=str(file.relative_to(ROOT)),sha256=sha_file(file),
            completion_path=str((path/'COMPLETE.json').relative_to(ROOT)),completion_sha256=sha_file(path/'COMPLETE.json')))
        return frame.prediction.to_numpy()
    def original(variant):return old[:,old_names.index(variant)]
    # Retain both supplied fits and numerical refit controls. Fresh sparse
    # comparisons use their matched 500-character controls; archived fitted
    # predictions are preserved as separately identified sensitivity panels.
    controls={};control_rows=[]
    for selection,name in [('n10000_selection42','tfidf_10000'),('full','tfidf_full')]:
        path=sparse/f'control_500_{selection}'
        control=load(path)
        controls[name]=control
        reference=metrics(target.true_label.tolist(),original(name).tolist())
        observed=metrics(target.true_label.tolist(),control.tolist())
        for metric in METRICS:
            control_rows.append(dict(system=name,metric=metric,source_fit=reference[metric],refit=observed[metric],
                difference=observed[metric]-reference[metric],
                differing_predictions=int(np.sum(control!=original(name))),test_rows=len(target)))
    panels={}
    method_names=['tfidf','bert','distilbert','roberta','qwen_ft','llama_ft']
    model_names=['tfidf','bert','distilbert','roberta','qwen','llama']
    for budget in [1000,5000,10000,25000]:
        arrays=[];specs=[]
        for system,model in zip(method_names,model_names):
            values=(controls['tfidf_10000'] if model=='tfidf' else original(model+'_42')) if budget==10000 else load(sparse/f'budget_{budget}') if model=='tfidf' else load(neural/f'budget_{budget}'/model/'evaluation_seed_42')
            specs.append(dict(system=system,indices=[len(arrays)],variants=['42'],train_rows=budget,selection_seed=42))
            arrays.append(values)
        panels[f'budget_{budget}']=(np.stack(arrays,axis=1),specs)
    source_anchor=panels['budget_10000'][0].copy()
    source_anchor[:,0]=original('tfidf_10000')
    panels['budget_10000_source_fit']=(source_anchor,panels['budget_10000'][1])
    for seed in [142,242]:
        arrays=[];specs=[]
        for system,model in zip(method_names,model_names):
            values=load(sparse/f'selection_{seed}') if model=='tfidf' else load(neural/f'selection_{seed}'/model/'evaluation_seed_42')
            specs.append(dict(system=system,indices=[len(arrays)],variants=['42'],train_rows=10000,selection_seed=seed))
            arrays.append(values)
        panels[f'selection_{seed}']=(np.stack(arrays,axis=1),specs)
    specs=[dict(system='tfidf' if s['system']=='tfidf_10000' else s['system'],indices=s['indices'],variants=[old_names[i] for i in s['indices']],train_rows=s['train_rows'],selection_seed=42) for s in old_specs]
    panels['input_500_source_fit']=(old,specs)
    refit_anchor=old.copy()
    for system in ['tfidf_10000','tfidf_full']:
        refit_anchor[:,old_names.index(system)]=controls[system]
    panels['input_500']=(refit_anchor,specs)
    for chars in [1500,None]:
        arrays=[];specs=[]
        if chars==1500:
            for model in ['qwen','llama']:
                for suffix,variants in [('base',['base']),('ft',['42','43','44'])]:
                    indices=[]
                    for variant in variants:
                        indices.append(len(arrays))
                        arrays.append(core.source_predictions(model,variant,target,'internal','long-input','chars1500_tokens2048'))
                    specs.append(dict(system=model+'_'+suffix,indices=indices,variants=variants,train_rows=0 if suffix=='base' else 10000,selection_seed=42))
        case=f'length_{chars or "full"}_n10000_selection42'
        for model in ['bert','distilbert','roberta']:
            indices=[]
            for seed in [42,43,44]:
                indices.append(len(arrays));arrays.append(load(neural/case/model/f'evaluation_seed_{seed}'))
            specs.append(dict(system=model,indices=indices,variants=['42','43','44'],train_rows=10000,selection_seed=42))
        for selection,system,count in [('n10000_selection42','tfidf',10000),('full','tfidf_full',120502)]:
            indices=[len(arrays)];arrays.append(load(sparse/f'length_{chars or "full"}_{selection}'))
            specs.append(dict(system=system,indices=indices,variants=['42'],train_rows=count,selection_seed=42))
        panels[f'input_{chars or "full"}']=(np.stack(arrays,axis=1),specs)
    args.output.mkdir(parents=True)
    metric_rows=[];class_rows=[];contrasts=[];variant_rows=[]
    with threadpool_limits(limits=4):
        for name,(predictions,specs) in panels.items():
            cm=group_confusions(encode(target.true_label.to_numpy()),encode(predictions),target.group.to_numpy())
            point,draws=paired_cluster_bootstrap(cm,10000,20261020)
            lookup={s['system']:s for s in specs}
            for spec in specs:
                indices=spec['indices'];observed=point[indices].mean(axis=0)
                low,high=np.quantile(draws[:,indices].mean(axis=1),[.025,.975],axis=0)
                for k,metric in enumerate(METRICS):
                    metric_rows.append(dict(panel=name,system=spec['system'],train_rows=spec['train_rows'],
                        selection_seed=spec['selection_seed'],optimization_variants=len(indices),metric=metric,
                        point=float(observed[k]),low=float(low[k]),high=float(high[k]),
                        optimization_sd=float(point[indices,k].std(ddof=1)) if len(indices)>1 else 0.0 if spec['system'].startswith('tfidf') else None))
                classes=[]
                for i,variant in zip(indices,spec['variants']):
                    computed=core.check_metrics(target.true_label,predictions[:,i],dict(zip(METRICS,point[i])))
                    for k,metric in enumerate(METRICS):variant_rows.append(dict(panel=name,system=spec['system'],variant=variant,metric=metric,value=float(computed[k])))
                    p,r,f,support=precision_recall_fscore_support(target.true_label,predictions[:,i],labels=LABELS,zero_division=0)
                    classes.append(np.stack([p,r,f],axis=1))
                mean=np.mean(classes,axis=0)
                for k,label in enumerate(LABELS):class_rows.append(dict(panel=name,system=spec['system'],label=label,
                    precision=float(mean[k,0]),recall=float(mean[k,1]),f1=float(mean[k,2]),support=int(support[k])))
            pairs=[('tfidf',s['system'],'matched_training_budget') for s in specs
                if s['train_rows']==10000 and s['system'] not in ['tfidf','tfidf_full']]
            # Other budgets still compare the same training membership.
            if name.startswith('budget_'):
                pairs=[('tfidf',s['system'],'matched_training_budget') for s in specs if s['system']!='tfidf']
            if 'tfidf_full' in lookup:
                pairs += [('tfidf_full',s,'unequal_training_budget_context') for s in ['qwen_ft','llama_ft'] if s in lookup]
            for reference,comparison,scope in pairs:
                a=lookup[reference]['indices'];b=lookup[comparison]['indices']
                delta=point[b].mean(axis=0)-point[a].mean(axis=0)
                values=draws[:,b].mean(axis=1)-draws[:,a].mean(axis=1)
                low,high=np.quantile(values,[.025,.975],axis=0)
                for k,metric in enumerate(METRICS):contrasts.append(dict(panel=name,reference=reference,comparison=comparison,
                    scope=scope,metric=metric,difference=float(delta[k]),low=float(low[k]),high=float(high[k])))
            np.savez_compressed(args.output/f'{name}_bootstrap.npz',samples=draws,
                variant=np.asarray([f'{s["system"]}_{v}' for s in specs for v in s['variants']]),metric=np.asarray(METRICS))
            print('Verified and summarised '+name,flush=True)
    for filename,rows in [('model_metrics.csv',metric_rows),('class_metrics.csv',class_rows),
        ('paired_contrasts.csv',contrasts),('per_variant_metrics.csv',variant_rows),('sparse_refit_controls.csv',control_rows)]:
        pd.DataFrame(rows).to_csv(args.output/filename,index=False)
    # Pair input conditions on the same evaluation-group draws. Baseline
    # contrasts include changing fitting inputs; LLM contrasts change only
    # inference inputs of the original fixed checkpoints.
    joined=[];offset=0;length_indices={};variant_names=[]
    for length in [500,1500,'full']:
        predictions,specs=panels[f'input_{length}'];joined.append(predictions)
        for spec in specs:
            length_indices[(length,spec['system'])]=[offset+i for i in spec['indices']]
            variant_names.extend(f'{length}_{spec["system"]}_{v}' for v in spec['variants'])
        offset+=predictions.shape[1]
    with threadpool_limits(limits=4):
        joined=np.concatenate(joined,axis=1)
        cm=group_confusions(encode(target.true_label.to_numpy()),encode(joined),target.group.to_numpy())
        point,draws=paired_cluster_bootstrap(cm,10000,20261020)
    length_rows=[]
    for a,b in [(500,1500),(500,'full'),(1500,'full')]:
        for length,system in length_indices:
            if length!=a or (b,system) not in length_indices:continue
            left=length_indices[(a,system)];right=length_indices[(b,system)]
            delta=point[right].mean(axis=0)-point[left].mean(axis=0)
            low,high=np.quantile(draws[:,right].mean(axis=1)-draws[:,left].mean(axis=1),[.025,.975],axis=0)
            for k,metric in enumerate(METRICS):length_rows.append(dict(system=system,reference_input=a,
                comparison_input=b,metric=metric,difference=float(delta[k]),low=float(low[k]),high=float(high[k]),
                changes_fitting_input=not system.startswith(('qwen','llama'))))
    pd.DataFrame(length_rows).to_csv(args.output/'input_length_contrasts.csv',index=False)
    np.savez_compressed(args.output/'input_length_joint_bootstrap.npz',samples=draws,
        variant=np.asarray(variant_names),metric=np.asarray(METRICS))
    frame=pd.DataFrame(contrasts)
    selected=frame.loc[frame.panel.isin(['budget_10000','selection_142','selection_242'])&frame.reference.eq('tfidf')]
    selection_summary=[]
    for (comparison,metric),values in selected.groupby(['comparison','metric']):
        assert len(values)==3
        delta=values.difference.to_numpy()
        selection_summary.append(dict(reference='tfidf',comparison=comparison,metric=metric,training_selections=3,
            mean_difference=float(delta.mean()),minimum_difference=float(delta.min()),maximum_difference=float(delta.max()),
            descriptive_selection_sd=float(delta.std(ddof=1)),optimization_seed=42))
    pd.DataFrame(selection_summary).to_csv(args.output/'training_selection_summary.csv',index=False)
    # Preserve all appearance-level source identities; no cross-sample p-value
    # is manufactured from only three training selections.
    method=dict(bootstrap_replicates=10000,bootstrap_rng_seed=20261020,internal_rows=len(target),internal_groups=target.group.nunique(),
        training_membership_fixed_in_each_bootstrap=True,training_selection_uncertainty_included=False,
        optimization_sd_separate=True,learning_curve_optimization_seed=42,
        fixed_validation_rows=2000,equal_performance_label_target_estimated=False,
        full_text_baselines_common_input_with_1500_char_llms=False,multiplicity_adjusted=False)
    method['environment']=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__)
    method['sparse_controls']=dict(additional_study_uses_matched_500_character_refits=True,
        supplied_source_fit_predictions_preserved_in_separate_panels=True,
        source_results_overwritten=False,hyperparameters_or_membership_changed_for_refit_controls=False,
        numerical_refit_differences_reported=True)
    method['internal_groups']=int(method['internal_groups'])
    (args.output/'statistical_method.json').write_text(json.dumps(method,indent=2)+'\n')
    (args.output/'source_files.json').write_text(json.dumps(sources+core.SOURCES,indent=2)+'\n')
    complete=dict(completed=True,plan_sha256=sha_file(args.config),analysis_code_sha256=sha_file(__file__),
        panels=list(panels),files_sha256={f.name:sha_file(f) for f in args.output.iterdir() if f.is_file()})
    (args.output/'RESULTS_COMPLETE.json').write_text(json.dumps(complete,indent=2)+'\n')

if __name__=='__main__':main()
