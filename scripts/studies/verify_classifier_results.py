#!/usr/bin/env python3
"""Verify saved classifier-study predictions, class metrics and paired intervals on CPU."""
from pathlib import Path
import argparse,json,sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score,f1_score,precision_recall_fscore_support
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/revision'))
import analyze_corrected_gpu_results as core
from analyze_archived_predictions import encode,group_confusions,paired_cluster_bootstrap,METRICS
from revision_gpu_common import LABELS,sha_file

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--results',type=Path,default=ROOT/'analysis/classifier_study_v2/results')
 p.add_argument('--output',type=Path,required=True)
 args=p.parse_args()
 if args.output.exists():p.error('Output directory must not already exist')
 r=args.results;complete=json.loads((r/'RESULTS_COMPLETE.json').read_text())
 assert complete['completed']
 for name,digest in complete['files_sha256'].items():assert sha_file(r/name)==digest,name
 assert sha_file(ROOT/'configs/classifier_study_v2.json')==complete['plan_sha256']
 plan=json.loads((ROOT/'configs/classifier_study_v2.json').read_text())
 for rel,digest in plan['protected_sources'].items():assert sha_file(ROOT/rel)==digest,rel
 for selection in plan['selections'].values():assert sha_file(ROOT/selection['path'])==selection['sha256']
 target,_=core.targets();old,_,old_names=core.systems_and_predictions(target,'internal')
 original=dict(zip(old_names,old.T));cache={};verified_sources={}
 def load(path):
  if path not in cache:
   file=path/'internal_test_predictions.csv.gz'
   receipt=json.loads((path/'COMPLETE.json').read_text())
   assert receipt['completed'] and sha_file(file)==receipt['files_sha256'][file.name],file
   frame=core.align_predictions(pd.read_csv(file,keep_default_na=False,dtype={'record_id':str}),target,'internal')
   core.check_metrics(target.true_label,frame.prediction,json.loads((path/'metrics.json').read_text()))
   cache[path]=frame.prediction.to_numpy();verified_sources[str(file.relative_to(ROOT))]=sha_file(file)
  return cache[path]
 neural=ROOT/'experiments/classifier_study_v2/neural';sparse=ROOT/'experiments/classifier_study_v2/sparse'
 def resolve(panel,system,variant):
  model=system.removesuffix('_ft').removesuffix('_base')
  if panel in ['input_500','input_500_source_fit']:
   if system in ['tfidf','tfidf_full']:
    key='tfidf_10000' if system=='tfidf' else 'tfidf_full'
    return original[key] if panel.endswith('source_fit') else load(sparse/('control_500_n10000_selection42' if system=='tfidf' else 'control_500_full'))
   return original[variant]
  if panel in ['budget_10000','budget_10000_source_fit']:
   if system=='tfidf':return original['tfidf_10000'] if panel.endswith('source_fit') else load(sparse/'control_500_n10000_selection42')
   return original[model+'_42']
  if panel in ['input_1500','input_full']:
   length=panel.removeprefix('input_')
   if model in ['qwen','llama']:
    return core.source_predictions(model,variant,target,'internal','long-input','chars1500_tokens2048')
   if system in ['tfidf','tfidf_full']:
    return load(sparse/f'length_{length}_{"full" if system=="tfidf_full" else "n10000_selection42"}')
   return load(neural/f'length_{length}_n10000_selection42'/model/f'evaluation_seed_{variant}')
  return load(sparse/panel) if system=='tfidf' else load(neural/panel/model/f'evaluation_seed_{variant}')
 variants=pd.read_csv(r/'per_variant_metrics.csv',dtype={'variant':str});models=pd.read_csv(r/'model_metrics.csv');classes=pd.read_csv(r/'class_metrics.csv');contrasts=pd.read_csv(r/'paired_contrasts.csv')
 def close(actual,expected,what):
  assert np.allclose(actual,expected,atol=1e-12,rtol=0),what
 panel_arrays={};panel_draws={};class_rows=0;variant_count=0;direct=[]
 with threadpool_limits(limits=4):
  for panel in complete['panels']:
   saved=np.load(r/f'{panel}_bootstrap.npz',allow_pickle=False)
   specs=variants.loc[variants.panel.eq(panel),['system','variant']].drop_duplicates()
   assert saved['variant'].tolist()==[f'{s}_{v}' for s,v in specs.itertuples(index=False,name=None)]
   arrays=[];by_system={}
   for system,variant in specs.itertuples(index=False,name=None):
    pred=resolve(panel,system,variant);arrays.append(pred);by_system.setdefault(system,[]).append(len(arrays)-1)
    actual=[accuracy_score(target.true_label,pred),f1_score(target.true_label,pred,labels=LABELS,average='macro',zero_division=0),f1_score(target.true_label,pred,labels=LABELS,average='weighted',zero_division=0)]
    sub=variants.loc[variants.panel.eq(panel)&variants.system.eq(system)&variants.variant.eq(variant)].set_index('metric')
    close(actual,sub.loc[METRICS,'value'].to_numpy(),(panel,system,variant));variant_count+=1
   predictions=np.stack(arrays,axis=1)
   point,draws=paired_cluster_bootstrap(group_confusions(encode(target.true_label.to_numpy()),encode(predictions),target.group.to_numpy()),10000,20261020)
   close(draws,saved['samples'],panel+' full bootstrap draws')
   for system,idx in by_system.items():
    mean=point[idx].mean(axis=0);low,high=np.quantile(draws[:,idx].mean(axis=1),[.025,.975],axis=0)
    sub=models.loc[models.panel.eq(panel)&models.system.eq(system)].set_index('metric')
    close(np.stack([mean,low,high],axis=1),sub.loc[METRICS,['point','low','high']].to_numpy(),(panel,system,'aggregate'))
    stat=[]
    for i in idx:
     pp,rr,ff,ss=precision_recall_fscore_support(target.true_label,predictions[:,i],labels=LABELS,zero_division=0);stat.append(np.stack([pp,rr,ff],axis=1))
    c=classes.loc[classes.panel.eq(panel)&classes.system.eq(system)].set_index('label').loc[LABELS]
    close(np.mean(stat,axis=0),c[['precision','recall','f1']].to_numpy(),(panel,system,'classes'));close(ss,c.support.to_numpy(),(panel,system,'support'));class_rows+=len(c)
   for row in contrasts.loc[contrasts.panel.eq(panel)].itertuples():
    a=by_system[row.reference];b=by_system[row.comparison];k=METRICS.index(row.metric)
    delta=point[b,k].mean()-point[a,k].mean();ci=np.quantile(draws[:,b,k].mean(axis=1)-draws[:,a,k].mean(axis=1),[.025,.975])
    close([delta,*ci],[row.difference,row.low,row.high],(panel,row.reference,row.comparison,row.metric))
   if panel=='input_1500':
    for reference in ['bert','distilbert','roberta']:
     for comparison in ['qwen_ft','llama_ft']:
      a=by_system[reference];b=by_system[comparison];k=METRICS.index('macro_f1')
      ci=np.quantile(draws[:,b,k].mean(axis=1)-draws[:,a,k].mean(axis=1),[.025,.975])
      direct.append(dict(panel=panel,reference=reference,comparison=comparison,metric='macro_f1',difference=float(point[b,k].mean()-point[a,k].mean()),low=float(ci[0]),high=float(ci[1])))
   panel_arrays[panel]=(predictions,by_system);panel_draws[panel]=draws
   print('Verified predictions, classes and all paired bootstrap draws:',panel,flush=True)
  joined=[];lookup={};offset=0
  for length in ['500','1500','full']:
   array,systems=panel_arrays['input_'+length];joined.append(array)
   for system,idx in systems.items():lookup[(length,system)]=[offset+i for i in idx]
   offset+=array.shape[1]
  joined=np.concatenate(joined,axis=1)
  point,draws=paired_cluster_bootstrap(group_confusions(encode(target.true_label.to_numpy()),encode(joined),target.group.to_numpy()),10000,20261020)
  close(draws,np.load(r/'input_length_joint_bootstrap.npz',allow_pickle=False)['samples'],'joint length draws')
  for row in pd.read_csv(r/'input_length_contrasts.csv',dtype={'reference_input':str,'comparison_input':str}).itertuples():
   a=lookup[(row.reference_input,row.system)];b=lookup[(row.comparison_input,row.system)];k=METRICS.index(row.metric)
   ci=np.quantile(draws[:,b,k].mean(axis=1)-draws[:,a,k].mean(axis=1),[.025,.975])
   close([point[b,k].mean()-point[a,k].mean(),*ci],[row.difference,row.low,row.high],('length',row.system))
 for row in pd.read_csv(r/'training_selection_summary.csv').itertuples():
  frame=contrasts.loc[contrasts.panel.isin(['budget_10000','selection_142','selection_242'])&contrasts.reference.eq(row.reference)&contrasts.comparison.eq(row.comparison)&contrasts.metric.eq(row.metric)]
  delta=frame.difference.to_numpy();assert len(delta)==row.training_selections==3
  close([delta.mean(),delta.min(),delta.max(),delta.std(ddof=1)],[row.mean_difference,row.minimum_difference,row.maximum_difference,row.descriptive_selection_sd],('selection dispersion',row.comparison,row.metric))
 for row in pd.read_csv(r/'sparse_refit_controls.csv').itertuples():
  system='tfidf' if row.system=='tfidf_10000' else 'tfidf_full'
  a,aa=panel_arrays['input_500_source_fit'];b,bb=panel_arrays['input_500']
  left=a[:,aa[system][0]];right=b[:,bb[system][0]]
  assert int(np.sum(left!=right))==row.differing_predictions
  points=models.loc[models.system.eq(system)&models.metric.eq(row.metric)].set_index('panel').point
  close([points['input_500_source_fit'],points['input_500'],points['input_500']-points['input_500_source_fit']],[row.source_fit,row.refit,row.difference],('sparse control',row.system,row.metric))
 args.output.mkdir(parents=True)
 pd.DataFrame(direct).to_csv(args.output/'long_input_encoder_contrasts.csv',index=False)
 (args.output/'VERIFIED.json').write_text(json.dumps(dict(passed=True,panels=len(complete['panels']),prediction_variants_checked=variant_count,class_rows_checked=class_rows,all_bootstrap_draws_recomputed=True,source_weights_required=False,plan_sha256=complete['plan_sha256'],results_receipt_sha256=sha_file(r/'RESULTS_COMPLETE.json'),verification_code_sha256=sha_file(__file__),prediction_sources=verified_sources),indent=2)+'\n')
 print('All saved-result checks passed; no training or inference performed.')

if __name__=='__main__':main()
