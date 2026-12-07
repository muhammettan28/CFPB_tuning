#!/usr/bin/env python3
"""Verify exact pinned-tokenizer separation for additional classifier fits on CPU."""
from pathlib import Path
import argparse
import json
import os
import sys

os.environ['USE_TORCH']='0'
os.environ['USE_TF']='0'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts/revision'))
import pandas as pd
from transformers import AutoTokenizer, __version__ as transformers_version
from revision_gpu_common import artifact_entry, prompt, sha_file, sha_text, sft_record, write_new


def encode(frame, tokenizer, model, chars):
    texts=frame.narrative.astype(str)
    if chars is not None:texts=texts.str[:chars]
    texts=texts.tolist()
    hashes=[];lengths=[]
    llm=model in ['qwen','llama']
    for start in range(0,len(texts),256):
        values=texts[start:start+256]
        if llm:values=[prompt(tokenizer,value,500) for value in values]
        # No tensor conversion and no neural weights; tokenisation is untruncated
        # to record natural lengths, followed by the stated 512-token cap.
        ids=tokenizer(values,add_special_tokens=not llm,truncation=False,verbose=False)['input_ids']
        lengths.extend(map(len,ids))
        # The actual tokenizer must apply its cap: BERT/RoBERTa preserve their
        # trailing special token when truncating content. Slicing a previously
        # serialized sequence would describe a different input for long text.
        capped=tokenizer(values,add_special_tokens=not llm,truncation=True,
            max_length=512,verbose=False)['input_ids'] if any(len(row)>512 for row in ids) else ids
        hashes.extend(sha_text(json.dumps(row)) for row in capped)
    return pd.DataFrame(dict(record_id=frame.record_id.astype(str),token_hash=hashes,tokens_before_cap=lengths))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/classifier_study_v2.json')
    parser.add_argument('--registry',type=Path,default=ROOT/'configs/model_registry.local.json')
    parser.add_argument('--output',type=Path,default=ROOT/'analysis/classifier_study_v2/input_audits')
    parser.add_argument('--model',action='append',choices=['qwen','llama','bert','distilbert','roberta'])
    args=parser.parse_args()
    signature=sha_file(args.config)
    assert signature==args.config.with_suffix('.sha256').read_text().split()[0]
    plan=json.loads(args.config.read_text())
    sources={**plan['protected_sources'],**{v['path']:v['sha256'] for v in plan['selections'].values()}}
    for rel,expected in sources.items():assert sha_file(ROOT/rel)==expected,rel
    union=pd.concat([pd.read_csv(ROOT/v['path'],keep_default_na=False) for k,v in plan['selections'].items() if k!='full']).drop_duplicates('record_id').reset_index(drop=True)
    validation=pd.read_csv(ROOT/plan['validation_path'],keep_default_na=False)
    internal=pd.read_csv(ROOT/plan['internal_test_path'],keep_default_na=False)
    groups=pd.read_csv(ROOT/'analysis/revision_v1/internal_test_manifest.csv',dtype={'record_id':str})
    assert groups.record_id.tolist()==internal.record_id.astype(str).tolist()
    train10k=pd.read_csv(ROOT/plan['selections']['n10000_selection42']['path'],keep_default_na=False)
    args.output.mkdir(parents=True,exist_ok=True)
    for model in args.model or ['bert','distilbert','roberta','qwen','llama']:
        destination=args.output/model
        if (destination/'AUDIT.json').exists():
            old=json.loads((destination/'AUDIT.json').read_text())
            assert old['plan_sha256']==signature and old['passed']
            assert old['audit_code_sha256']==sha_file(__file__)
            for rel,expected in old['output_sha256'].items():assert sha_file(destination/rel)==expected
            print(model+': verified existing audit',flush=True);continue
        if destination.exists() and any(destination.iterdir()):
            raise RuntimeError('Incomplete audit; inspect before rerun: '+str(destination))
        destination.mkdir(parents=True,exist_ok=True)
        artifact,snapshot=artifact_entry(args.registry,model)
        previous_path=ROOT/f'analysis/gpu_preparation/input_audit_{model}.json'
        previous=json.loads(previous_path.read_text())
        assert previous['artifact']==artifact
        for rel,expected in previous['tokenizer_files_sha256'].items():
            assert sha_file(snapshot/rel)==expected,'Tokenizer artifact changed: '+rel
        tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,use_fast=True)
        tokenizer.truncation_side='right'
        old_keys_path=ROOT/f'analysis/gpu_preparation/input_keys_{model}.csv.gz'
        old_keys=pd.read_csv(old_keys_path,keep_default_na=False,dtype={'record_id':str})
        assert sha_file(old_keys_path)==previous['keys_sha256']
        legacy=set(old_keys.loc[old_keys.role.eq('legacy'),'token_hash'])
        conditions=[500] if model in ['qwen','llama'] else [500,1500,None]
        rows=[];outputs=[]
        for chars in conditions:
            name=f'chars{chars if chars is not None else "full"}_tokens512'
            frames={'train':union if chars==500 else train10k,'validation':validation,'internal_test':internal}
            keys={}
            for role,frame in frames.items():
                keys[role]=encode(frame,tokenizer,model,chars)
                filename=f'{name}_{role}.csv.gz'
                keys[role].to_csv(destination/filename,index=False)
                outputs.append(filename)
                if chars==500:
                    saved=old_keys.loc[old_keys.role.eq(role),['record_id','token_hash']]
                    indexed=keys[role].set_index('record_id')
                    assert indexed.loc[saved.record_id,'token_hash'].tolist()==saved.token_hash.tolist(),f'{model}/{role}: old-input parity failed'
            counts=[]
            for a,b in [('train','validation'),('train','internal_test'),('validation','internal_test')]:
                shared=len(set(keys[a].token_hash)&set(keys[b].token_hash))
                counts.append(dict(left=a,right=b,shared_token_keys=shared))
            for role in ['train','validation']:
                counts.append(dict(left=role,right='benchmark',shared_token_keys=len(set(keys[role].token_hash)&legacy)))
            frame=keys['internal_test'].assign(group=groups.group.to_numpy())
            spanning=int((frame.groupby('token_hash').group.nunique()>1).sum())
            record=dict(condition=name,rows={k:len(v) for k,v in keys.items()},separation=counts,
                token_keys_spanning_internal_groups=spanning,
                token_clipping={k:int((v.tokens_before_cap>512).sum()) for k,v in keys.items()})
            rows.append(record)
            assert all(c['shared_token_keys']==0 for c in counts),f'{model}/{name}: new fitting collision; protocol amendment required'
            assert spanning==0,f'{model}/{name}: frozen groups do not cover new input dependencies'
            print(f'{model}/{name}: exact separation and frozen-group compatibility passed',flush=True)
        if model in ['qwen','llama']:
            for row in union.itertuples(index=False):sft_record(tokenizer,row.narrative,row.product)
        write_new(destination/'AUDIT.json',dict(passed=True,plan_sha256=signature,model=model,artifact=artifact,
            gpu_used=False,neural_weights_loaded=False,transformers=transformers_version,
            audit_code_sha256=sha_file(__file__),prompt_code_sha256=sha_file(ROOT/'scripts/revision/revision_gpu_common.py'),
            old_input_key_sha256=sha_file(old_keys_path),prior_audit_sha256=sha_file(previous_path),
            tokenizer_files_sha256=previous['tokenizer_files_sha256'],conditions=rows,
            all_additional_fitting_selections_covered=True,sft_completion_boundaries_checked=model in ['qwen','llama'],
            output_sha256={name:sha_file(destination/name) for name in outputs}))

if __name__=='__main__':
    main()
