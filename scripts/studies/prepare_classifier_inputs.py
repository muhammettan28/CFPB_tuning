#!/usr/bin/env python3
"""Freeze additional training selections and input-length comparisons on CPU."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import itertools

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/revision'))
import pandas as pd
from audit_revision_data import NATURAL_SAMPLE
from revision_gpu_common import LABELS, sha_file, write_new, verify_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'dataset/classifier_study_v2')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/classifier_study_v2.json')
    args = parser.parse_args()
    original = verify_data(include_final=True)
    train_path = ROOT/'dataset/revision_v1/train.csv'
    train = pd.read_csv(train_path, keep_default_na=False)
    manifest = pd.read_csv(ROOT/'analysis/revision_v1/train_manifest.csv', dtype={'record_id':str})
    assert manifest.record_id.tolist() == train.record_id.astype(str).tolist()
    assert len(train) == 120502
    selected_original = pd.read_csv(ROOT/'dataset/revision_v1/train_10000.csv', keep_default_na=False)
    reconstructed = NATURAL_SAMPLE(train, 10000, 42)
    assert reconstructed.equals(selected_original), '10k anchor must match the original selection exactly'
    args.output.mkdir(parents=True, exist_ok=True)
    selections = {}
    generated = {}
    for size, seed in [(1000,42),(5000,42),(10000,42),(25000,42),(10000,142),(10000,242)]:
        frame = NATURAL_SAMPLE(train, size, seed)
        key = f'n{size}_selection{seed}'
        if (size,seed)==(10000,42):
            path = ROOT/'dataset/revision_v1/train_10000.csv'
        else:
            path = args.output/f'train_{key}.csv'
            write_new(path, frame.to_csv(index=False))
        generated[key] = frame
        selections[key] = dict(path=str(path.relative_to(ROOT)), sha256=sha_file(path),
            rows=len(frame), selection_seed=seed, class_counts=frame['product'].value_counts().to_dict(),
            selected_groups=int(manifest.loc[manifest.record_id.isin(frame.record_id.astype(str)), 'group'].nunique()))
    for a,b in [(1000,5000),(5000,10000),(10000,25000)]:
        assert set(generated[f'n{a}_selection42'].record_id) <= set(generated[f'n{b}_selection42'].record_id)
    overlaps = []
    for a,b in itertools.combinations([42,142,242],2):
        left=set(generated[f'n10000_selection{a}'].record_id)
        right=set(generated[f'n10000_selection{b}'].record_id)
        overlaps.append(dict(left_selection_seed=a,right_selection_seed=b,shared_rows=len(left&right)))
    selections['full'] = dict(path=str(train_path.relative_to(ROOT)), sha256=sha_file(train_path),
        rows=len(train), selection_seed=None, class_counts=train['product'].value_counts().to_dict())
    cases = []
    for size in [1000,5000,25000]:
        cases.append(dict(id=f'budget_{size}', comparison='learning_curve', selection=f'n{size}_selection42', chars=500))
    for seed in [142,242]:
        cases.append(dict(id=f'selection_{seed}', comparison='training_selection', selection=f'n10000_selection{seed}', chars=500))
    for selection in ['n10000_selection42','full']:
        for chars in [1500,None]:
            cases.append(dict(id=f'length_{chars or "full"}_{selection}',comparison='input_length',selection=selection,chars=chars))
    for selection in ['n10000_selection42','full']:
        cases.append(dict(id=f'control_500_{selection}',comparison='environment_control',selection=selection,chars=500,
            existing_selected_config=f'experiments/tfidf_revision_v1/budget_{"10000" if selection!="full" else "full"}/selected_config.json'))
    paths = [ROOT/'dataset/revision_v1/validation_2000.csv',ROOT/'dataset/revision_v1/internal_test.csv',
             ROOT/'analysis/revision_v1/internal_test_manifest.csv',ROOT/'analysis/revision_v1/role_assignment_manifest.csv',
             ROOT/'analysis/revision_v1/protocol.json']
    plan = dict(schema='classifier_study_v2', base_protocol_sha256=sha_file(paths[-1]),
        selections=selections, sparse_cases=cases, labels=LABELS,
        validation_path=str(paths[0].relative_to(ROOT)), internal_test_path=str(paths[1].relative_to(ROOT)),
        protected_sources={str(p.relative_to(ROOT)):sha_file(p) for p in paths},
        sparse_search=original['tfidf_search'], optimization_seed=42,
        learning_curve=dict(sizes=[1000,5000,10000,25000],selection_seed=42,
            methods=['tfidf','bert','distilbert','roberta','qwen','llama'],
            original_10000_anchor_optimization_seed=42,additional_seeds_per_size=1,
            original_three_optimization_refits_shown_separately=True),
        training_selection=dict(seeds=[42,142,242],rows=10000,optimization_seed=42,
            fixed_validation_rows=2000, independent_random_draws_allow_overlap=True,
            forced_disjoint_samples=False, observed_pairwise_overlaps=overlaps,
            interpretation='Variation across three independently seeded training selections; same validation set and optimization seed. Not three disjoint corpora or an estimate of all selection uncertainty.'),
        input_length=dict(common_long_chars=1500,encoder_max_tokens=512,
            encoder_fit_and_evaluation_same_length=True,encoder_optimization_seeds=[42,43,44],
            encoder_validation_grid_source='configs/gpu_revision_v1.json',
            llm_existing_long_condition='chars1500_tokens2048',
            llm_long_condition_changes_inference_only=True,
            full_text_sparse_no_character_or_token_cap=True,
            full_text_encoder_token_cap=512,
            full_text_baselines_separate_from_common_1500_comparison=True,
            exact_tokenizer_separation_audit_required_before_new_neural_fitting=True),
        scope='Additional retrospective comparisons on the unchanged internal evaluation cohort. No data-source or prospective generalisation claim. No target-performance label requirement is estimated.',
        test_based_hyperparameter_selection=False,
        prepare_code_sha256=sha_file(__file__))
    write_new(args.config, plan)
    write_new(args.config.with_suffix('.sha256'),sha_file(args.config)+'  '+args.config.name+'\n')
    print(json.dumps(dict(config=str(args.config.relative_to(ROOT)),config_sha256=sha_file(args.config),
        generated_selections=len(selections)-2,sparse_conditions=len(cases),
        nested_learning_curve_inputs=True,training_sample_overlap=overlaps),indent=2))

if __name__ == '__main__':
    main()
