# Classifier training budgets, sample selections and input lengths

The machine-readable design is frozen in `configs/classifier_study_v2.json`
and its SHA-256 file. These comparisons retain the original screened training
pool, the same 2,000 validation records and the same 15,428 internal-test records.
They are retrospective experiments on one source-related evaluation cohort.

## Learning curves

Naturally stratified training selections contain 1,000, 5,000, 10,000 and
25,000 rows. Selection seed 42 produces nested sets. The 10,000-row selection
is exactly the existing primary selection, including row order. TF-IDF/LR,
BERT, DistilBERT, RoBERTa and both QLoRA model families use identical training
membership at each budget.

These budgets count training labels only. Including the common 2,000 labelled
validation records gives total fitting/selection allocations of 3k, 7k, 12k and
27k labels; the full-pool sparse allocation totals 122,502 labels. Test labels
are excluded from these allocation counts.

Additional sizes use optimization seed 42. Curves use the corresponding
seed-42 10k fit rather than mixing a three-fit mean with single-fit points.
The original optimization-seed variation at 10k is reported separately.
Intervals derived from fixed fitted predictions do not measure learning-curve
or training-selection uncertainty. Budget points do not estimate the number
of labels needed by each method to reach a prespecified common target.

## Training-selection variation

Three independent random selections of 10,000 training rows use selection
seeds 42, 142 and 242. All use the same validation set and optimization seed
42. The comparisons isolate changing training membership under that fixed
optimization seed and validation allocation. They are not disjoint datasets:
the observed pairwise overlaps are 855, 839 and 807 rows. No overlap between
different random training draws is removed. These three draws give a limited
description of selection sensitivity, rather than a population-level estimate
of all training or model-selection uncertainty.

## Input-length comparisons

At the original matched 10k selection, sparse and encoder classifiers are
fitted and evaluated with 1,500 narrative characters, alongside the preserved
500-character conditions. The encoders retain their native 512-token cap.
The common 1,500-character evaluation is compared with the existing LLM
1,500-character/2,048-token predictions. Those LLMs were fitted using 500
characters, so this comparison does not imply common longer-text training.

Separate full-text sparse and full-text/512-token encoder conditions assess
each baseline's longer-input behavior. Full-text baseline results are not
presented as a common-input comparison with 1,500-character LLM inference.
Full-pool sparse classifiers are also fitted at the stated lengths and remain
unequal-training-budget comparisons.

## Selection, checks and execution

Sparse conditions use the same 48-candidate validation-only grid as the main
study. Encoders use the same six learning-rate/epoch candidates, with candidate
ID breaking validation-score ties. The winning search-seed fit is retained as
the seed-42 model; longer-input encoder conditions also have fresh seeds 43
and 44. QLoRA hyperparameters, serialization, loss mask and checkpoint selection
follow the frozen main protocol, without new test-based tuning.

Pinned tokenizer checks cover the union of every additional training selection,
the fixed validation set and internal test. Longer encoder conditions are
checked separately. Exact input collisions or token dependencies spanning
different frozen test groups stop fitting until a documented amendment resolves
them. Completion boundaries are checked for every selected LLM training row.
Reloaded encoder predictions must reproduce all saved validation predictions
before opening the test set for that fitted model.

The sparse study includes matched 500-character controls using the original
winning configurations to detect numerical changes in the current CPU software
environment. Additional sparse comparisons use these refit controls as their
500-character reference, so a longer-input fit is not compared across different
numerical fitting procedures. The supplied primary fitted predictions are also
retained in separate source-fit sensitivity panels. Control differences in row
predictions and all three aggregate metrics are reported; no source predictions,
training selections, hyperparameters or validation-selection rules are changed
to force bit-for-bit agreement. Neural fitting uses an isolated environment with the recorded
main-study package versions. Jobs retain configuration hashes, training and
validation manifests, snapshot hashes, package versions, code copies, validation
predictions, training histories and final predictions. Existing experiment
outputs are never replaced; execution stops on the first failed check.

Preparation, CPU fitting, token auditing and GPU execution tools are in
`scripts/studies/`. Neural execution is a dry run unless `--execute-gpu` is
explicitly supplied. All output locations and identities are recorded per job.
