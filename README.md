# Gradient-guided clause feedback for coalesced Tsetlin Machines

Code of the paper

> **Gradient-Guided Training of Shared Conjunctive Features in Coalesced Tsetlin Machines**
> H. Shrot and L. Yavits, unpublished manuscript, 2027.

Gradient-guided (GG) feedback trains the clauses of a Tsetlin Machine (TM) from the gradient of a differentiable readout:

- For each sample and clause, compute $g_j = \partial \log p_y / \partial c_j$.
- The sign of $g_j$ selects Type I ($g_j>0$) or Type II ($g_j<0$) feedback.
- The clause is selected with probability $\pi_j=(1-p_y)\min(1,|g_j|/\bar g)$.

In a coalesced TM (CoTM), GG feedback replaces the clause feedback and leaves the integer weights and the inference unchanged. This
**CoTM with GG feedback** is the main model of the paper. **GG-TL** has a ternary linear readout, i.e., votes in {-1, 0, +1} and one
offset per class. **GG-TH** adds a ternary hidden layer.

## Installation

```bash
git clone https://github.com/leonid-yavits/Gradient-Guided-Tsetlin-Machine-public.git
cd Gradient-Guided-Tsetlin-Machine-public
python -m pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5, SciPy 1.18 and scikit-learn 1.9. `requirements-lock.txt` lists the exact versions. The option `--fast` needs gcc.

The baselines from other sources are optional:

```bash
# TMU library, in an environment of its own (the PyPI release 0.7.1 fails under NumPy 2)
python -m venv venv_tmu && venv_tmu/bin/pip install "git+https://github.com/cair/tmu.git@17f17231b944d1aa7ae1a36541ba0bc9f0e52bc4"
export TMU_PYTHON=$PWD/venv_tmu/bin/python

# FPTM reference implementation, needs Julia (tested with 1.13)
git clone https://github.com/BooBSD/FuzzyPatternTM fptm/FuzzyPatternTM
git -C fptm/FuzzyPatternTM checkout e25a51e1ad6778f503f8725b9d98b60b4904e68b
export JULIA=julia FPTM_SRC=$PWD/fptm/FuzzyPatternTM/src/FuzzyPatternTM.jl
```

## Data

The code uses eight public datasets in one prepared format. [`data/README.md`](data/README.md) gives the sources and the preparation of each.
Set `GGTH_DATA` to the folder that holds the dataset folders:

```bash
export GGTH_DATA=$PWD/data/TreeTM_datasets
```

## Quick start

```bash
# CoTM with GG feedback, 200 clauses, R52, at its tuned setting, with focused sampling of the negative class
python train.py --fast --dataset r52 --readout cotm --fb gg_int --neg focused --clauses 200 --s 1 --T 200 --P 100 --epochs 150 --seed 2 --out run.json
# CoTM at its tuned setting, with focused sampling
python train.py --fast --dataset r52 --readout cotm --fb cotm_sep --neg focused --clauses 200 --s 1.5 --T 2000 --P 100 --epochs 150 --seed 2 --out run_cotm.json
```

These are the runs of the paper with seed 2 (150-epoch protocol). In the logs of the paper, the test macro F1 at the epoch with the best validation macro F1 is
57.9% with GG feedback and 54.2% for the CoTM. Every run writes one JSON log with one record per epoch and the field `best_epoch`. `python train.py --help` lists all options.

## Repository layout

```
train.py                      one training run
ggth/tm.py                    clause bank, CoTM readout, GG-TL, GG-TH and loss-guided readouts
ggth/fast.c, ggth/fast.py     C kernel of the clause layer (train.py --fast), bit-identical to the NumPy code
ggth/gradclause.py            Boolean clauses with latent weights trained by gradients
ggth/tnn.py                   clause-free ternary network
ggth/data.py                  prepared splits, class-balanced sampling, metrics
data_prep/                    encodings of the eight datasets
fptm/                         driver for the FPTM reference implementation and export of the splits
experiments/                  tuning and final runs of every study
analysis/                     tables and figures from the run logs
tests/                        checks of the C kernel and of the gradient-trained clause layer
```

## Names in the code and in the paper

| Paper | Code |
|---|---|
| CoTM and CoTM with GG feedback with the sampler selected on the validation set | `co`, `ct` in the table scripts |
| CoTM, uniform (separate draws for the feedback and the votes) | `cotm_sep`, `train.py --readout cotm --fb cotm_sep` |
| CoTM, focused | `cotm_sep_fns`, `train.py --readout cotm --fb cotm_sep --neg focused` |
| CoTM, one draw, and its versions with focused sampling and with the update of all classes | `cotm`, `cotm_fns`, `cotm_all` |
| CoTM with the probability of GG | `cotm_cotype`, `train.py --readout cotm --fb cotype_int` |
| CoTM with GG, uniform / focused | `cotm_gg`, `cotm_gg_fns`, `train.py --readout cotm --fb gg_int` without / with `--neg focused` |
| GG-TL | `gg_lintern`, `gg_tl` |
| GG-TL with a tuned amount of feedback, Eq. (8) | `sgd` |
| GG-TL with index R (weights rounded after training) | `gg_linr`, trained as `gg_lin` |
| GG-TH, TNN | `gg_hidtern` or `gg_th`, `tnn` |
| Exact-effect rule | `exact` |
| Loss-guided rule, loss-guided TM | `lg` or `lg_tl`, `lgtm` |
| Ternary CoTM rule, the same with zeros skipped | `fb_cotm`, `fb_cotm0` |
| CoTM type, CoTM type with zeros skipped | `cotype`, `cotype0` |
| Sign only | `sign` |
| GG-TL and CoTM with GG feedback for one sampled class | `gg_pair`, `cotm_gg_pair` |
| Gradient-trained clauses with the readout of GG-TL | `grad` |
| TM, TMU coalesced classifier, FPTM | `tmu_tm`, `tmu_cotm`, `fptm` |
| R52, 20NG, K49, GTSRB | `r52`, `news20`, `k49`, `gtsrb` |

## Studies

| Label | Content | Script |
|---|---|---|
| Early stopping | six text and tabular tasks, six clause budgets, all models | `experiments/es.py`, `experiments/tmu_check.py` |
| A to G | ablations, clause dumps, mini-batch size, steps beyond the grid, further seeds, linear models, tuned TMU coalesced classifier | `experiments/rev1.py`, `experiments/linear_baselines.py` |
| A2 to A6 | variants of the ternary CoTM rule, tuned amount of feedback | `experiments/rev1.py` |
| A7 | loss-guided feedback (arXiv:2611.26114), our implementation | `experiments/rev1.py` |
| A8, A9 | gradient sign against the exact effect of a clause flip | `experiments/flip_diag.py` |
| A10, A12 | 150 epochs for every model, ablations, steps beyond the grid | `experiments/a10.py`, `experiments/a12.py` |
| A12, unplanned checks | CoTM with the update of all classes against the number of classes and the minibatch size | `experiments/a12_class_probe.py <work_dir>`, `experiments/a12_batch_probe.py` |
| A11 | convergence check with 400 epochs | `experiments/a11.py` |
| A13, A14, A16 | image tasks, with a convergence check | `experiments/a13.py` |
| A15, A16 | comparison models on the image tasks | `experiments/a15.py` |
| A17 | CoTM with GG feedback at all budgets, one sampled class, gradient-trained clauses, training times | `experiments/a17.py` |
| A18 to A20 | TMU coalesced classifier on the image tasks | `experiments/a18.py` |
| A21 | CoTM with separate draws, CoTM with the probability of GG, exchanged settings | `experiments/a21.py` |
| A22 | checks of the CoTM with separate draws, e.g., focused sampling of the negative class | `experiments/a22.py` |
| A23 | CoTM with GG feedback and focused sampling, sampler as a hyperparameter of both rules | `experiments/a23.py` |

## Running the studies

Finished runs are skipped, and interrupted runs resume from their checkpoint. Every run uses one core. `--dry` prints the number of open runs and sample commands
without training. It works for `es.py`, `tmu_check.py`, `rev1.py`, `a10.py` to `a12.py`, `a13.py study|edges|long`, `a15.py study`, `a17.py pilot|study|edges`,
`a18.py run|tune|more`, `a21.py`, `a22.py study|long|edges|batch1` and `a23.py`, once the logs of the earlier studies exist. The other scripts and parts start at once.
The later studies read the logs of the earlier ones, so the order below matters. The run logs are not part of this repository.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GGTH_BIN=$PWD/data/bin
python fptm/export_bin.py wos alerce r52 sector rcv1 news20 k49 gtsrb          # binaries for the Julia driver

# early stopping
python experiments/es.py tune --workers 8 && python experiments/es.py all --workers 8 && python experiments/es.py ext --workers 8
python experiments/tmu_check.py tune --workers 8 && python experiments/tmu_check.py final --workers 8
python experiments/linear_baselines.py
for p in dump abl_tune abl_final abl2_tune abl2_final abl3_tune abl3_final batch ext_tune ext_final seeds \
         tm_ext_tune tm_ext_final tmucotm_tune tmucotm_final sgd_tune sgd_final sgd2_tune sgd2_tune sgd2_final; do
  python experiments/rev1.py $p --workers 8
done
while [ "$(python experiments/rev1.py lg_tune --dry | head -1 | cut -d' ' -f1)" != 0 ]; do python experiments/rev1.py lg_tune --workers 8; done
python experiments/rev1.py lg_final --workers 8
python experiments/flip_diag.py && python experiments/flip_diag.py final

# 150 epochs, text and tabular tasks (about 1100 core-hours). pack_a10.py packs the finished logs of a study, which the later steps read
python experiments/a10.py --workers 72 && python experiments/a11.py --workers 72
python experiments/a12.py exact --workers 72 && python experiments/a12.py edges --workers 72
for p in a10 a11; do python analysis/pack_a10.py $p; done

# 150 epochs, image tasks
for t in k49 gtsrb; do
  for p in study edges long linear linedges; do IMG_TASK=$t python experiments/a13.py $p --workers 48; done
  IMG_TASK=$t python experiments/a15.py study --workers 48 && IMG_TASK=$t python experiments/a15.py knn --workers 16
done
for p in a13 a14 a15 a16 a16_400 a16_cmp; do python analysis/pack_a10.py $p; done

# additions on all eight tasks
python experiments/a17.py pilot --workers 48
for p in study edges; do
  python experiments/a17.py $p --workers 48
  for t in k49 gtsrb; do IMG_TASK=$t python experiments/a17.py $p --workers 48; done
done
for p in a17 a17_k49 a17_gtsrb; do python analysis/pack_a10.py $p; done          # the timing runs are compared with the packed logs
for p in time time2; do
  python experiments/a17.py $p --workers 48
  for t in k49 gtsrb; do IMG_TASK=$t python experiments/a17.py $p --workers 48; done
done
for t in k49 gtsrb; do IMG_TASK=$t python experiments/a18.py run && IMG_TASK=$t python experiments/a18.py tune --workers 48; done
IMG_TASK=gtsrb python experiments/a18.py more
for p in a18 a19 a20; do python analysis/pack_a10.py $p; done

# controls of the CoTM and checks of the CoTM with separate draws, on all eight tasks
python experiments/a21.py study --workers 72 && python experiments/a21.py cross --workers 72 && python experiments/a21.py budgets --workers 72
for t in k49 gtsrb; do for p in study budgets; do IMG_TASK=$t python experiments/a21.py $p --workers 48; done; done
for p in a21 a21_k49 a21_gtsrb; do python analysis/pack_a10.py $p; done
python experiments/a22.py batch1 --workers 9
for p in study edges long; do
  python experiments/a22.py $p --workers 72
  for t in k49 gtsrb; do IMG_TASK=$t python experiments/a22.py $p --workers 48; done
done
python experiments/a23.py study --workers 72
for t in k49 gtsrb; do IMG_TASK=$t python experiments/a23.py study --workers 48; done
for p in a22 a22_k49 a22_gtsrb a23 a23_k49 a23_gtsrb; do python analysis/pack_a10.py $p; done

# clauses of the figure of learned clauses
mkdir -p results_rev1/a16_dump
python train.py --fast --dataset k49 --readout gg_lintern --clauses 500 --s 5 --lr 1e-4 --epochs 150 --P 1000 --seed 2 --dump results_rev1/a16_dump/k49_500_seed2.npz
python train.py --fast --dataset gtsrb --readout gg_lintern --clauses 500 --s 2 --lr 1e-4 --epochs 150 --P 800 --seed 2 --dump results_rev1/a16_dump/gtsrb_500_seed2.npz

# tables and figures from the logs
mkdir -p figures <out_dir> && python analysis/paper_tables.py <out_dir>
```

- **Tuning:** seed 1 at 200 and 1000 clauses, selection on the validation macro F1. The test split is never used for selection.
- **Final runs:** seeds 1 to 3 with early stopping (up to 60 epochs, patience 10), and seeds 2 to 8 with 150 epochs. Test metrics are read at the best
  validation epoch.
- **Sampling:** each epoch draws the same number of samples from every class.
- **Repeatability:** the last bits of a run depend on the kernel of the BLAS library. With the OpenBLAS wheels of NumPy, the environment variable
  `OPENBLAS_CORETYPE` fixes it. The setting for exact reruns is `SkylakeX` for the early-stopping runs of `es.py`, and `Haswell` for the loss-guided
  phases `lg_tune` and `lg_final` of `rev1.py` and for the studies with 150 and 400 epochs. Do not set it for the linear models of the image tasks
  (`linear`, `linedges`): with OpenBLAS 0.3.34, the double-precision matrix product then fails on this data.

## Tests

```bash
python tests/check_gradclause.py
python tests/check_fast.py --datasets r52
```

## Citation

```bibtex
@unpublished{shrot2027ggcotm,
  title  = {Gradient-Guided Training of Shared Conjunctive Features in Coalesced {T}setlin Machines},
  author = {Shrot, Harel and Yavits, Leonid},
  note   = {Unpublished manuscript. Code: https://github.com/leonid-yavits/Gradient-Guided-Tsetlin-Machine-public},
  year   = {2027}
}
```

## License

MIT, see [`LICENSE`](LICENSE). The TMU library and the FPTM reference implementation are not included. The datasets keep their original licenses.
