"""Train a Tsetlin Machine with a CoTM, GG-TL or GG-TH readout on a prepared dataset.

Example (GG-TH, WOS, 200 clauses):
  python train.py --dataset wos --readout gg_hidtern --clauses 200 --s 10 --lr 3e-3 --H 256 \
                  --P 300 --epochs 20 --seed 1 --out run.json

Every epoch logs validation and test accuracy, balanced accuracy and macro F1, the mean number of
included literals per clause and the epoch time. No model selection is done on the test split.
"""
import argparse
import json
import os
import pickle
import time
import numpy as np
from ggth.tm import ClauseBank, make_readout
from ggth.data import load_prepared, balanced_perm, metrics
from ggth.tnn import TernaryNet


def predict(bank, ro, X, chunk=2000, rounded=False, split=None):
    out = []
    for j in range(0, len(X), chunk):
        if split is not None:                              # --fast
            c = bank.evaluate_split(split, np.arange(j, min(j + chunk, len(X))), train=False)
            out.append(np.argmax(ro.scores_rounded(c) if rounded else ro.scores(c), 1))
            continue
        if bank is None:                                   # clause-free ternary network
            z = ro.scores(X[j:j + chunk])
        else:
            c = bank.evaluate(ClauseBank.literals(X[j:j + chunk]), train=False)
            z = ro.scores_rounded(c) if rounded else ro.scores(c)
        out.append(np.argmax(z, 1))
    return np.concatenate(out)


def _save(path, state):
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def dump_model(path, bank, ro, epoch):
    """Clause include masks and readout weights at the current best validation epoch (analysis of clauses)."""
    W = getattr(ro, 'W', None)
    if W is not None and getattr(ro, 'kind', '') == 'gg_lintern':
        from ggth.tm import ternarize
        W = ternarize(W)
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, include=np.packbits(bank.include(), axis=1), n_lit=bank.C.shape[1], epoch=epoch,
                        W=W if W is not None else np.zeros(0), b=getattr(ro, 'b', np.zeros(0)))
    os.replace(tmp, path)


def run(args):
    ckpt = args.out + '.ckpt' if args.out and args.resume else None
    d = load_prepared(args.dataset, args.data)
    (Xtr, ytr), (Xva, yva), (Xte, yte), m = d['train'], d['val'], d['test'], d['m']
    if ckpt and os.path.exists(ckpt):                      # resume an interrupted run bit-exactly
        with open(ckpt, 'rb') as f:
            st = pickle.load(f)
        bank, ro, rng, log = st['bank'], st['ro'], st['rng'], st['log']
        print(f'resumed after epoch {len(log["epochs"])}', flush=True)
    else:
        rng = np.random.default_rng(args.seed)
        if args.readout == 'tnn':
            bank, ro = None, TernaryNet(Xtr.shape[1], args.clauses, m, rng, H=args.H, lr=args.lr)
        else:
            Bank = ClauseBank
            if getattr(args, 'fast', False):
                from ggth.fast import FastClauseBank as Bank
            if args.fb == 'grad':                          # clauses trained by gradients, study A17
                from ggth.gradclause import GradClauseBank
                assert args.fast and args.readout == 'gg_lintern'
                bank = GradClauseBank(args.clauses, Xtr.shape[1], rng, lr=args.clr, kind=args.learner, decay=args.clr_decay)
            else:
                bank = Bank(args.clauses, Xtr.shape[1], N=args.N, s=args.s, rng=rng)
            abl = dict(neg=getattr(args, 'neg', 'uniform'), fb={'gg_int': 'gg', 'gg_int_pair': 'gg_pair', 'cotm_sep': 'cotm_sep', 'cotype_int': 'cotype'}.get(getattr(args, 'fb', ''), 'cotm'))
            if args.readout != 'cotm':
                abl = dict(fb=args.fb, no_pfac=args.no_pfac, no_mag=args.no_mag, no_bias=args.no_bias,
                           prob_rule=args.prob_rule, lam=args.lam)
            ro = make_readout(args.readout, args.clauses, m, rng, T=args.T, H=args.H, lr=args.lr, **abl)
        log = {'args': vars(args), 'epochs': []}
    args.fast = getattr(args, 'fast', False) and args.readout != 'tnn'
    S = dict(val=None, test=None)
    if getattr(args, 'fast', False):
        from ggth.fast import Split, enable
        enable()
        S = dict(train=Split(Xtr), val=Split(Xva), test=Split(Xte))
    sel = 'val_f1_round' if getattr(args, 'select', 'f1') == 'f1_round' else 'val_f1'
    best = max([(e[sel], e['epoch']) for e in log['epochs']], default=(-1.0, 0))
    for ep in range(len(log['epochs']), args.epochs):
        if args.patience and ep - best[1] >= args.patience:
            break
        t0 = time.time()
        perm = balanced_perm(ytr, args.P, m, rng) if args.P else rng.permutation(len(ytr))
        if getattr(args, 'fb', '') == 'grad':
            bank.epoch(ep)
        for i in range(0, len(perm), args.batch):
            idx = perm[i:i + args.batch]
            if bank is None:
                ro.train_step(Xtr[idx], ytr[idx])
                continue
            if getattr(args, 'fast', False):               # bit-identical C kernel
                c = bank.evaluate_split(S['train'], idx, train=True)
                SI, SII = ro.train_step(c, ytr[idx])
                if args.fb == 'grad':                      # SI holds dL/dc
                    bank.step(S['train'], idx, SI)
                    continue
                bank.feedback_split(S['train'], idx, c, SI, SII, counts=getattr(args, 'neg', '') == 'all' or args.fb == 'cotm_sep')
                continue
            Lit = ClauseBank.literals(Xtr[idx])
            c = bank.evaluate(Lit, train=True)
            SI, SII = ro.train_step(c, ytr[idx])
            bank.feedback(Lit, c, SI, SII)
        rec = {'epoch': ep + 1, 'sec': time.time() - t0,
               'mean_literals': ro.mean_nonzero() if bank is None else bank.mean_literals()}
        if getattr(ro, 'fb_cnt', 0):                     # mean feedback probability and mean |g| over clauses with g != 0
            rec['fb_rate'], rec['mean_absg'] = ro.fb_sum / ro.fb_cnt, ro.g_sum / ro.fb_cnt
            ro.fb_sum, ro.fb_cnt, ro.g_sum = 0.0, 0, 0.0
        for split, X, y in (('val', Xva, yva), ('test', Xte, yte))[:1 if getattr(args, 'no_test', False) else 2]:
            a, ba, f = metrics(y, predict(bank, ro, X, split=S[split]))
            rec.update({f'{split}_acc': a, f'{split}_bacc': ba, f'{split}_f1': f})
            if args.readout == 'gg_lin':                   # post-hoc ternary rounding of the readout
                a, ba, f = metrics(y, predict(bank, ro, X, rounded=True, split=S[split]))
                rec.update({f'{split}_acc_round': a, f'{split}_bacc_round': ba, f'{split}_f1_round': f})
        log['epochs'].append(rec)
        if getattr(args, 'dump', '') and bank is not None and rec[sel] > best[0]:
            dump_model(args.dump, bank, ro, rec['epoch'])
        best = max(best, (rec[sel], rec['epoch']))
        print(json.dumps(rec), flush=True)
        if args.out:
            with open(args.out, 'w') as f:
                json.dump(log, f)
        if ckpt:
            _save(ckpt, {'bank': bank, 'ro': ro, 'rng': rng, 'log': log})
    log['best_epoch'] = best[1]
    log['done'] = True
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(log, f)
    if ckpt and os.path.exists(ckpt):
        os.remove(ckpt)
    return log


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, help='folder name under the data root, e.g., r52')
    ap.add_argument('--data', default=None, help='data root holding <dataset>/prepared.npz (default: $GGTH_DATA or data/TreeTM_datasets)')
    ap.add_argument('--readout', default='gg_hidtern', choices=['cotm', 'gg_lin', 'gg_lintern', 'gg_hidtern', 'tnn', 'lgtm'])
    ap.add_argument('--clauses', type=int, default=200, help='size n of the shared clause pool')
    ap.add_argument('--T', type=float, default=None, help='CoTM vote margin (default 2.5 * clauses); unused by GG readouts')
    ap.add_argument('--s', type=float, default=10.0, help='specificity')
    ap.add_argument('--N', type=int, default=128, help='TA states per action (2N states in total)')
    ap.add_argument('--H', type=int, default=256, help='hidden units of the ternary layer (gg_hidtern)')
    ap.add_argument('--lr', type=float, default=2e-3, help='Adam learning rate (GG readouts)')
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--P', type=int, default=0, help='samples per class per epoch (0: one pass in random order)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='', help='JSON log, rewritten after every epoch')
    ap.add_argument('--patience', type=int, default=0, help='stop after this many epochs without a validation macro F1 gain (0: off)')
    ap.add_argument('--select', default='f1', choices=['f1', 'f1_round'],
                    help='early stopping and best epoch on validation macro F1 (f1) or, for gg_lin, on the validation '
                         'macro F1 of the post-hoc rounded readout (f1_round)')
    ap.add_argument('--resume', action='store_true', help='checkpoint every epoch to <out>.ckpt and resume from it')
    ap.add_argument('--fb', default='gg', choices=['gg', 'cotm', 'cotm0', 'cotype', 'cotype0', 'gg_int', 'gg_pair', 'gg_int_pair', 'grad', 'cotm_sep', 'cotype_int'],
                    help='clause feedback of gg_lintern: GG (default), the CoTM rule on the ternary votes with margin --T, or the '
                         'CoTM feedback type with the GG probability (cotype, A10). cotm0, cotype0: no feedback for zero votes. '
                         'gg_int, with --readout cotm: GG clause feedback with the integer weights of the CoTM (A10). Without gg_int or '
                         'gg_int_pair, --readout cotm uses the feedback of the CoTM, also with the default gg. '
                         'cotm_sep, cotype_int, with --readout cotm: the two controls of CoTMReadout. '
                         'gg_pair, gg_int_pair: the same two with the softmax over the target and one sampled class (A17). '
                         'grad: clauses with latent weights trained by gradients instead of automata (A17)')
    ap.add_argument('--learner', default='log', choices=['log', 'nlaf', 'ste'], help='learner of --fb grad, see ggth/gradclause.py')
    ap.add_argument('--clr', type=float, default=1e-2, help='Adam learning rate of the latent clause weights of --fb grad')
    ap.add_argument('--clr_decay', type=float, default=1.0, help='factor on --clr every 10 epochs')
    ap.add_argument('--neg', default='uniform', choices=['uniform', 'focused', 'all'],
                    help='negative class of --readout cotm: uniform, focused negative sampling as in TMU (A10), or all negative '
                         'classes as in the original description of the CoTM (A12)')
    ap.add_argument('--no_test', action='store_true', help='tuning runs: do not evaluate the test split')
    ap.add_argument('--fast', action='store_true', help='C kernel for the clause layer (ggth/fast.c), bit-identical, needs gcc')
    ap.add_argument('--no_pfac', action='store_true', help='ablation: drop the factor (1 - p_y) of GG feedback')
    ap.add_argument('--no_mag', action='store_true', help='ablation: replace min(1, |g|/mean|g|) of GG feedback by 1')
    ap.add_argument('--no_bias', action='store_true', help='ablation: keep the class offsets of gg_lintern at 0')
    ap.add_argument('--prob_rule', default='gg', choices=['gg', 'sgd', 'lg', 'const', 'exact'],
                    help="feedback probability: 'gg' Eq. (4), 'sgd' min(1, lam|g|) (A5), 'lg' 1 - exp(-lam|dL|) with the loss change of a clause flip (A7), 'const' lam for every clause with g != 0 (A10), 'exact' min(1, lam|dL|) (A12)")
    ap.add_argument('--lam', type=float, default=1.0, help='scale lam of the sgd and lg feedback probabilities and of the lgtm readout')
    ap.add_argument('--dump', default='', help='write clause include masks and readout weights at the best epoch (.npz)')
    return ap


if __name__ == '__main__':
    run(parser().parse_args())
