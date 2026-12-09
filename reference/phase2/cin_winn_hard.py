"""cin_winn_hard.py -- R5, harder associative retrieval so that fast weights are not at ceiling.

16 keys, 4 values, hidden size 16; trained on K in {4, 6, 8} pairs, tested on K = 8 and on the unseen length K = 12.
Usage: python cin_winn_hard.py
"""
import json, time
import numpy as np
import cin_winn as W

W.NK, W.KMAX = 16, 8
W.DIN = W.NK + W.NV + 1
SPECS = [('rnn', 16, 'none'), ('fw', 16, 'none'), ('winn', 16, 'add'), ('winn', 16, 'mul'), ('winn', 16, 'pair')]


def run(out='p2_winn_hard.json', iters=3000, batch=64, n_seeds=10, lrs=(0.01, 0.003)):
    Xtr, ytr = W.gen_assoc(20000, (4, 6, 8), 1)
    tests = {'K8': W.gen_assoc(2000, (8,), 2), 'K4': W.gen_assoc(2000, (4,), 3, length=W.KMAX + 1),
             'K12_unseen_length': W.gen_assoc(2000, (12,), 4)}
    R = []
    for kind, H, interf in SPECS:
        t0 = time.time()
        net = W.Net(kind, H, interf)
        rec = {'model': net.label(), 'n_params': net.n_params(), 'macs_per_step': net.macs_per_step(), 'lrs': {}}
        best = None
        for lr in lrs:
            P, curve = W.train(net, Xtr, ytr, iters, batch, lr, n_seeds)
            acc = W.accuracy(net, P, *tests['K8'])
            rec['lrs'][str(lr)] = {'K8_accuracy': acc.tolist(), 'loss_curve': curve}
            if best is None or acc.mean() > best[0]:
                best = (acc.mean(), lr, P)
        rec['best_lr'] = best[1]
        rec['tests'] = {name: W.accuracy(net, best[2], X, y).tolist() for name, (X, y) in tests.items()}
        if kind == 'winn':
            rec['learned_g'] = np.asarray(best[2]['g']).tolist()
        rec['seconds'] = round(time.time() - t0, 1)
        R.append(rec)
        json.dump({'chance': 1.0 / W.NV, 'keys': W.NK, 'hidden': 16, 'results': R}, open(out, 'w'), indent=1)
        print(rec['model'], 'params', rec['n_params'], 'macs', rec['macs_per_step'], 'lr', rec['best_lr'],
              {k: (round(float(np.mean(v)), 3), int(sum(a >= 0.95 for a in v))) for k, v in rec['tests'].items()}, 't', rec['seconds'], flush=True)
    return R


if __name__ == '__main__':
    run()
