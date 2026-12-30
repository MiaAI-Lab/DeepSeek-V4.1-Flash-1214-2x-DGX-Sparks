"""CPU-only. The old log has no token IDs, routes, logits or model weights."""

from collections import Counter, defaultdict
import csv
import json
from math import prod
from pathlib import Path
from statistics import mean, median
import sys


def events(d):
    choices, commits = {}, defaultdict(list)
    for line in (d / 'accept-20261222.jsonl').read_text().splitlines():
        e = json.loads(line)
        if e['ev'] == 'choose':
            choices[e['r']] = e
        elif e['ev'] == 'commit':
            commits[e['r']].append(e)
    both = []
    for r, a in choices.items():
        if a['windows'] != 1 or len(a['asks']) != 1 or a['asks'][0]['start'] <= 90000:
            continue
        ask = a['asks'][0]
        for b in commits[r]:
            if b['slot'] != ask['slot'] or not b['drafted']:
                continue
            nxt = choices.get(r + 1)
            cont = (not b['finished'] and len(commits[r]) == 1 and nxt and nxt['windows'] == 1
                    and len(nxt['asks']) == 1 and nxt['asks'][0]['slot'] == ask['slot']
                    and nxt['asks'][0]['start'] == ask['start'] + b['keep'])
            both.append(dict(ask, **b, gap=(nxt['t'] - b['t']) / 1e6 if cont else None,
                             verify=(b['t'] - a['t']) / 1e6))
    return both


def baseline(d):
    print('M from data/requests.csv, batches.csv, W1/1. Starts are NOT new content.')
    groups = defaultdict(list)
    with (d / 'requests.csv').open() as f:
        for row in csv.DictReader(f):
            if row['tag'] == 'W1/1':
                groups[row['leg']].append(row)
    with (d / 'batches.csv').open() as f:
        times = [float(r['total_tok_s']) for r in csv.DictReader(f) if r['tag'] == 'W1/1']
    counts, times_rd = set(), []
    for key, rows in groups.items():
        counts.add(tuple(sum(int(r[k]) for r in rows) for k in ('rounds', 'drafted', 'accepted')))
        times_rd.append(1e3 * sum(float(r['decode_s']) for r in rows) / sum(int(r['rounds']) for r in rows))
    print('  per-start rounds/drafted/accepted', sorted(counts), 'pooled ms/rd per start',
          ' '.join(f'{t:.3f}' for t in times_rd))
    print('  server mean over starts ms/round %.4f; median of client rates %.4f' % (mean(times_rd), median(times)))
    print('  C distinct hashes each start', [len({r['token_sha256'] for r in g}) for g in groups.values()],
          'all starts combined',len({r['token_sha256'] for g in groups.values() for r in g}))
    assert len(counts)==1
    r, k, a = next(iter(counts))
    print('  C rows/round %.4f yield %.4f unused %.4f' % (1 + k/r, 1 + a/r, (k-a)/r))
    print('  C ms to 70, client-scaled %.4f; sums of server counters %.4f' %
          (mean(times_rd) * (1-median(times)/70), mean(times_rd) - 1e3 * (1+a/r)/70))


def summary(log):
    print('M data/accept-20261222.jsonl: choices, one window start>90000 matched to drafted commit by round + slot')
    print('  rounds', len(log), 'budget', sorted(Counter(e['most'] for e in log).items()))
    print('  commit R / counts by keep=1..R / median choice-to-commit, commit-to-next if continuous ms')
    for r in sorted({e['rows'] for e in log}):
        sub = [e for e in log if e['rows'] == r]
        continuous = [e for e in sub if e['gap'] is not None and e['most'] == 3]
        by_keep = [sum(e['keep'] == j for e in sub) for j in range(1, r+1)]
        stats = 'n/a' if not continuous else '%.3f %.3f' % tuple(median(e[k] for e in continuous) for k in ('verify','gap'))
        print(' ', r, by_keep, len(continuous), stats)
    print('  C total verification rows, kept, unused, unused on first miss', sum(e['rows'] for e in log),
          sum(e['keep'] for e in log), sum(e['rows'] - e['keep'] for e in log),
          sum(e['rows'] - 1 for e in log if e['keep'] == 1))
    print('  C full accepts', sum(e['rows'] == e['keep'] for e in log), 'first misses', sum(e['keep'] == 1 for e in log))
    print('  C next starts exactly after keep', sum(e['gap'] is not None for e in log))
    print('  C bonus position has a prior draft row (keep <= most)', sum(e['keep'] <= e['most'] for e in log))
    print('  C bonus position has prior row, or not, on continuous most=3 intervals',
          Counter(e['keep'] <= 3 for e in log if e['most'] == 3 and e['gap'] is not None))


def ceilings(d, log):
    narrow = [e for e in log if e['rows'] <= 4]
    print('M data/fixed-p{4,6}.json, 220-token calibration. C oracle cost differences on the old trace.')
    for slots in [4, 6]:
        v = json.loads((d/f'fixed-p{slots}.json').read_text())
        print(' ', slots, 'slots verify', v['verify'][:4], 'one sampled window', v['verify_multi'][0][:4],
              'draft w=3,5', v['draft_narrow'][0], v['draft_wide'][0])
        for name, prices in [('verify', v['verify']), ('sampled', v['verify_multi'][0])]:
            delta = [prices[e['rows']-1]-prices[e['keep']-1] for e in narrow]
            first = sum(x for x, e in zip(delta,narrow) if e['keep'] == 1)
            print('   %s clairvoyant R->keep %.3f ms/rd of which first misses %.3f' % (name,mean(delta),first/len(narrow)))
    print('C live benchmark unused rows = (495-319)/254. G marginal distinct expert count per unused row ->')
    for du in [0,2,3,4,5,6]:
        mb = du*256.57344*(495-319)/254
        print('   %d new -> %.2f MB, %.3f ms/rd (clairvoyant, average widths)' % (du,mb,mb/231))
    print('C 3.6ms needs %.2f new IDs per unused row if eliminated at every layer' % (231*3.6/((495-319)/254*256.57344)))


def defer(d, log):
    # Counterfactual, not accepting by confidence. Predict a miss and run only first-row experts below L8.
    # If the first draft actually matches, charge the full verification with the original width, no saved-prefix credit.
    prices = json.loads((d/'fixed-p6.json').read_text())['verify_multi'][0]
    trace = [e for e in log if e['rows'] <= 4 and e['most'] == 3 and e['gap'] is not None]
    print('G deferred experts after 8/40 layers, 3 new IDs/layer/suffix row, redo on false alarm. N =', len(trace))
    print('  cutoff, M triggers, correct (keep=1), C gross MB/rd, redo ms/rd, net ms/rd')
    for field in ['q', 'conf']:
        for threshold in [.1,.15,.2,.25,.3,.4,.5]:
            elig = [e for e in trace if e[field][0] < threshold]
            good = [e for e in elig if e['keep']==1]
            mb = 3*256.57344*.8*sum(e['rows']-1 for e in elig)/len(trace)
            cost = sum(prices[e['rows']-1] for e in elig if e['keep']>1)/len(trace)
            print('  %4s<%.2f %4d %4d %9.3f %7.4f %8.4f' % (field,threshold,len(elig),len(good),mb,cost,mb/231-cost))
    print('G recall 1/3 uniform over first misses, false alarms uniform over positives, full width replays')
    miss = [e for e in trace if e['keep']==1]
    ok = [e for e in trace if e['keep']>1]
    for du in (2,3,4):
        for prec in [.8,.9,.95,.99,1]:
            tp = len(miss)/len(trace)/3
            fp = tp*(1-prec)/prec
            rows = tp*mean(e['rows']-1 for e in miss)+fp*mean(e['rows']-1 for e in ok)
            mb = 256.57344*du*.8*rows
            cost = fp*mean(prices[e['rows']-1] for e in ok)
            print('  G dU=%d PPV %.2f -> C gross %.1f MB, replay %.3f ms, net %.3f ms/round before overhead' %
                  (du,prec,mb,cost,mb/231-cost))


def marginal(d, log):
    # A different intervention: make the final proposal unavailable, not a demand to re-run if correct.
    # Keep physical R; synthetic last-row picks copy row 0. Prefix logits cannot be selected by this rule.
    trace = [e for e in log if 2 <= e['rows'] <= 4 and e['most'] == 3 and e['gap'] is not None]
    assert all(e['rows'] == e['k']+1 for e in trace)
    prices = json.loads((d/'fixed-p6.json').read_text())['verify_multi'][0]
    value = 35.1925 * 254/573
    print('M last proposal: eligible R2..4, continuous most=3; C product of logged q over shown guesses.')
    print('  C charge %.4f ms per lost token (W1 server). Static R->R-1 at short sampled prices:' % value)
    for r in [2,3,4]:
        sub = [e for e in trace if e['rows']==r]
        p = [prod(e['q'][:r-1]) for e in sub]
        print('  R%d n=%d q-prod min/mean %.3f/%.3f all kept %.3f; C price diff %.3f ms' %
              (r,len(sub),min(p),mean(p),mean(e['keep']==r for e in sub),prices[r-1]-prices[r-2]))
    print('  G always forecast dU exclusive final-row IDs in every remaining layer after L0..3; one ID 6.4143 MB.')
    print('    dU | n re-priced / full matches lost | C gross MB; net ms/rd (also chronological thirds); static ms')
    def calc(part, du):
        mb_cut = du*256.57344*.9
        eligible = [e for e in part if prod(e['q'][:e['k']]) < mb_cut/231/value]
        lost = sum(e['keep']==e['rows'] for e in eligible)
        mb = mb_cut*len(eligible)/len(part)
        static = sum(prices[e['rows']-1]-prices[e['rows']-2] for e in eligible)
        return len(eligible),lost,mb,mb/231-lost*value/len(part),(static-lost*value)/len(part)
    n = len(trace)
    for du in [2,2.5,3,3.5,4,4.5,5,6]:
        count,lost,mb,ms,static = calc(trace,du)
        thirds = [calc(trace[i*n//3:(i+1)*n//3],du)[3] for i in range(3)]
        print('    %3.1f | %4d /%4d | %8.3f %7.4f |'% (du,count,lost,mb,ms),
              ' '.join('%7.4f'%t for t in thirds), '| %7.4f'%static)
    print('  G high-cost stratum dU=5 occurs 1/4 of time, independent of outcomes; else dU=3. Trigger only on forecast high.')
    count,lost,_,_,_ = calc(trace,5)
    for tpr,fpr in [(1,0),(.75,.1),(.75,.25),(1,1)]:
        pos = .25*tpr+.75*fpr
        mb = (.25*tpr*5+.75*fpr*3)*256.57344*.9*count/n
        print('  G TPR/FPR %.2f/%.2f -> C %.2f MB/rd, %+.4f ms/rd before guard; no observed routes'%
              (tpr,fpr,mb,mb/231-pos*lost*value/n))


def reuse(d, log):
    prices = json.loads((d/'fixed-p6.json').read_text())
    print('C reusing unused predictions as next drafts: not KV. No IDs or probabilities for actual bonus matches.')
    trace = [e for e in log if e['rows'] <= 4 and e['most'] == 3 and e['gap'] is not None]
    print('  M continuous most=3 leftover verify draws on mismatch',
          sorted(Counter(e['rows'] - e['keep'] for e in trace if e['keep'] < e['rows']).items()))
    print('  M full accepts with at least one remaining DS prediction AFTER the new pending row',
          sum(e['rows'] == e['keep'] and e['keep'] < 3 for e in trace))
    print('  C break-even mean accepted drafts for free proposals, fixed W1/1 rate from server, short calibration')
    for n,cost in enumerate(prices['verify_multi'][0][:4]):
        print('   %d recycled needs %.3f matches' % (n, cost*(573/254)/35.1925-1))
    print('  M last windows flagged finished', sum(e['finished'] for e in log))
    print('  C 1 redundant W3 per W1/1 reply, if any: at most %.4f ms per round' % (prices['draft']*3/254))


def replay(d):
    baseline(d)
    history = events(d)
    summary(history)
    ceilings(d, history)
    defer(d, history)
    marginal(d, history)
    reuse(d, history)


if __name__ == '__main__':
    replay(Path(sys.argv[1]) / 'data')
