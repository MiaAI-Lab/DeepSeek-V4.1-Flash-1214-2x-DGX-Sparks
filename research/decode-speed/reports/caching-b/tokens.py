"""Two held-out token tests. These texts are proxies; there are no production token IDs here."""

from collections import Counter, OrderedDict
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from replay import events

V = 129280
NOISE = 128799
BLOCK = 128
HALF = V // 2 // BLOCK
SITE = (16384 + 512)*2 + 24*4  # local unrotated Q, KV and site1 coefficients
RESIDUAL = 2 * 5120  # one copy of the four identical streams after embedSum
T_COST = 4096000 + 1638400 + 13107200 + 983040
D_COST = 3276800 + 1310720 + 10485760 + 983040


def corpora(d, research):
    tok = Tokenizer.from_file(str(d / 'data/weights/tokenizer.json'))
    if hasattr(tok, 'compile'):
        tok = tok.compile()
    fam = Path(__file__).resolve().parents[2] / 'engine/zig/src/families/deepseek_v41'
    raw = research / 'texts'
    files = {'notes': sorted(raw.glob('*.md')),
             'Zig': sorted(fam.glob('*.zig'))[:150]}
    docs = {}
    for label, names in files.items():
        assert len(names) >= 60
        data = [np.asarray(tok.encode(p.read_text(errors='replace'), add_special_tokens=False).ids, dtype=np.int32)
                for p in names]
        assert all(x.min() >= 0 and x.max() < V for x in data if len(x))
        cut = len(names)*2//3
        docs[label] = np.concatenate(data[:cut]), [x for x in data[cut:] if len(x) >= 8]
        print('  %s files %d train %d tokens, test %d tokens in %d files' %
              (label, len(names), len(docs[label][0]), sum(map(len, docs[label][1])), len(docs[label][1])))
    return docs


def fraction_all(hits, n):
    counts, total = 0, 0
    for h in hits:
        if len(h) < n:
            continue
        counts += np.lib.stride_tricks.sliding_window_view(h, n).all(axis=-1).sum()
        total += len(h)-n+1
    return counts / total


def entry(train, test, mix):
    order = np.argsort(-np.bincount(train, minlength=V), kind='stable')
    print('  C entries/MB incl u16 index | M anchor (also DS with noise), whole windows R2/3/4, mix | C MB,ms/pair')
    for cap in (2048, 4096, 8192, 16384):
        hot = np.zeros(V, dtype=bool)
        hot[NOISE] = True
        hot[order[order != NOISE][:cap-1]] = True
        hits = [hot[x] for x in test]
        rates = [0.] + [fraction_all(hits, r) for r in range(1, 7)]
        target = sum(p*rates[r] for r, p in mix.items())
        # Charge cache reads, never credit avoided embed traffic or network stalls. Assume DS W=3 every time.
        gain_t = sum(p*rates[r]*(T_COST-r*(SITE+RESIDUAL)) for r, p in mix.items())
        gain_d = rates[1]*(D_COST-3*(SITE+RESIDUAL))
        gain = (gain_t+gain_d)/1e6
        size = cap*(RESIDUAL+2*SITE) + 2*V
        print('   %5d %8.3f |'% (cap,size/1e6), ' '.join(f'{100*f:5.1f}%' for f in [*rates[1:5],target]),
              '| %6.3f + %6.3f = %6.3f %.4f' % (gain_t/1e6, gain_d/1e6, gain, gain/231))


def online(train,test,log):
    # A cold, direct-mapped cache per site; fill every row on a window miss (last writer wins).
    # Use R,keep pairs cyclically, never archived text. Proxy rejected tails: unrelated samples or uniform IDs.
    trace=[(e['rows'],e['keep']) for e in log if e['most']==3 and e['gap'] is not None]
    cap=8192
    order=np.argsort(-np.bincount(train,minlength=V),kind='stable')
    frozen=set(order[order!=NOISE][:cap-1].tolist()+[NOISE])
    size=2*cap*(SITE+RESIDUAL+4)
    print('  C direct mapped %d slots/site incl tags, separate residuals: %.3f MB.'%(cap,size/1e6))
    print('  G rejected IDs; flush each file | M windows, T/D hits | C MB/ms incl fills | same stream frozen T/D, MB/ms')
    for dist_name,flush in [('train',False),('train',True),('uniform',False)]:
        rng=np.random.default_rng(1122)
        t=[-1]*cap
        d=[-1]*cap
        n=th=dh=nr=ft=fd=fr=0
        for doc in test:
            if flush:
                t=[-1]*cap
                d=[-1]*cap
            s=0
            doc=doc.tolist()
            while s+4<=len(doc):
                r,k=trace[n%len(trace)]
                proposals=doc[s:s+k]
                while len(proposals)<r:
                    tok=int(rng.integers(V) if dist_name=='uniform' else train[rng.integers(len(train))])
                    if len(proposals)>k or tok!=doc[s+k]:
                        proposals.append(tok)
                th+=all(t[i%cap]==i for i in proposals)
                for i in proposals:
                    t[i%cap]=i
                anchor=doc[s]
                idx=0 if anchor==NOISE else 1+anchor%(cap-1)
                dh+=int(d[idx]==anchor and d[0]==NOISE)
                d[0],d[idx]=NOISE,anchor
                if all(i in frozen for i in proposals):
                    ft+=1
                    fr+=r
                if anchor in frozen:
                    fd+=1
                    fr+=3
                s+=k
                n+=1
                nr+=r+3
        mb=(th*T_COST+dh*D_COST-nr*(SITE+RESIDUAL))/(n*1e6)
        fm=(ft*T_COST+fd*D_COST-fr*(SITE+RESIDUAL))/(n*1e6)
        print('    %s %s | %d %.3f %.3f | %.2f %.4f | %.3f %.3f %.2f %.4f'%
              (dist_name,flush,n,th/n,dh/n,mb,mb/231,ft/n,fd/n,fm,fm/231))


def panel_order(train):
    counts = np.bincount(train//BLOCK, minlength=2*HALF).reshape(2, HALF)
    return np.argsort(-counts, axis=1, kind='stable') + np.arange(2)[:,None]*HALF


def coverage(train, test, mix):
    # Only the order of the full verifier scan changes. No vocabulary is discarded on either pass.
    order = panel_order(train)
    print('  C pilot panels/rank, MB | M in pilot, all kept IDs in pilot (synthetic windows) | C hit needed, ms if h=90%')
    for n in [32,96,128,192]:
        mask = np.zeros(2*HALF, dtype=bool)
        mask[order[:,:n]] = True
        hits = [mask[x//BLOCK] for x in test]
        pct = fraction_all(hits, 1)
        all_kept = sum(p * fraction_all(hits,k) for k, p in mix.items())
        pilot = n * 128*5120*6 / 8e6
        saved = (248.2176 - pilot)/231
        print('    %3d %7.3f | %5.1f%% %5.1f%% | %5.1f%% %.3f' %
              (n, pilot, 100*pct, 100*all_kept, 100*(1-saved/3.279), saved-.1*3.279))


def races():
    # Stress only. T=1, top_k=20, no nucleus. Conditional on the old winner its time is Exp(Z20).
    # If retained it beats every newly admitted outsider with probability Z20/(Z20+Zextra).
    rng = np.random.default_rng(1516)
    noise = rng.gumbel(size=(65536,25))
    print('G joint pilot stress: remove ranks 16..20, add 21..25; shared Gumbels across old/new races.')
    print('  G Zipf exponent, C survival given winner retained, M CPU Monte Carlo, M unconditional agreement')
    for slope in (0,1,2):
        mass = np.arange(1.,26.)**(-slope)
        score = noise+np.log(mass)
        base = score[:,:20].argmax(axis=1)
        score[:,15:20] = -np.inf
        hit = base==score.argmax(axis=1)
        print('   %d %.4f %.4f %.4f'%(slope, mass[:20].sum()/mass.sum(),hit[base<15].mean(),hit.mean()))


def interference(train, test, log):
    # For each start of a held-out proxy window, use only static panels, history BEFORE the window,
    # and earlier winning proposals. No bonus lookahead. Misses in wrong-guess panels get no lucky credit.
    trace = [e for e in log if e['most'] == 3 and e['gap'] is not None]
    mix = dist(trace,'keep')
    assert max(mix)==4
    print('  G fixed 32 dynamic panels/rank: last 29 distinct nonstatic + all <=3 proposal IDs; U_D=6.')
    print('  static | M proxy bonus coverage for keep 1..4 | C weighted coverage | G slope 0/1/2: C h, net MB/ms')
    for n in (32,64,96,128):
        mask = np.zeros(2*HALF, dtype=bool)
        mask[panel_order(train)[:,:n]] = True
        hits = np.zeros(4)
        total = 0
        for ids in test:
            p = (ids//BLOCK).tolist()
            # Reset the per-rank histories between test files.
            hot = [OrderedDict(),OrderedDict()]
            for j,b in enumerate(p[:-3]):
                for k in range(4):
                    y = p[j+k]
                    if mask[y] or y in hot[y//HALF] or y in p[j:j+k]:
                        hits[k]+=1
                if not mask[b]:
                    m = hot[b//HALF]
                    m[b]=True
                    m.move_to_end(b)
                    if len(m)>29:
                        m.popitem(last=False)
            total += len(p)-3
        cond = hits/total
        present = sum(cond[k-1]*f for k,f in mix.items())
        pilot = (n+32)*128*5120*6/8e6
        saved = 248.2176-pilot
        row = '%4d | '%n + ' '.join('%.3f'%v for v in cond) + ' | %.4f'%present
        for slope in (0,1,2):
            # Earlier accepted winners are the proposals, always included. No production logits or masks.
            mass = np.arange(1., 26.)**(-slope)
            survive = mass[:20].sum() / mass.sum()
            h = sum(cond[k-1]*f*survive**k for k,f in mix.items())
            mb = saved - (1-h)*(386.433024 + 6*26.54208)  # Keep ingest; defer Markov chain until confirmed.
            row += ' | %.3f %6.1f/%+.3f'%(h,mb,saved/231-(1-h)*3.279)
        print('  ',row)


def dist(log, name):
    return {k:n/len(log) for k, n in sorted(Counter(ev[name] for ev in log).items())}


def tokens(d, research):
    print('M local tokenizer, no special tokens. Sorted files: first 2/3 by file train, rest test; no crossing boundaries.')
    data = corpora(d, research)
    log = events(d/'data')
    print('C archived commit row/keep frequencies, independent of test texts:', dist(log,'rows'), dist(log,'keep'))
    print('C bytes per ID residual, each site, both sites with one residual:', RESIDUAL, SITE, 2*SITE+RESIDUAL)
    print('C site matrices skipped, T and D:', T_COST, D_COST)
    print('G one W3 draft/verification, IDs distributed like these texts incl rejected rows; no prefetch for either entry.')
    print('G pilot: use fixed-p6 W3 3.279 ms for miss replay; no extra gather, staging, overlap or graph penalty.')
    print('C pilot 128 panels/rank: net MB,ms if h=0.8/0.9/1; h required at overhead 0/0.1/0.25 ms')
    gross = 248.2176-128*128*5120*6/8e6
    for h,t in zip((.8,.9,1.),(0,.1,.25)):
        print('  %.1f -> %.3f MB, %+.4f ms; %.2f ms cost -> %.4f hit required'%
              (h,gross-(1-h)*(386.433024+6*26.54208),gross/231-(1-h)*3.279,t,1-(gross/231-t)/3.279))
    races()
    for ref, held in [('notes','notes'), ('Zig','Zig'), ('Zig','notes'), ('notes','Zig')]:
        print('Train %s, held-out %s'% (ref,held))
        entry(data[ref][0], data[held][1], dist(log,'rows'))
        if ref==held:
            online(data[ref][0],data[held][1],log)
        coverage(data[ref][0], data[held][1], dist(log,'keep'))
        interference(data[ref][0], data[held][1], log)
    return data


if __name__ == '__main__':
    tokens(Path(sys.argv[1]), Path(sys.argv[2]))
