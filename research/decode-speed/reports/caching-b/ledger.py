"""Offline TP2 matrix inventory, from the checkpoint header rather than whole-model bpw."""

import collections as c
import json
from math import ceil
from pathlib import Path
import re
import sys


MB = 1_000_000
MiB = 1 << 20
GBPS = 231


def flags(root):
    print('M from data/baseline-env.rank{0,1}: common settings used, no inference of runtime success')
    expected = ('R1=1 BRANCHES=1 BRANCHES_PRIO=side KV_NORM_STORE=1 L2PF=1 L2PF_O_MB=16 L2PF_F_MB=11 L2PF_X_MB=16 L2PF_HEAD_MB=16 L2PF_PACE_GBPS=150 '
                'L2PF_ENGRAM_LATE=1 L2PF_F2=1 DS_L2PF_MASK=15 DENSE_GB10=1 EXPERT_TOPP=0.85 '
                'X3LD_EPI=1 X3LD_EPI_GU_FILL=0 X3LD_EPI_PD_GU=1 X3LD_GRID_CAP=0 IX_WP_KERNEL=0 KV_SPLIT=0 '
                'ENGRAM_WKV_SHARD=1 ENGRAM_X8=0 MHC_DEFER=1 MHC_PFDEC=0 MHC_PROJ_MIN_ROWS=6 MHC_PROJ_DEFER=14 '
                'EMC=0 MARKOV_FULL=2 MARKOV_FP8=1 MARKOV_SNAKE=0 SPEC_DRAFT=1 DRAFT_OVERLAP=1 '
                'DSPARK_NARROW=3 DSPARK_WIDTH=5')
    for rank in [0, 1]:
        lines = (root / 'data' / f'baseline-env.rank{rank}').read_text().splitlines()
        for flag in expected.split():
            assert 'TF_DSV41_' + flag in lines, (rank, flag)
        for flag in ('L2PF_SITE_MASK', 'L2PF_O_NO_IX', 'L2PF_ROWS', 'L2PF_EXPERTS', 'DSPARK_INT4_HEAD',
                     'L2PF_CHUNK_KB', 'L2PF_PACE_CTAS', 'L2PF_DELAY_US', 'DS_EXPERT_TOPP', 'MHC_DEFER_AT'):
            assert not any(s.startswith('TF_DSV41_' + flag + '=') for s in lines), (rank, flag)
    print(expected)


def inventory(root):
    path = root / 'data' / 'headers.json'
    source = json.loads(path.read_bytes())
    groups = c.defaultdict(c.Counter)
    spans = []
    for key, (shard, start, size, dtype, dims) in source.items():
        if not key.startswith(('embed.', 'head.', 'layers.', 'mtp.', 'norm.')):
            continue
        spans.append((shard, start, start+size))
        name = re.sub(r'\.\d+\.', '.*.', key)
        if name.endswith(('.suh', '.svh', '.mul1')):
            continue
        groups[name][size, dtype, tuple(dims)] += 1
    spans.sort()
    assert all(a[0]!=b[0] or a[2]<=b[1] for a,b in zip(spans,spans[1:]))
    print('M headers.json:',len(spans),'text tensors, no overlapping source extents (content equality not tested).')
    print('M source matrix families >=100 kB (trellises before TP; not LPDDR traffic)')
    for name in sorted(groups):
        layouts = sorted(groups[name].items())
        if max(s for (s, _, _), n in layouts) < 100_000:
            continue
        if len(layouts) > 1:
            print(name, ' '.join(f'{size}x{n}' for (size, _, _), n in layouts))
        else:
            (size, dtype, dims), n = layouts[0]
            print(f'{name} {n}x{size} B {dtype} {dims}')
    return source


def ledger(root):
    flags(root)
    h = inventory(root)
    cfg = json.loads((root / 'data/weights/config.json').read_text())['text_config']
    v = cfg['vocab_size'] // 2
    assert v == 64640 and cfg['hidden_size'] == 5120 and cfg['num_hidden_layers'] == 40
    head = h['head.trellis'][2] // 2
    assert head == v * 5120 * 6 // 8
    mp = sum(a[2] for k, a in h.items() if k.endswith('.main_proj.trellis'))
    print('\nC decimal MB per rank, one read of each matrix per launch, NOT DRAM counters.')
    costs = {}
    for part, layers, experts in [('layers', 40, 384), ('mtp', 3, 128)]:
        print('---', part, '---')
        totals, widths = c.Counter(), c.Counter()
        budget = c.defaultdict(list)
        table = c.defaultdict(list)
        for l in range(layers):
            block = f'{part}.{l}.'

            def b(name):
                return h.get(block + name, (None, 0, 0))[2]

            def tre(name):
                return b(name + '.trellis')

            def expert(label):
                return tuple(tre(f'ffn.{label}.w{i}') // 2 for i in [1, 3, 2])

            qa, kv = (tre('attn.' + key) for key in ['wq_a', 'wkv'])
            qb, ob = (tre('attn.' + key) // 2 for key in ['wq_b', 'wo_b'])
            oa = sum(tre(f'attn.wo_a.slice.{i}') for i in range(4))
            assert oa == sum(tre(f'attn.wo_a.slice.{i}') for i in range(4, 8))
            router, fn = b('ffn.gate.weight'), b('hc_attn_fn') // 2
            assert fn == b('hc_ffn_fn') // 2 == 983040
            share = expert('shared_experts')
            routed = [expert('experts.' + str(i)) for i in range(experts)]
            widths.update(routed)
            comp = b('attn.compressor.wkv.weight') + b('attn.compressor.wgate.weight')
            qi = tre('attn.indexer.wq_b')
            weights = dict(qa=qa, kv=kv, qb=qb, oa=oa, ob=ob, router=router, mixers=fn * 2,
                           shared_gu=sum(share[:2]), shared_d=share[2], comp=comp, ix_q=qi,
                           ix_k=b('attn.indexer.wk.weight'), ix_w=b('attn.indexer.weights_proj.weight'),
                           engram=b('engram.wkv.weight') // 2)
            assert min(qa, kv, qb, oa, ob, router, *share) > 0
            totals.update(weights)
            totals['U_gu'] += sum(a + z for a, z, _ in routed) / experts
            totals['U_d'] += sum(j for _, _, j in routed) / experts
            for key, x in weights.items():
                if x:
                    table[key].append(x)
            # F2: all 16 stripes of each shared matrix fit, even after the gate and FP32 bias.
            assert share[0] == share[1] and share[0] // 16 <= ((11*MiB-router)//32)//16*16
            budget['F'].append(min(11*MiB, router + experts*4 + sum(share[:2])))
            budget['O'].append(min(16*MiB, oa + ob + 2*(4*(4096+1024) + 4096+5120)))
            if l:
                xscales = 2*(5120 + 1280 + 5120 + 512 + 1280 + 16384 + (1280 + 4096 if qi else 0))
                budget['X'].append(min(16*MiB, qa + kv + qb + comp + qi + xscales))
        budget['H'].append(min(16*MiB, head + 2*(5120 + v)))
        totals['head'] = head
        print('    matrix         MB/site x count -> total MB')
        for name, val in totals.items():
            items = c.Counter(table[name])
            s = ' + '.join(f'{m/MB:.6f} x {n}' for m, n in sorted(items.items()))
            if val:
                print(f'    {name:10s} {s} -> {val/MB:.6f}')
        print('    counts by routed (gate,up,down) bytes:', sorted(widths.items()))
        fixed = sum(x for k, x in totals.items() if not k.startswith('U_'))
        unit = totals['U_gu'] + totals['U_d']
        print(f'    fixed={fixed/MB:.6f} MB; uniform ID unit={unit/MB:.6f} MB per mean U across these layers')
        print('    C nominal prefetch by site, incl. dense scales/bias, not additional compulsory bytes:')
        for k in ('O', 'F', 'X', 'H'):
            print('   ', k, dict(c.Counter(budget[k])), 'total MB %.6f' % (sum(budget[k])/MB))
        pf = sum(map(sum, budget.values()))
        print('    PF total %.6f MB' % (pf/MB))
        costs[part] = fixed, unit, pf, totals
        if part == 'layers':
            print('    R  feasible U       min..max MB at avg ID width    G U if k=5 uniform/no inter-row correlation')
            for r in range(1, 5):
                u = experts * (1 - (1-5/experts)**r)
                print(f'    {r}     3..{6*r:2d}        {(fixed+unit*3)/MB:8.2f}..{(fixed+unit*6*r)/MB:8.2f}'
                      f'                   {u:5.2f} -> {(fixed+unit*u)/MB:8.2f} MB')
    fixed, unit, pf, t = costs['layers']
    df, du, dp, dt = costs['mtp']
    ing = mp + dt['kv']
    w2 = v*256 + ceil(v/32)*8
    print('C MTP ingest main_proj %.6f MB, 3 wkv %.6f MB (also in pass), total %.6f MB' %
          (mp/MB, dt['kv']/MB, ing/MB))
    print('C W2 per step %.6f MB (Q %.6f + scales %.6f); W1 512 unique bytes/step/slot' %
          (w2/MB, v*256/MB, ceil(v/32)*8/MB))
    print('C W1 requests %.6f MB (one 512 B row x %d CTAs/step), W2 scale requests %d B (scalar lanes)' %
          (v//8*512/MB, v//8, v*32))
    for w in [3, 5]:
        print('C W%d draft, one slot, J=W, W2 fully warm after first to always cold' % w)
        for u in [3, 2*w, 3*w]:
            print('    G U=%d -> %.4f to %.4f MB/rank incl ingest, W2, both wkv applications' %
                  (u, (df + ing + du*u + w2)/MB, (df + ing + du*u + w*w2)/MB))
    print('C su+sv side terms per live MoE id %d B, 1 head %.4f MB, 1 target layer dense %.4f MB (no ix)' %
          (2*3*(5120+1152), 2*(5120+v)/MB, 2*(5120+1280+5120+512+1280+16384+4*(4096+1024)+4096+5120)/MB))
    print('C one W3 draft at U=6; G target U -> C unique matrix + W2 first/last bounds (before PF reloads, attention, scales)')
    for u in [10,13,16]:
        low = (fixed + u*unit + df + ing + du*6 + w2)/MB
        print('   ',u,'%.3f..%.3f MB (%.3f..%.3f ms at 231 GB/s)' %
              (low, low+2*w2/MB, low/GBPS, (low+2*w2/MB)/GBPS))
    print('C 3.6 ms = %.1f MB = %.3f fewer target expert IDs/layer at mean widths' %
          (3.6*GBPS,3.6*GBPS*MB/unit))
    print('C PF bytes if all sites active %.4f MB. G reload fractions -> MB and ideal ms saved, not all removable.' % ((pf+dp)/MB))
    for frac in [0, .01, .05, .1, .2]:
        print('   %4.0f%% %8.3f MB %6.3f ms' % (frac*100, (pf+dp)*frac/MB, (pf+dp)*frac/MB/GBPS))
    print('C L2 24 MiB; if reserving the reported maximum 18 MiB for reuse across one gap: %.4f ms peak credit' %
          (18*MiB/MB/GBPS))


if __name__ == '__main__':
    ledger(Path(sys.argv[1]))
