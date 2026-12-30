"""Operand-level checks on real slices. Does not emulate CUDA kernels, attention or a sampler."""

from pathlib import Path
import sys

import numpy as np


def windows(words, offsets):
    # Big-endian windows starting at bit offsets 22 (even lanes) or 6 (odd) for the 6-bit trellis.
    w = np.pad(words.astype(np.uint64), ((0,0),(0,0),(0,1)))
    states = []
    for i in range(8):
        pos = offsets + 6*i
        q = pos//32
        p = pos%32
        pair = (w[:,np.arange(32),q] << 32) | w[:,np.arange(32),q+1]
        states.append(((pair >> (48 - p).astype(np.uint64)) & 65535).astype(np.uint16))
    return np.stack(states,axis=-1)


def compare_tiles(src):
    # exl3_decode.cuh lane_start(12), linear.cu load_step. Every lane reads 3 words in the reference.
    l = np.arange(32)
    start = 48*l + 6 - 16
    idx = (start[:,None]//32 + np.arange(3))%48
    offsets = start % 32
    ref = windows(src[:,idx],offsets)
    # Reorder each 48-word tile into a full warp's and a half warp's contiguous load.
    A = src[:, 3*(l//2) + 2*(l%2)]
    B = src[:, 3*np.arange(16)+1]
    cross = B[:,l//2]
    new = np.stack([np.where(l%2, cross, A[:, (l-1)%32]), A,
                    np.where(l%2, np.uint32(0), cross)],axis=-1)
    test = windows(new,offsets)
    assert np.array_equal(ref,test)
    new[:,0,0] ^= np.uint32(1)
    assert not np.array_equal(ref,windows(new,offsets)), 'planted failure not detected'
    return ref.size, [len(set(q//8)) for q in idx.T]


def head(s):
    raw = np.fromfile(s/'head.trellis.bin',dtype='<u4')
    tiles = raw[:len(raw)//48*48].reshape(-1,48)
    n = 0
    for i in range(0,len(tiles),1024):
        m,sectors = compare_tiles(tiles[i:i+1024])
        n += m
    print('M head.trellis.bin: %d complete 192-B tiles, %d identical 16-bit windows; planted wrap error detected.' %
          (len(tiles),n))
    print('C ideal aligned 32-B sectors/warp, each u32 load counted separately:', sectors, '-> [4, 2].')
    nt = 64640*5120//256
    print('C per head, 1..4 rows, %d tiles: scalar lane request %.4f -> %.4f MB' %
          (nt,nt*32*3*4/1e6,nt*192/1e6))
    print('C sector request %.4f -> %.4f MB, two heads delta %.4f MB. No DRAM savings assumed.' %
          (nt*sum(sectors)*32/1e6,nt*192/1e6,2*nt*(sum(sectors)*32-192)/1e6))


def bf(x):
    u = x.astype(np.float32).view(np.uint32)
    return ((u + 0x7fff + ((u>>16)&1)) & np.uint32(0xffff0000)).view(np.float32)


def project(x,w):
    # Ordered FP32 sums: a 128-input FMA chain per stream/block followed by 160 ordered additions.
    # The normal BF16*BF16 products in this test fit in fp32 exactly.
    p = np.zeros((x.shape[0],w.shape[0],160),np.float32)
    for col in range(128):
        p += x[:,None,:,col]*w[None,:,:,col]
    return p


def finish(p):
    return np.add.accumulate(p,axis=-1,dtype=np.float32)[:,:,-1]


def mhc(s):
    rng = np.random.default_rng(912)
    n = permuted = reordered = 0
    files = sorted(s.glob('layers.*.hc_*_fn.bin'))
    print('M/C mHC, %d weight slices + generated BF16 inputs; r=1..4. Projection only.' % len(files))
    for f in files:
        w = bf(np.fromfile(f,'<f4').reshape(24,160,128))
        for r in range(1,5):
            x = bf(rng.normal(size=(r,160,128)))
            p = project(x,w)
            ref = finish(p)
            # All 160 chains of each output owned by one rank: no FP combining at the receiver.
            test = np.concatenate([finish(project(x,w[:8])),finish(project(x,w[8:]))],axis=1)
            bad = finish(p[:,:,:80])+finish(p[:,:,80:])
            n += ref.size
            permuted += np.sum(ref.view('u4')!=test.view('u4'))
            reordered += np.sum(ref.view('u4')!=bad.view('u4'))
    assert not permuted and reordered
    print('  split by mixer kind, differences %d/%d; split by stream halves then add %d/%d' %
          (permuted,n,reordered,n))
    for sites in [80,86]:
        avg = sites*12*20480*2/1e6
        slow = sites*8*20480*2/1e6
        print('  C %d sites -> mean per-rank %.5f MB; per-site heavier rank %.5f MB, %.4f ms @231' %
              (sites,avg,slow,slow/231))
    print('  C 80 sites, R=4: 64 B trailer per row per rank (pad small side), %.4f MB/rank over the wire.' %
          (80*4*64/1e6))
    print('  C maximum new uncovered time per site before losing slower-rank saving: %.3f us' %
          (8*20480*2/231000))
    print('  C R=4 message size %d -> %d B per rank. G extra us/site -> C slower rank saving ms/80 sites:' %
          (4*5120*2,4*(5120*2+64)))
    print(' ',[(us,round(26.2144/231-.08*us,4)) for us in (0,.5,1,1.5,2)])
    print('  C half MTP main_proj saves %.4f MB (%.4f ms), payload %d B per rank at R4.' %
          (39.3216/2,39.3216/2/231,2560*2*4))


def xshape(nb):
    # block.zig:509, for D=5120, target, K2=10.
    sk = 1
    while nb*sk < 28 and sk < 8:
        sk *= 2
    pw = 320//(sk*8)
    assert pw>=8 and pw%2==0 and sk*8*pw==320
    return sk,8,pw


def fold(parts,nb):
    # Generated float32 terms, not tensor-core arithmetic. Look for counterexamples to replanning.
    def ordered(x):
        return np.add.accumulate(x,axis=-1,dtype=np.float32)[...,-1]
    sk,wk,pw=xshape(nb)
    return ordered(ordered(ordered(parts.reshape(*parts.shape[:-1],sk,wk,pw))))


def wkv():
    print('C non-index X: 10 QA + 4 KV strips -> 10 + 2. (SK, WK, K-steps/warp)',xshape(14),'->',xshape(12))
    rng=np.random.default_rng(1516)
    replanned=wrong_layout=total=0
    for r in range(1,5):
        parts=rng.normal(size=(r,512,320)).astype('f4')
        ref=fold(parts,14)
        assert np.array_equal(ref,np.concatenate([fold(p,14) for p in np.split(parts,2,axis=1)],axis=1))
        replanned+=np.sum(fold(parts,12).view('u4')!=ref.view('u4'))
        # Ordered BF16 post-transform outputs; rank-major gather then the original row-major norm/store input.
        bits=(bf(rng.normal(size=(r,512))).view('u4')>>16).astype('u2')
        wire=np.stack(np.split(bits,2,axis=1))
        assert np.array_equal(wire.transpose(1,0,2).reshape(r,512),bits)
        wrong_layout+=np.sum(wire.reshape(r,512)!=bits)
        total+=ref.size
    print('  M random FP32 pre-Hadamard partials R=1..4: unchanged split 0/%d; replan changes %d/%d.'%
          (total,replanned,total))
    print('  M random post-transform BF16 wire round-trip 0/%d; misreading rank-major as row-major %d/%d.'%
          (total,wrong_layout,total))
    print('  C R=4: %d B/rank on the wire. Q-B stream %.2f us. Saved bytes/site 819200, budget %.3f us.' %
          (4*256*2,13107200/231000,819200/231000))
    print('  C avoid L0 + 8 indexers: 31 sites, %.4f MB. G uncovered us/site -> C net ms after transfer:' %
          (31*.8192))
    print(' ',[(us,round(31*(.8192/231-us/1e3),4)) for us in (0,1,2,4,8)])


def layouts(d):
    head(d/'data/weights')
    mhc(d/'data/weights')
    wkv()


if __name__ == '__main__':
    layouts(Path(sys.argv[1]))
