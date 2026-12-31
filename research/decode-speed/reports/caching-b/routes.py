"""Gates, not an engine trace. No trained activations, router biases or draft gates are available."""

from pathlib import Path
import sys

import numpy as np

from layouts import bf


def proxy(x, w):
    # Stand-in for router_gemv.cu:137. CPU BLAS, not the target accumulation order.
    lg = bf(x) @ w.T
    return np.sqrt(np.logaddexp(0.,lg))


def picks(scores, n):
    order = np.argsort(-scores,axis=-1,kind='stable')[...,:n]
    top = np.take_along_axis(scores,order,axis=-1)
    return order,top/top.sum(axis=-1,keepdims=True)


def verify(scores):
    ids,f=picks(scores,6)
    prior=f.cumsum(axis=-1)-f
    keep=(prior<.85) | (np.arange(6)<3)
    ids=np.where(keep,ids,-1)
    u=np.zeros((len(ids),4))
    for i,rows in enumerate(ids):
        seen={-1}
        for j,row in enumerate(rows):
            seen.update(row)
            u[i,j]=len(seen)-1
    return [keep.sum(axis=-1).mean(),*u.mean(axis=0)]


def substitution(scores,tol):
    # Only the drafter's last MoE; 128-way gate is a shape proxy (first 128 target experts).
    # Keep anchor and every row's first two picks. Replace unique third choices from this paid set only.
    ids,f=picks(scores,3)
    paid=np.zeros_like(scores[:,0,:],dtype=bool)
    b=np.arange(len(ids))
    for j in range(3):
        for z in range(3 if j==0 else 2):
            paid[b,ids[:,j,z]]=True
    changed=ids.copy()
    for j in (1,2):
        own=ids[:,j,2]
        pool=paid.copy()
        pool[b,ids[:,j,0]]=pool[b,ids[:,j,1]]=False
        alt=np.where(pool,scores[:,j],-np.inf).argmax(axis=-1)
        unique=(ids==own[:,None,None]).sum(axis=(1,2))==1
        mask=unique & (scores[b,j,alt]>=(1-tol)*scores[b,j,own])
        changed[mask,j,2]=alt[mask]
    def counts(v):
        return np.array([len(set(row.ravel())) for row in v])
    diff=counts(ids)-counts(changed)
    assert np.all(diff==(ids!=changed).sum(axis=(1,2)))
    assert np.array_equal(changed[:,0],ids[:,0])
    # G independent zero-mean unit-variance expert outputs: RMS of perturbation / original RMS.
    new=np.take_along_axis(scores,changed,axis=-1)
    new/=new.sum(axis=-1,keepdims=True)
    affected=ids[:,:,2]!=changed[:,:,2]
    residual=((f-new)**2).sum(axis=-1)+2*f[:,:,2]*new[:,:,2]*affected
    rms=np.sqrt(residual/(f**2).sum(axis=-1))
    return counts(ids).mean(),diff.mean(),rms[affected]


def routes(s):
    rng=np.random.default_rng(408)
    files=sorted(s.glob('layers.*.ffn.gate.weight.bin'))
    layers=[bf(np.fromfile(f,'<f2')).reshape(384,5120) for f in files]
    print('M CPU numerical proxy:',len(files),'real target gate matrices. 256 windows/layer. NO measured routes.')
    print('G i.i.d. N(0,1) features with common-component correlation rho, rounded BF16, zero router bias.')
    print('G T top6, .85 pruning min 3, score sqrt(softplus), no shared included. Mean over gates.')
    print('  rho | M k and U(R=1..4) | C marginal U2..4 and MB/rd if all unused rows cost like the last R3 row')
    x=rng.normal(size=(256,4,5120)).astype('f4')
    h=rng.normal(size=(256,1,5120)).astype('f4')
    for rho in (0,.5,.9,.99,1.):
        z=np.float32(rho**.5)*h+np.float32((1-rho)**.5)*x
        line=np.mean([verify(proxy(z,w)) for w in layers],axis=0)
        du=np.diff(line[1:])
        print('  %.2f |'%rho,' '.join('%5.2f'%v for v in line),'|',' '.join('%5.2f'%v for v in du),
              '-> %.2f MB'%(du[1]*256.57344*176/254))
    print('G D W3, independent anchor + two correlated noise rows; first 128 T outputs stand in for D.')
    print('Only last DS layer: keep top 2, switch unique 3rd to a paid ID if close in score.')
    print('  rho tol | M U before, switches/slot | C MB/ms | G RMS change on changed rows (iid expert outputs)')
    for rho in (0,.5,.9,.99,1.):
        z=x[:,:3].copy()
        z[:,1:]=np.float32(rho**.5)*h+np.float32((1-rho)**.5)*x[:,1:3]
        scores=np.concatenate([proxy(z,w[:128]) for w in layers])
        for tol in (0,.01,.05,.15):
            u,delta,rms=substitution(scores,tol)
            mb=delta*8.84736
            print('  %.2f %4.2f | %.3f %.3f | %6.3f %6.4f | %s'%
                  (rho,tol,u,delta,mb,mb/231,'n/a' if not len(rms) else '%.3f'%rms.mean()))
    print('C W1/1 one accepted token lost per start costs %.4f ms/rd. Last-layer max 2 switches %.4f ms/rd.'%
          (35.1925/573,2*8.84736/231))


if __name__ == '__main__':
    routes(Path(sys.argv[1])/'data/weights')
