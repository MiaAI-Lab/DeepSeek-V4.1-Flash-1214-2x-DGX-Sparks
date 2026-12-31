"""Piece deadlines and limited LRU counterfactual. Not a GB10 simulator or a GPU timeline."""

from collections import OrderedDict
from math import ceil


CHUNK = 32768
T = round(CHUNK/150) / 1000  # us per piece, from block_prefetch.zig:207
QUANTUM = 256


def intervals(size, width):
    for off in range(0,size,width):
        yield off, min(off+width,size)


def shared(start, span, stagger):
    # F2 has bias, gate, then 16 pairs of gate/up stripes. KT=320, SK=4, 4 warps => 20 steps.
    # One step across nine column CTAs: 9 * 128 * 16 * 5 / 8 bytes. Gate and up each have 9*4 CTAs.
    k = 1 + ceil(3932160/CHUNK)
    step = 9*128*16*5//8
    for stripe in range(32):
        # G: all the gate CTAs are resident concurrently. Stagger the up CTAs in the last stress case.
        for lo,hi in intervals(20*step,CHUNK):
            last = start + (stripe%2)*stagger + ((hi-1)//step)*span/20
            yield k*T, last, hi-lo
            k += 1


def qb(start, span, slots):
    # X on non-index layers 1..39. Scales first per group, then words, with 32 KiB pieces per span.
    before = [10240,2560,10240,1024,4096000,1638400,2560,32768]
    k = sum(ceil(n/CHUNK) for n in before)
    available = (16<<20)-sum(before)
    # K2=10, 128 strips of 128 columns. WK=8, SK=1; 5 groups of 2 steps per warp.
    group = 2*16*128*5//8
    per_strip = group*5*8
    assert 128*per_strip == 13107200
    waves = ceil(128/slots)
    for lo,hi in intervals(available,CHUNK):
        last = 0
        # G: ordered CTA waves. dense3 loads groups 0,1 up front, 2..4 ahead by one group.
        for g in range(lo//group,ceil(hi/group)):
            wave = (g//40)//slots
            last = max(last, start + (wave + max(0, g%5-1)/5)*span/waves)
        yield k*T, last, hi-lo
        k += 1


def trial(title, gen, n, cases):
    pieces = list(gen(*cases[0]))
    print('C', title, 'x',n, 'pieces/site', len(pieces), 'B/site', sum(x[2] for x in pieces),
          'first..last due us %.3f..%.3f' % (pieces[0][0],pieces[-1][0]))
    print('  G start_us span_us third_param -> C MB/rd of whole pieces nominally issued after last use by >0/5/20/109 us')
    for case in cases:
        pieces = list(gen(*case))
        print('   %3d %3d %3d ->'%case, ' '.join('%7.3f'%(n*sum(b for t,d,b in pieces if t>d+gap)/1e6)
                                                  for gap in (0,5,20,109)))


def timeline(pieces, end, clock):
    # Compare identical schedules: predicate a PF off without making any subsequent PF earlier.
    events=[(clock(off),1,off,False) for off in range(0,end,QUANTUM)]
    base=0
    for t,d,b in pieces:
        assert b%QUANTUM==0
        assert abs(max(clock(off) for off in range(base,base+b,QUANTUM))-d)<1e-6
        events.extend((t,0,off,t>d+5) for off in range(base,base+b,QUANTUM))
        base+=b
    return sorted(events)


def misses(events,mib,clip):
    cache=OrderedDict()
    c=[0,0]
    cap=mib*(1<<20)//QUANTUM
    for t,demand,off,late in events:
        if clip and late:
            continue
        if off not in cache:
            c[demand]+=QUANTUM
            if len(cache)==cap:
                cache.popitem(last=False)
            cache[off]=1
        else:
            cache.move_to_end(off)
    return c


def lru():
    f=timeline(shared(45,32,0),7372800,lambda off:45+(off%230400//11520)*32/20)
    x=timeline(qb(50,60,48),13107200,
               lambda off:50+(off//102400//48+max(0,off//2560%5-1)/5)*60/3)
    print('G fully associative LRU restricted to these matrices, atomic 256 B accesses, no latency/other traffic.')
    print('G middle schedule; capacity available to THIS matrix, NOT a GB10 replacement policy. Clip leaves holes.')
    print('  MiB | C total miss reduction MB F, X | PF miss reduction; demand miss reduction | total MB, ms/rd')
    for cap in (1,2,4,6,8,12,18,24):
        total = [0,0]
        both=[]
        for stream,n in ((f,40),(x,31)):
            a=misses(stream,cap,False)
            b=misses(stream,cap,True)
            both.append(n*(sum(a)-sum(b))/1e6)
            for j in range(2):
                total[j]+=n*(a[j]-b[j])/1e6
        print('   %2d | %7.2f %7.2f | %7.2f %7.2f | %7.2f %.4f'%
              (cap,*both,*total,sum(total),sum(total)/231))


def pace():
    print('C engine offsets and due times. G consumer timing, CTA waves and reuse horizons; no measured late reads.')
    print('C 24 MiB / 231 GB/s = %.2f us (stream size comparison only, not an eviction guarantee)' %
          (24*2**20/231000))
    print('G F assumes shared ID scheduled first; third parameter is delay before up relative to gate, us.')
    trial('F shared subset', shared, 40, [(35,20,0),(45,32,0),(55,32,0),(65,48,0),(45,32,20),(85,32,0)])
    print('G X third parameter is strips per wave. Span is nominal whole Q-B duration across all waves.')
    trial('X non-index Q-B subset', qb, 31, [(40,40,48),(50,60,48),(60,60,48),(70,80,48),
                                            (50,60,96),(70,80,96),(115,60,48)])
    print('G middle case: 45/32/0 + 50/60/48. Static drop if >5 us late. Time credit only on true refetches.')
    cand = lambda chunks: sum(b for t,d,b in chunks if t > d+5)
    mb = (40*cand(shared(45,32,0))+31*cand(qb(50,60,48)))/1e6
    for rho in (0,.10,.25,.50,1):
        print('  G rho=%.2f -> C %.3f MB, %.4f ms' % (rho,rho*mb,rho*mb/231))
    lru()


if __name__ == '__main__':
    pace()
