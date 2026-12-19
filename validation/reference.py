"""Independent path oracle. Only Python standard library; no production geometry imports."""
from math import hypot
from itertools import chain


def frame(dx,dy):
    length=hypot(dx,dy)
    assert length>0
    c,s=dx/length,dy/length
    def rotate(ring):
        return [(c*x+s*y,c*y-s*x) for x,y in ring]
    return length,rotate


def pairs(p):
    return zip(p,p[1:]+p[:1])


def cells(rings,d=0):
    """Yield (initial, added) trapezoids of an even-odd polygon under horizontal motion."""
    ys=sorted({y for ring in rings for x,y in ring})
    segments=[(a,b) for ring in rings for a,b in pairs(ring) if a[1]!=b[1]]
    def cell(l,r,y,z):
        return [(l[0],y),(r[0],y),(r[1],z),(l[1],z)]
    for y,z in zip(ys,ys[1:]):
        if z-y<1e-11: continue
        mid=(y+z)/2
        spans=[]
        for (u,v),(w,h) in segments:
            if min(v,h)<mid<max(v,h):
                f=(w-u)/(h-v)
                spans.append((u+(y-v)*f,u+(z-v)*f))
        spans.sort(key=sum)
        assert len(spans)%2==0
        for i in range(0,len(spans),2):
            l,r=spans[i:i+2]
            yield False,cell(l,r,y,z)
            if not d: continue
            # At height h the new interval is (right, min(right+d, next_left)).
            right=(r[0]+d,r[1]+d)
            if i+2==len(spans):
                yield True,cell(r,right,y,z)
                continue
            nxt=spans[i+2]
            a,b=right[0]-nxt[0],right[1]-nxt[1]
            cap=tuple(map(min,right,nxt))
            if a*b<0:
                t=a/(a-b)
                yy=y+t*(z-y)
                xx=r[0]+t*(r[1]-r[0])
                yield True,cell((r[0],xx),(cap[0],xx+d),y,yy)
                yield True,cell((xx,r[1]),(xx+d,cap[1]),yy,z)
            else:
                yield True,cell(r,cap,y,z)


def gap(p,q):
    """Signed separation on convex separating axes. Negative implies interior overlap."""
    result=-float("inf")
    for (x,y),(u,v) in chain(pairs(p),pairs(q)):
        a,b=y-v,u-x
        h=hypot(a,b)
        if h<1e-11: continue
        p1=[a*i+b*j for i,j in p]
        q1=[a*i+b*j for i,j in q]
        result=max(result,(min(q1)-max(p1))/h,(min(p1)-max(q1))/h)
    return result


def point_distance(xy,ab):
    (x,y),((a,b),(u,v))=xy,ab
    dx,dy=u-a,v-b
    t=max(0,min(1,((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy or 1)))
    return hypot(x-a-t*dx,y-b-t*dy)


def distance(p,line):
    if gap(p,line)<=0: return 0.
    return min(min(point_distance(v,line) for v in p),
               min(point_distance(v,e) for v in line for e in pairs(p)))


def bbox(p):
    x,y=zip(*p)
    return min(x),min(y),max(x),max(y)


def apart(a,b,r):
    return a[0]>b[2]+r or b[0]>a[2]+r or a[1]>b[3]+r or b[1]>a[3]+r


def evidence(move,scene):
    dx,dy=move['dx'],move['dy']
    d,rot=frame(dx,dy)
    outline=move['poly']
    whole=bbox(outline+[(x+dx,y+dy) for x,y in outline])
    traps=list(cells([rot(r) for r in [outline,*move['holes']]],d))
    starts=[p for added,p in traps if not added]
    added=[p for flag,p in traps if flag]
    ends=[[(x+d,y) for x,y in p] for p in starts]
    boxes=[[(bbox(p),p) for p in group] for group in (starts,added,ends)]
    out=[]
    for o in scene['roads']+scene['waters']:
        water=o.get('kind')=='polygon'
        radius=0 if water else o['width']/2
        pad=0 if water else .5
        lim=radius+pad+1e-5
        if apart(whole,bbox(o['line']),lim):continue
        line=rot(o['line'])
        if water:
            parts=[p for _,p in cells([line,*map(rot,o['holes'])])]
        else:
            parts=[[a,b] for a,b in zip(line,line[1:]) if a!=b]
        obstacles=[(bbox(p),p) for p in parts]
        def clearance(group):
            values=((gap(p,q) if water else distance(p,q)-radius)
                    for bb,p in group for bq,q in obstacles if not apart(bb,bq,lim))
            return min(values,default=None)
        vals=list(map(clearance,boxes))
        if any(v is not None and v<=pad+1e-5 for v in vals):
            out.append(dict(fid=o['fid'],pad=pad,initial=vals[0],added=vals[1],end=vals[2]))
    return out


def classify(obs,eps=1e-8):
    flags=set()
    for e in obs:
        a,n,b=[float('inf') if e[k] is None else e[k] for k in ('initial','added','end')]
        if a>eps and b>eps and n < -eps: flags.add('through')
        if n < -eps: flags.add('new')
        if b < -eps: flags.add('end')
        if min(n,b)<e['pad']-eps: flags.add('margin')
        if abs(min(n,b)-e['pad'])<=eps: flags.add('touch')
        if a< -eps: flags.add('initial')
    label=next((k for k in ('through','new','end','margin','touch') if k in flags),'clear')
    return label,sorted(flags)


def test():
    def box(a,b,c,d):return [(a,b),(c,b),(c,d),(a,d)]
    def check(x,dx=10,holes=None,w=1):
        m=dict(poly=box(0,0,4,6),holes=holes or [],dx=dx,dy=0)
        s=dict(roads=[dict(fid='r',width=w,line=[(x,2),(x,3)])],waters=[])
        return classify(evidence(m,s))[0]
    assert check(7)=='through'
    assert check(-.1)=='clear'
    assert check(3.8)=='new'
    assert check(2,1)=='end'
    assert check(14.6)=='margin'
    assert check(15)=='touch'
    assert check(16)=='clear'
    assert check(2,.1,[box(.2,.2,3.8,5.8)])=='clear'
    m=dict(poly=box(0,0,4,6),holes=[],dx=10,dy=0)
    s=dict(roads=[],waters=[dict(fid='w',kind='polygon',line=box(5,1,6,4),holes=[])])
    assert classify(evidence(m,s))[0]=='through'
    s["waters"][0].update(line=box(-5,-5,20,20),holes=[box(-1,-1,16,8)])
    assert classify(evidence(m,s))[0]=='clear'
    print('PASS reference analytic cases')


if __name__=='__main__':test()
