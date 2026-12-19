"""Analytic rectangle oracle for rigid motion with rotations and changes of winding."""
import math,random
from reference import evidence,classify,test

def main():
    test()
    rng=random.Random(20261219)
    for i in range(1000):
        w,h,d,r=[rng.uniform(.2,10) for _ in range(4)]
        a,b=rng.uniform(-3,w+d+3),rng.uniform(-3,h+3)
        ang=rng.uniform(-math.pi,math.pi)
        c,s=math.cos(ang),math.sin(ang)
        def rot(x,y):
            return (100+c*x-s*y,300+s*x+c*y)
        rect=[rot(0,0),rot(w,0),rot(w,h),rot(0,h)]
        if i%2: rect.reverse()
        m=dict(dx=d*c,dy=d*s,poly=rect,holes=[])
        scene=dict(roads=[dict(width=2*r,line=[rot(a,b),rot(a,b+.3)],fid="r")],waters=[])
        def sep(left,right):
            return math.hypot(max(0,left-a,a-right),max(0,-b-.3,b-h))-r
        init,end,new=sep(0,w),sep(d,d+w),sep(w,w+d)
        actual=classify(evidence(m,scene))[0]
        expected=("through" if init>0 and end>0 and new<0 else "new" if new<0 else
                  "end" if end<0 else "margin" if min(new,end)<.5 else "clear")
        assert actual==expected,(i,expected,actual)
    print("PASS 1000 seeded analytic controls")

if __name__=="__main__":main()
