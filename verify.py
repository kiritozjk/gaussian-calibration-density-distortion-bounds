"""Exact fibre bound witnesses and independent LP checks. Python 3 + NumPy/SciPy."""
from fractions import Fraction as F
from itertools import product
import math
import numpy as np
from scipy.optimize import linprog
from scipy.special import ndtri

def ab(a,R):
    m=1-1/R;n=R-1
    return min(m*a,n*(1-a)),min(n*a,m*(1-a))
def gap(a,K,R):
    A,B=ab(a,R)
    return (K-1)*A*B/(K*A+B)
def witness(a,K,R,kappa,reverse):
    A,B=ab(a,R);rho=A/B
    m=1-1/R;n=R-1
    delta=min(a,1-a)*(1-kappa)/2
    height=kappa*B
    slopes=[F(0),height/(a-delta),-height/(1-delta-a)]
    margin=min(min(x+m,n-x,-rho*x+m,n+rho*x) for x in slopes)
    assert margin>0
    p=A/(A+B)
    if reverse:
        scales=[F(1),K];pi=[K*p/(K*p+1-p),(1-p)/(K*p+1-p)]
    else:
        scales=[K,F(1)];pi=[p,1-p]
    for v in [F(i,50) for i in range(1,50)]+[a]:
        r=F(0) if v<=delta or v>=1-delta else height*(v-delta)/(a-delta) if v<=a else height*(1-delta-v)/(1-delta-a)
        G=[v+r,v-rho*r]
        lo,hi=ab(v,R)
        assert all(v-lo<=g<=v+hi for g in G)
        cc=sum(q*g for q,g in zip(pi,G));tc=sum(q*s*g for q,s,g in zip(pi,scales,G))/sum(q*s for q,s in zip(pi,scales))
        assert (tc if reverse else cc)==v
        if v==a:assert (cc if reverse else tc)-a==kappa*gap(a,K,R)
    return margin
N=0
for a,K,R,k,rev in product([F(1,100),F(1,10),F(1,3),F(1,2),F(4,5),F(99,100)], [F(2),F(4),F(9),F(81)], [F(3,2),F(2),F(5)], [F(1,2),F(9,10),F(99,100)],[False,True]):
    witness(a,K,R,k,rev);N+=1
print('Exact rational constructions:',N,'; level checks:',N*50)
Nmax=0
for j,R in product([2,3,4,9,99],[F(3,2),F(2),F(3),F(10)]):
    K=F(j*j);m=1-1/R
    a=1/(1+min(F(j),R))
    expected=m*(j-1)/(j+1) if j<=R else m*(K-1)*R/((R+1)*(K+R))
    assert gap(a,K,R)==expected
    for i in range(1,1000):assert gap(F(i,1000),K,R)<=expected;Nmax+=1
print('Exact global-max grid comparisons:',Nmax)
rng=np.random.default_rng(20261201);worst=0
for _ in range(300):
    R=1+5*rng.random();K=1+50*rng.random();a=rng.uniform(.001,.999)
    p=rng.dirichlet(np.ones(8));w=rng.uniform(1,K,8);A,B=ab(a,R)
    res=linprog(-p*w/(p@w),A_eq=p[None,:],b_eq=[a],bounds=[(a-A,a+B)]*8,method='highs')
    assert res.success
    violation=-res.fun-a-gap(a,K,R);worst=max(worst,violation)
    assert violation<1e-9
print('Independent fibre LP checks: 300; maximum bound violation:',worst)
a=F(1,3);R=F(2);K=F(9);kappa=F(99,100);A,B=ab(a,R);rho=A/B;delta=min(a,1-a)*(1-kappa)/2
margin=float(witness(a,K,R,kappa,False));H=float(kappa*B);dd=float(delta);aa=float(a)
hmax=abs(ndtri(dd));hp=math.sqrt(2*math.pi)*math.exp(hmax*hmax/2)
width=2*float(K)*hp*max(1,float(rho))*H/margin+1
low=float(K)*hmax+1; L=2*low+2*width+2
for reverse in [False,True]:
    p=float(A/(A+B));s=np.array([1.,float(K)] if reverse else [float(K),1.]);pi=np.array([float(K)*p/(float(K)*p+1-p),(1-p)/(float(K)*p+1-p)] if reverse else [p,1-p])
    for _ in range(2000):
        v=rng.uniform(dd,1-dd); t=rng.uniform(low,L-low); c=np.array([1.,-float(rho)])
        assert np.all((t-s*ndtri(v)>0)&(t-s*ndtri(v)<L))
        chi=max(0,min(1,(t-low)/width,(L-low-t)/width))
        cp=1/width if t<low+width else -1/width if t>L-low-width else 0
        r=H*(v-dd)/(aa-dd) if v<=aa else H*(1-dd-v)/(1-dd-aa)
        rp=H/(aa-dd) if v<=aa else -H/(1-dd-aa)
        G=v+chi*c*r; deriv=1+chi*c*rp+cp*s*c*r*math.sqrt(2*math.pi)*math.exp(ndtri(v)**2/2)
        assert np.all(deriv>=1/float(R)-1e-10) and np.all(deriv<=float(R)+1e-10)
        assert abs((pi*s@G/(pi@s) if reverse else pi@G)-v)<1e-12
print('Gaussian CDF derivative and cancellation checks: 4000')
print('PASS')
