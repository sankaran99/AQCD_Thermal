import numpy as np, itertools, re
C=np.array([450.,550,700]);B=np.array([5.35,5.9,6.4]);M=np.array([.25,.2,.2])
f0=lambda r:.78+.32*r-.1*r*r
def york(r):
    h=lambda x:.03999642+.250943*x+.7067059*x*x
    return r/(h(r)/h(1.))
class Pl:
    def __init__(s,C=C,B=B,M=M,beta=(.012,)*3,u=1,v=1,f=None,pump=None,fan=None):
        s.C,s.B,s.M,s.b,s.u,s.v,s.pump,s.fan=map(lambda x:x,(np.array(C,float),np.array(B,float),np.array(M,float),np.array(beta),u,v,pump,fan)); s.f=f or [f0]*3
    def unit(s,i,Q,T):
        r=Q/s.C[i]; cop=s.B[i]*s.f[i](r)*np.clip(1-s.b[i]*(T-20),.8,1.1)
        if s.pump is None: return Q/cop+.008*s.u*s.C[i]+.006*s.v*Q
        return Q/cop+.0187669*s.pump*s.C[i]+.0105*s.fan*s.C[i]*r**3
    def P(s,A,q,T): return sum(s.unit(i,x,T) for i,x in zip(A,q))
    def feas(s,A,Q): A=list(A); return (s.M[A]*s.C[A]).sum()-1e-7<=Q<=s.C[A].sum()+1e-7
    def prefix(s,order,Q,T):
        for k in range(1,4):
            for st in range(1):
                A=list(order[:k])
                if s.feas(A,Q):
                    q=Q*s.C[A]/s.C[A].sum(); return tuple(sorted(A)),s.P(A,q,T)
        # lead below its min: first feasible single
        for i in order:
            if s.feas([i],Q): return (i,),s.P([i],[Q],T)
        return None,np.nan
    def grid(s,Q,T,st=.025):
        best=(None,np.inf)
        for k in (1,2,3):
            for A in itertools.combinations(range(3),k):
                if not s.feas(A,Q): continue
                rs=[np.arange(s.M[i],1+1e-9,st)*s.C[i] for i in A[:-1]]
                if k==1: cand=[np.array([Q])]
                else:
                    g=np.meshgrid(*rs,indexing='ij'); g=[x.ravel() for x in g]; last=Q-sum(g); j=A[-1]
                    ok=(last>=s.M[j]*s.C[j]-1e-7)&(last<=s.C[j]+1e-7); cand=[x[ok] for x in g]+[last[ok]]
                    if not ok.any(): continue
                p=s.P(A,cand,T); p=np.atleast_1d(p); m=p.min()
                if m<best[1]-1e-9: best=(A,m)
        return best
    def vert(s,Q,T,subs=None):
        best=(None,np.inf)
        for A in (subs or [a for k in (1,2,3) for a in itertools.combinations(range(3),k)]):
            if not s.feas(A,Q): continue
            for j in A:
                o=[i for i in A if i!=j]
                for bd in itertools.product((0,1),repeat=len(o)):
                    q={i:(s.C[i] if h else s.M[i]*s.C[i]) for i,h in zip(o,bd)}; q[j]=Q-sum(q.values())
                    if not (s.M[j]*s.C[j]-1e-7<=q[j]<=s.C[j]+1e-7): continue
                    p=s.P(A,[q[i] for i in A],T)
                    if p<best[1]-1e-9: best=(A,p)
        return best
PTS=[(Q,T) for T in range(14,29,2) for Q in range(150,1001,50)]
def summ(p,fn):
    e=np.argsort(-p.B,kind='stable'); 
    a=np.array([p.prefix([0,1,2],Q,T)[1] for Q,T in PTS]); d=np.array([p.prefix(list(e),Q,T)[1] for Q,T in PTS])
    r=[fn(Q,T) for Q,T in PTS]; o=np.array([x[1] for x in r]); q=np.array([x[0] for x in PTS],float)
    I=lambda P:np.mean(1000*P/q)
    return dict(asc=I(a),desc=I(d),opt=I(o),sa=100*(1-I(o)/I(a)),sd=100*(1-I(o)/I(d)),sp=100*np.mean(1-o/a),cop=(np.mean(q/a),np.mean(q/d),np.mean(q/o)),sets=[x[0] for x in r],a=a,d=d,o=o,I=I)
if __name__=='__main__':
    sh=lambda s:{k:np.round(s[k],3) for k in ('asc','desc','opt','sa','sd','sp','cop')}
    p=Pl(); g=summ(p,p.grid); print('T10',sh(g)); ix=PTS.index((1000,28)); print(g['a'][ix],g['d'][ix],g['o'][ix],100*(1-g['o'][ix]/g['a'][ix]))
    for st in (.05,.01): print(st,sh(summ(p,lambda Q,T:p.grid(Q,T,st))))
    c=summ(p,p.vert); print('cont',sh(c))
    print('A3'); 
    for u,v in ((.5,1),(2,1),(1,.5),(1,2)): q=Pl(u=u,v=v); print(u,v,sh(summ(q,q.grid)))
    print('T14')
    for n,q in dict(half=Pl(u=.5,v=.5),dbl=Pl(u=2,v=2),mr=Pl(M=[.3,.25,.21]),eq=Pl(B=[5.9]*3),rev=Pl(B=[6.4,5.9,5.35]),cap=Pl(C=[500,600,600]),sl=Pl(beta=(.006,.012,.018))).items():
        s=summ(q,q.vert); print(n,round(s['sa'],2),round(s['sd'],2))
    q=Pl(f=[york]*3); s=summ(q,q.grid); print('york',s['sa'],s['sd'])
    # library
    t=open('../data/E.mo').read()
    recs=re.findall(r'record (\w+)\s*=?.*?end \1;|record (\w+) =\s*(.*?)annotation',t,re.S)
    R=[]
    for m in re.finditer(r'record (\w+)\s*(.*?)(?=\n  record |\Z)',t,re.S):
        s=m.group(2); g1=lambda k:re.search(k+r'\s*=\s*(-?[\d.eE+-]+)',s); e=re.search(r'EIRFunPLR\s*=\s*\{([^}]*)\}',s)
        if not e or not g1('QEva_flow_nominal'): continue
        R.append((m.group(1),abs(float(g1('QEva_flow_nominal').group(1)))/1e3,float(g1('COP_nominal').group(1)),float(g1('PLRMin(?!Unl)').group(1)),[float(x) for x in e.group(1).split(',')],float(g1('PLRMax').group(1))))
    print(len(R)); cop=[r[2] for r in R]; mn=[r[3] for r in R]; print(min(cop),max(cop),min(mn),max(mn))
    P=lambda c,x:np.polyval(c[::-1],x); hl=[.5*P(r[4],1)/P(r[4],.5) for r in R]; print(np.percentile(hl,[25,50,75]))
    sel=[min(R,key=lambda r:abs(r[1]-c)) for c in C]; print([(r[:4],r[5],.5*P(r[4],1)/P(r[4],.5)) for r in sel])
    fs=[(lambda c:(lambda r:r*P(c,1)/P(c,r)))(r[4]) for r in sel]
    for nm,kw in (('Ass',{}),('Cat',dict(C=[r[1] for r in sel],B=[r[2] for r in sel],M=[r[3] for r in sel],f=fs))):
        base=None
        for pu,fa in ((1,1),(.5,1),(2,1),(1,.5),(1,2)):
            q=Pl(pump=pu,fan=fa,**kw)
            if nm=='Cat':
                e=np.argsort(q.B)
                oa=[q.prefix(list(e),Q,T)[1] for Q,T in PTS]
            s=summ(q,q.grid); base=base or s['sets']
            sa=s['sa'] if nm=='Ass' else 100*(1-s['opt']/s['I'](np.array(oa)))
            print(nm,pu,fa,round(s['opt'],2),round(sa,2),round(s['sd'],2),sum(a!=b for a,b in zip(base,s['sets'])))
