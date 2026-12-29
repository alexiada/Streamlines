"""Checks and videos for sph_solver_3d_sphere_time_dependent. Everything in the axes of grad_u."""
import base64, html, json
import numpy as np

COLOURS=['#2a78d6','#e0592a','#159a6c','#8a5cd6','#c99700','#d6336c']

def inside(r,X):
    """Distance from the centre as a fraction of the sphere: 1 on the surface."""
    return np.linalg.norm(X,axis=-1)*2/r['D']

def free_fraction(r):
    """Radius of the free region (inside the band) as a fraction of the sphere: 1 - 2k/D."""
    return 1-2*r.get('k',0.)/r['D']

def free(r,X):
    """True for particles in the free region (not in the band)."""
    return inside(r,X)<free_fraction(r)

def rate_history(r):
    """Strength of the target flow found in the calculated one, for every saved frame (free region only)."""
    out=[]
    for X,V in zip(r['X'],r['V']):
        i=free(r,X);E=X[i].astype(np.float64)@r['grad_u'].T;out.append((V[i]*E).sum()/(E**2).sum())
    return np.array(out)

def steady_start(r,tolerance=.02):
    """First frame after which the smoothed strength stays within tolerance of its final value."""
    q=rate_history(r);w=max(1,len(q)//20);m=np.convolve(q,np.ones(w)/w,'valid')
    out=np.flatnonzero(np.abs(m-q[3*len(q)//4:].mean())>tolerance)
    k=int(out[-1])+w if len(out) else 1
    if k>2*len(q)//3:
        k=2*len(q)//3;print('WARNING: steady state not reached or too short. Run for more steps.')
    return k

def gradient_by_box(r,k,blocks=5):
    """Velocity gradient inside growing centred spheres, from frame k on.

    Least-squares fit of v = v0 + G x to all particles in the sphere. The steady period is
    split into blocks: returns sphere sizes, mean G and its standard error.
    """
    size=np.arange(2,11)/10;size=size[size<=free_fraction(r)+1e-9];G=np.empty((blocks,len(size),3,3))
    for b,f in enumerate(np.array_split(np.arange(k,len(r['X'])),blocks)):
        X=r['X'][f].reshape(-1,3).astype(np.float64);V=r['V'][f].reshape(-1,3).astype(np.float64);d=inside(r,X)
        for i,z in enumerate(size):
            x,v=X[d<=z],V[d<=z];x=x-x.mean(0);v=v-v.mean(0);G[b,i]=np.linalg.solve(x.T@x,x.T@v).T
    return size,G.mean(0),G.std(0,ddof=1)/np.sqrt(blocks)

def check(r):
    """Strength in time, velocity of every particle at the end, and average density variation.

    Free region only: particles in the band (velocity imposed) are left out, and shown in light colour.
    """
    import matplotlib.pyplot as plt
    k=steady_start(r);t=r['t'];q=rate_history(r);e=r['rho'][k:][free(r,r['X'][k:])];e=e[np.isfinite(e)]/r['rho0']-1;ff=free_fraction(r)
    print(f'Steady state from time {t[k]:.3g} to {t[-1]:.3g}. Free region: central sphere {ff:.2f} D (band of {r.get("k",0.):.3g} around it):\n  flow strength / target    = {q[k:].mean():.3f}\n  average density variation = {100*np.sqrt((e**2).mean()):.2f}%')
    fig,ax=plt.subplots(1,4,figsize=(17,4),layout='constrained')
    ax[0].axvspan(t[k],t[-1],color='#e9edf1',label='Steady state');ax[0].plot(t,q,color=COLOURS[0]);ax[0].axhline(1,color='#555',ls='--',lw=1)
    ax[0].set(xlabel='Time',ylabel='Flow strength / target',title='Strength of the flow',ylim=(0,max(1.1,np.nanmax(q)*1.05)));ax[0].legend(loc='lower right')
    X=r['X'][-1].astype(np.float64);i=free(r,X);E=X@r['grad_u'].T;V=r['V'][-1];b=np.abs(E).max()*1.15
    for d,a in enumerate(ax[1:]):
        a.plot([-b,b],[-b,b],color='#555',ls='--',lw=1);a.scatter(E[~i,d],V[~i,d],s=2,color='#c9d6e6',label='band');a.scatter(E[i,d],V[i,d],s=2,color=COLOURS[0],alpha=.3,label='free')
        if d==0:a.legend(loc='upper left')
        a.set(xlabel='Target',ylabel='Calculated',title='UVW'[d]+' of every particle at the end',aspect='equal',xlim=(-b,b),ylim=(-b,b))
    plt.show()

def check_gradient(r):
    """Steady-state velocity gradient in growing spheres inside the free region, against grad_u."""
    import matplotlib.pyplot as plt;ff=free_fraction(r)
    k=steady_start(r);size,G,E=gradient_by_box(r,k);goal=r['grad_u'];top=np.abs(goal).max()
    error=100*np.linalg.norm(G-goal,axis=(1,2))/np.linalg.norm(goal)
    print(f"Steady period time {r['t'][k]:.3g} to {r['t'][-1]:.3g}. Divided by {top:.4g}. Free region: central sphere {ff:.2f} D\n")
    show=sorted(set(np.linspace(0,len(size)-1,3).round().astype(int)))
    names=['target']+[f'sphere {size[i]:.1f} D' for i in show];M=[goal]+[G[i] for i in show]
    print('   '.join(f'{n:^23s}' for n in names))
    for d in range(3):print('   '.join(' '.join(f'{v/top+0.:7.3f}' for v in m[d]) for m in M))
    print('   '.join([' '*23]+[f"{'error %.1f%%'%error[i]:^23s}" for i in show]))
    fig,ax=plt.subplots(1,3,figsize=(15,4),layout='constrained');n=0
    for i in range(3):
        for j in range(3):
            a=ax[0] if i==j else ax[1];c=COLOURS[i] if i==j else COLOURS[n%6];n+=i!=j
            a.axhline(goal[i,j]/top,color=c,ls='--',lw=1);a.errorbar(size,G[:,i,j]/top,E[:,i,j]/top,color=c,marker='o',ms=4,capsize=3,label='d'+'uvw'[i]+'/d'+'xyz'[j])
    for a,t in zip(ax,('Diagonal terms','Off-diagonal terms')):a.set(title=t+' (dashed: target)',ylabel=f'Gradient / {top:.4g}',ylim=(-1.25,1.25));a.legend(ncol=2,fontsize=8)
    ax[2].plot(size,error,'o-',color=COLOURS[0]);ax[2].set(title='Error of the whole gradient',ylabel='|G − target| / |target| (%)',ylim=(0,None))
    for a in ax:a.axvspan(ff,1.05,color='#eef1f4');a.set(xlabel='Sphere size / D (1 = full sphere)',xlim=(0,1.05))
    plt.show()

def mean_velocity(r,k,cells=12):
    """Velocity of the simulation averaged in time from frame k on: a function of position.

    The velocities are averaged in small cells. At every node of a grid a plane is fitted to the
    surrounding cells. Between the nodes the velocity is interpolated. The target is not used.
    """
    half=r['D']/2;X=r['X'][k:].reshape(-1,3).astype(np.float64)/half;V=r['V'][k:].reshape(-1,3).astype(np.float64)
    q=(np.linalg.norm(X,axis=-1)<=1);X,V=X[q],V[q];key=np.zeros(len(X),int)
    for d in range(3):key=key*cells+np.clip(((X[:,d]+1)/2*cells).astype(int),0,cells-1)
    total=lambda f:np.stack([np.bincount(key,weights=f[:,d],minlength=cells**3) for d in range(3)],-1)
    count=np.bincount(key,minlength=cells**3);i=count>0;C=total(X)[i]/count[i,None];U=total(V)[i]/count[i,None];count=count[i]
    g=np.linspace(-1,1,cells+1);nodes=np.stack(np.meshgrid(*[g]*3,indexing='ij'),-1).reshape(-1,3);F=np.zeros((len(nodes),3))
    for n,x in enumerate(nodes):
        d=C-x;e=(d**2).sum(1)*(cells/2)**2;w=count*np.exp(-(e-e.min())/1.5);A=np.c_[np.ones(len(d)),d]
        F[n]=np.linalg.lstsq((A.T*w)@A,(A.T*w)@U,rcond=1e-9)[0][0]
    F=F.reshape(*[cells+1]*3,3)
    def velocity(x):
        y=np.clip((x/half+1)/2*cells,0,cells-1e-9);j=y.astype(int);f=y-j;out=0
        for corner in np.ndindex(*[2]*3):
            c=np.array(corner);out=out+np.prod(np.where(c,f,1-f),axis=1)[:,None]*F[tuple((j+c).T)]
        return out
    return velocity

def trace(velocity,start,outside,step):
    """Streamlines from the starting points, in steps of equal length, until they leave or close."""
    x=start.copy();lines=[[p] for p in x];alive=np.ones(len(x),bool)
    unit=lambda v:v/np.maximum(np.linalg.norm(v,axis=1),1e-30)[:,None]
    for n in range(1200):
        u=unit(velocity(x));y=x+step*unit(velocity(x+.5*step*u))
        for i in np.flatnonzero(alive):lines[i].append(y[i])
        alive&=~outside(y)&~((n>20)&(np.linalg.norm(y-start,axis=1)<step));x=np.where(alive[:,None],y,x)
        if not alive.any():break
    return [np.array(l) for l in lines]

def streamlines(r):
    """Streamlines from the same points: real (solid grey) and of the simulation in steady state (dotted black)."""
    import matplotlib.pyplot as plt
    half=r['D']/2;L=r['grad_u']
    i=np.arange(70)+.5;z=1-2*i/70;f=i*np.pi*(1+5**.5);s=np.sqrt(1-z*z);p=np.stack([s*np.cos(f),s*np.sin(f),z],-1)   # evenly spread directions
    n=p
    flux=(p@L.T*n).sum(1);start=p[flux<-.08*np.abs(L).max()]*.999*half                        # where the fluid enters
    exact=lambda x:x@L.T;outside=lambda X:np.linalg.norm(X,axis=-1)>half
    t=np.linspace(0,2*np.pi,100);o=0*t;E=[np.stack(q,-1) for q in ((np.cos(t),np.sin(t),o),(np.cos(t),o,np.sin(t)),(o,np.cos(t),np.sin(t)))]
    fig=plt.figure(figsize=(8,8),layout='constrained');a=fig.add_subplot(projection='3d');a.view_init(22,-58);a.grid(False)
    for velocity,style,arrow in ((exact,dict(color='#a9a9a9',lw=1.6,label='Real'),False),(mean_velocity(r,steady_start(r)),dict(color='k',lw=1.1,ls=':',label='Simulation'),True)):
        for q in trace(velocity,start,outside,half/50):
            a.plot(*q.T,**style);style.pop('label',None);m=len(q)//2
            if arrow and len(q)>4:
                d=q[m+1]-q[m-1];d*=.07*half/np.linalg.norm(d);a.quiver(*(q[m]-d),*d,color='k',lw=.9,arrow_length_ratio=1)
    for q in E:a.plot(*(q*half).T,color='#777',lw=.8);a.plot(*(q*half*free_fraction(r)).T,color='#aaa',lw=.7,ls='--')
    w=np.max([np.abs(q*half).max() for q in E]);a.set(title='Streamlines',xlabel='x',ylabel='y',zlabel='z',xlim=(-w,w),ylim=(-w,w),zlim=(-w,w));a.set_box_aspect((1,1,1))
    fig.legend(loc='outside lower center',ncol=2,frameon=False)
    plt.show()

def passages(r,ids):
    """For each particle: [frame it leaves, frame it is back, exit point, entry point], on the surface of the sphere."""
    X=r['X'][:,ids].astype(np.float64);V=r['V'][:,ids].astype(np.float64);dt=r['t'][1]-r['t'][0];out=[]
    def surface(x,v):
        s=np.linspace(0,4*dt,400)[:,None];p=x+s*v;o=np.flatnonzero(inside(r,p)>=1);return p[o[0] if len(o) else -1]
    for i in range(len(ids)):
        x,v=X[:,i],V[:,i];home=inside(r,x)<1;list_=[];last=0 if home[0] else None
        for f in range(1,len(x)):
            if not home[f]:continue
            moved=last==f-1 and np.linalg.norm(x[f]-x[f-1]-.5*dt*(v[f]+v[f-1]))>.2*r['D']
            if last is not None and (moved or last<f-1):list_.append([last,f,surface(x[last],v[last]),surface(x[f],-v[f])])
            last=f
        if last is not None and last<len(x)-1:list_.append([last,len(x)+99,surface(x[last],v[last]),None])
        out.append(list_)
    return out

def pick_tracers(r,count=6):
    """Particles that leave and come back, spend most of the time in the sphere, and start far from each other."""
    home=inside(r,r['X'])<1;P=r['X'][0];start=np.flatnonzero(inside(r,P)<.9)
    some=np.random.default_rng(1).choice(start,min(400,len(start)),replace=False)
    back=np.array([sum(q[3] is not None for q in p) for p in passages(r,some)]);stay=home[:,some].mean(0)
    ok=some[(back>=1)&(back<=5)&(stay>.6)]
    if len(ok)<count:ok=some
    chosen=[0]
    while len(chosen)<min(count,len(ok)):
        d=np.min([np.linalg.norm(P[ok]-P[ok[c]],axis=1) for c in chosen],axis=0);chosen.append(int(np.argmax(d)))
    return ok[chosen]

_PAGE="""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Particles</title></head>
<body style="margin:0;background:#fff;color:#222;font:14px sans-serif"><div style="width:640px;padding:8px">
<canvas id="c" width="1280" height="1200" style="width:640px;height:600px;display:block;cursor:grab;touch-action:none"></canvas>
<div style="display:flex;gap:10px;align-items:center;margin-top:6px"><button id="b" style="width:64px">Pause</button>
<input id="s" type="range" min="0" max="@LAST@" value="0" aria-label="Time" style="flex:1"><span id="t" style="width:80px;text-align:right"></span>
<label><input id="l" type="checkbox" checked> Show exit and entry</label></div><div style="color:#666;margin-top:4px">Drag to turn. Circles joined by a dashed line: where the particle leaves the sphere and where it enters again.</div></div>
<script>
const raw=atob("@DATA@"),u=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)u[i]=raw.charCodeAt(i);
const P=new Int16Array(u.buffer),IN=atob("@IN@"),T=@TIME@,N=@N@,M=@M@,C=@COL@,E=@JUMP@,Q=@CORNERS@,g=c.getContext("2d");
let k=0,on=true,last=0,A=-.6,B=.35,drag=null;const Z=@ZOOM@;
const pr=(x,y,z)=>{const a=Math.cos(A)*x-Math.sin(A)*y,d=Math.sin(A)*x+Math.cos(A)*y;return [640+Z*a,600-Z*(Math.cos(B)*z+Math.sin(B)*d),Math.cos(B)*d-Math.sin(B)*z]};
const at=(f,i)=>{const o=3*(f*N+i);return pr(P[o]/30000,P[o+1]/30000,P[o+2]/30000)},isin=(f,i)=>IN.charCodeAt(f*N+i)==49;
function line(a,b){g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke()}
function draw(){g.clearRect(0,0,1280,1200);
const IB=@INNER@*30000,band=(f,i)=>{const o=3*(f*N+i);return Math.hypot(P[o],P[o+1],P[o+2])>IB};
for(let i=M;i<N;i++)if(isin(k,i)){const p=at(k,i),b=band(k,i);g.fillStyle=p[2]>0?(b?"#eef0f2":"#dfe3e7"):(b?"#d9dde1":"#b4bbc2");g.beginPath();g.arc(p[0],p[1],4,0,7);g.fill()}
g.strokeStyle="#777";g.lineWidth=2;for(const w of Q)for(let i=1;i<w.length;i++)line(pr(...w[i-1]),pr(...w[i]));g.strokeStyle="#333";g.beginPath();g.arc(640,600,Z*@RAD@,0,7);g.stroke();
g.font="26px sans-serif";g.fillStyle="#222";g.lineWidth=3;[[1,0,0,"x"],[0,1,0,"y"],[0,0,1,"z"]].forEach(e=>{const o=pr(0,0,0),p=pr(e[0]*.3,e[1]*.3,e[2]*.3),dx=110-o[0],dy=1080-o[1];line([o[0]+dx,o[1]+dy],[p[0]+dx,p[1]+dy]);g.fillText(e[3],p[0]+dx+8,p[1]+dy)});
for(let i=0;i<M;i++){g.strokeStyle=g.fillStyle=C[i];let a=0;for(const e of E[i])if(e[1]<=k)a=e[1];
 for(let f=a+1;f<=k;f++)if(isin(f-1,i)&&isin(f,i)){g.globalAlpha=Math.max(.25,1-(k-f)/25);g.lineWidth=5;line(at(f-1,i),at(f,i))}
 if(l.checked)for(const e of E[i])if(k>=e[0]&&k<e[1]+8&&e[3]){g.globalAlpha=k<e[1]?1:1-(k-e[1])/9;g.lineWidth=3;const p=pr(...e[2]),q=pr(...e[3]);
  g.setLineDash([12,9]);line(p,q);g.setLineDash([]);for(const c of [p,q]){g.beginPath();g.arc(c[0],c[1],15,0,7);g.stroke()}}
 g.globalAlpha=1;if(isin(k,i)){const p=at(k,i);g.beginPath();g.arc(p[0],p[1],13,0,7);g.fill();g.lineWidth=4;g.strokeStyle="#fff";g.stroke()}}
s.value=k;t.textContent="time "+T[k].toPrecision(3)}
function tick(n){if(on&&n-last>=1000/@FPS@){last=n;k=(k+1)%T.length;draw()}requestAnimationFrame(tick)}
b.onclick=()=>{on=!on;b.textContent=on?"Pause":"Play"};s.oninput=()=>{k=+s.value;on=false;b.textContent="Play";draw()};l.onchange=draw;
c.onpointerdown=e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointerup=()=>drag=null;
c.onpointermove=e=>{if(drag){A+=(e.clientX-drag[0])*.008;B=Math.max(-1.5,Math.min(1.5,B+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw()}};
draw();requestAnimationFrame(tick);
</script></body></html>"""

def video(r,tracers=None,background=4000,fps=20,filename=None):
    """A few coloured particles in the sphere, with their path since they entered (grey: others, lighter in the band).

    Only the sphere is shown. While a particle is outside (before it re-enters), it is not drawn.
    """
    from IPython.display import HTML
    ids=pick_tracers(r) if tracers is None else np.asarray(tracers);M=len(ids);n=r['X'].shape[1];events=passages(r,ids)
    ids=np.concatenate([ids,np.random.default_rng(0).choice(n,min(background,n),replace=False)])
    X=r['X'][:,ids];Y=X;half=r['D']/2;size=float(max(np.abs(Y).max(),half*1.8));point=lambda p:None if p is None else (p/size).round(4).tolist()
    t=np.linspace(0,2*np.pi,49);o=0*t
    corner=np.array([np.stack(q,-1) for q in ((np.cos(t),np.sin(t),o),(np.cos(t),o,np.sin(t)),(o,np.cos(t),np.sin(t)))])*half/size   # three circles
    data=np.clip(np.rint(Y/size*30000),-32767,32767).astype('<i2').tobytes();flags=(48+(inside(r,X)<=1).astype(np.uint8)).tobytes()
    page=_PAGE
    for key,value in dict(LAST=len(X)-1,N=len(ids),M=M,FPS=fps,INNER=free_fraction(r)*half/size,ZOOM=round(560/(half/size)),RAD=round(half/size,4),COL=json.dumps([COLOURS[q%6] for q in range(M)]),
                          JUMP=json.dumps([[[int(a),int(b),point(p),point(q)] for a,b,p,q in e] for e in events]),CORNERS=json.dumps(corner.round(4).tolist()),
                          TIME=json.dumps([float(f'{q:.5g}') for q in r['t']]),IN=base64.b64encode(flags).decode(),DATA=base64.b64encode(data).decode()).items():
        page=page.replace(f'@{key}@',str(value))
    if filename:
        with open(filename,'w',encoding='utf-8') as f:f.write(page)
    return HTML(f'<iframe srcdoc="{html.escape(page)}" width="670" height="690" style="border:0"></iframe>')

_FRAMES="""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Images</title></head>
<body style="margin:0;background:#fff;color:#222;font:14px sans-serif"><div style="width:640px;padding:8px">
<canvas id="c" width="1280" height="1200" style="width:640px;height:600px;display:block;cursor:grab;touch-action:none"></canvas>
<div style="display:flex;gap:10px;align-items:center;margin-top:6px"><button id="b" style="width:64px">Pause</button>
<input id="s" type="range" min="0" max="@LAST@" value="0" aria-label="Time" style="flex:1"><span id="t" style="width:80px;text-align:right"></span></div>
<div style="color:#666;margin-top:4px">Drag to turn.</div></div>
<script>
const dec=s=>{const r=atob(s),u=new Uint8Array(r.length);for(let i=0;i<r.length;i++)u[i]=r.charCodeAt(i);return new Int16Array(u.buffer)};
const P=dec("@DATA@"),Q=dec("@IMG@"),T=@TIME@,N=@N@,M=@M@,K=@COUNT@,CO=@CORNERS@,g=c.getContext("2d");
let k=0,on=true,last=0,A=-.6,B=.35,drag=null;const Z=@ZOOM@;
const pr=(x,y,z)=>{const a=Math.cos(A)*x-Math.sin(A)*y,d=Math.sin(A)*x+Math.cos(A)*y;return [640+Z*a,600-Z*(Math.cos(B)*z+Math.sin(B)*d),Math.cos(B)*d-Math.sin(B)*z]};
function line(a,b){g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.stroke()}
const IB=@INNER@*30000;
function dots(S,o,cnt,near,far,real){const pts=[];for(let i=0;i<cnt;i++){const j=3*(o+i),p=pr(S[j]/30000,S[j+1]/30000,S[j+2]/30000);p.push(real&&Math.hypot(S[j],S[j+1],S[j+2])>IB);pts.push(p)}
 pts.sort((a,b)=>b[2]-a[2]);for(const p of pts){g.fillStyle=p[3]?(p[2]>0?"#eceef0":"#d6dade"):(p[2]>0?far:near);g.beginPath();g.arc(p[0],p[1],@R@,0,7);g.fill()}}
function draw(){g.clearRect(0,0,1280,1200);
dots(P,k*N,N,"#a9b0b7","#d4d9de",true);dots(Q,k*M,K[k],"@NEAR@","@FAR@",false);
g.strokeStyle="#777";g.lineWidth=2;for(const w of CO)for(let i=1;i<w.length;i++)line(pr(...w[i-1]),pr(...w[i]));g.strokeStyle="#333";g.lineWidth=2.5;g.beginPath();g.arc(640,600,Z*@RAD@,0,7);g.stroke();
g.font="26px sans-serif";g.fillStyle="#222";g.lineWidth=3;[[1,0,0,"x"],[0,1,0,"y"],[0,0,1,"z"]].forEach(e=>{const o=pr(0,0,0),p=pr(e[0]*.3,e[1]*.3,e[2]*.3),dx=110-o[0],dy=1080-o[1];line([o[0]+dx,o[1]+dy],[p[0]+dx,p[1]+dy]);g.fillText(e[3],p[0]+dx+8,p[1]+dy)});
g.fillText("@LABEL@",40,50);s.value=k;t.textContent="time "+T[k].toPrecision(3)}
function tick(n){if(on&&n-last>=1000/@FPS@){last=n;k=(k+1)%T.length;draw()}requestAnimationFrame(tick)}
b.onclick=()=>{on=!on;b.textContent=on?"Pause":"Play"};s.oninput=()=>{k=+s.value;on=false;b.textContent="Play";draw()};
c.onpointerdown=e=>{drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointerup=()=>drag=null;
c.onpointermove=e=>{if(drag){A+=(e.clientX-drag[0])*.008;B=Math.max(-1.5,Math.min(1.5,B+(e.clientY-drag[1])*.008));drag=[e.clientX,e.clientY];draw()}};
draw();requestAnimationFrame(tick);
</script></body></html>"""

def frames_video(r,which='past',background=4000,fps=20,filename=None):
    """Real particles in grey (a sample of 'background', lighter in the band) and one frame of images around the sphere.

    which = 'past'   : images of particles near the exit, moved back along their streamline
                       (light green, outside the surface where the fluid enters)
    which = 'future' : images of particles near the entry, moved forward along their streamline
                       (light blue, outside the surface where the fluid leaves)
    """
    from IPython.display import HTML
    k={'past':0,'future':1}[which];X=r['X'];G=r['G'];K=r['kind'];n=r['images'];F=len(X)
    ids=np.random.default_rng(0).choice(X.shape[1],min(background,X.shape[1]),replace=False);X=X[:,ids]
    count=[int((K[f,:n[f]]==k).sum()) for f in range(F)];M=max(max(count),1)
    I=np.zeros((F,M,3),np.float32)
    for f in range(F):I[f,:count[f]]=G[f,:n[f]][K[f,:n[f]]==k]
    half=r['D']/2;size=float(max(np.abs(X).max(),np.abs(I).max(),half*1.4))
    enc=lambda A:base64.b64encode(np.clip(np.rint(A/size*30000),-32767,32767).astype('<i2').tobytes()).decode()
    t=np.linspace(0,2*np.pi,49);o=0*t
    corner=np.array([np.stack(q,-1) for q in ((np.cos(t),np.sin(t),o),(np.cos(t),o,np.sin(t)),(o,np.cos(t),np.sin(t)))])*half/size   # three circles
    page=_FRAMES
    for key,value in dict(LAST=F-1,N=X.shape[1],M=M,FPS=fps,ZOOM=560,R=4,RAD=round(half/size,4),INNER=free_fraction(r)*half/size,
                          NEAR={'past':'#5fb85f','future':'#5d9de0'}[which],FAR={'past':'#b5e2b5','future':'#b7d6f5'}[which],
                          LABEL={'past':'past images','future':'future images'}[which],CORNERS=json.dumps(corner.round(4).tolist()),
                          COUNT=json.dumps(count),TIME=json.dumps([float(f'{q:.5g}') for q in r['t']]),DATA=enc(X),IMG=enc(I)).items():
        page=page.replace(f'@{key}@',str(value))
    if filename:
        with open(filename,'w',encoding='utf-8') as f:f.write(page)
    return HTML(f'<iframe srcdoc="{html.escape(page)}" width="670" height="690" style="border:0"></iframe>')

# ================================================================ measures for comparison with the literature
# Werdelmann et al. (2021), J. Comput. Phys. 444, 110562: Eqs. 61 to 64 and Fig. 25, applied to v = L x.
# Every setting is passed from the notebook; nothing here has a default.

def _inner(r):return r['D']/2-r.get('k',0.)

def _grid(r,spacing):
    """Equidistant grid through the centre, points in the free region; and their distance from the edge of the band."""
    m=int(_inner(r)/spacing);z=np.arange(-m,m+1)*spacing;G=np.stack(np.meshgrid(z,z,z,indexing='ij'),-1).reshape(-1,3)
    d=_inner(r)-np.linalg.norm(G,axis=1);return G[d>0],d[d>0]

def _surface(r,points):
    """Midpoints, outward normals and areas of the sphere cut into 'points' rings (polar angle) x 2 'points' pieces."""
    R=r['D']/2;th=np.pi*(np.arange(points)+.5)/points;ph=np.pi*(np.arange(2*points)+.5)/points;T,P=[q.ravel() for q in np.meshgrid(th,ph)]
    n=np.stack([np.sin(T)*np.cos(P),np.sin(T)*np.sin(P),np.cos(T)],-1)
    return R*n,n,R*R*np.sin(T)*(np.pi/points)**2

def _kernel(q):
    """Wendland C2 shape (its constant cancels in the Shepard filter)."""
    t=np.clip(1-.5*q,0,None);return t**4*(2*q+1)

def _exact_pressure(r,X):
    """p = p0 - (rho0/2) x^T L^2 x (L^2 symmetric), with p0 = 0. Only differences matter."""
    L2=r['grad_u']@r['grad_u'];return -.5*r['rho0']*np.einsum('...i,ij,...j->...',X,L2,X)

def _speed_scale(r):
    """u_ref: largest exact speed in the free region (the analogue of their inflow velocity u0):
    largest singular value of L times the radius of the free region."""
    return np.linalg.norm(r['grad_u'],2)*_inner(r)

def _interpolate(r,G,frames):
    """Shepard filter, as in Werdelmann: phi(x) = sum_j phi_j W(x - x_j) / sum_j W(x - x_j), every saved frame.
    Pressure from the equation of state of the solver, p = c0^2 (rho - rho0). Returns V (frames, points, d), p (frames, points)."""
    from scipy.spatial import cKDTree
    h=r['h'];c2=r['c0']**2;Vs=[];Ps=[]
    for f in frames:
        X=r['X'][f].astype(np.float64);tree=cKDTree(X)
        kmax=max(int(tree.query_ball_point(G,2*h,return_length=True).max()),1)
        d,i=tree.query(G,k=kmax,distance_upper_bound=2*h);d=d.reshape(len(G),-1);i=i.reshape(len(G),-1)
        ok=np.isfinite(d);i=np.where(ok,i,0);w=np.where(ok,_kernel(np.where(ok,d,0)/h),0.);s=w.sum(1)
        p=c2*(r['rho'][f].astype(np.float64)-r['rho0'])
        Vs.append((w[...,None]*r['V'][f][i].astype(np.float64)).sum(1)/s[:,None]);Ps.append((w*p[i]).sum(1)/s)
    return np.array(Vs),np.array(Ps)

def grid_fields(r,spacing):
    """Velocity and pressure interpolated on a fixed equidistant grid (step 'spacing') covering the free
    region, at every saved frame of the steady state."""
    k=steady_start(r);G,d=_grid(r,spacing);V,P=_interpolate(r,G,range(k,len(r['X'])))
    return dict(G=G,d=d,V=V,P=P,k=k,spacing=spacing)

def _binned(d,y,bins):
    e=np.linspace(0,d.max()+1e-12,bins+1);i=np.clip(np.digitize(d,e)-1,0,bins-1);c=np.bincount(i,minlength=bins)
    m=np.bincount(i,weights=y,minlength=bins)/np.maximum(c,1);return (.5*(e[1:]+e[:-1]))[c>0],m[c>0]

def field_errors(r,g,bins):
    """Eq. 61: L2 error of the time-averaged velocity and pressure on the grid, against the exact solution.

    Velocity: sqrt(mean |v_avg - L x|^2) / range of the exact speed on the grid.
    Pressure: the mean is removed from both (p0 is arbitrary); sqrt(mean (p_avg - p_exact)^2) / range of the
    exact pressure on the grid. In simple shear the exact pressure is uniform (range 0): then rho0 u_ref^2 is used.
    """
    import matplotlib.pyplot as plt
    G=g['G'];Ve=G@r['grad_u'].T;Pe=_exact_pressure(r,G);Pe=Pe-Pe.mean()
    Vm=g['V'].mean(0);Pm=g['P'].mean(0);Pm=Pm-Pm.mean();sp=np.linalg.norm(Ve,axis=1);u=_speed_scale(r)
    rv=sp.max()-sp.min();rp=Pe.max()-Pe.min();pscale,pname=(rp,'range of the exact pressure') if rp>1e-9*r['rho0']*u*u else (r['rho0']*u*u,'rho0 u_ref^2 (exact pressure uniform)')
    ev=np.linalg.norm(Vm-Ve,axis=1);ep=np.abs(Pm-Pe)
    Ev=np.sqrt((ev**2).mean())/rv;Ep=np.sqrt((ep**2).mean())/pscale
    print(f"Eq. 61, time average over {len(g['V'])} frames, {len(G)} grid points (step {g['spacing']:.3g}) in the free region:")
    print(f'  velocity error = {100*Ev:.2f}%   (divided by the range of the exact speed, {rv:.4g})')
    print(f'  pressure error = {100*Ep:.2f}%   (divided by the {pname}, {pscale:.4g})')
    print('  Werdelmann: about 1% (pressure, 1D duct; velocity profile, 2D Poiseuille)')
    fig,ax=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for a,e,s,t in ((ax[0],ev/rv,'velocity','|v_avg − v_exact| / range'),(ax[1],ep/pscale,'pressure','|p_avg − p_exact| / scale')):
        a.scatter(g['d']/r['h'],100*e,s=6,color='#c9d6e6');x,y=_binned(g['d'],e,bins);a.plot(x/r['h'],100*y,'o-',color=COLOURS[0],label='average')
        a.set(xlabel='Distance from the edge of the band / h',ylabel=t+' (%)',title='Error of the time-averaged '+s,ylim=(0,None));a.legend()
    plt.show()
    return dict(velocity=Ev,pressure=Ep)

def fluctuations(r,g,bins):
    """Eq. 62: rms in time of (phi - phi_avg) at each grid point, in the scaled units of Werdelmann (Eq. 57):
    velocity / u_ref, pressure / (rho0 c0^2) (their p+ = p gamma / (rho0 c0^2); here the equation of state is
    linear, gamma = 1). Shown against the distance from the edge of the band."""
    import matplotlib.pyplot as plt
    u=_speed_scale(r);ps=r['rho0']*r['c0']**2
    fv=np.sqrt(((g['V']-g['V'].mean(0))**2).sum(-1).mean(0))/u;fp=np.sqrt(((g['P']-g['P'].mean(0))**2).mean(0))/ps
    print(f"Eq. 62, {len(g['V'])} frames: velocity fluctuation {100*fv.mean():.3f}% on average, {100*fv.max():.3f}% at most;"
          f" pressure {100*fp.mean():.4f}% on average, {100*fp.max():.4f}% at most")
    print('  Werdelmann: below 0.01% (1D duct), about 0.1% (2D Poiseuille), largest near the boundary')
    fig,ax=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
    for a,e,t in ((ax[0],fv,'velocity / u_ref'),(ax[1],fp,'pressure / (ρ0 c0²)')):
        a.scatter(g['d']/r['h'],100*e,s=6,color='#c9d6e6');x,y=_binned(g['d'],e,bins);a.plot(x/r['h'],100*y,'o-',color=COLOURS[0],label='average')
        a.set(xlabel='Distance from the edge of the band / h',ylabel='rms in time (%)',title='Fluctuation of the '+t,ylim=(0,None));a.legend()
    plt.show()
    return dict(velocity=fv,pressure=fp)

def mass_flux(r,points):
    """Eqs. 63-64 and the Poiseuille mass flow: mass entering per unit time.

    Simulation: particles re-entered x particle mass, per unit time, over the steady state.
    Exact: rho0 times the integral of the inflow, -(L x).n where it is positive, over the boundary
    ('points' per side for the quadrature). The imbalance between mass in and mass out is zero by
    construction (every particle that leaves enters again), so it is not shown.
    """
    import matplotlib.pyplot as plt
    k=steady_start(r);t=r['t'];C=r['crossed'].astype(np.float64)*r['m'];X,Nn,W=_surface(r,points)
    Q=r['rho0']*(W*np.clip(-((X@r['grad_u'].T)*Nn).sum(1),0,None)).sum()
    if Q<=0:print('No fluid crosses the boundary (rigid rotation in a circle or sphere): nothing to compare.');return None
    q=(C[-1]-C[k])/(t[-1]-t[k])
    print(f'Mass entering per unit time, steady state (time {t[k]:.3g} to {t[-1]:.3g}): simulation {q:.5g}, exact {Q:.5g}, difference {100*(q/Q-1):+.2f}%')
    print('  Werdelmann (2D Poiseuille): about 1% from the analytical mass flow')
    fig,a=plt.subplots(figsize=(5.5,3.6),layout='constrained')
    a.plot(t,C-C[k],color=COLOURS[0],label='simulation');a.plot(t[k:],Q*(t[k:]-t[k]),'--',color='#555',label='exact')
    a.axvspan(t[k],t[-1],color='#e9edf1');a.set(xlabel='Time',ylabel='Mass entered since the steady state',title='Mass through the boundary');a.legend()
    plt.show()
    return dict(simulation=q,exact=Q)

def profile(r,component,axis,points):
    """Fig. 25: time-averaged velocity component ('u', 'v' or 'w') along the 'axis' line ('x', 'y' or 'z')
    through the centre, across the free region, against the exact one. Max deviation / u_ref."""
    import matplotlib.pyplot as plt
    dim=r['X'].shape[-1];c='uvw'.index(component);a='xyz'.index(axis);s=np.linspace(-_inner(r),_inner(r),points)*(1-1e-9)
    G=np.zeros((points,dim));G[:,a]=s;k=steady_start(r);V,_=_interpolate(r,G,range(k,len(r['X'])));v=V.mean(0)[:,c]
    e=(G@r['grad_u'].T)[:,c];u=_speed_scale(r);dev=np.abs(v-e).max()/u
    print(f'Profile of {component} along {axis}: largest deviation {100*dev:.2f}% of u_ref = {u:.4g}  (Werdelmann, 2D Poiseuille: about 1%)')
    fig,ax=plt.subplots(figsize=(5.5,3.6),layout='constrained')
    ax.plot(s,e,color='#a9a9a9',lw=2,label='exact');ax.plot(s,v,'o',ms=3,color=COLOURS[0],label='simulation, time average')
    ax.set(xlabel=axis,ylabel=component,title=f'{component} along the {axis} axis (free region)');ax.legend()
    plt.show()
    return dev

def boundary_cost(r):
    """Time spent in each part of the run (the solver must run with timing = True)."""
    T=r.get('timing')
    if not T:print('No timing: run the solver with timing = True.');return None
    tot=sum(T.values());b=np.mean([(~free(r,X)).mean() for X in r['X']])
    print(f'Run time measured: {tot:.1f} s')
    for name,s in T.items():print(f'  {100*s/tot:5.1f}%  {s:8.2f} s  {name}')
    print(f'Particles in the band: {100*b:.1f}% on average. Their forces are not computed.')
    print('  Tafuni et al. (2018): buffer treatment about 13% of the run time')
    return {name:s/tot for name,s in T.items()}

def compare(r,*,grid_spacing,bins,profile_line,profile_points,quadrature_points):
    """All the measures above, in order. profile_line = (component, axis), for example ('u', 'y')."""
    g=grid_fields(r,grid_spacing)
    out=dict(errors=field_errors(r,g,bins),fluctuations=fluctuations(r,g,bins),flux=mass_flux(r,quadrature_points),
             profile=profile(r,*profile_line,profile_points),cost=boundary_cost(r))
    return out

# ================================================================ time-dependent flow, L(t) = f(t) L0
# The functions above that average over a steady state are not meant for these runs.
# Every setting is passed from the notebook; nothing here has a default.

_STYLE={'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#898781','axes.grid':True,'grid.color':'#e1e0d9',
        'grid.linewidth':.6,'axes.axisbelow':True,'legend.frameon':False,'lines.linewidth':1.8,'axes.titlesize':9,'axes.titlelocation':'left'}
_EXACT=dict(color='#b4b2aa',lw=4,label='exact')
_RUNS=(dict(color='#eb6834',label='boundary band only'),dict(color='#2a78d6',label='boundary band and force'))

def velocity_error(r,spacing):
    """e_v at every saved frame: rms over a grid in the core of |v - L(t) x|, divided by the largest exact
    speed in the core over the whole run. The velocity is interpolated as in the other measures, without time average."""
    G,_=_grid(r,spacing);V,_=_interpolate(r,G,range(len(r['X'])));E=r['f'][:,None,None]*(G@r['grad_u'].T)
    return np.sqrt(((V-E)**2).sum(-1).mean(1))/(_speed_scale(r)*r['f'].max())

def follow(r):
    """Velocity in the core at every saved frame, as a multiple of L0 x: the exact flow gives f(t).
    Its size and delay come from a least-squares fit of size*(f(t) - delay*f'(t)), that is size*f(t - delay) for a small delay."""
    q=rate_history(r);(a,b),*_=np.linalg.lstsq(np.stack([r['f'],-r['df']],1),q,rcond=None);return q,a,b/a

def _table(rows):
    print(f"{'':12s}{'':26s}{'size':>8s}{'delay':>10s}{'mean e_v':>11s}{'largest e_v':>13s}")
    for name,style,(q,a,d),e in rows:print(f"{name:12s}{style['label']:26s}{a:8.3f}{d+0.:10.4f}{100*e.mean():10.2f}%{100*e.max():12.2f}%")

def _save(fig,filename,dpi):
    if filename:fig.savefig(filename,dpi=dpi)

def compare_force(name,band_only,with_force,*,grid_spacing,profile_line,profile_points,profile_times,filename,dpi):
    """One flow, without and with the force: velocity in the core and e_v in time, and velocity profiles.

    profile_line = (component, axis), for example ('u', 'y'): line through the centre, across the core.
    profile_times: instants of the profiles (the nearest saved frames are used). No time average.
    """
    import matplotlib.pyplot as plt
    runs=(band_only,with_force);c='uvw'.index(profile_line[0]);a='xyz'.index(profile_line[1]);m=len(profile_times)
    F=[follow(r) for r in runs];E=[velocity_error(r,grid_spacing) for r in runs];_table([(name,s,q,e) for s,q,e in zip(_RUNS,F,E)])
    with plt.rc_context(_STYLE):
        fig=plt.figure(figsize=(8,5),layout='constrained');top,low=fig.subfigures(2,1);t=band_only['t']
        p,b=top.subplots(1,2);p.plot(t,band_only['f'],**_EXACT)
        for r,s,q,e in zip(runs,_RUNS,F,E):p.plot(r['t'],q[0],**s);b.plot(r['t'],100*e,**s)
        p.set(title='(a) Velocity in the core / largest exact velocity',xlabel='Time',ylim=(0,None),xlim=(t[0],t[-1]));b.set(title='(b) Velocity error $e_v$ (%)',xlabel='Time',ylim=(0,None),xlim=(t[0],t[-1]))
        w=np.linspace(-_inner(band_only),_inner(band_only),profile_points)*(1-1e-9);X=np.zeros((profile_points,3));X[:,a]=w
        for i,(z,time) in enumerate(zip(low.subplots(1,m,sharey=True,squeeze=False)[0],profile_times)):
            k=int(np.abs(t-time).argmin());z.plot(w,band_only['f'][k]*(X@band_only['grad_u'].T)[:,c],**_EXACT)
            for r,s in zip(runs,_RUNS):z.plot(w,_interpolate(r,X,[k])[0][0,:,c],**s)
            z.set(title=f'({"cdefgh"[i]}) t = {t[k]:.2g}',xlabel=profile_line[1])
            if not i:z.set_ylabel(profile_line[0])
        low.legend(*p.get_legend_handles_labels(),loc='outside lower center',ncol=3);_save(fig,filename,dpi);plt.show()

def compare_flows(flows,*,grid_spacing,filename,dpi):
    """All the flows together. flows = {name: (run without force, run with force)}."""
    import matplotlib.pyplot as plt
    rows=[]
    with plt.rc_context(_STYLE):
        fig,ax=plt.subplots(2,len(flows),figsize=(8,4.4),sharex=True,sharey='row',layout='constrained',squeeze=False)
        for i,(name,runs) in enumerate(flows.items()):
            ax[0,i].plot(runs[0]['t'],runs[0]['f'],**_EXACT)
            for r,s in zip(runs,_RUNS):
                q=follow(r);e=velocity_error(r,grid_spacing);rows.append((name,s,q,e));ax[0,i].plot(r['t'],q[0],**s);ax[1,i].plot(r['t'],100*e,**s)
            ax[0,i].set_title(f'({"abcdefgh"[i]}) {name}');ax[1,i].set_title(f'({"abcdefgh"[len(flows)+i]}) {name}');ax[1,i].set(xlabel='Time',xlim=(runs[0]['t'][0],runs[0]['t'][-1]))
        ax[0,0].set(ylabel='Velocity in the core',ylim=(0,None));ax[1,0].set(ylabel='$e_v$ (%)',ylim=(0,None))
        fig.legend(*ax[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3);_save(fig,filename,dpi);plt.show()
    _table(rows)
