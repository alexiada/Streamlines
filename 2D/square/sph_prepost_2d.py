"""Checks and videos for sph_solver_2d. The box is not turned: x, y are the axes of grad_u."""
import base64, html, json
import numpy as np

COLOURS=['#2a78d6','#e0592a','#159a6c','#8a5cd6','#c99700','#d6336c']

def target(r,X):
    """Target velocity at positions X."""
    return X@r['grad_u'].T

def free_fraction(r):
    """Width of the free region (inside the band) as a fraction of the box: 1 - 2k/H."""
    return 1-2*r.get('k',0.)/r['H']

def free(r,X):
    """True for particles in the free region (not in the band)."""
    return np.abs(X).max(-1)<free_fraction(r)*r['H']/2

def rate_history(r):
    """Strength of the target flow found in the calculated one, for every saved frame (free region only)."""
    X=r['X'].astype(np.float64);V=r['V'].astype(np.float64);E=target(r,X);w=free(r,X)[...,None]
    return (V*E*w).sum((1,2))/(E**2*w).sum((1,2))

def steady_start(r,tolerance=.01):
    """First frame after which the smoothed rate stays within tolerance of its final value."""
    q=rate_history(r);w=max(1,len(q)//30);m=np.convolve(q,np.ones(w)/w,'valid')
    out=np.flatnonzero(np.abs(m-q[3*len(q)//4:].mean())>tolerance)
    k=int(out[-1])+w if len(out) else 1
    if k>2*len(q)//3:
        k=2*len(q)//3;print('WARNING: steady state not reached or too short. Run for longer (time=...).')
    return k

def error_by_box(r,k,cells=20):
    """Error of the time-averaged velocity inside centred boxes, from frame k on.

    The velocity is averaged in time in small cells and compared with the target there.
    Returns the box sizes (fraction of H) and the error in % of the rms target speed in the same box.
    Only boxes inside the free region are returned.
    """
    half=r['H']/2;X=r['X'][k:].reshape(-1,2).astype(np.float64)/half;V=r['V'][k:].reshape(-1,2).astype(np.float64)
    E=target(r,X*half);e=np.linspace(-1,1,cells+1);count=np.histogram2d(*X.T,bins=[e,e])[0]
    mean=lambda f:np.stack([np.histogram2d(*X.T,bins=[e,e],weights=f[:,d])[0]/np.maximum(count,1) for d in (0,1)],-1)
    ME,MV=mean(E),mean(V);c=np.abs((e[1:]+e[:-1])/2);ring=np.maximum(*np.meshgrid(c,c,indexing='ij'));size=np.arange(2,cells+1,2)/cells
    size=size[size<=free_fraction(r)+1e-9]
    return size,np.array([100*np.sqrt(((MV-ME)[ring<f]**2).sum()/(ME[ring<f]**2).sum()) for f in size])

def check(r):
    """Flow strength in time, particle velocities at the end, steady-state error in growing boxes, density.

    Free region only: particles in the band (velocity imposed) are left out, and shown in light colour.
    """
    import matplotlib.pyplot as plt
    k=steady_start(r);t=r['t'];q=rate_history(r);size,error=error_by_box(r,k);ff=free_fraction(r)
    w=free(r,r['X'][k:]);density=100*np.sqrt(((r['rho'][k:][w].astype(np.float64)/r['rho0']-1)**2).mean())
    print(f'Steady state from time {t[k]:.3g} to {t[-1]:.3g}. Free region: central {ff:.2f} H (band of {r.get("k",0.):.3g} around it):')
    print(f'  flow strength / target    = {q[k:].mean():.3f}\n  error of the mean velocity = {error[-1]:.1f}% (whole free region, {size[-1]:.1f} H), {error[min(3,len(error)-1)]:.1f}% (central {size[min(3,len(size)-1)]:.1f} H)\n  average density variation  = {density:.2f}%')
    fig,ax=plt.subplots(1,4,figsize=(17,4),layout='constrained')
    ax[0].axvspan(t[k],t[-1],color='#e9edf1',label='Steady state');ax[0].plot(t,q,color=COLOURS[0]);ax[0].axhline(1,color='#555',ls='--',lw=1)
    ax[0].set(xlabel='Time',ylabel='Flow strength / target',title='Strength of the flow',ylim=(0,max(1.1,np.nanmax(q)*1.05)));ax[0].legend(loc='lower right')
    V=r['V'][-1];E=target(r,r['X'][-1].astype(np.float64));b=np.abs(E).max()*1.1;w=free(r,r['X'][-1])
    for d,a in enumerate(ax[1:3]):
        a.plot([-b,b],[-b,b],color='#555',ls='--',lw=1);a.scatter(E[~w,d],V[~w,d],s=4,color='#c9d6e6',label='band');a.scatter(E[w,d],V[w,d],s=4,color=COLOURS[0],alpha=.5,label='free')
        if d==0:a.legend(loc='upper left')
        a.set(xlabel='Target',ylabel='Calculated',title='UV'[d]+' of every particle at the end',aspect='equal')
    ax[3].plot(size,error,'o-',color=COLOURS[0]);ax[3].axvspan(ff,1.05,color='#eef1f4',label='band')
    ax[3].set(xlabel='Box size / H (1 = full box)',ylabel='Relative velocity error (%)',title='Error of the mean velocity in a centred box',ylim=(0,None),xlim=(0,1.05));ax[3].legend(loc='upper left')
    plt.show()

def gradient_by_box(r,k,blocks=5):
    """Velocity gradient inside growing centred boxes, from frame k on.

    Least-squares fit of v = v0 + G x to all particles in the box. The steady period is
    split into blocks: returns box sizes, mean G and its standard error.
    """
    size=np.arange(1,11)/10;size=size[size<=free_fraction(r)+1e-9];G=np.empty((blocks,len(size),2,2))
    for b,f in enumerate(np.array_split(np.arange(k,len(r['X'])),blocks)):
        X=r['X'][f].reshape(-1,2).astype(np.float64);V=r['V'][f].reshape(-1,2).astype(np.float64);R=np.abs(X).max(1)*2/r['H']
        for i,z in enumerate(size):
            x,v=X[R<=z],V[R<=z];x=x-x.mean(0);v=v-v.mean(0)
            G[b,i]=np.linalg.solve(x.T@x,x.T@v).T
    return size,G.mean(0),G.std(0,ddof=1)/np.sqrt(blocks)

def check_gradient(r):
    """Steady-state velocity gradient in growing boxes inside the free region, against grad_u."""
    import matplotlib.pyplot as plt;ff=free_fraction(r)
    k=steady_start(r);size,G,E=gradient_by_box(r,k);goal=r['grad_u'];top=np.abs(goal).max()
    error=100*np.linalg.norm(G-goal,axis=(1,2))/np.linalg.norm(goal)
    print(f"Steady period time {r['t'][k]:.3g} to {r['t'][-1]:.3g}. Divided by {top:.4g}. Free region: central {ff:.2f} H")
    row=lambda g:'  '.join(f'{q:7.3f}' for q in g.ravel()/top+0.)
    print('Box size / H |  du/dx    du/dy    dv/dx    dv/dy | error of the whole gradient');print('    target   | '+row(goal)+' |')
    for z,g,e in zip(size,G,error):print(f'     {z:.1f}     | '+row(g)+f' | {e:5.1f}%')
    fig,ax=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for q,parts,title in ((ax[0],((0,0,'du/dx'),(1,1,'dv/dy')),'Diagonal terms'),(ax[1],((0,1,'du/dy'),(1,0,'dv/dx')),'Off-diagonal terms')):
        for (i,j,name),colour,m in zip(parts,COLOURS,'os'):
            q.axhline(goal[i,j]/top,color=colour,ls='--',lw=1);q.errorbar(size,G[:,i,j]/top,E[:,i,j]/top,color=colour,marker=m,capsize=3,label=name)
        q.set(title=title+' (dashed: target)',ylabel=f'Gradient / {top:.4g}',ylim=(-1.25,1.25));q.legend()
    ax[2].plot(size,error,'o-',color=COLOURS[0]);ax[2].set(title='Error of the whole gradient',ylabel='|G − target| / |target| (%)',ylim=(0,None))
    for q in ax:q.axvspan(ff,1.05,color='#eef1f4');q.set(xlabel='Box size / H (1 = full box)',xlim=(0,1.05))
    plt.show()

def mean_velocity(r,k,cells=24):
    """Velocity of the simulation averaged in time from frame k on: a function of position.

    The velocities are averaged in small cells. At every node of a grid a plane is fitted to the
    surrounding cells. Between the nodes the velocity is interpolated. The target is not used.
    """
    half=r['H']/2;X=r['X'][k:].reshape(-1,2).astype(np.float64)/half;V=r['V'][k:].reshape(-1,2).astype(np.float64)
    q=(np.abs(X).max(-1)<=1);X,V=X[q],V[q];key=np.zeros(len(X),int)
    for d in range(2):key=key*cells+np.clip(((X[:,d]+1)/2*cells).astype(int),0,cells-1)
    total=lambda f:np.stack([np.bincount(key,weights=f[:,d],minlength=cells**2) for d in range(2)],-1)
    count=np.bincount(key,minlength=cells**2);i=count>0;C=total(X)[i]/count[i,None];U=total(V)[i]/count[i,None];count=count[i]
    g=np.linspace(-1,1,cells+1);nodes=np.stack(np.meshgrid(*[g]*2,indexing='ij'),-1).reshape(-1,2);F=np.zeros((len(nodes),2))
    for n,x in enumerate(nodes):
        d=C-x;e=(d**2).sum(1)*(cells/2)**2;w=count*np.exp(-(e-e.min())/1.5);A=np.c_[np.ones(len(d)),d]
        F[n]=np.linalg.lstsq((A.T*w)@A,(A.T*w)@U,rcond=1e-9)[0][0]
    F=F.reshape(*[cells+1]*2,2)
    def velocity(x):
        y=np.clip((x/half+1)/2*cells,0,cells-1e-9);j=y.astype(int);f=y-j;out=0
        for corner in np.ndindex(*[2]*2):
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
    half=r['H']/2;L=r['grad_u']
    g=(np.arange(10)+.5)/5-1;p=np.concatenate([np.stack([q,c],-1) for q in (g,) for c in (g*0-1,g*0+1)]+[np.stack([c,g],-1) for c in (g*0-1,g*0+1)]);n=np.where(np.abs(p)>=.9999,np.sign(p),0)
    flux=(p@L.T*n).sum(1);start=p[flux<-.08*np.abs(L).max()]*.999*half                        # where the fluid enters
    if np.linalg.det(L)>0:start=np.r_[start,np.stack([np.linspace(.15,.9,5),np.zeros(5)],-1)*half]   # closed streamlines
    exact=lambda x:x@L.T;outside=lambda X:np.abs(X).max(-1)>half
    edge=np.array([[-1,-1],[1,-1],[1,1],[-1,1],[-1,-1]])*half
    fig,a=plt.subplots(figsize=(6.5,6.5),layout='constrained')
    for velocity,style,arrow in ((exact,dict(color='#a9a9a9',lw=1.6,label='Real'),False),(mean_velocity(r,steady_start(r)),dict(color='k',lw=1.1,ls=':',label='Simulation'),True)):
        for q in trace(velocity,start,outside,half/100):
            a.plot(*q.T,**style);style.pop('label',None);m=len(q)//2
            if arrow and len(q)>4:a.annotate('',q[m+1],q[m-1],arrowprops=dict(arrowstyle='-|>',color='k',lw=.8,mutation_scale=9))
    a.plot(*edge.T,color='#222',lw=1.2);a.plot(*(edge*free_fraction(r)).T,color='#999',lw=1,ls='--',label='Edge of the band');a.set(title='Streamlines',aspect='equal',xlabel='x',ylabel='y');fig.legend(loc='outside lower center',ncol=2,frameon=False)
    plt.show()

def pick_tracers(r,count=6):
    """Particles that cross more than once, starting far from each other."""
    X=r['X'];ok=np.flatnonzero((r['crossings']>=2)&(r['crossings']<=8))
    if len(ok)==0:ok=np.arange(X.shape[1])
    P=X[0,ok];chosen=[int(np.argmax(np.hypot(P[:,0]+.25*r['H'],P[:,1]-.35*r['H'])*-1))]
    while len(chosen)<min(count,len(ok)):
        d=np.min([np.hypot(*(P-P[c]).T) for c in chosen],axis=0)-.6*np.abs(np.hypot(*P.T)-.35*r['H']);d[chosen]=-np.inf;chosen.append(int(np.argmax(d)))
    return ok[chosen]

_PAGE="""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Particles</title></head>
<body style="margin:0;background:#fff;color:#222;font:14px sans-serif"><div style="width:640px;padding:8px">
<canvas id="c" width="1280" height="1280" style="width:640px;height:640px;display:block"></canvas>
<div style="display:flex;gap:10px;align-items:center;margin-top:6px"><button id="b" style="width:64px">Pause</button>
<input id="s" type="range" min="0" max="@LAST@" value="0" aria-label="Time" style="flex:1"><span id="t" style="width:90px;text-align:right"></span>
<label><input id="l" type="checkbox" checked> Show jumps</label></div></div>
<script>
const raw=atob("@DATA@"),u=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)u[i]=raw.charCodeAt(i);
const P=new Int16Array(u.buffer),T=@TIME@,N=@N@,C=@COL@,I=@ID@,J=@JUMP@,B=@BOX@,g=c.getContext("2d");let k=0,on=true,last=0;
const x=(f,i)=>650+P[2*(f*N+i)]/30000*540,y=(f,i)=>600-P[2*(f*N+i)+1]/30000*540;
const txt=(s,a,b,al)=>{g.textAlign=al||"center";g.fillText(s,a,b)};
const IN=@INNER@*30000;
function draw(){g.clearRect(0,0,1280,1280);
for(let i=0;i<N;i++){const o=2*(k*N+i);g.fillStyle=(Math.abs(P[o])>IN||Math.abs(P[o+1])>IN)?"#e4e7ea":"#c3c8cd";g.beginPath();g.arc(x(k,i),y(k,i),@R@,0,7);g.fill()}
g.strokeStyle="#222";g.lineWidth=3;g.beginPath();B.forEach((q,i)=>i?g.lineTo(650+q[0]*540,600-q[1]*540):g.moveTo(650+q[0]*540,600-q[1]*540));g.closePath();g.stroke();g.lineWidth=1;g.strokeStyle="#c3c8cd";g.strokeRect(110,60,1080,1080);g.fillStyle="#222";g.font="24px sans-serif";
for(let i=0;i<5;i++){const w=((i/4-.5)*2*@HALF@+0).toPrecision(2)*1;txt(w,110+i*270,1172);txt(w,98,1148-i*270,"right")}
txt("x",650,1212);g.save();g.translate(34,600);g.rotate(-Math.PI/2);txt("y",0,0);g.restore();
I.forEach((i,n)=>{g.strokeStyle=g.fillStyle=C[n];g.lineWidth=5;
 for(let f=Math.max(1,k-14);f<=k;f++){if(J[n].includes(f))continue;g.globalAlpha=1-(k-f)/16;g.beginPath();g.moveTo(x(f-1,i),y(f-1,i));g.lineTo(x(f,i),y(f,i));g.stroke()}
 if(l.checked)for(const f of J[n])if(k>=f&&k<f+14){g.globalAlpha=1-(k-f)/16;g.lineWidth=3;g.setLineDash([12,9]);g.beginPath();g.moveTo(x(f-1,i),y(f-1,i));g.lineTo(x(f,i),y(f,i));g.stroke();g.setLineDash([]);
  for(const e of [f-1,f]){g.beginPath();g.arc(x(e,i),y(e,i),17,0,7);g.stroke()}}
 g.globalAlpha=1;g.beginPath();g.arc(x(k,i),y(k,i),13,0,7);g.fill();g.strokeStyle="#fff";g.lineWidth=2.5;g.stroke()});
s.value=k;t.textContent="time "+T[k].toPrecision(3)}
function tick(n){if(on&&n-last>=1000/@FPS@){last=n;k=(k+1)%T.length;draw()}requestAnimationFrame(tick)}
b.onclick=()=>{on=!on;b.textContent=on?"Pause":"Play"};s.oninput=()=>{k=+s.value;on=false;b.textContent="Play";draw()};l.onchange=draw;
draw();requestAnimationFrame(tick);
</script></body></html>"""

def video(r,tracers=None,fps=25,filename=None):
    """Grey particles (lighter in the band), a few coloured ones.

    Circles mark where a coloured particle leaves and where it enters.
    """
    from IPython.display import HTML
    X=r['X'];half=r['H']/2;ids=pick_tracers(r) if tracers is None else np.asarray(tracers)
    dt=r['t'][1]-r['t'][0];jumps=[]
    for i in ids:
        step=X[1:,i]-X[:-1,i]-.5*dt*(r['V'][1:,i]+r['V'][:-1,i])
        jumps.append([int(f)+1 for f in np.flatnonzero(np.hypot(*step.T)>.08*r['H'])])
    corner=np.array([[-1,-1],[1,-1],[1,1],[-1,1]]);view=1.
    page=_PAGE;data=np.clip(np.rint(X/half*30000),-32767,32767).astype('<i2').tobytes()
    for key,value in dict(LAST=len(X)-1,N=X.shape[1],FPS=fps,HALF=half,INNER=free_fraction(r),R=round(540*.5/np.sqrt(X.shape[1])/view,1),BOX=json.dumps((corner/view).round(4).tolist()),COL=json.dumps([COLOURS[q%6] for q in range(len(ids))]),
                          ID=json.dumps([int(i) for i in ids]),JUMP=json.dumps(jumps),TIME=json.dumps([float(f'{q:.5g}') for q in r['t']]),
                          DATA=base64.b64encode(data).decode()).items():page=page.replace(f'@{key}@',str(value))
    if filename:
        with open(filename,'w',encoding='utf-8') as f:f.write(page)
    return HTML(f'<iframe srcdoc="{html.escape(page)}" width="670" height="710" style="border:0"></iframe>')

_FRAMES="""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Images</title></head>
<body style="margin:0;background:#fff;color:#222;font:14px sans-serif"><div style="width:640px;padding:8px">
<canvas id="c" width="1280" height="1280" style="width:640px;height:640px;display:block"></canvas>
<div style="display:flex;gap:10px;align-items:center;margin-top:6px"><button id="b" style="width:64px">Pause</button>
<input id="s" type="range" min="0" max="@LAST@" value="0" aria-label="Time" style="flex:1"><span id="t" style="width:90px;text-align:right"></span></div></div>
<script>
const dec=s=>{const r=atob(s),u=new Uint8Array(r.length);for(let i=0;i<r.length;i++)u[i]=r.charCodeAt(i);return new Int16Array(u.buffer)};
const P=dec("@DATA@"),Q=dec("@IMG@"),T=@TIME@,N=@N@,M=@M@,C=@COUNT@,S=@SCALE@,g=c.getContext("2d");let k=0,on=true,last=0;
const px=v=>640+v/30000*S,py=v=>640-v/30000*S;
const IN=@INNER@;
function draw(){g.clearRect(0,0,1280,1280);
for(let i=0;i<N;i++){const a=P[2*(k*N+i)],b=P[2*(k*N+i)+1];g.fillStyle=(Math.abs(a)>IN||Math.abs(b)>IN)?"#dde1e4":"#b4b9be";g.beginPath();g.arc(px(a),py(b),@R@,0,7);g.fill()}
g.fillStyle="@COLOUR@";for(let i=0;i<C[k];i++){g.beginPath();g.arc(px(Q[2*(k*M+i)]),py(Q[2*(k*M+i)+1]),@R@,0,7);g.fill()}
g.strokeStyle="#222";g.lineWidth=3;g.strokeRect(640-S*@BOX@,640-S*@BOX@,2*S*@BOX@,2*S*@BOX@);
g.fillStyle="#222";g.font="26px sans-serif";g.fillText("@LABEL@",40,50);
s.value=k;t.textContent="time "+T[k].toPrecision(3)}
function tick(n){if(on&&n-last>=1000/@FPS@){last=n;k=(k+1)%T.length;draw()}requestAnimationFrame(tick)}
b.onclick=()=>{on=!on;b.textContent=on?"Pause":"Play"};s.oninput=()=>{k=+s.value;on=false;b.textContent="Play";draw()};
draw();requestAnimationFrame(tick);
</script></body></html>"""

def frames_video(r,which='past',fps=25,filename=None):
    """Real particles in grey (lighter in the band) and one frame of images around the box.

    which = 'past'   : images of particles near the exit, moved back along their streamline
                       (light green, outside the faces where the fluid enters)
    which = 'future' : images of particles near the entry, moved forward along their streamline
                       (light blue, outside the faces where the fluid leaves)
    """
    from IPython.display import HTML
    k={'past':0,'future':1}[which];X=r['X'];G=r['G'];K=r['kind'];n=r['images'];F=len(X)
    count=[int(((K[f,:n[f]])==k).sum()) for f in range(F)];M=max(max(count),1)
    I=np.zeros((F,M,2),np.float32)
    for f in range(F):I[f,:count[f]]=G[f,:n[f]][K[f,:n[f]]==k]
    view=max(np.abs(X).max(),np.abs(I).max() if max(count) else 0)*1.04;unit=view/30000
    enc=lambda A:base64.b64encode(np.clip(np.rint(A/unit),-32767,32767).astype('<i2').tobytes()).decode()
    S=600;half=r['H']/2
    page=_FRAMES
    for key,value in dict(LAST=F-1,N=X.shape[1],M=M,FPS=fps,SCALE=S,BOX=half/view,INNER=free_fraction(r)*half/unit,R=round(S*half/view/np.sqrt(X.shape[1]),1),
                          COLOUR={'past':'#8fd08f','future':'#8cbff0'}[which],LABEL={'past':'past images','future':'future images'}[which],
                          COUNT=json.dumps(count),TIME=json.dumps([float(f'{q:.5g}') for q in r['t']]),
                          DATA=enc(X),IMG=enc(I)).items():page=page.replace(f'@{key}@',str(value))
    if filename:
        with open(filename,'w',encoding='utf-8') as f:f.write(page)
    return HTML(f'<iframe srcdoc="{html.escape(page)}" width="670" height="710" style="border:0"></iframe>')

# ================================================================ measures for comparison with the literature
# Werdelmann et al. (2021), J. Comput. Phys. 444, 110562: Eqs. 61 to 64 and Fig. 25, applied to v = L x.
# Every setting is passed from the notebook; nothing here has a default.

def _inner(r):return r['H']/2-r.get('k',0.)

def _grid(r,spacing):
    """Equidistant grid through the centre, points in the free region; and their distance from the edge of the band."""
    m=int(_inner(r)/spacing);z=np.arange(-m,m+1)*spacing;G=np.stack(np.meshgrid(z,z,indexing='ij'),-1).reshape(-1,2)
    d=_inner(r)-np.abs(G).max(1);return G[d>0],d[d>0]

def _surface(r,points):
    """Midpoints, outward normals and lengths of 'points' pieces on each side of the box."""
    a=r['H']/2;s=(np.arange(points)+.5)/points*2*a-a;X=[];N=[]
    for d in range(2):
        for sg in (-1,1):
            p=np.zeros((points,2));p[:,d]=sg*a;p[:,1-d]=s;n=np.zeros((points,2));n[:,d]=sg;X.append(p);N.append(n)
    return np.concatenate(X),np.concatenate(N),np.full(4*points,2*a/points)

def _kernel(q):
    """Wendland C2 shape (its constant cancels in the Shepard filter)."""
    t=np.clip(1-.5*q,0,None);return t**4*(2*q+1)

def _exact_pressure(r,X):
    """p = p0 - (rho0/2) x^T L^2 x (L^2 symmetric), with p0 = 0. Only differences matter."""
    L2=r['grad_u']@r['grad_u'];return -.5*r['rho0']*np.einsum('...i,ij,...j->...',X,L2,X)

def _speed_scale(r):
    """u_ref: largest exact speed in the free region (the analogue of their inflow velocity u0).
    |L x| is convex, so its largest value is at a corner of the free region."""
    d=r['X'].shape[-1];C=np.array(np.meshgrid(*[[-1.,1.]]*d)).reshape(d,-1).T*_inner(r)
    return np.linalg.norm(C@r['grad_u'].T,axis=1).max()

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
