"""2D SPH in a fixed circle for any steady, uniform, incompressible velocity gradient L = grad_u.

The target flow is v = L x. The same code is used for every L (shear, extension, rotation,
any mix); L is not split. The domain is a circle of radius R = D/2.

Path of a point along the target flow: x(t) = exp(L t) x0. In 2D, L has zero trace, so
L L = q I with q = -det(L), and exp(L t) = c(t) I + s(t) L:
    q > 0: c = cosh(w t), s = sinh(w t)/w, w = sqrt(q)
    q < 0: c = cos(w t),  s = sin(w t)/w,  w = sqrt(-q)
    q = 0: c = 1,         s = t
This is the exact exponential, one formula evaluated for any L.

Boundary: images along the particle's own streamline.
  For each particle j, r_j is the time since it entered the circle and s_j the time until it
  leaves, both along its own streamline. T_j = r_j + s_j is its transit time.
  - past image:   j moved back by T_j.    It lies s_j before the edge where it enters.
  - future image: j moved forward by T_j. It lies r_j after the edge where it leaves.
  Images within reach of the circle are kept. They move with the target velocity; density and
  pressure are copied from the parent. Where no streamline through the circle passes (near the places
  where the flow runs along the edge) there are no images.
  A particle that leaves is moved back along its own streamline by its transit time, so it
  enters again on the same streamline, with the target velocity. (In a circle, pure rotation
  never crosses the edge: then there are no images and no re-entry, and the band turns with the flow.)
Any consistent units (dimensionless, or SI). float32/int32. Wendland C2 kernel, support 2h.
"""
import math
from time import perf_counter
import numpy as np
from numba import config, njit, objmode, prange, set_num_threads

f32=np.float32
i32=np.int32

# ---------------------------------------------------------------- target flow
@njit(cache=True,fastmath=True,inline='always')
def advance(x,y,t,L,q):
    """Point reached from (x,y) after time t along the target flow (t < 0: back in time)."""
    if q>f32(0):w=f32(math.sqrt(q));c=f32(math.cosh(w*t));s=f32(math.sinh(w*t))/w
    elif q<f32(0):w=f32(math.sqrt(-q));c=f32(math.cos(w*t));s=f32(math.sin(w*t))/w
    else:c=f32(1);s=t
    return c*x+s*(L[0]*x+L[1]*y),c*y+s*(L[2]*x+L[3]*y)

@njit(cache=True,fastmath=True)
def follow(x,y,t,L,q,sub):
    """As advance, in pieces no longer than sub, so that float32 stays accurate for long times."""
    k=int(abs(t)/sub)+1;d=t/f32(k)
    for _ in range(k):x,y=advance(x,y,d,L,q)
    return x,y

@njit(cache=True,fastmath=True,inline='always')
def inside_box(x,y,half):
    """Inside the circle (half = R)."""
    return x*x+y*y<=half*half

@njit(cache=True,fastmath=True)
def cross(x,y,sgn,want_inside,half,L,q,step,tmax,lmax):
    """Follow the target flow from (x,y), forward (sgn=1) or back (sgn=-1), until the point is
    inside the circle (want_inside) or outside it (not want_inside).

    Steps of length about 'step', then bisection. Returns time, x, y; time < 0 if not found
    within the time tmax or the path length lmax (for example, a closed streamline that
    never leaves the circle).
    """
    t=f32(0);px=x;py=y;cap=f32(4)*step*step;length=f32(0)
    while t<tmax and length<lmax:
        u=L[0]*px+L[1]*py;v=L[2]*px+L[3]*py;sp=f32(math.sqrt(u*u+v*v))
        dt=tmax if sp*tmax<step else step/sp
        while True:
            nx,ny=advance(px,py,sgn*dt,L,q)
            if (nx-px)**2+(ny-py)**2<=cap:break
            dt*=f32(.5)
        if dt>tmax-t:dt=tmax-t;nx,ny=advance(px,py,sgn*dt,L,q)
        if inside_box(nx,ny,half)==want_inside:
            lo=f32(0);hi=dt
            for _ in range(24):
                mid=f32(.5)*(lo+hi);mx,my=advance(px,py,sgn*mid,L,q)
                if inside_box(mx,my,half)==want_inside:hi=mid
                else:lo=mid
            qx,qy=advance(px,py,sgn*hi,L,q)
            return t+hi,qx,qy
        length+=f32(math.sqrt((nx-px)**2+(ny-py)**2));t+=dt;px=nx;py=ny
    return f32(-1),x,y

# ---------------------------------------------------------------- boundary
@njit(cache=True,fastmath=True,parallel=True)
def find_images(x,n,half,reach,L,q,step,tmax,lmax,sub,img,ok):
    """Past and future image of every particle (ok = 0 if not kept).

    A streamline can leave the circle and come back (rotation). On the piece outside, between
    an exit and the next entry, a point is either a future image (time r after the exit) or a
    past image (time s before the entry). It is kept only as the one nearer in time, so that
    every point outside is covered once.
    """
    a=half+reach
    for i in prange(n):
        ok[i,0]=0;ok[i,1]=0
        s,ex,ey=cross(x[i,0],x[i,1],f32(1),False,half,L,q,step,tmax,lmax)      # exit, after s
        if s<f32(0):continue
        r,nx,ny=cross(x[i,0],x[i,1],f32(-1),False,half,L,q,step,tmax,lmax)     # entry, r ago
        if r<f32(0):continue
        X,Y=follow(nx,ny,-s,L,q,sub)                                           # past: T back
        if not inside_box(X,Y,half) and X*X+Y*Y<a*a:
            b,_,_=cross(X,Y,f32(-1),True,half,L,q,step,s,lmax)                 # previous exit, if nearer than s
            if b<f32(0):img[i,0,0]=X;img[i,0,1]=Y;ok[i,0]=1
        X,Y=follow(ex,ey,r,L,q,sub)                                            # future: T forward
        if not inside_box(X,Y,half) and X*X+Y*Y<a*a:
            e,_,_=cross(X,Y,f32(1),True,half,L,q,step,r,lmax)                  # next entry, if nearer than r
            if e<f32(0) or e>=r:img[i,1,0]=X;img[i,1,1]=Y;ok[i,1]=1

@njit(cache=True,fastmath=True)
def make_ghosts(x,n,img,ok,parent,kind):
    """Put the kept images after the n real particles. kind: 0 past, 1 future."""
    m=0
    for i in range(n):
        for k in range(2):
            if ok[i,k]:
                if n+m>=len(x):return -1
                x[n+m,0]=img[i,k,0];x[n+m,1]=img[i,k,1];parent[m]=i;kind[m]=k;m+=1
    return m

@njit(cache=True,fastmath=True,parallel=True)
def move_ghosts(x,v,n,m,L,q,dt):
    """Images move with the target flow; velocity = target at their position."""
    for g in prange(n,n+m):
        X,Y=advance(x[g,0],x[g,1],dt,L,q);x[g,0]=X;x[g,1]=Y
        v[g,0]=L[0]*X+L[1]*Y;v[g,1]=L[2]*X+L[3]*Y

@njit(cache=True,fastmath=True,parallel=True)
def re_enter(x,v,vh,n,half,L,q,step,tmax,lmax,sub,crossings,fallback):
    """A particle that has left goes back along its own streamline by its transit time.

    Back in time it reaches the exit (after t1), then the entry (after t2 more). It is placed
    t1 after the entry, with the target velocity.
    If its streamline does not pass through the circle (it drifted off the target streamline where
    there are no images, near the edge), the streamline through the nearest point of the circle is
    used instead, with t1 = distance outside / target speed there (counted in 'fallback').
    """
    for i in prange(n):
        X=x[i,0];Y=x[i,1]
        if inside_box(X,Y,half):continue
        t1,px,py=cross(X,Y,f32(-1),True,half,L,q,step,tmax,lmax)
        done=False
        if t1>=f32(0):
            t2,ex,ey=cross(px,py,f32(-1),False,half,L,q,step,tmax,lmax)
            if t2>=f32(0):
                X,Y=follow(ex,ey,t1,L,q,sub)
                done=inside_box(X,Y,half)
        if not done:
            r_=f32(math.sqrt(x[i,0]**2+x[i,1]**2));px=x[i,0]*half/r_;py=x[i,1]*half/r_   # nearest point of the circle
            u=L[0]*px+L[1]*py;w=L[2]*px+L[3]*py
            t1=f32(math.sqrt((x[i,0]-px)**2+(x[i,1]-py)**2)/max(math.sqrt(u*u+w*w),1e-20))
            t2,ex,ey=cross(px,py,f32(-1),False,half,L,q,step,tmax,lmax)
            if t2>=f32(0):X,Y=follow(ex,ey,t1,L,q,sub)
            else:X=px;Y=py
            r_=f32(math.sqrt(X*X+Y*Y))
            if r_>half:X*=half/r_;Y*=half/r_
            fallback[i]+=1
        U=L[0]*X+L[1]*Y;V=L[2]*X+L[3]*Y
        x[i,0]=X;x[i,1]=Y;v[i,0]=U;v[i,1]=V;vh[i,0]=U;vh[i,1]=V;crossings[i]+=1

# ---------------------------------------------------------------- neighbours
@njit(cache=True,fastmath=True,parallel=True)
def neighbour_list(x,n,N,reach,half,start,order,count,nbr):
    """Full list for the n real particles (no write conflicts between threads)."""
    lo=-half-f32(2)*reach;nc=int((half-lo+f32(2)*reach)/reach)+1
    start[:nc*nc+1]=0
    cell=np.empty(N,np.int32)
    for i in range(N):
        a=min(nc-1,max(0,int((x[i,0]-lo)/reach)));b=min(nc-1,max(0,int((x[i,1]-lo)/reach)))
        cell[i]=a*nc+b;start[cell[i]+1]+=1
    for c in range(nc*nc):start[c+1]+=start[c]
    fill=start[:nc*nc].copy()
    for i in range(N):
        order[fill[cell[i]]]=i;fill[cell[i]]+=1
    r2=reach*reach;cap=nbr.shape[1]
    for i in prange(n):
        a=cell[i]//nc;b=cell[i]%nc;c=0;xi=x[i,0];yi=x[i,1]
        for aa in range(max(0,a-1),min(nc,a+2)):
            for q in range(start[aa*nc+max(0,b-1)],start[aa*nc+min(nc-1,b+1)+1]):
                j=order[q];dx=xi-x[j,0];dy=yi-x[j,1]
                if dx*dx+dy*dy<r2 and j!=i:
                    if c<cap:nbr[i,c]=j
                    c+=1
        count[i]=c

# ---------------------------------------------------------------- physics
@njit(cache=True,fastmath=True,parallel=True)
def density(x,n,count,nbr,h,m,rho0,c0,rho,P):
    wn=m*f32(7)/(f32(4)*f32(math.pi)*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        xi=x[i,0];yi=x[i,1];s=f32(1)
        for c in range(count[i]):
            j=nbr[i,c];dx=xi-x[j,0];dy=yi-x[j,1];r2=dx*dx+dy*dy
            if r2<s2:
                q=f32(math.sqrt(r2))*ih;t=f32(1)-f32(.5)*q;t*=t
                s+=t*t*(f32(2)*q+f32(1))
        rho[i]=s*wn;P[i]=c0*c0*(rho[i]-rho0)/(rho[i]*rho[i])

@njit(cache=True,fastmath=True,parallel=True)
def acceleration(x,v,n,count,nbr,h,m,nu,rho,P,a,inner):
    """Pressure and viscous acceleration of the free particles. Band particles move exactly along their
    streamlines and never use an acceleration, so theirs is not computed (set to 0)."""
    gn=-m*f32(35)/(f32(4)*f32(math.pi)*h*h*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    eps=f32(.01)*h*h;visc=f32(16)*nu
    for i in prange(n):
        if in_band(x[i,0],x[i,1],inner):a[i,0]=f32(0);a[i,1]=f32(0);continue
        xi=x[i,0];yi=x[i,1];ui=v[i,0];vi=v[i,1];Pi=P[i];ri=rho[i];ax=f32(0);ay=f32(0)
        for c in range(count[i]):
            j=nbr[i,c];dx=xi-x[j,0];dy=yi-x[j,1];r2=dx*dx+dy*dy
            if r2<s2:
                t=f32(1)-f32(.5)*f32(math.sqrt(r2))*ih
                g=gn*t*t*t*(Pi+P[j]-visc*((ui-v[j,0])*dx+(vi-v[j,1])*dy)/((r2+eps)*(ri+rho[j])))
                ax-=g*dx;ay-=g*dy
        a[i,0]=ax;a[i,1]=ay

# ---------------------------------------------------------------- band and density options
@njit(cache=True,fastmath=True,inline='always')
def in_band(x,y,inner):
    """True if the point is in the band: farther than R - k from the centre."""
    return x*x+y*y>inner*inner

@njit(cache=True,fastmath=True,parallel=True)
def drift(x,v,vh,a,ref,n,dt,rho,rhoh,drho,continuity,frozen,inner,L,q):
    """Real particles: half kick and full move (leapfrog). Band particles: exact move along the
    streamline, target velocity. A real particle that moves into the band takes the target velocity."""
    far=f32(0)
    for i in prange(n):
        if in_band(x[i,0],x[i,1],inner):
            X,Y=advance(x[i,0],x[i,1],dt,L,q);x[i,0]=X;x[i,1]=Y
            v[i,0]=L[0]*X+L[1]*Y;v[i,1]=L[2]*X+L[3]*Y;vh[i,0]=v[i,0];vh[i,1]=v[i,1]
        else:
            vh[i,0]=v[i,0]+f32(.5)*dt*a[i,0];vh[i,1]=v[i,1]+f32(.5)*dt*a[i,1]
            v[i,0]+=dt*a[i,0];v[i,1]+=dt*a[i,1]          # predicted, for viscosity
            x[i,0]+=dt*vh[i,0];x[i,1]+=dt*vh[i,1]
            if in_band(x[i,0],x[i,1],inner):
                X=x[i,0];Y=x[i,1];v[i,0]=L[0]*X+L[1]*Y;v[i,1]=L[2]*X+L[3]*Y;vh[i,0]=v[i,0];vh[i,1]=v[i,1]
        if continuity:
            rhoh[i]=rho[i]+f32(.5)*dt*drho[i];rho[i]+=dt*drho[i]     # predicted
        dx=x[i,0]-ref[i,0];dy=x[i,1]-ref[i,1];far=max(far,dx*dx+dy*dy)
    return far

@njit(cache=True,fastmath=True,parallel=True)
def kick(x,v,vh,a,n,dt,rho,rhoh,drho,continuity,inner):
    """Second half kick, real particles only (band particles keep the target velocity)."""
    for i in prange(n):
        if not in_band(x[i,0],x[i,1],inner):
            v[i,0]=vh[i,0]+f32(.5)*dt*a[i,0];v[i,1]=vh[i,1]+f32(.5)*dt*a[i,1]
        if continuity:rho[i]=rhoh[i]+f32(.5)*dt*drho[i]

@njit(cache=True,fastmath=True)
def copy_to_ghosts(q,n,m,parent):
    for g in range(m):q[n+g]=q[parent[g]]

@njit(cache=True,fastmath=True,parallel=True)
def keep_band_density(x,n,inner,was_band,rho_keep,rho,rho0,c0,P):
    """Band density 'constant': a particle keeps the density it had when it entered the band."""
    for i in prange(n):
        b=in_band(x[i,0],x[i,1],inner)
        if b and not was_band[i]:rho_keep[i]=rho[i]
        if b:rho[i]=rho_keep[i];P[i]=c0*c0*(rho[i]-rho0)/(rho[i]*rho[i])
        was_band[i]=b

@njit(cache=True,fastmath=True,parallel=True)
def shepard(x,n,count,nbr,h,m,rho0,c0,rho,rho_new,P):
    """Summation divided by the concentration: rho_i = sum m W / sum (m/rho_j) W (rho_j of the previous step)."""
    wn=f32(7)/(f32(4)*f32(math.pi)*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        xi=x[i,0];yi=x[i,1];s=f32(1);c=f32(1)/rho[i]
        for k in range(count[i]):
            j=nbr[i,k];dx=xi-x[j,0];dy=yi-x[j,1];r2=dx*dx+dy*dy
            if r2<s2:
                q=f32(math.sqrt(r2))*ih;t=f32(1)-f32(.5)*q;t*=t;w=t*t*(f32(2)*q+f32(1))
                s+=w;c+=w/rho[j]
        rho_new[i]=s/c
    for i in prange(n):
        rho[i]=rho_new[i];P[i]=c0*c0*(rho[i]-rho0)/(rho[i]*rho[i])

@njit(cache=True,fastmath=True,parallel=True)
def pressure(n,rho,rho0,c0,P):
    for i in prange(n):P[i]=c0*c0*(rho[i]-rho0)/(rho[i]*rho[i])

@njit(cache=True,fastmath=True,parallel=True)
def continuity_rate(x,v,n,count,nbr,h,m,rho,c0,corrected,det_guard,delta,frozen,inner,drho):
    """d rho_i/dt = -rho_i div(v)_i, plus density diffusion (Molteni and Colagrossi).

    standard : d rho_i/dt = sum_j m (v_i - v_j) . grad_i W_ij
    corrected: div(v)_i = trace(A_i G_i^-1), A_i = sum_j V_j (v_j - v_i) (x) grad_i W_ij,
               G_i = sum_j V_j (x_j - x_i) (x) grad_i W_ij (= I with a full kernel); exact for a linear
               velocity. If |det G_i| < det_guard the standard form is used.
    diffusion: + delta h c0 sum_j V_j 2 (rho_j - rho_i) (x_j - x_i) . grad_i W_ij / |x_j - x_i|^2
    Band particles with constant density: 0.
    """
    gn=-m*f32(35)/(f32(4)*f32(math.pi)*h*h*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        if frozen and in_band(x[i,0],x[i,1],inner):drho[i]=f32(0);continue
        xi=x[i,0];yi=x[i,1];ui=v[i,0];wi=v[i,1];ri=rho[i]
        std=f32(0);dif=f32(0)
        a=f32(0);b=f32(0);c=f32(0);d=f32(0);gxx=f32(0);gxy=f32(0);gyx=f32(0);gyy=f32(0)
        for k in range(count[i]):
            j=nbr[i,k];X=x[j,0]-xi;Y=x[j,1]-yi;r2=X*X+Y*Y
            if r2<s2:
                t=f32(1)-f32(.5)*f32(math.sqrt(r2))*ih;t3=gn*t*t*t       # m W'/r  (grad_i W_ij = (t3/m) (x_i - x_j))
                U=ui-v[j,0];W=wi-v[j,1]
                std+=t3*(-U*X-W*Y)                                        # m (v_i - v_j).grad_i W_ij
                g=t3/rho[j]                                               # V_j grad_i W_ij = -g (X, Y)
                dif-=f32(2)*(rho[j]-ri)*g
                if corrected:
                    gx=-g*X;gy=-g*Y
                    a+=-U*gx;b+=-U*gy;c+=-W*gx;d+=-W*gy                   # A = sum V (v_j - v_i) (x) grad W
                    gxx+=X*gx;gxy+=X*gy;gyx+=Y*gx;gyy+=Y*gy               # G = sum V (x_j - x_i) (x) grad W
        r=std
        if corrected:
            e=gxx*gyy-gxy*gyx
            if abs(e)>=det_guard:
                div=(a*gyy-b*gyx+d*gxx-c*gxy)/e                           # trace(A G^-1)
                r=-ri*div
        drho[i]=r+delta*h*c0*dif

@njit(cache=True,fastmath=True,parallel=True)
def shift(x,v,n,count,nbr,h,m,rho,D,dt,dx,dv,drh,inner,fix_density):
    """Move particles from crowded to empty regions: dx = -D dt grad(C).

    C is the local particle concentration. Each particle also takes the velocity
    of the fluid at its new position: dv = grad(v) dx (and, if fix_density, d rho = grad(rho) dx).
    Real particles only.
    """
    gn=-m*f32(35)/(f32(4)*f32(math.pi)*h*h*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        dx[i,0]=f32(0);dx[i,1]=f32(0);dv[i,0]=f32(0);dv[i,1]=f32(0);drh[i]=f32(0)
        if in_band(x[i,0],x[i,1],inner):continue
        cx=f32(0);cy=f32(0);xx=f32(0);xy=f32(0);yy=f32(0);a=f32(0);b=f32(0);c=f32(0);d=f32(0);ex=f32(0);ey=f32(0)
        for q in range(count[i]):
            j=nbr[i,q];X=x[j,0]-x[i,0];Y=x[j,1]-x[i,1];r2=X*X+Y*Y
            if r2<s2:
                t=f32(1)-f32(.5)*f32(math.sqrt(r2))*ih;g=gn*t*t*t/rho[j]   # volume * W'/r
                U=v[j,0]-v[i,0];V=v[j,1]-v[i,1];R=rho[j]-rho[i]
                cx-=g*X;cy-=g*Y;xx-=g*X*X;xy-=g*X*Y;yy-=g*Y*Y
                a-=g*U*X;b-=g*U*Y;c-=g*V*X;d-=g*V*Y;ex-=g*R*X;ey-=g*R*Y
        sx=-D*dt*cx;sy=-D*dt*cy
        e=xx*yy-xy*xy;px=(yy*sx-xy*sy)/e;py=(xx*sy-xy*sx)/e      # corrected gradient
        dx[i,0]=sx;dx[i,1]=sy;dv[i,0]=a*px+b*py;dv[i,1]=c*px+d*py
        if fix_density:drh[i]=ex*px+ey*py
    for i in prange(n):
        x[i,0]+=dx[i,0];x[i,1]+=dx[i,1];v[i,0]+=dv[i,0];v[i,1]+=dv[i,1];rho[i]+=drh[i]

# ---------------------------------------------------------------- timing
@njit(cache=True)
def clock(on):
    """Wall-clock time in seconds (0 if timing is off)."""
    t=0.
    if on:
        with objmode(t='float64'):t=perf_counter()
    return t

@njit(cache=True)
def lap(T,i,c,on):
    """Add the time since c to part i of the run; return the new time."""
    if on:
        t=clock(on);T[i]+=t-c;return t
    return c

PARTS=('time integration (free particles; exact moves of band particles)','images and re-entry (the boundary)',
       'neighbour list','density','forces (free particles only)','shifting','saving frames')

# ---------------------------------------------------------------- time loop
@njit(cache=True,fastmath=True)
def _run(x,v,n,R,L,q,rho0,nu,h,m,c0,dt,steps,every,skin,rebuild_at,max_neighbours,D_shift,
         step,tmax,lmax,sub,k_band,mode,corrected,det_guard,delta,frozen,fix_density,
         FX,FV,FR,FG,FK,FN,FC,crossings,fallback,timing,T):
    half=R;reach=f32(2)*h+skin;limit2=(rebuild_at*skin)**2;cap=x.shape[0];inner=half-k_band
    continuity=mode==2
    sx=np.zeros((n,2),np.float32);sv=np.zeros((n,2),np.float32);sr=np.zeros(n,np.float32)
    vh=np.zeros((n,2),np.float32);a=np.zeros((n,2),np.float32);ref=x[:n].copy()
    rho=np.full(cap,rho0,np.float32);P=np.zeros(cap,np.float32);rho_new=np.zeros(n,np.float32)
    rhoh=np.zeros(n,np.float32);drho=np.zeros(n,np.float32);rho_keep=np.full(n,rho0,np.float32)
    was_band=np.zeros(n,np.bool_)
    for i in range(n):was_band[i]=in_band(x[i,0],x[i,1],inner)
    img=np.zeros((n,2,2),np.float32);ok=np.zeros((n,2),np.int8)
    parent=np.empty(cap,np.int32);kind=np.empty(cap,np.int8);order=np.empty(cap,np.int32)
    nc=int((f32(2)*R+f32(4)*reach)/reach)+2;start=np.zeros(nc*nc+1,np.int32)
    count=np.empty(n,np.int32);nbr=np.empty((n,max_neighbours),np.int32)
    g=0;frame=0;lists=0;far=f32(1e30);c=clock(timing)
    for step_ in range(steps+1):
        if step_>0:
            far=drift(x,v,vh,a,ref,n,dt,rho,rhoh,drho,continuity,frozen,inner,L,q);c=lap(T,0,c,timing)
            move_ghosts(x,v,n,g,L,q,dt);c=lap(T,1,c,timing)
        if step_==0 or far>limit2:
            # Boundary, then new images and new neighbours.
            re_enter(x,v,vh,n,half,L,q,step,tmax,lmax,sub,crossings,fallback)
            find_images(x,n,half,reach,L,q,step,tmax,lmax,sub,img,ok)
            g=make_ghosts(x,n,img,ok,parent,kind)
            if g<0:return frame,step_,lists,False
            move_ghosts(x,v,n,g,L,q,f32(0))
            copy_to_ghosts(rho,n,g,parent);c=lap(T,1,c,timing)
            neighbour_list(x,n,n+g,reach,half,start,order,count,nbr);lists+=1
            if count.max()>nbr.shape[1]:return frame,step_,lists,False
            ref[:]=x[:n];c=lap(T,2,c,timing)
        if mode==0:density(x,n,count,nbr,h,m,rho0,c0,rho,P)
        elif mode==1:shepard(x,n,count,nbr,h,m,rho0,c0,rho,rho_new,P)
        else:pressure(n,rho,rho0,c0,P)
        if frozen and not continuity:keep_band_density(x,n,inner,was_band,rho_keep,rho,rho0,c0,P)
        c=lap(T,3,c,timing)
        copy_to_ghosts(rho,n,g,parent);copy_to_ghosts(P,n,g,parent);c=lap(T,1,c,timing)
        if continuity:continuity_rate(x,v,n,count,nbr,h,m,rho,c0,corrected,det_guard,delta,frozen,inner,drho);c=lap(T,3,c,timing)
        acceleration(x,v,n,count,nbr,h,m,nu,rho,P,a,inner);c=lap(T,4,c,timing)
        if step_>0:kick(x,v,vh,a,n,dt,rho,rhoh,drho,continuity,inner);c=lap(T,0,c,timing)
        if D_shift>0:shift(x,v,n,count,nbr,h,m,rho,D_shift,dt,sx,sv,sr,inner,fix_density and continuity);c=lap(T,5,c,timing)
        if step_%every==0:
            FX[frame]=x[:n];FV[frame]=v[:n];FR[frame]=rho[:n]
            FG[frame,:g]=x[n:n+g];FK[frame,:g]=kind[:g];FN[frame]=g;FC[frame]=crossings.sum();frame+=1
            c=lap(T,6,c,timing)
    return frame,step_,lists,True

def starting_positions(R,n,lattice):
    """Particles in a circle of radius R, about n across the diameter."""
    dx=2*R/n
    if lattice=='circular':                      # concentric rings
        rng=np.random.default_rng(0);out=[]
        for i in range(n//2):
            k=round(2*np.pi*(i+.5));t=2*np.pi*(np.arange(k)+rng.random())/k
            out.append((i+.5)*dx*np.stack([np.cos(t),np.sin(t)],-1))
        return np.concatenate(out).astype(f32)
    i,j=np.meshgrid(np.arange(-n,n),np.arange(-n,n),indexing='ij')
    if lattice=='square':x,y=(i+.5)*dx,(j+.5)*dx
    elif lattice=='hexagonal':                   # same area per particle as the square one
        w=dx*np.sqrt(2/np.sqrt(3));x,y=(i+.5*(j%2))*w,j*w*np.sqrt(3)/2
    else:raise ValueError("lattice must be 'square', 'hexagonal' or 'circular'")
    q=np.stack([x.ravel(),y.ravel()],-1)
    return q[np.hypot(*q.T)<R].astype(f32)

def simulate(grad_u,*,D,n,rho0,nu,c0,h,dt,steps,save_every,skin,rebuild_at,max_neighbours,D_shift,
             k,density,gradient,det_guard,delta,band_density,shift_density,
             search_step,search_length,search_time,follow_piece,timing,
             lattice='square',start='rest',threads=4,verbose=True):
    """Run the flow with velocity gradient grad_u in a circle of diameter D.

    Every setting is used exactly as given; nothing is chosen or corrected here.
    grad_u         : 2x2 velocity gradient, grad_u[i, j] = du_i/dx_j, zero trace
    D              : diameter of the circle
    n              : particles across the diameter
    rho0, nu       : density and kinematic viscosity
    c0             : speed of sound
    h              : smoothing length (the kernel reaches 2h)
    dt, steps      : time step and number of steps
    save_every     : steps between two saved frames
    skin           : extra distance in the neighbour list
    rebuild_at     : rebuild the list when a particle has moved rebuild_at*skin (0.5 at most)
    max_neighbours : room in the list for each particle
    D_shift        : strength of particle shifting (0 = off); real particles only
    k              : thickness of the band inside the circle where the velocity is the target (0 = no band)
    density        : 'summation', 'shepard' (summation / concentration) or 'continuity'
    gradient       : continuity only: 'standard' or 'corrected' (exact for a linear velocity)
    det_guard      : corrected gradient: if |det G| is below this, the standard form is used
    delta          : continuity only: density diffusion (Molteni and Colagrossi), 0 = off
    band_density   : 'constant' (a particle keeps the density it had when it entered the band) or 'computed'
    shift_density  : continuity only: shifting also corrects the density, d rho = grad(rho) dx
    search_step    : step along a streamline when looking for where it crosses the circle (a length)
    search_length  : longest path followed; a streamline still in the circle after it is taken as closed
    search_time    : longest time followed (nearly stagnant streamlines)
    follow_piece   : long moves along a streamline are cut into pieces with |grad_u| t at most this
    lattice        : starting positions, 'square', 'hexagonal' or 'circular'
    start          : 'rest' or 'flow' (particles start with the target velocity); band particles always
                     have the target velocity
    timing         : True: measure the time spent in each part of the run (see PARTS); False: no timers
    Images (past and future) are also saved at every frame, for the videos, and the total number of
    crossings up to every frame, for the mass flux.
    """
    from time import perf_counter
    G=np.asarray(grad_u,np.float64)
    if abs(np.trace(G))>1e-6*np.abs(G).max():raise ValueError('grad_u must have zero trace (incompressible)')
    modes={'summation':0,'shepard':1,'continuity':2}
    if density not in modes:raise ValueError("density must be 'summation', 'shepard' or 'continuity'")
    if gradient not in ('standard','corrected'):raise ValueError("gradient must be 'standard' or 'corrected'")
    if band_density not in ('constant','computed'):raise ValueError("band_density must be 'constant' or 'computed'")
    norm=np.linalg.norm(G,2);q=-np.linalg.det(G)
    if abs(q)<1e-9*norm**2:q=0.
    L=G.ravel().astype(f32);q=f32(q)
    set_num_threads(min(threads,config.NUMBA_NUM_THREADS))
    R,nu,rho0=f32(D/2),f32(nu),f32(rho0);pos=starting_positions(D/2,n,lattice);N=len(pos)
    m=f32(rho0*np.pi*R*R/N)                       # the particles fill the circle
    h,c0,dt,skin,rebuild_at=map(f32,(h,c0,dt,skin,rebuild_at));steps,every=int(steps),int(save_every);F=steps//every+1
    x=np.zeros((3*N+4000,2),f32);v=np.zeros_like(x)
    x[:N]=pos;inner=float(R)-k
    band=np.hypot(*pos.T)>inner
    if start=='flow':v[:N]=x[:N]@G.T.astype(f32)
    v[:N][band]=(x[:N][band]@G.T).astype(f32)
    FX=np.empty((F,N,2),f32);FV=np.empty_like(FX);FR=np.empty((F,N),f32)
    FG=np.zeros((F,2*N,2),f32);FK=np.zeros((F,2*N),np.int8);FN=np.zeros(F,i32)
    crossings=np.zeros(N,i32);fallback=np.zeros(N,i32);FC=np.zeros(F,np.int64);T=np.zeros(len(PARTS))
    if verbose:
        print(f'{N:,} particles ({int(band.sum()):,} in the band, {N-int(band.sum()):,} free), {steps:,} steps of {dt:.3e} = time {steps*float(dt):.4g}, {F} frames')
        print(f'density: {density}'+(f', gradient {gradient}, diffusion delta = {delta}' if density=='continuity' else '')+f'; band density {band_density}; free region of radius {float(R)-k:.3g}')
        print(f'dt / limits: sound {dt*c0/h:.3f} (keep below about 0.25), viscosity {dt*nu/h**2:.4f} (keep below about 0.125)',flush=True)
    t0=perf_counter()
    k_,last,lists,ok=_run(x,v,N,R,L,q,rho0,nu,h,m,c0,dt,steps,every,skin,rebuild_at,int(max_neighbours),f32(D_shift),
                          f32(search_step),f32(search_time),f32(search_length),f32(follow_piece/norm),f32(k),modes[density],
                          gradient=='corrected',f32(det_guard),f32(delta),band_density=='constant',bool(shift_density),
                          FX,FV,FR,FG,FK,FN,FC,crossings,fallback,bool(timing),T)
    if verbose:
        print(f'done in {perf_counter()-t0:.1f} s, {crossings.sum():,} crossings, neighbour list rebuilt {lists:,} times')
        print(f'images per frame: {FN[:k_].mean():.0f} on average; re-entries whose streamline missed the circle: {fallback.sum():,}')
    if not ok:print(f'STOPPED at step {last:,}: a particle has more than max_neighbours = {max_neighbours} neighbours, or no room for the images')
    return dict(X=FX[:k_],V=FV[:k_],rho=FR[:k_],G=FG[:k_],kind=FK[:k_],images=FN[:k_],t=np.arange(k_)*every*float(dt),R=float(R),k=float(k),
                grad_u=G,rho0=float(rho0),crossings=crossings,fallback=fallback,density=density,
                crossed=FC[:k_],c0=float(c0),h=float(h),m=float(m),nu=float(nu),dt=float(dt),
                timing=dict(zip(PARTS,T)) if timing else None)
