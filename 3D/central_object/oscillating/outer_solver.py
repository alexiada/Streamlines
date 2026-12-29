"""3D SPH in a fixed sphere for a uniform, incompressible velocity gradient that changes in time, L(t) = f(t) L0.

L0 = grad_u is constant and f(t) >= 0. The target flow is v = L(t) x. The streamlines are those of L0
and do not change; f(t) only changes the speed along them. A point moves by exp(L0 tau) x0, where
tau(t) is the integral of f. Below, L in the paths is L0 and the time along a streamline is tau.
Force: with force = True the free particles also have the acceleration (dL/dt + L^2) x of the target flow.

The same code is used for every valid L; L is not split and the
domain is a sphere of radius R = D/2.

Path of a point along the target flow: x = exp(L t) x0 (t is tau here). In 3D there is no short formula
valid for every L, so exp(L t) x0 is computed from its series, sum_k (L t)^k x0 / k!, on short
pieces of time (exp_substep: largest |L| t in one piece; exp_terms: terms of the series).

Boundary: images along the particle's own streamline, as in 2D.
  For each particle j, r_j is the time since it entered the sphere and s_j the time until it
  leaves, both along its own streamline. T_j = r_j + s_j is its transit time.
  - past image:   j moved back by T_j.    It lies s_j before the entry face.
  - future image: j moved forward by T_j. It lies r_j after the exit face.
  Images within reach of the sphere are kept. They move with the target velocity; density and
  pressure are copied from the parent. Where no streamline through the sphere passes, there are
  no images. A particle that leaves is moved back along its own streamline by its transit time.
Band: inside the sphere, within k of the faces, the velocity is the target and particles move
exactly along their streamlines. Density: summation, Shepard or continuity (see simulate).
Any consistent units. float32/int32. Wendland C2 kernel, support 2h.
"""
import math
from time import perf_counter
import numpy as np
from numba import config, njit, objmode, prange, set_num_threads

f32=np.float32
i32=np.int32

# ---------------------------------------------------------------- target flow
@njit(cache=True,fastmath=True,inline='always')
def advance(x,y,z,t,L,norm,sub,terms):
    """Point reached from (x,y,z) after time t along the target flow (t < 0: back in time)."""
    k=int(abs(t)*norm/sub)+1;d=t/f32(k)
    for _ in range(k):
        a=x;b=y;c=z;sx=x;sy=y;sz=z
        for q in range(1,terms+1):
            f=d/f32(q);A=f*(L[0]*a+L[1]*b+L[2]*c);B=f*(L[3]*a+L[4]*b+L[5]*c);C=f*(L[6]*a+L[7]*b+L[8]*c)
            a=A;b=B;c=C;sx+=a;sy+=b;sz+=c
        x=sx;y=sy;z=sz
    return x,y,z

@njit(cache=True,fastmath=True,inline='always')
def inside_box(x,y,z,half):
    """Inside the sphere (half = R)."""
    return x*x+y*y+z*z<=half*half

@njit(cache=True,fastmath=True)
def cross(x,y,z,sgn,want_inside,half,L,norm,sub,terms,step,tmax,lmax,bisections):
    """Follow the target flow from (x,y,z), forward (sgn=1) or back (sgn=-1), until the point is
    inside the sphere (want_inside) or outside it (not want_inside).

    Steps of length about 'step', then bisection. Returns time, x, y, z; time < 0 if not found
    within the time tmax or the path length lmax (for example, a closed streamline).
    """
    t=f32(0);px=x;py=y;pz=z;cap=f32(4)*step*step;length=f32(0)
    while t<tmax and length<lmax:
        u=L[0]*px+L[1]*py+L[2]*pz;v=L[3]*px+L[4]*py+L[5]*pz;w=L[6]*px+L[7]*py+L[8]*pz
        sp=f32(math.sqrt(u*u+v*v+w*w))
        dt=tmax if sp*tmax<step else step/sp
        while True:
            nx,ny,nz=advance(px,py,pz,sgn*dt,L,norm,sub,terms)
            if (nx-px)**2+(ny-py)**2+(nz-pz)**2<=cap:break
            dt*=f32(.5)
        if dt>tmax-t:dt=tmax-t;nx,ny,nz=advance(px,py,pz,sgn*dt,L,norm,sub,terms)
        if inside_box(nx,ny,nz,half)==want_inside:
            lo=f32(0);hi=dt
            for _ in range(bisections):
                mid=f32(.5)*(lo+hi);mx,my,mz=advance(px,py,pz,sgn*mid,L,norm,sub,terms)
                if inside_box(mx,my,mz,half)==want_inside:hi=mid
                else:lo=mid
            qx,qy,qz=advance(px,py,pz,sgn*hi,L,norm,sub,terms)
            return t+hi,qx,qy,qz
        length+=f32(math.sqrt((nx-px)**2+(ny-py)**2+(nz-pz)**2));t+=dt;px=nx;py=ny;pz=nz
    return f32(-1),x,y,z

# ---------------------------------------------------------------- boundary
@njit(cache=True,fastmath=True,parallel=True)
def find_images(x,n,half,reach,L,norm,sub,terms,step,tmax,lmax,bisections,img,ok):
    """Past and future image of every particle (ok = 0 if not kept).

    A streamline can leave the sphere and come back. On the piece outside, between an exit and
    the next entry, a point is kept only as the image nearer in time (future image: after the
    exit; past image: before the entry), so that every point outside is covered once.
    """
    a=half+reach
    for i in prange(n):
        ok[i,0]=0;ok[i,1]=0
        s,ex,ey,ez=cross(x[i,0],x[i,1],x[i,2],f32(1),False,half,L,norm,sub,terms,step,tmax,lmax,bisections)    # exit, after s
        if s<f32(0):continue
        r,nx,ny,nz=cross(x[i,0],x[i,1],x[i,2],f32(-1),False,half,L,norm,sub,terms,step,tmax,lmax,bisections)   # entry, r ago
        if r<f32(0):continue
        X,Y,Z=advance(nx,ny,nz,-s,L,norm,sub,terms)                                                              # past: T back
        if not inside_box(X,Y,Z,half) and X*X+Y*Y+Z*Z<a*a:
            b,_,_,_=cross(X,Y,Z,f32(-1),True,half,L,norm,sub,terms,step,s,lmax,bisections)                      # previous exit, if nearer than s
            if b<f32(0):img[i,0,0]=X;img[i,0,1]=Y;img[i,0,2]=Z;ok[i,0]=1
        X,Y,Z=advance(ex,ey,ez,r,L,norm,sub,terms)                                                               # future: T forward
        if not inside_box(X,Y,Z,half) and X*X+Y*Y+Z*Z<a*a:
            e,_,_,_=cross(X,Y,Z,f32(1),True,half,L,norm,sub,terms,step,r,lmax,bisections)                       # next entry, if nearer than r
            if e<f32(0) or e>=r:img[i,1,0]=X;img[i,1,1]=Y;img[i,1,2]=Z;ok[i,1]=1

@njit(cache=True,fastmath=True)
def make_ghosts(x,n,img,ok,parent,kind):
    """Put the kept images after the n real particles. kind: 0 past, 1 future."""
    m=0
    for i in range(n):
        for k in range(2):
            if ok[i,k]:
                if n+m>=len(x):return -1
                for d in range(3):x[n+m,d]=img[i,k,d]
                parent[m]=i;kind[m]=k;m+=1
    return m

@njit(cache=True,fastmath=True,parallel=True)
def move_ghosts(x,v,n,m,L,Lt,norm,sub,terms,dtau):
    """Images move with the target flow; velocity = target at their position."""
    for g in prange(n,n+m):
        X,Y,Z=advance(x[g,0],x[g,1],x[g,2],dtau,L,norm,sub,terms);x[g,0]=X;x[g,1]=Y;x[g,2]=Z
        for d in range(3):v[g,d]=Lt[3*d]*X+Lt[3*d+1]*Y+Lt[3*d+2]*Z

@njit(cache=True,fastmath=True,parallel=True)
def re_enter(x,v,vh,n,half,L,Lt,norm,sub,terms,step,tmax,lmax,bisections,moved,fell):
    """A particle that has left goes back along its own streamline by its transit time.

    Back in time it reaches the exit (after t1), then the entry (after t2 more). It is placed
    t1 after the entry, with the target velocity. If its streamline does not pass through the
    sphere, the streamline through the nearest point of the sphere is used instead, with
    t1 = distance outside / target speed there (counted in 'fell').
    """
    for i in prange(n):
        moved[i]=0;fell[i]=0
        X=x[i,0];Y=x[i,1];Z=x[i,2]
        if inside_box(X,Y,Z,half):continue
        t1,px,py,pz=cross(X,Y,Z,f32(-1),True,half,L,norm,sub,terms,step,tmax,lmax,bisections)
        done=False
        if t1>=f32(0):
            t2,ex,ey,ez=cross(px,py,pz,f32(-1),False,half,L,norm,sub,terms,step,tmax,lmax,bisections)
            if t2>=f32(0):
                X,Y,Z=advance(ex,ey,ez,t1,L,norm,sub,terms)
                done=inside_box(X,Y,Z,half)
        if not done:
            r_=f32(math.sqrt(x[i,0]**2+x[i,1]**2+x[i,2]**2));px=x[i,0]*half/r_;py=x[i,1]*half/r_;pz=x[i,2]*half/r_   # nearest point of the sphere
            u=L[0]*px+L[1]*py+L[2]*pz;w=L[3]*px+L[4]*py+L[5]*pz;q=L[6]*px+L[7]*py+L[8]*pz
            t1=f32(math.sqrt((x[i,0]-px)**2+(x[i,1]-py)**2+(x[i,2]-pz)**2)/max(math.sqrt(u*u+w*w+q*q),1e-20))
            t2,ex,ey,ez=cross(px,py,pz,f32(-1),False,half,L,norm,sub,terms,step,tmax,lmax,bisections)
            if t2>=f32(0):X,Y,Z=advance(ex,ey,ez,t1,L,norm,sub,terms)
            else:X=px;Y=py;Z=pz
            r_=f32(math.sqrt(X*X+Y*Y+Z*Z))
            if r_>half:X*=half/r_;Y*=half/r_;Z*=half/r_
            fell[i]=1
        x[i,0]=X;x[i,1]=Y;x[i,2]=Z;moved[i]=1
        for d in range(3):U=Lt[3*d]*X+Lt[3*d+1]*Y+Lt[3*d+2]*Z;v[i,d]=U;vh[i,d]=U

# ---------------------------------------------------------------- neighbours
@njit(cache=True,fastmath=True)
def cell_list(x,N,lo,cell,nc,start,order):
    key=np.empty(N,np.int32);start[:]=0
    for i in range(N):
        q=0
        for d in range(3):q=q*nc+min(nc-1,max(0,int((x[i,d]-lo)/cell)))
        key[i]=q;start[q+1]+=1
    for c in range(nc**3):start[c+1]+=start[c]
    fill=start[:-1].copy()
    for i in range(N):order[fill[key[i]]]=i;fill[key[i]]+=1

@njit(cache=True,fastmath=True,parallel=True)
def neighbour_list(x,n,lo,cell,nc,start,order,reach,count,nbr):
    """Full list for the particles of the fluid."""
    cap=nbr.shape[1];r2=reach*reach
    for i in prange(n):
        c=0
        X=x[i,0];Y=x[i,1];Z=x[i,2]
        p=int((X-lo)/cell);q=int((Y-lo)/cell);r=int((Z-lo)/cell)
        for a in range(max(0,p-1),min(nc,p+2)):
            for b in range(max(0,q-1),min(nc,q+2)):
                row=(a*nc+b)*nc
                for k in range(start[row+max(0,r-1)],start[row+min(nc-1,r+1)+1]):
                    j=order[k];dx=X-x[j,0];dy=Y-x[j,1];dz=Z-x[j,2]
                    if dx*dx+dy*dy+dz*dz<r2 and j!=i:
                        if c<cap:nbr[i,c]=j
                        c+=1
        count[i]=c

# ---------------------------------------------------------------- physics
@njit(cache=True,fastmath=True,parallel=True)
def density(x,n,count,nbr,h,m,rho0,c0,rho,P):
    """Summation. P = p/rho^2."""
    wn=m*f32(21)/(f32(16)*f32(math.pi)*h*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        X=x[i,0];Y=x[i,1];Z=x[i,2];s=f32(1)
        for c in range(count[i]):
            j=nbr[i,c];dx=X-x[j,0];dy=Y-x[j,1];dz=Z-x[j,2];r2=dx*dx+dy*dy+dz*dz
            if r2<s2:
                q=f32(math.sqrt(r2))*ih;t=f32(1)-f32(.5)*q;t*=t
                s+=t*t*(f32(2)*q+f32(1))
        rho[i]=s*wn;P[i]=c0*c0*(rho[i]-rho0)/(rho[i]*rho[i])

@njit(cache=True,fastmath=True,parallel=True)
def acceleration(x,v,n,count,nbr,h,m,nu,rho,P,acc,inner,A):
    """Pressure and viscous acceleration of the free particles, plus the added force per unit mass A x.
    Band particles move exactly along their
    streamlines and never use an acceleration, so theirs is not computed (set to 0)."""
    gn=-m*f32(105)/(f32(16)*f32(math.pi)*h*h*h*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    eps=f32(.01)*h*h;visc=f32(20)*nu              # 20 = 4(d+2) in three dimensions
    for i in prange(n):
        if in_band(x[i,0],x[i,1],x[i,2],inner):acc[i,0]=f32(0);acc[i,1]=f32(0);acc[i,2]=f32(0);continue
        X=x[i,0];Y=x[i,1];Z=x[i,2];U=v[i,0];V=v[i,1];W=v[i,2];Pi=P[i];ri=rho[i]
        ax=f32(0);ay=f32(0);az=f32(0)
        for c in range(count[i]):
            j=nbr[i,c];dx=X-x[j,0];dy=Y-x[j,1];dz=Z-x[j,2];r2=dx*dx+dy*dy+dz*dz
            if r2<s2:
                t=f32(1)-f32(.5)*f32(math.sqrt(r2))*ih
                g=gn*t*t*t*(Pi+P[j]-visc*((U-v[j,0])*dx+(V-v[j,1])*dy+(W-v[j,2])*dz)/((r2+eps)*(ri+rho[j])))
                ax-=g*dx;ay-=g*dy;az-=g*dz
        acc[i,0]=ax+A[0]*X+A[1]*Y+A[2]*Z;acc[i,1]=ay+A[3]*X+A[4]*Y+A[5]*Z;acc[i,2]=az+A[6]*X+A[7]*Y+A[8]*Z

# ---------------------------------------------------------------- band and density options
@njit(cache=True,fastmath=True,inline='always')
def in_band(x,y,z,inner):
    """True if the point is in the band: farther than inner = R - k from the centre."""
    return x*x+y*y+z*z>inner*inner

@njit(cache=True,fastmath=True,parallel=True)
def drift(x,v,vh,acc,ref,n,dt,dtau,rho,rhoh,drho,continuity,inner,L,Lt,norm,sub,terms):
    """Free particles: half kick and full move (leapfrog). Band particles: exact move along the
    streamline, target velocity. A free particle that moves into the band takes the target velocity."""
    far=f32(0)
    for i in prange(n):
        if in_band(x[i,0],x[i,1],x[i,2],inner):
            X,Y,Z=advance(x[i,0],x[i,1],x[i,2],dtau,L,norm,sub,terms);x[i,0]=X;x[i,1]=Y;x[i,2]=Z
            for d in range(3):U=Lt[3*d]*X+Lt[3*d+1]*Y+Lt[3*d+2]*Z;v[i,d]=U;vh[i,d]=U
        else:
            for d in range(3):
                vh[i,d]=v[i,d]+f32(.5)*dt*acc[i,d];v[i,d]+=dt*acc[i,d]       # v: predicted, for viscosity
                x[i,d]+=dt*vh[i,d]
            if in_band(x[i,0],x[i,1],x[i,2],inner):
                X=x[i,0];Y=x[i,1];Z=x[i,2]
                for d in range(3):U=Lt[3*d]*X+Lt[3*d+1]*Y+Lt[3*d+2]*Z;v[i,d]=U;vh[i,d]=U
        if continuity:
            rhoh[i]=rho[i]+f32(.5)*dt*drho[i];rho[i]+=dt*drho[i]                  # predicted
        s=f32(0)
        for d in range(3):q=x[i,d]-ref[i,d];s+=q*q
        far=max(far,s)
    return far

@njit(cache=True,fastmath=True,parallel=True)
def kick(x,v,vh,acc,n,dt,rho,rhoh,drho,continuity,inner):
    """Second half kick, free particles only (band particles keep the target velocity)."""
    for i in prange(n):
        if not in_band(x[i,0],x[i,1],x[i,2],inner):
            for d in range(3):v[i,d]=vh[i,d]+f32(.5)*dt*acc[i,d]
        if continuity:rho[i]=rhoh[i]+f32(.5)*dt*drho[i]

@njit(cache=True,fastmath=True,parallel=True)
def keep_band_density(x,n,inner,was_band,rho_keep,rho,rho0,c0,P):
    """Band density 'constant': a particle keeps the density it had when it entered the band."""
    for i in prange(n):
        b=in_band(x[i,0],x[i,1],x[i,2],inner)
        if b and not was_band[i]:rho_keep[i]=rho[i]
        if b:rho[i]=rho_keep[i];P[i]=c0*c0*(rho[i]-rho0)/(rho[i]*rho[i])
        was_band[i]=b

@njit(cache=True,fastmath=True,parallel=True)
def shepard(x,n,count,nbr,h,m,rho0,c0,rho,rho_new,P):
    """Summation divided by the concentration: rho_i = sum m W / sum (m/rho_j) W (rho_j of the previous step)."""
    s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        X=x[i,0];Y=x[i,1];Z=x[i,2];s=f32(1);c=f32(1)/rho[i]
        for k in range(count[i]):
            j=nbr[i,k];dx=X-x[j,0];dy=Y-x[j,1];dz=Z-x[j,2];r2=dx*dx+dy*dy+dz*dz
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
    gn=-m*f32(105)/(f32(16)*f32(math.pi)*h*h*h*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        if frozen and in_band(x[i,0],x[i,1],x[i,2],inner):drho[i]=f32(0);continue
        xi=x[i,0];yi=x[i,1];zi=x[i,2];ri=rho[i]
        std=f32(0);dif=f32(0)
        a00=f32(0);a01=f32(0);a02=f32(0);a10=f32(0);a11=f32(0);a12=f32(0);a20=f32(0);a21=f32(0);a22=f32(0)   # A = sum V (v_j - v_i) (x) grad W
        g00=f32(0);g01=f32(0);g02=f32(0);g10=f32(0);g11=f32(0);g12=f32(0);g20=f32(0);g21=f32(0);g22=f32(0)   # G = sum V (x_j - x_i) (x) grad W
        for k in range(count[i]):
            j=nbr[i,k];X=x[j,0]-xi;Y=x[j,1]-yi;Z=x[j,2]-zi;r2=X*X+Y*Y+Z*Z
            if r2<s2:
                t=f32(1)-f32(.5)*f32(math.sqrt(r2))*ih;t3=gn*t*t*t           # m W'/r  (grad_i W_ij = (t3/m) (x_i - x_j))
                U=v[j,0]-v[i,0];V=v[j,1]-v[i,1];W=v[j,2]-v[i,2]
                std+=t3*(U*X+V*Y+W*Z)                                        # m (v_i - v_j).grad_i W_ij
                g=t3/rho[j]                                                  # V_j grad_i W_ij = -g (X, Y, Z)
                dif-=f32(2)*(rho[j]-ri)*g
                if corrected:
                    gx=-g*X;gy=-g*Y;gz=-g*Z
                    a00+=U*gx;a01+=U*gy;a02+=U*gz;a10+=V*gx;a11+=V*gy;a12+=V*gz;a20+=W*gx;a21+=W*gy;a22+=W*gz
                    g00+=X*gx;g01+=X*gy;g02+=X*gz;g10+=Y*gx;g11+=Y*gy;g12+=Y*gz;g20+=Z*gx;g21+=Z*gy;g22+=Z*gz
        r=std
        if corrected:
            c00=g11*g22-g12*g21;c01=g12*g20-g10*g22;c02=g10*g21-g11*g20
            e=g00*c00+g01*c01+g02*c02
            if abs(e)>=det_guard:
                c10=g02*g21-g01*g22;c11=g00*g22-g02*g20;c12=g01*g20-g00*g21
                c20=g01*g12-g02*g11;c21=g02*g10-g00*g12;c22=g00*g11-g01*g10
                # G^-1[b,a] = cofactor[a,b]/det, so trace(A G^-1) = sum_ab A[a,b] cofactor[a,b] / det
                div=(a00*c00+a01*c01+a02*c02+a10*c10+a11*c11+a12*c12+a20*c20+a21*c21+a22*c22)/e
                r=-ri*div
        drho[i]=r+delta*h*c0*dif

@njit(cache=True,fastmath=True,parallel=True)
def shift(x,v,n,count,nbr,h,m,rho,Ddt,dx,dv,drh,inner,fix_density):
    """Particle shifting: dx = -D dt grad(C), then dv = grad(v) dx (as in 2D); and, if fix_density,
    d rho = grad(rho) dx. Free particles only."""
    gn=m*f32(105)/(f32(16)*f32(math.pi)*h*h*h*h*h);s2=f32(4)*h*h;ih=f32(1)/h
    for i in prange(n):
        for d in range(3):dx[i,d]=f32(0);dv[i,d]=f32(0)
        drh[i]=f32(0)
        if in_band(x[i,0],x[i,1],x[i,2],inner):continue
        a=f32(0);b=f32(0);c=f32(0)
        xx=f32(0);xy=f32(0);xz=f32(0);yy=f32(0);yz=f32(0);zz=f32(0)
        ux=f32(0);uy=f32(0);uz=f32(0);vx=f32(0);vy=f32(0);vz=f32(0);wx=f32(0);wy=f32(0);wz=f32(0);ex=f32(0);ey=f32(0);ez=f32(0)
        for k in range(count[i]):
            j=nbr[i,k];X=x[j,0]-x[i,0];Y=x[j,1]-x[i,1];Z=x[j,2]-x[i,2];r2=X*X+Y*Y+Z*Z
            if r2<s2:
                t=f32(1)-f32(.5)*f32(math.sqrt(r2))*ih;g=gn*t*t*t/rho[j]
                a+=g*X;b+=g*Y;c+=g*Z
                xx+=g*X*X;xy+=g*X*Y;xz+=g*X*Z;yy+=g*Y*Y;yz+=g*Y*Z;zz+=g*Z*Z
                U=g*(v[j,0]-v[i,0]);V=g*(v[j,1]-v[i,1]);W=g*(v[j,2]-v[i,2]);Rr=g*(rho[j]-rho[i])
                ux+=U*X;uy+=U*Y;uz+=U*Z;vx+=V*X;vy+=V*Y;vz+=V*Z;wx+=W*X;wy+=W*Y;wz+=W*Z;ex+=Rr*X;ey+=Rr*Y;ez+=Rr*Z
        a*=-Ddt;b*=-Ddt;c*=-Ddt
        A=yy*zz-yz*yz;B=xz*yz-xy*zz;C=xy*yz-xz*yy;E=xx*zz-xz*xz;F=xy*xz-xx*yz;G=xx*yy-xy*xy
        det=xx*A+xy*B+xz*C
        p=(A*a+B*b+C*c)/det;q=(B*a+E*b+F*c)/det;r=(C*a+F*b+G*c)/det      # corrected gradient
        dx[i,0]=a;dx[i,1]=b;dx[i,2]=c
        dv[i,0]=ux*p+uy*q+uz*r;dv[i,1]=vx*p+vy*q+vz*r;dv[i,2]=wx*p+wy*q+wz*r
        if fix_density:drh[i]=ex*p+ey*q+ez*r
    for i in prange(n):
        for d in range(3):x[i,d]+=dx[i,d];v[i,d]+=dv[i,d]
        rho[i]+=drh[i]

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
       'neighbour list (and sorting)','density','forces (free particles only)','shifting','saving frames')

# ---------------------------------------------------------------- time loop
@njit(cache=True,fastmath=True)
def _run(x,v,n,R,L,L2,ft,dft,dtau,force,norm,sub,terms,step,tmax,lmax,bisections,rho0,nu,h,m,c0,dt,steps,every,skin,rebuild_at,max_neighbours,
         D_shift,shift_every,k_band,mode,corrected,det_guard,delta,frozen,fix_density,FX,FV,FR,FG,FK,FN,FC,timing,T):
    half=R;reach=f32(2)*h+skin;limit2=(rebuild_at*skin)**2;cap=len(x);inner=half-k_band
    continuity=mode==2
    vh=np.zeros((n,3),np.float32);acc=np.zeros((n,3),np.float32);ref=x[:n].copy()
    sx=np.zeros((n,3),np.float32);sv=np.zeros((n,3),np.float32);sr=np.zeros(n,np.float32)
    rho=np.full(cap,rho0,np.float32);P=np.zeros(cap,np.float32);ident=np.arange(n,dtype=np.int32)
    rho_new=np.zeros(n,np.float32);rhoh=np.zeros(n,np.float32);drho=np.zeros(n,np.float32);rho_keep=np.full(n,rho0,np.float32)
    was_band=np.zeros(n,np.bool_)
    for i in range(n):was_band[i]=in_band(x[i,0],x[i,1],x[i,2],inner)
    img=np.zeros((n,2,3),np.float32);ok=np.zeros((n,2),np.int8);moved=np.zeros(n,np.int8);fell=np.zeros(n,np.int8)
    parent=np.empty(cap,np.int32);kind=np.empty(cap,np.int8);order=np.empty(cap,np.int32)
    count=np.zeros(n,np.int32);nbr=np.empty((n,max_neighbours),np.int32)
    size=half+reach
    nc=max(1,int(f32(2)*size/reach));cell=f32(2)*size/nc;lo=-size;start=np.empty(nc**3+1,np.int32)
    frame=0;lists=0;crossings=0;fallbacks=0;g=0;far=f32(1e30);c=clock(timing)
    Lt=np.zeros(9,np.float32);A=np.zeros(9,np.float32)
    for step_ in range(steps+1):
        for d in range(9):
            Lt[d]=ft[step_]*L[d]                                                     # L(t)
            if force:A[d]=dft[step_]*L[d]+ft[step_]*ft[step_]*L2[d]                  # dL/dt + L^2
        if step_>0:
            far=drift(x,v,vh,acc,ref,n,dt,dtau[step_],rho,rhoh,drho,continuity,inner,L,Lt,norm,sub,terms);c=lap(T,0,c,timing)
            move_ghosts(x,v,n,g,L,Lt,norm,sub,terms,dtau[step_]);c=lap(T,1,c,timing)
        if step_==0 or far>limit2:
            re_enter(x,v,vh,n,half,L,Lt,norm,sub,terms,step,tmax,lmax,bisections,moved,fell)
            crossings+=int(moved.sum());fallbacks+=int(fell.sum());c=lap(T,1,c,timing)
            # Sort the particles in space (faster memory access); every per-particle array follows.
            cell_list(x,n,lo,cell,nc,start,order);q=order[:n].copy()
            x[:n]=x[:n][q];v[:n]=v[:n][q];vh[:]=vh[q];ident[:]=ident[q]
            rho[:n]=rho[:n][q];rhoh[:]=rhoh[q];drho[:]=drho[q];rho_keep[:]=rho_keep[q];was_band[:]=was_band[q];c=lap(T,2,c,timing)
            # New images and new neighbours.
            find_images(x,n,half,reach,L,norm,sub,terms,step,tmax,lmax,bisections,img,ok)
            g=make_ghosts(x,n,img,ok,parent,kind)
            if g<0:return frame,step_,lists,crossings,fallbacks,0
            move_ghosts(x,v,n,g,L,Lt,norm,sub,terms,f32(0))
            for q_ in range(g):rho[n+q_]=rho[parent[q_]]
            c=lap(T,1,c,timing)
            cell_list(x,n+g,lo,cell,nc,start,order)
            neighbour_list(x,n,lo,cell,nc,start,order,reach,count,nbr);lists+=1
            if count.max()>max_neighbours:return frame,step_,lists,crossings,fallbacks,int(count.max())
            ref[:]=x[:n];c=lap(T,2,c,timing)
        if mode==0:density(x,n,count,nbr,h,m,rho0,c0,rho,P)
        elif mode==1:shepard(x,n,count,nbr,h,m,rho0,c0,rho,rho_new,P)
        else:pressure(n,rho,rho0,c0,P)
        if frozen and not continuity:keep_band_density(x,n,inner,was_band,rho_keep,rho,rho0,c0,P)
        c=lap(T,3,c,timing)
        for q_ in range(g):rho[n+q_]=rho[parent[q_]];P[n+q_]=P[parent[q_]]
        c=lap(T,1,c,timing)
        if continuity:continuity_rate(x,v,n,count,nbr,h,m,rho,c0,corrected,det_guard,delta,frozen,inner,drho);c=lap(T,3,c,timing)
        acceleration(x,v,n,count,nbr,h,m,nu,rho,P,acc,inner,A);c=lap(T,4,c,timing)
        if step_>0:kick(x,v,vh,acc,n,dt,rho,rhoh,drho,continuity,inner);c=lap(T,0,c,timing)
        if D_shift>0 and step_%shift_every==0:shift(x,v,n,count,nbr,h,m,rho,D_shift*dt*shift_every,sx,sv,sr,inner,fix_density and continuity);c=lap(T,5,c,timing)
        if step_%every==0:
            for i in range(n):
                j=ident[i];FR[frame,j]=rho[i]
                for d in range(3):FX[frame,j,d]=x[i,d];FV[frame,j,d]=v[i,d]
            FG[frame,:g]=x[n:n+g];FK[frame,:g]=kind[:g];FN[frame]=g;FC[frame]=crossings
            frame+=1
            c=lap(T,6,c,timing)
    return frame,step_,lists,crossings,fallbacks,-1

def check_flow(grad_u):
    """Raise an error if grad_u cannot be a steady incompressible flow.

    Incompressible: zero trace. Steady: the acceleration (grad_u)^2 x must be a pressure gradient,
    so (grad_u)^2 must be symmetric.
    """
    G=np.asarray(grad_u,np.float64);size=np.abs(G).max();small=1e-6*size
    if G.shape!=(3,3):raise ValueError('grad_u must be 3x3')
    if abs(np.trace(G))>small:raise ValueError('grad_u must have zero trace (incompressible)')
    G2=G@G
    if np.abs(G2-G2.T).max()>small*size:
        raise ValueError('This flow cannot be steady: (grad_u)^2 is not symmetric. The flow stretches or turns '
                         'its own rotation axis, so the rotation would change in time.')
    return G

def simulate(grad_u,*,f,df,tau,force,D,n,rho0,nu,c0,h,dt,steps,save_every,skin,rebuild_at,max_neighbours,D_shift,shift_every,
             k,density,gradient,det_guard,delta,band_density,shift_density,
             search_step,search_length,search_time,bisections,exp_substep,exp_terms,timing,
             start='rest',threads=4,verbose=True):
    """Run the flow with velocity gradient L(t) = f(t) grad_u in a sphere of diameter D.

    Every setting is used exactly as given; nothing is chosen or corrected here.
    grad_u         : the constant matrix L0
    f, df, tau     : functions of time: f(t) >= 0, its derivative, and its integral from 0 to t
    force          : True: add the acceleration (dL/dt + L^2) x to the free particles; False: do not
    D, n           : diameter of the sphere and particles across the diameter
    rho0, nu, c0   : density, kinematic viscosity, speed of sound
    h              : smoothing length (the kernel reaches 2h)
    dt, steps      : time step and number of steps
    save_every     : steps between two saved frames
    skin           : extra distance in the neighbour list
    rebuild_at     : rebuild the list when a particle has moved rebuild_at*skin (0.5 at most)
    max_neighbours : room in the list for each particle
    D_shift        : strength of particle shifting (0 = off); free particles only
    shift_every    : steps between two shifts (each one is shift_every times larger)
    k              : thickness of the band inside the sphere where the velocity is the target (0 = no band)
    density        : 'summation', 'shepard' (summation / concentration) or 'continuity'
    gradient       : continuity only: 'standard' or 'corrected' (exact for a linear velocity)
    det_guard      : corrected gradient: if |det G| is below this, the standard form is used
    delta          : continuity only: density diffusion (Molteni and Colagrossi), 0 = off
    band_density   : 'constant' (a particle keeps the density it had when it entered the band) or 'computed'
    shift_density  : continuity only: shifting also corrects the density, d rho = grad(rho) dx
    search_step    : step along a streamline when looking for where it crosses the sphere (a length)
    search_length  : longest path followed; a streamline still in the sphere after it is taken as closed
    search_time    : longest time followed (for nearly stagnant streamlines)
    bisections     : halvings used to find the crossing point after a step has crossed
    exp_substep    : largest |grad_u| t in one piece of exp(grad_u t) x
    exp_terms      : terms of the series of exp(grad_u t) x in each piece
    start          : 'rest' or 'flow' (particles start with the target velocity); band particles always
                     have the target velocity
    timing         : True: measure the time spent in each part of the run (see PARTS); False: no timers
    Positions and velocities are in the original axes. Images (past and future) are saved too, and the
    total number of crossings up to every frame, for the mass flux.
    """
    from time import perf_counter
    G=check_flow(grad_u);set_num_threads(min(threads,config.NUMBA_NUM_THREADS))
    times=np.arange(int(steps)+1)*float(dt);ft,dft,taut=(np.array([float(q(t)) for t in times]) for q in (f,df,tau))
    if ft.min()<-1e-9*np.abs(ft).max():raise ValueError('f(t) must not be negative: the flow would run backwards along the streamlines')
    dtau=np.diff(taut,prepend=taut[0])                                       # advance along the streamlines in each step
    modes={'summation':0,'shepard':1,'continuity':2}
    if density not in modes:raise ValueError("density must be 'summation', 'shepard' or 'continuity'")
    if gradient not in ('standard','corrected'):raise ValueError("gradient must be 'standard' or 'corrected'")
    if band_density not in ('constant','computed'):raise ValueError("band_density must be 'constant' or 'computed'")
    norm=np.abs(G).sum(1).max()                                             # largest row sum: a bound of |grad_u|
    dxp=D/n;R=D/2;kk=math.ceil(R/dxp);z=(np.arange(-kk,kk)+.5)*dxp                          # cubic lattice cut to a sphere
    q=np.stack(np.meshgrid(z,z,z,indexing='ij'),-1).reshape(-1,3);q=q[np.linalg.norm(q,axis=1)<R].astype(f32);N=len(q)
    MASS=rho0*4/3*np.pi*R**3/N                                                                # the particles fill the sphere
    x=np.zeros((3*N,3),f32);v=np.zeros_like(x);x[:N]=q;Lf=G.ravel().astype(f32)
    band=np.linalg.norm(q,axis=1)>R-k
    G0=ft[0]*G                                                               # L at the start
    if start=='flow':v[:N]=q@G0.T.astype(f32)
    v[:N][band]=(q[band]@G0.T).astype(f32)
    steps,every=int(steps),int(save_every);F=steps//every+1
    FX=np.empty((F,N,3),f32);FV=np.empty_like(FX);FR=np.empty((F,N),f32)
    FG=np.zeros((F,2*N,3),f32);FK=np.zeros((F,2*N),np.int8);FN=np.zeros(F,i32);FC=np.zeros(F,np.int64);T=np.zeros(len(PARTS))
    if verbose:
        print(f'{N:,} particles ({int(band.sum()):,} in the band, {N-int(band.sum()):,} free), {steps:,} steps of {dt:.3e} = time {steps*dt:.4g}, {F} frames')
        print(f'density: {density}'+(f', gradient {gradient}, diffusion delta = {delta}' if density=='continuity' else '')+f'; band density {band_density}; free sphere of radius {R-k:.3g}')
        print('force (dL/dt + L^2) x on the free particles: '+('on' if force else 'off'))
        print(f'dt / limits: sound {dt*c0/h:.3f} (keep below about 0.25), viscosity {dt*nu/h**2:.4f} (keep below about 0.1)',flush=True)
    t0=perf_counter()
    k_,last,lists,crossings,fallbacks,bad=_run(x,v,N,f32(R),Lf,(G@G).ravel().astype(f32),ft.astype(f32),dft.astype(f32),dtau.astype(f32),bool(force),f32(norm),f32(exp_substep),int(exp_terms),f32(search_step),f32(search_time),
                                               f32(search_length),int(bisections),f32(rho0),f32(nu),f32(h),f32(MASS),f32(c0),f32(dt),steps,every,
                                               f32(skin),f32(rebuild_at),int(max_neighbours),f32(D_shift),int(shift_every),f32(k),modes[density],
                                               gradient=='corrected',f32(det_guard),f32(delta),band_density=='constant',bool(shift_density),FX,FV,FR,FG,FK,FN,FC,bool(timing),T)
    if verbose:
        print(f'done in {perf_counter()-t0:.1f} s, {crossings:,} crossings, neighbour list rebuilt {lists:,} times')
        print(f'images per frame: {FN[:k_].mean():.0f} on average; re-entries whose streamline missed the sphere: {fallbacks:,}')
    if bad>=0:print(f'STOPPED at step {last:,}: '+(f'a particle has {bad} neighbours, more than max_neighbours = {max_neighbours}' if bad else 'no room for the images'))
    return dict(X=FX[:k_],V=FV[:k_],rho=FR[:k_],G=FG[:k_],kind=FK[:k_],images=FN[:k_],t=np.arange(k_)*every*float(dt),D=float(D),R=float(R),k=float(k),
                rho0=float(rho0),grad_u=G,f=ft[::every][:k_],df=dft[::every][:k_],force=bool(force),crossings=crossings,fallbacks=fallbacks,density=density,
                crossed=FC[:k_],c0=float(c0),h=float(h),m=float(MASS),nu=float(nu),dt=float(dt),
                timing=dict(zip(PARTS,T)) if timing else None)
