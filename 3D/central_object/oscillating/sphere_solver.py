"""Fixed rigid sphere at the centre of a spherical domain, in an oscillating shear with the added force.

Flow: L(t) = f(t) L0 with f(t) = sin(omega t). Womersley number Wo = a (omega/nu)^(1/2).
Force: every free particle has the extra acceleration (dL/dt + L^2) x of the undisturbed flow.

Outer boundary: outer_solver.py is the time-dependent solver of the empty domain, unchanged
(time_dependent/sphere/sph_solver_3d_sphere_time_dependent.py). In the band (thickness k = 2h) the
velocity L(t) x is imposed, and a particle that leaves goes back along its own streamline. When
f < 0 the flow runs backwards, so the streamline is followed in the opposite direction.
Band density: 'constant' (a particle keeps the density it had when it entered the band) or 'computed'
(it changes with the same equation as in the core).
Density at re-entry: 'rho0' (it starts again from rho0) or 'exit' (it keeps the density it had).
There are no past or future images: with k = 2h no free particle reaches the empty region outside.

Central sphere: frozen particles in concentric layers, 2h thick. Their velocity and pressure are
extrapolated from the fluid at every step (Adami, Hu and Adams 2012, doi:10.1016/j.jcp.2012.05.005),
and the pressure includes the added force.

Two groups of particles, given by their limits [start, end) in the arrays:
    group_fluid = [0, n)          moved, sorted in space
    group_solid = [n, n + ns)     never moved, never sorted
Reals are float32; group limits are int64; neighbour indices are int32. Nothing runs on import.
"""
import hashlib
import json
import math
import os
from pathlib import Path
from time import perf_counter
import numpy as np
from numba import njit, objmode, prange, set_num_threads, config
import outer_solver as O

f32=np.float32
i64=np.int64
PARTS=('time integration','re-entry along the streamlines','neighbour list (and sorting)','pressure',
       'density rate and forces','shifting','saving','central sphere: velocity and pressure','force, torque, stresslet and profiles')

# ---------------------------------------------------------------- central sphere
def solid_layers(a,dx,layers):
    """Frozen particles on concentric spheres of radius a - dx/2, a - 3dx/2, ...

    Each layer has as many particles as its volume (thickness dx) divided by dx^3, placed at equal
    distances along a spiral from pole to pole, so that they are evenly spaced.
    """
    out=[]
    for l in range(layers):
        r=a-(l+.5)*dx
        N=int(round(4/3*np.pi*((r+dx/2)**3-(r-dx/2)**3)/dx**3))
        q=np.arange(N)+.5;z=1-2*q/N;phi=np.pi*(1+5**.5)*q;s=np.sqrt(1-z*z)
        out.append(r*np.stack((s*np.cos(phi),s*np.sin(phi),z),1))
    return np.concatenate(out)

@njit(cache=True,fastmath=True,parallel=True)
def solid_states(x,v,rho,P,group_fluid,group_solid,count,nbr,h,rho0,c0,A):
    """Velocity and pressure of the frozen particles, from the fluid particles within 2h.

    u~ = sum u_f W / sum W over group_fluid. The sphere is at rest, so the velocity is -u~ (no slip).
    p = [sum p_f W + g . sum rho_f (x_s - x_f) W] / sum W (Adami et al. 2012, wall at rest),
    where g = A x_s is the added force per unit mass at the frozen particle s. The density is the one
    that gives p. P = p/rho^2.
    """
    ih=f32(1)/h
    for s in prange(group_solid[0],group_solid[1]):
        sw=f32(0);sp=f32(0);sx=f32(0);sy=f32(0);sz=f32(0)
        a=x[s,0];b=x[s,1];c=x[s,2]
        gx=A[0]*a+A[1]*b+A[2]*c;gy=A[3]*a+A[4]*b+A[5]*c;gz=A[6]*a+A[7]*b+A[8]*c      # added force per unit mass
        for k in range(count[s]):
            j=nbr[s,k]
            if j>=group_fluid[1]:continue
            X=x[j,0]-x[s,0];Y=x[j,1]-x[s,1];Z=x[j,2]-x[s,2]
            q=f32(math.sqrt(X*X+Y*Y+Z*Z))*ih;t=max(f32(0),f32(1)-f32(.5)*q);t*=t;w=t*t*(f32(2)*q+f32(1))
            sw+=w;sp+=w*(rho[j]*rho[j]*P[j]-rho[j]*(gx*X+gy*Y+gz*Z));sx+=w*v[j,0];sy+=w*v[j,1];sz+=w*v[j,2]
        if sw>f32(1e-6):
            p=sp/sw;rho[s]=rho0+p/(c0*c0);P[s]=p/(rho[s]*rho[s])
            v[s,0]=-sx/sw;v[s,1]=-sy/sw;v[s,2]=-sz/sw
        else:                                                           # no fluid within 2h
            rho[s]=rho0;P[s]=f32(0);v[s,0]=f32(0);v[s,1]=f32(0);v[s,2]=f32(0)

@njit(cache=True,parallel=True)
def minimum_radius(x,n):
    """Smallest distance of a fluid particle from the centre (-1 if a position is not finite)."""
    result=1e300;invalid=0
    for i in prange(n):
        r2=float(x[i,0])**2+float(x[i,1])**2+float(x[i,2])**2
        if not math.isfinite(r2):invalid+=1
        result=min(result,r2)
    if invalid:return -1.0
    return math.sqrt(result)

# ---------------------------------------------------------------- physics
@njit(cache=True,fastmath=True,parallel=True)
def rates(x,v,n,count,nbr,h,m,nu,rho,P,c0,det_guard,delta,frozen,inner,acc,drho,A):
    """Density rate and acceleration in one pass over the neighbours.

    Same equations as O.continuity_rate (corrected gradient, density diffusion) and O.acceleration,
    with the added force per unit mass A x. Band particles have no acceleration (their velocity is
    imposed). Their density rate is 0 if frozen (band density 'constant'), and the same as in the core
    if not ('computed'). Beyond 2h the kernel factor
    t is 0, so the pair adds nothing.
    """
    gn=-m*f32(105)/(f32(16)*f32(math.pi)*h*h*h*h*h);ih=f32(1)/h
    eps=f32(.01)*h*h;visc=f32(20)*nu                                    # 20 = 4(d+2) in three dimensions
    for i in prange(n):
        band=O.in_band(x[i,0],x[i,1],x[i,2],inner)
        if band and frozen:
            drho[i]=f32(0);acc[i,0]=f32(0);acc[i,1]=f32(0);acc[i,2]=f32(0)
            continue
        xi=x[i,0];yi=x[i,1];zi=x[i,2];ui=v[i,0];vi=v[i,1];wi=v[i,2];ri=rho[i];Pi=P[i]
        std=f32(0);dif=f32(0);ax=f32(0);ay=f32(0);az=f32(0)
        a00=f32(0);a01=f32(0);a02=f32(0);a10=f32(0);a11=f32(0);a12=f32(0);a20=f32(0);a21=f32(0);a22=f32(0)
        g00=f32(0);g01=f32(0);g02=f32(0);g11=f32(0);g12=f32(0);g22=f32(0)      # G is symmetric
        for k in range(count[i]):
            j=nbr[i,k];X=x[j,0]-xi;Y=x[j,1]-yi;Z=x[j,2]-zi;r2=X*X+Y*Y+Z*Z
            t=max(f32(0),f32(1)-f32(.5)*f32(math.sqrt(r2))*ih);t3=gn*t*t*t
            U=v[j,0]-ui;V=v[j,1]-vi;W=v[j,2]-wi;rj=rho[j];s=U*X+V*Y+W*Z
            std+=t3*s;g=t3/rj;dif-=f32(2)*(rj-ri)*g
            gx=-g*X;gy=-g*Y;gz=-g*Z
            a00+=U*gx;a01+=U*gy;a02+=U*gz;a10+=V*gx;a11+=V*gy;a12+=V*gz;a20+=W*gx;a21+=W*gy;a22+=W*gz
            g00+=X*gx;g01+=X*gy;g02+=X*gz;g11+=Y*gy;g12+=Y*gz;g22+=Z*gz
            f=t3*(Pi+P[j]-visc*s/((r2+eps)*(ri+rj)))
            ax+=f*X;ay+=f*Y;az+=f*Z
        r=std
        c00=g11*g22-g12*g12;c01=g12*g02-g01*g22;c02=g01*g12-g11*g02
        e=g00*c00+g01*c01+g02*c02
        if abs(e)>=det_guard:
            c11=g00*g22-g02*g02;c12=g01*g02-g00*g12;c22=g00*g11-g01*g01
            r=-ri*(a00*c00+a11*c11+a22*c22+(a01+a10)*c01+(a02+a20)*c02+(a12+a21)*c12)/e
        drho[i]=r+delta*h*c0*dif
        if band:acc[i,0]=f32(0);acc[i,1]=f32(0);acc[i,2]=f32(0)
        else:acc[i,0]=ax+A[0]*xi+A[1]*yi+A[2]*zi;acc[i,1]=ay+A[3]*xi+A[4]*yi+A[5]*zi;acc[i,2]=az+A[6]*xi+A[7]*yi+A[8]*zi

# ---------------------------------------------------------------- measurements
@njit(cache=True,fastmath=True,parallel=True)
def sphere_moments(x,v,rho,P,group_fluid,group_solid,count,nbr,h,m,nu,radius,moments):
    """Force, torque and stresslet of the fluid on the sphere, per fluid particle (columns of moments).

    The pair forces are those of rates(), with the opposite sign, between group_fluid and group_solid
    only. Each one acts where the line between the two particles crosses the surface r = a. Torque is
    about the centre; the stresslet is the symmetric, trace-free first moment.
    """
    gn=-m*f32(105)/(f32(16)*f32(math.pi)*h*h*h*h*h);ih=f32(1)/h;eps=f32(.01)*h*h;visc=f32(20)*nu
    far=(radius+f32(2)*h)**2;a2=float(radius)**2
    for i in prange(group_fluid[0],group_fluid[1]):
        for k in range(15):moments[i,k]=0.0
        if x[i,0]**2+x[i,1]**2+x[i,2]**2>far:continue
        for c in range(count[i]):
            j=nbr[i,c]
            if j<group_solid[0]:continue
            X=x[j,0]-x[i,0];Y=x[j,1]-x[i,1];Z=x[j,2]-x[i,2];r2=X*X+Y*Y+Z*Z
            t=f32(1)-f32(.5)*f32(math.sqrt(r2))*ih
            if t<=f32(0):continue
            s=(v[j,0]-v[i,0])*X+(v[j,1]-v[i,1])*Y+(v[j,2]-v[i,2])*Z
            g=gn*t*t*t*(P[i]+P[j]-visc*s/((r2+eps)*(rho[i]+rho[j])))
            fx=-float(m*g*X);fy=-float(m*g*Y);fz=-float(m*g*Z)
            # point x_j - q (x_j - x_i) on the surface
            xj=float(x[j,0]);yj=float(x[j,1]);zj=float(x[j,2]);A=float(r2);B=-(xj*X+yj*Y+zj*Z);C=xj*xj+yj*yj+zj*zj-a2
            q=(-B+math.sqrt(max(0.0,B*B-A*C)))/A
            rx=xj-q*X;ry=yj-q*Y;rz=zj-q*Z;tr=(rx*fx+ry*fy+rz*fz)/3.0
            moments[i,0]+=fx;moments[i,1]+=fy;moments[i,2]+=fz
            moments[i,3]+=ry*fz-rz*fy;moments[i,4]+=rz*fx-rx*fz;moments[i,5]+=rx*fy-ry*fx
            xy=(rx*fy+ry*fx)/2.0;xz=(rx*fz+rz*fx)/2.0;yz=(ry*fz+rz*fy)/2.0
            moments[i,6]+=rx*fx-tr;moments[i,7]+=xy;moments[i,8]+=xz
            moments[i,9]+=xy;moments[i,10]+=ry*fy-tr;moments[i,11]+=yz
            moments[i,12]+=xz;moments[i,13]+=yz;moments[i,14]+=rz*fz-tr

@njit(cache=True,parallel=True)
def profile_velocity(x,v,n,h,points,out):
    """Fluid velocity at the given points: weighted linear fit to the fluid particles within 2h
    (exact for a linear velocity, also next to the sphere where one side is empty)."""
    s2=float(f32(4)*h*h)
    for p in prange(len(points)):
        M=np.zeros((4,7));e=np.empty(7);e[0]=1.0
        for i in range(n):
            X=float(x[i,0])-points[p,0];Y=float(x[i,1])-points[p,1];Z=float(x[i,2])-points[p,2];r2=X*X+Y*Y+Z*Z
            if r2<s2:
                q=math.sqrt(r2)/h;t=1.0-.5*q;w=t*t*t*t*(2.0*q+1.0)
                e[1]=X/h;e[2]=Y/h;e[3]=Z/h;e[4]=v[i,0];e[5]=v[i,1];e[6]=v[i,2]
                for a in range(4):
                    for b in range(7):M[a,b]+=w*e[a]*e[b]
        for a in range(4):                                              # elimination; M is symmetric positive
            d=M[a,a]
            if d<=0.0:
                M[:,:]=np.nan
                break
            for b in range(7):M[a,b]/=d
            for c in range(4):
                if c!=a:
                    g=M[c,a]
                    for b in range(7):M[c,b]-=g*M[a,b]
        for d_ in range(3):out[p,d_]=M[0,4+d_]

# ---------------------------------------------------------------- theory
def torque_ratio(Wo,lam):
    """Torque divided by -4 pi mu a^3 (rate) for a shear rate e^(i omega t): its modulus is the amplitude
    and its angle the phase (positive: the torque is ahead of the shear).

    Unsteady Stokes flow with the force, velocity imposed at r = R, lam = a/R. With F(r) the part of the
    rotation removed by the sphere: F'' + 4F'/r = (i omega/nu) F, F(a) = 1, F(R) = 0; ratio = -a F'(a)/3.
    lam = 0: infinite domain, Hsiao and Young (2019), Eq. (3.8) with s = i omega.
    """
    al=np.exp(.25j*np.pi)*Wo
    if lam==0:return 1+al**2/3/(1+al)
    be=al/lam;d=be-al
    return 1+al**2/3*(be*np.cosh(d)-np.sinh(d))/(d*np.cosh(d)+(al*be-1)*np.sinh(d))

# ---------------------------------------------------------------- output
def _write_npz(path,**arrays):
    path=Path(path);temporary=path.with_suffix('.partial')
    with temporary.open('wb') as handle:np.savez_compressed(handle,**arrays)
    os.replace(temporary,path)

def write_fields(directory,chunk,X,V,rho,t,step):
    _write_npz(Path(directory)/('fields_%04d.npz'%chunk),X=X,V=V,rho=rho,t=t,step=step)

def write_diagnostics(directory,t,step,force,torque,stresslet,profile,crossings,core_count,rmin,density,timers):
    _write_npz(Path(directory)/'diagnostics.npz',t=t,step=step,force=force,torque=torque,stresslet=stresslet,
               profile_velocity=profile,crossings=crossings,core_count=core_count,minimum_radius=rmin,
               density_range=density,timer_seconds=timers)
    print('step %d, t=%.6g, Tz=%.6g, Sxy=%.6g, density %.4f to %.4f, %d crossings'%
          (step[-1],t[-1],torque[-1,2],stresslet[-1,0,1],density[-1,0],density[-1,1],crossings[-1]),flush=True)

@njit(cache=True,inline='never')
def flush_field_buffer(directory,chunk,FX,FV,FR,FT,FS,filled):
    """Keep the Python I/O bridge outside the integration loop's control flow."""
    with objmode():
        write_fields(directory,chunk,FX[:filled],FV[:filled],FR[:filled],FT[:filled],FS[:filled])

@njit(cache=True,inline='never')
def flush_diagnostic_buffer(directory,DT,DS,DF,DQ,DST,DP,DC,DCORE,DRMIN,DRHO,T,nd):
    """Straight-line I/O bridge; all inputs are explicit function arguments."""
    with objmode():
        write_diagnostics(directory,DT[:nd],DS[:nd],DF[:nd],DQ[:nd],DST[:nd],DP[:nd],DC[:nd],DCORE[:nd],DRMIN[:nd],DRHO[:nd],T)

# ---------------------------------------------------------------- time loop
@njit(cache=True,fastmath=True)
def _run(x,v,group_fluid,group_solid,half,radius,L,L2,ft,dft,dtau,force,norm,sub,terms,step,tmax,lmax,bisections,rho0,nu,h,m,c0,dt,steps,
         every,diag_every,pack,skin,rebuild_at,max_neighbours,D_shift,shift_every,k_band,det_guard,delta,frozen,reset_density,fix_density,points,timing,directory):
    n=group_fluid[1];N=group_solid[1]                                   # fluid particles; all particles
    reach=f32(2)*h+skin;limit2=(rebuild_at*skin)**2;inner=half-k_band
    vh=np.zeros((n,3),np.float32);acc=np.zeros((n,3),np.float32);ref=x[:n].copy()
    sx=np.zeros((n,3),np.float32);sv=np.zeros((n,3),np.float32);sr=np.zeros(n,np.float32)
    rho=np.full(N,rho0,np.float32);P=np.zeros(N,np.float32);ident=np.arange(n,dtype=np.int32)
    rhoh=np.zeros(n,np.float32);drho=np.zeros(n,np.float32)
    moved=np.zeros(n,np.int8);fell=np.zeros(n,np.int8);order=np.empty(N,np.int32)
    count=np.zeros(N,np.int32);nbr=np.empty((N,max_neighbours),np.int32);moments=np.zeros((n,15),np.float64)
    size=half+reach;nc=max(1,int(f32(2)*size/reach));cell=f32(2)*size/nc;lo=-size
    start=np.empty(nc**3+1,np.int32)
    FX=np.empty((pack,n,3),np.float32);FV=np.empty_like(FX);FR=np.empty((pack,n),np.float32)
    FT=np.empty(pack,np.float64);FS=np.empty(pack,np.int64)
    nd=steps//diag_every+2
    DT=np.empty(nd,np.float64);DS=np.empty(nd,np.int64);DF=np.empty((nd,3),np.float64);DQ=np.empty((nd,3),np.float64)
    DST=np.empty((nd,3,3),np.float64);DP=np.empty((nd,len(points),3),np.float64);DC=np.empty(nd,np.int64)
    DCORE=np.empty(nd,np.int64);DRMIN=np.empty(nd,np.float64);DRHO=np.empty((nd,2),np.float64)
    Lt=np.zeros(9,np.float32);Lr=np.zeros(9,np.float32);A=np.zeros(9,np.float32)
    T=np.zeros(len(PARTS),np.float64)
    filled=0;chunks=0;d_=0;fields=0;lists=0;crossings=0;fallbacks=0;far=f32(1e30);c=O.clock(timing)
    for step_ in range(steps+1):
        for d in range(9):
            Lt[d]=ft[step_]*L[d]                                                     # L(t)
            Lr[d]=L[d] if ft[step_]>=f32(0) else -L[d]                               # direction of the flow, for the re-entry
            if force:A[d]=dft[step_]*L[d]+ft[step_]*ft[step_]*L2[d]                  # dL/dt + L^2
        if step_>0:far=O.drift(x,v,vh,acc,ref,n,dt,dtau[step_],rho,rhoh,drho,True,inner,L,Lt,norm,sub,terms);c=O.lap(T,0,c,timing)
        rmin=minimum_radius(x,n);c=O.lap(T,7,c,timing)
        if rmin<=float(radius):raise ValueError('A fluid particle entered the central sphere, or a position is not finite. Nothing was corrected.')
        if step_==0 or far>limit2:
            O.re_enter(x,v,vh,n,half,Lr,Lt,norm,sub,terms,step,tmax,lmax,bisections,moved,fell)
            if reset_density:
                for i in range(n):
                    if moved[i]:rho[i]=rho0;rhoh[i]=rho0
            crossings+=int(moved.sum());fallbacks+=int(fell.sum());c=O.lap(T,1,c,timing)
            # Sort group_fluid in space (faster memory access). group_solid stays where it is.
            O.cell_list(x,n,lo,cell,nc,start,order);q=order[:n].copy()
            x[:n]=x[:n][q];v[:n]=v[:n][q];vh[:]=vh[q];ident[:]=ident[q];rho[:n]=rho[:n][q];rhoh[:]=rhoh[q];drho[:]=drho[q]
            # One neighbour list for both groups.
            O.cell_list(x,N,lo,cell,nc,start,order)
            O.neighbour_list(x,N,lo,cell,nc,start,order,reach,count,nbr);lists+=1
            if count.max()>max_neighbours:raise ValueError('More neighbours than max_neighbours.')
            ref[:]=x[:n];c=O.lap(T,2,c,timing)
        O.pressure(n,rho,rho0,c0,P);c=O.lap(T,3,c,timing)
        solid_states(x,v,rho,P,group_fluid,group_solid,count,nbr,h,rho0,c0,A);c=O.lap(T,7,c,timing)
        rates(x,v,n,count,nbr,h,m,nu,rho,P,c0,det_guard,delta,frozen,inner,acc,drho,A);c=O.lap(T,4,c,timing)
        if step_%diag_every==0 or step_==steps:
            sphere_moments(x,v,rho,P,group_fluid,group_solid,count,nbr,h,m,nu,radius,moments)
            profile_velocity(x,v,n,h,points,DP[d_])
            DT[d_]=step_*float(dt);DS[d_]=step_;DC[d_]=crossings;DRMIN[d_]=rmin;DCORE[d_]=0
            total=np.zeros(15);low=float(rho[0]);high=low
            for i in range(n):
                for k in range(15):total[k]+=moments[i,k]
                if not O.in_band(x[i,0],x[i,1],x[i,2],inner):DCORE[d_]+=1
                low=min(low,float(rho[i]));high=max(high,float(rho[i]))
            DRHO[d_,0]=low;DRHO[d_,1]=high
            for a in range(3):
                DF[d_,a]=total[a];DQ[d_,a]=total[3+a]
                for b in range(3):DST[d_,a,b]=total[6+3*a+b]
            d_+=1;c=O.lap(T,8,c,timing)
        if step_>0:O.kick(x,v,vh,acc,n,dt,rho,rhoh,drho,True,inner)
        c=O.lap(T,0,c,timing)
        if D_shift>0 and step_%shift_every==0:
            O.shift(x,v,n,count,nbr,h,m,rho,D_shift*dt*shift_every,sx,sv,sr,inner,fix_density);c=O.lap(T,5,c,timing)
        if step_%every==0 or step_==steps:
            for i in range(n):
                j=ident[i];FR[filled,j]=rho[i]
                for d in range(3):FX[filled,j,d]=x[i,d];FV[filled,j,d]=v[i,d]
            FT[filled]=step_*float(dt);FS[filled]=step_;filled+=1;fields+=1
            if filled==pack or step_==steps:
                flush_field_buffer(directory,chunks,FX,FV,FR,FT,FS,filled);chunks+=1;filled=0
            flush_diagnostic_buffer(directory,DT,DS,DF,DQ,DST,DP,DC,DCORE,DRMIN,DRHO,T,d_);c=O.lap(T,6,c,timing)
    return T,lists,crossings,fallbacks,fields,d_,chunks

# ---------------------------------------------------------------- comparison with the theory
def compare(directory,s,a,R):
    """Amplitude and phase of the torque against the theory. Writes torque.csv and results.json.

    The torque divided by -4 pi mu a^3 (rate) is fitted (least squares) with
    c + p sin(omega t) + q cos(omega t) for t >= fit_from_period periods.
    Amplitude = (p^2 + q^2)^(1/2), phase = angle of p + i q.
    """
    directory=Path(directory);q=np.load(directory/'diagnostics.npz');w=s['omega'];t=q['step']*s['dt'];keep=t>=s['fit_from_period']*2*np.pi/w-1e-12
    y=q['torque'][:,2]/(-4*np.pi*s['rho0']*s['nu']*a**3*s['rate']);z=torque_ratio(s['Wo'],a/R);z0=torque_ratio(s['Wo'],0)
    M=np.stack((np.ones(len(t)),np.sin(w*t),np.cos(w*t)),1);c=np.linalg.lstsq(M[keep],y[keep],rcond=None)[0];sim=c[1]+1j*c[2]
    np.savetxt(directory/'torque.csv',np.stack((t,w*t/(2*np.pi),np.sin(w*t),y,(z*np.exp(1j*w*t)).imag),1),delimiter=',',fmt='%.8g',
               header='t,t/period,shear rate/amplitude,torque simulation,torque theory (after the start-up)',comments='')
    e=lambda q_:dict(amplitude=float(abs(q_)),phase_degrees=float(np.degrees(np.angle(q_))))
    out=dict(Wo=s['Wo'],omega=w,lam=a/R,samples=int(keep.sum()),simulation=e(sim),theory=e(z),theory_infinite_domain=e(z0),
             amplitude_difference_percent=float(100*(abs(sim)/abs(z)-1)),phase_difference_degrees=float(np.degrees(np.angle(sim/z))),
             fit_constant=float(c[0]),fit_residual_rms=float(np.sqrt(np.mean((M[keep]@c-y[keep])**2))))
    (directory/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    return out

# ---------------------------------------------------------------- run
def prepare(s):
    """Initial particles and derived quantities of one flow. Nothing is chosen here: all is in settings.json."""
    if s['density']!='continuity' or s['gradient']!='corrected':
        raise ValueError('rates() is written for the continuity density and the corrected gradient.')
    if s['band_density'] not in ('constant','computed'):raise ValueError("band_density must be 'constant' or 'computed'")
    if s['reentry_density'] not in ('rho0','exit'):raise ValueError("reentry_density must be 'rho0' or 'exit'")
    G=s['rate']*O.check_flow(s['grad_u']);H=s['H'];a=s['D']/2;h=s['h'];dx=H/s['n'];R=H/2-s['k']
    if s['solid_layers']*dx<2*h*(1-1e-9):raise ValueError('The frozen layers are thinner than 2h.')
    if a+2*h>=R:raise ValueError('The central sphere is too close to the band.')
    if abs(s['dt']*s['steps']-s['end_time'])>1e-9:raise ValueError('dt x steps is not end_time.')
    if abs(s['Wo']-a*math.sqrt(s['omega']/s['nu']))>1e-9:raise ValueError('omega is not nu (Wo/a)^2.')
    limits=dict(viscosity=s['limit_viscosity']*h*h/s['nu'],sound=s['limit_sound']*h/s['c0'])
    if s['dt']>min(limits.values())*(1+1e-9):raise ValueError('dt is larger than its limits: %s'%limits)
    kk=math.ceil(H/2/dx);z=(np.arange(-kk,kk)+.5)*dx                    # cubic lattice, cut to the shell a < r < H/2
    q=np.stack(np.meshgrid(z,z,z,indexing='ij'),-1).reshape(-1,3);r=np.linalg.norm(q,axis=1);q=q[(r>a)&(r<H/2)].astype(f32)
    solid=solid_layers(a,dx,s['solid_layers']).astype(f32);n=len(q);N=n+len(solid)
    mass=s['rho0']*4/3*np.pi*((H/2)**3-a**3)/n                          # the particles fill the shell
    x=np.concatenate((q,solid));v=np.zeros_like(x)                      # f(0) = 0: everything starts at rest
    band=np.linalg.norm(q,axis=1)>R
    line=np.linspace(a+dx/2,H/2-s['k'],s['profile_points'])             # from half a spacing outside the sphere to the band
    arms=np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0]]);points=(arms[:,None]*line[None,:,None]).reshape(-1,3)
    return dict(G=G,a=a,R=R,dx=dx,n=n,N=N,mass=mass,x=x,v=v,band=int(band.sum()),points=points,arms=len(arms),limits=limits,
                group_fluid=np.array([0,n],i64),group_solid=np.array([n,N],i64))

def run_to_disk(settings,output_directory,output_settings):
    """Run one flow and write the results during the integration."""
    s=dict(settings);o=output_settings;out=Path(output_directory);out.mkdir(parents=True,exist_ok=True)
    if s['threads']>config.NUMBA_NUM_THREADS:raise ValueError('Fewer Numba threads available than requested.')
    set_num_threads(s['threads']);p=prepare(s);G,a,R,n=p['G'],p['a'],p['R'],p['n']
    norm=np.abs(G).sum(axis=1).max()
    w=s['omega'];times=np.arange(s['steps']+1)*s['dt'];ft=np.sin(w*times);dft=w*np.cos(w*times)
    dtau=np.diff((1-np.cos(w*times))/w,prepend=0.)                      # integral of f over each step
    metadata=dict(settings=s,output=o,fluid_particles=n,band_particles_at_start=p['band'],solid_particles=p['N']-n,
                  group_fluid=p['group_fluid'].tolist(),group_solid=p['group_solid'].tolist(),spacing=p['dx'],particle_mass=float(f32(p['mass'])),
                  Re_L=a**2*float(np.linalg.norm(G,2))/s['nu'],velocity_imposed_at_radius=R,dt_limits=p['limits'],
                  actual_dt=float(f32(s['dt'])),actual_end_time=float(f32(s['dt']))*s['steps'],
                  torque_unit=4*np.pi*s['rho0']*s['nu']*a**3*s['rate'],period=2*np.pi/w,
                  profile_points=p['points'].tolist(),timer_labels=list(PARTS),
                  source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (Path(__file__),Path(O.__file__))})
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('%d fluid particles (%d in the band), %d frozen particles, %d steps, dt %.6g'%(n,p['band'],p['N']-n,s['steps'],s['dt']))
    print('Wo = %.4g, omega = %.6g, %.4g periods, force %s'%(s['Wo'],w,s['steps']*s['dt']*w/(2*np.pi),'on' if s['force'] else 'off'))
    print('Re_L = %.4g, a/R = %.4g, dt limits: viscosity %.4g, sound %.4g'%(metadata['Re_L'],a/R,p['limits']['viscosity'],p['limits']['sound']),flush=True)
    started=perf_counter()
    result=_run(p['x'],p['v'],p['group_fluid'],p['group_solid'],f32(s['H']/2),f32(a),G.ravel().astype(f32),(G@G).ravel().astype(f32),
                ft.astype(f32),dft.astype(f32),dtau.astype(f32),s['force'],f32(norm),f32(s['exp_substep']),
                s['exp_terms'],f32(s['search_step']),f32(s['search_time']),f32(s['search_length']),s['bisections'],f32(s['rho0']),f32(s['nu']),
                f32(s['h']),f32(p['mass']),f32(s['c0']),f32(s['dt']),s['steps'],o['field_every_steps'],o['diagnostic_every_steps'],
                o['snapshots_per_npz'],f32(s['skin']),f32(s['rebuild_at']),s['max_neighbours'],f32(s['D_shift']),s['shift_every'],f32(s['k']),
                f32(s['det_guard']),f32(s['delta']),s['band_density']=='constant',s['reentry_density']=='rho0',s['shift_density'],p['points'],s['timing'],str(out))
    elapsed=perf_counter()-started;timers,lists,crossings,fallbacks,fields,samples,chunks=result
    results=compare(out,s,a,R)
    print(json.dumps(results,indent=2),flush=True)
    report=dict(elapsed_integration_call_s=elapsed,scope='Includes compilation and output',operation_seconds=dict(zip(PARTS,map(float,timers))),
                fluid_particles=n,solid_particles=p['N']-n,neighbour_list_rebuilds=int(lists),crossings=int(crossings),fallbacks=int(fallbacks),
                field_snapshots=int(fields),diagnostic_samples=int(samples),field_npz_files=int(chunks),final_step=s['steps'],
                final_time=float(f32(s['dt']))*s['steps'],results=results,status='completed')
    (out/'run_summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
