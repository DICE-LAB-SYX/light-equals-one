/* dyn_core.c : the inner loops of dyn.py. Positions are double X[K][C][3]: node k (0 = root) of chain c. Everything is plain C, one thread, no state: the same input always gives the same output.
   build:  char/lib/dyn_core.bat <version>   (the number in dc_version below and CORE in dyn.py; Visual Studio 2022) */
#include <math.h>
#include <string.h>
#define API __declspec(dllexport)
#define MAXK 64
typedef double real;
#define AT(X,k,c) ((X)+3*((size_t)(k)*C+(c)))
static __forceinline real dot(const real*a,const real*b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
static __forceinline void sub(real*o,const real*a,const real*b){ o[0]=a[0]-b[0]; o[1]=a[1]-b[1]; o[2]=a[2]-b[2]; }
static __forceinline void cross(real*o,const real*a,const real*b){ o[0]=a[1]*b[2]-a[2]*b[1]; o[1]=a[2]*b[0]-a[0]*b[2]; o[2]=a[0]*b[1]-a[1]*b[0]; }
static __forceinline real unit(real*a){ real l=sqrt(dot(a,a))+1e-15; a[0]/=l; a[1]/=l; a[2]/=l; return l; }
/* quaternions w x y z */
static __forceinline void qrot(real*o,const real*q,const real*v){ real t[3],u[3]; cross(t,q+1,v); t[0]*=2; t[1]*=2; t[2]*=2; cross(u,q+1,t); o[0]=v[0]+q[0]*t[0]+u[0]; o[1]=v[1]+q[0]*t[1]+u[1]; o[2]=v[2]+q[0]*t[2]+u[2]; }
static __forceinline void qmul(real*o,const real*a,const real*b){ real w=a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3],x=a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2],y=a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1],z=a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]; o[0]=w;o[1]=x;o[2]=y;o[3]=z; }
static void qbetween(real*q,const real*a,const real*b){          /* smallest turn from unit a to unit b */
  real c=dot(a,b); q[0]=1+c; cross(q+1,a,b);
  if(q[0]<1e-6){ real e[3]={0,0,0}; if(fabs(a[0])<.8) e[0]=1; else e[1]=1; q[0]=0; cross(q+1,a,e); }
  { real l=sqrt(q[0]*q[0]+dot(q+1,q+1))+1e-15; q[0]/=l;q[1]/=l;q[2]/=l;q[3]/=l; } }
API int dc_version(void){ return 20; }

/* link lengths: the tridiagonal system of all links of a chain at once (tension travels the whole lock in one step) */
API void dc_length(int K,int C,const int*num,real*X,const real*W,const real*len,int iters){
  for(int c=0;c<C;c++){ int n=num[c]-1; if(n<1) continue;
    for(int it=0;it<iters;it++){ real N[MAXK][3],d[MAXK],a[MAXK],b[MAXK],cp[MAXK];
      for(int k=0;k<n;k++){ sub(N[k],AT(X,k+1,c),AT(X,k,c)); real l=unit(N[k]); d[k]=l-len[(size_t)k*C+c]; a[k]=W[(size_t)(k+1)*C+c]+W[(size_t)k*C+c]+1e-9; }
      for(int k=0;k<n-1;k++) b[k]=-W[(size_t)(k+1)*C+c]*dot(N[k],N[k+1]);
      d[0]/=a[0]; if(n>1) cp[0]=b[0]/a[0];
      for(int k=1;k<n;k++){ real m=a[k]-b[k-1]*cp[k-1]; d[k]=(d[k]-b[k-1]*d[k-1])/m; if(k<n-1) cp[k]=b[k]/m; }
      for(int k=n-2;k>=0;k--) d[k]-=cp[k]*d[k+1];
      for(int k=0;k<n;k++){ real*p=AT(X,k,c),*q=AT(X,k+1,c),w0=W[(size_t)k*C+c]*d[k],w1=W[(size_t)(k+1)*C+c]*d[k]; for(int i=0;i<3;i++){ p[i]+=w0*N[k][i]; q[i]-=w1*N[k][i]; } } } } }

/* elastic rods. Bending energy sum b_k |k_k - r_k|^2 /2 with k_k = difference of the unit tangents at node k (node 0: against the root direction), r_k = the modelled curl, turned with the lock, times curl[k].
   (M/h^2 + D'(b+bt)D) y = M/h^2 Y + D'(b r + bt k(X)): five bands, factor L (l0 diagonal, l1, l2) from dyn.py for nodes 1..n-1; a1,a2: what node 0 (given) contributes to rows 1 and 2. F: frames of the links. */
API void dc_rods(int K,int C,const int*num,const unsigned char*rod,real*Y,const real*X,const real*q0,const real*T0,const real*L0,const real*L1,const real*L2,const real*A1,const real*A2,const real*m,const real*b,const real*bt,const real*il,const real*curl,real*F){
  for(int c=0;c<C;c++){ int n=num[c]; real q[4],r[MAXK][3],g[MAXK][3]; memcpy(q,q0+4*c,sizeof q); qrot(r[0],q,AT(T0,0,c));
    for(int k=0;k<K-1;k++){ real*f=F+4*((size_t)k*C+c);
      if(k<n-1){ real d[3],e[3],t[4],s[3]; qrot(d,q,AT(T0,k,c)); sub(e,AT(Y,k+1,c),AT(Y,k,c)); unit(e); qbetween(t,d,e); qmul(q,t,q);
        { real l=1/sqrt(q[0]*q[0]+dot(q+1,q+1)); q[0]*=l;q[1]*=l;q[2]*=l;q[3]*=l; }
        if(k<n-2){ sub(s,AT(T0,k+1,c),AT(T0,k,c)); qrot(r[k+1],q,s); real w=curl[(size_t)(k+1)*C+c]; r[k+1][0]*=w; r[k+1][1]*=w; r[k+1][2]*=w; } }
      memcpy(f,q,sizeof q); }
    if(!rod[c]||n<3) continue;
#define ID(k) ((size_t)(k)*C+c)
    for(int k=0;k<n-1;k++){ const real*x0=AT(X,k,c),*x1=AT(X,k+1,c); real i1=il[ID(k)];          /* g = b r + bt k(X) */
      for(int i=0;i<3;i++){ real kx=(x1[i]-x0[i])*i1; if(k>0) kx-=(x0[i]-AT(X,k-1,c)[i])*il[ID(k-1)]; g[k][i]=b[ID(k)]*r[k][i]+bt[ID(k)]*kx; } }
    real y[MAXK][3];
    for(int k=1;k<n;k++) for(int i=0;i<3;i++){ real v=m[ID(k)]*AT(Y,k,c)[i]; v+=g[k-1][i]*il[ID(k-1)]; if(k<n-1) v-=g[k][i]*(il[ID(k-1)]+il[ID(k)]); if(k<n-2) v+=g[k+1][i]*il[ID(k)]; y[k][i]=v; }
    { const real*x0=AT(Y,0,c); for(int i=0;i<3;i++){ y[1][i]-=A1[c]*x0[i]; if(n>2) y[2][i]-=A2[c]*x0[i]; } }
    for(int k=1;k<n;k++) for(int i=0;i<3;i++){ real v=y[k][i]; if(k>1) v-=L1[ID(k)]*y[k-1][i]; if(k>2) v-=L2[ID(k)]*y[k-2][i]; y[k][i]=v/L0[ID(k)]; }
    for(int k=n-1;k>0;k--) for(int i=0;i<3;i++){ real v=y[k][i]; if(k<n-1) v-=L1[ID(k+1)]*y[k+1][i]; if(k<n-2) v-=L2[ID(k+2)]*y[k+2][i]; y[k][i]=v/L0[ID(k)]; }
    for(int k=1;k<n;k++) memcpy(AT(Y,k,c),y[k],sizeof y[k]); } }

/* ---- the body: one distance field per bone (tools/motion/bodysdf.py), rest space of that bone */
#define MAXB 64
typedef struct { int nb; const float*d; const int*off; const int*n; const real*org; real h; const real*R; const real*T; const real*Rp; const real*Tp; const real*rad; } Body;          /* rad: extra radius per field (dyn: swell) */
static __forceinline int field(const Body*B,int b,const real*p,real*dist,real*g,real*loc){
  const real*R=B->R+9*b,*T=B->T+3*b,*o=B->org+3*b; const int*n=B->n+3*b; real v[3]={p[0]-T[0],p[1]-T[1],p[2]-T[2]},q[3];
  for(int i=0;i<3;i++){ q[i]=R[i]*v[0]+R[3+i]*v[1]+R[6+i]*v[2]; real s=(q[i]-o[i])/B->h; if(s<0||s>=n[i]-1) return 0; loc[i]=q[i]; q[i]=s; }
  int i=(int)q[0],j=(int)q[1],k=(int)q[2]; real x=q[0]-i,y=q[1]-j,z=q[2]-k; const float*d=B->d+B->off[b]+((size_t)i*n[1]+j)*n[2]+k; size_t sx=(size_t)n[1]*n[2],sy=n[2];
  real a00=d[0]+(d[1]-d[0])*z,a01=d[sy]+(d[sy+1]-d[sy])*z,a10=d[sx]+(d[sx+1]-d[sx])*z,a11=d[sx+sy]+(d[sx+sy+1]-d[sx+sy])*z,a0=a00+(a01-a00)*y,a1=a10+(a11-a10)*y; *dist=a0+(a1-a0)*x;
  if(g){ real gx=a1-a0,gy=(a01-a00)*(1-x)+(a11-a10)*x,gz=((d[1]-d[0])*(1-y)+(d[sy+1]-d[sy])*y)*(1-x)+((d[sx+1]-d[sx])*(1-y)+(d[sx+sy+1]-d[sx+sy])*y)*x;
    for(int a=0;a<3;a++) g[a]=R[3*a]*gx+R[3*a+1]*gy+R[3*a+2]*gz; unit(g); }
  return 1; }
static void balls(const Body*B,real*cen,real*r2){ for(int b=0;b<B->nb&&b<MAXB;b++){ real c[3],q=0; for(int i=0;i<3;i++){ real e=.5*(B->n[3*b+i]-1)*B->h; c[i]=B->org[3*b+i]+e; q+=e*e; } r2[b]=q; const real*R=B->R+9*b,*T=B->T+3*b; for(int a=0;a<3;a++) cen[3*b+a]=R[3*a]*c[0]+R[3*a+1]*c[1]+R[3*a+2]*c[2]+T[a]; } }
static __forceinline int far_(const real*cen,const real*r2,int b,const real*p){ real x=p[0]-cen[3*b],y=p[1]-cen[3*b+1],z=p[2]-cen[3*b+2]; return x*x+y*y+z*z>r2[b]; }
static __forceinline void carry(const Body*B,int b,const real*loc,real*prev){ const real*R=B->Rp+9*b,*T=B->Tp+3*b; for(int a=0;a<3;a++) prev[a]=R[3*a]*loc[0]+R[3*a+1]*loc[1]+R[3*a+2]*loc[2]+T[a]; }
/* a sample is a weighted sum of up to four nodes (a node, the middle of a link, of a patch of cloth) ix[4*s+j] = k*C+c or -1, w; so: offset in the rest pose, turned with link fr[s]: the edge of a wide lock */
static __forceinline void place(const real*X,const real*F,const int*ix,const real*w,const real*so,int fr,real*p){
  p[0]=p[1]=p[2]=0; for(int j=0;j<4&&ix[j]>=0;j++){ const real*x=X+3*(size_t)ix[j]; p[0]+=w[j]*x[0]; p[1]+=w[j]*x[1]; p[2]+=w[j]*x[2]; }
  if(fr>=0){ real o[3]; qrot(o,F+4*(size_t)fr,so); p[0]+=o[0]; p[1]+=o[1]; p[2]+=o[2]; } }
static __forceinline void push(real*X,const real*W,real*cor,const int*ix,const real*w,const real*v){          /* moves the sample by v, its nodes share the way by weight and mass */
  real q=0; for(int j=0;j<4&&ix[j]>=0;j++) q+=w[j]*w[j]*W[ix[j]]; if(q<=1e-9) return;
  for(int j=0;j<4&&ix[j]>=0;j++){ real a=w[j]*W[ix[j]]/q; if(a>1.5) a=1.5; real*p=X+3*(size_t)ix[j],*c=cor+3*(size_t)ix[j]; for(int i=0;i<3;i++){ p[i]+=a*v[i]; c[i]+=a*v[i]; } } }
static __forceinline void feel(real*vel,real*vw,const int*ix,const real*w,real e,const real*v){ for(int j=0;j<4&&ix[j]>=0;j++){ real a=e*w[j]; real*q=vel+3*(size_t)ix[j]; q[0]+=a*v[0]; q[1]+=a*v[1]; q[2]+=a*v[2]; vw[ix[j]]+=a; } }
/* distances of points from every field, 9 where there is none (rest pose: R = 1, T = 0) */
API void dc_dist(int ns,const real*p,int nb,const float*fd,const int*off,const int*n,const real*org,real h,const real*R,const real*T,real*out){ Body B={nb,fd,off,n,org,h,R,T,R,T,0}; for(int s=0;s<ns;s++) for(int b=0;b<nb;b++){ real d,l[3]; out[(size_t)s*nb+b]=field(&B,b,p+3*s,&d,0,l)?d:9.; } }
/* loose hair, ribbons and capelets leave the body by the shortest way. Samples (ix,w,so,fr), sr: radius per sample and field (dyn.py limits it to the clearance of the rest pose; below -8: does not touch).
   most (m/s): how much faster than the skin itself something that got inside is let out again: no kick, however deep it was.
   hk: how an arm meets a lock (0: as said above). 1 back hair: it belongs behind the arms (direction hd[c][0]); on the wrong side the arm lets it through, hstep per call, instead of dragging it along. 2 locks in front of the shoulder and
   the upper arm: they are moved aside (hd[c][1]) as far as 7 cm, not carried. 3 the same locks and the fore arm: only pressed towards the body (hd[c][0]). An arm that goes up never lifts hair (up)
   vel: velocity of the skin they touch (for the friction), with weight in vw */
API int dc_body(int ns,const int*ix,const real*w,const real*so,const int*fr,const int*ch,const real*F,const real*sr,const unsigned char*hk,const real*hd,const real*up,real hstep,int nb,const float*fd,const int*off,const int*n,const real*org,real h,const real*R,const real*T,const real*Rp,const real*Tp,const real*rad,real*X,const real*W,real*cor,real*vel,real*vw,real dt,real relax,real most){
  Body B={nb,fd,off,n,org,h,R,T,Rp,Tp,rad}; int hits=0; real cen[3*MAXB],r2[MAXB]; balls(&B,cen,r2);
  for(int s=0;s<ns;s++){ const int*I=ix+4*s; const real*w4=w+4*s; real p[3]; int moved=1;
    for(int b=0;b<nb;b++){ real r=sr[(size_t)s*nb+b]+rad[b]; if(r<-8) continue; if(moved){ place(X,F,I,w4,so+3*s,fr[s],p); moved=0; }
      if(far_(cen,r2,b,p)) continue; real d,g[3],loc[3],soft=1; if(!field(&B,b,p,&d,0,loc)||d>=r) continue; field(&B,b,p,&d,g,loc); moved=1;
      { int hh=hk[(size_t)s*nb+b]; if(hh){ const real*D=hd+3*(2*(size_t)ch[s]+(hh==2)); real gu=dot(g,up); if(gu>0){ for(int i=0;i<3;i++) g[i]-=gu*up[i]; } real gl=sqrt(dot(g,g)),gd=dot(g,D);
        if(hh==3){ soft=(gd-.25)/.5; if(soft<=0) continue; if(soft>1) soft=1; }          /* fades in and out: a rule that switches makes the lock tremble */
        else if(hh==2){ const real*Bk=hd+3*(2*(size_t)ch[s]); real best=.07,dir[3]={0,0,0};          /* inwards or forwards, whichever is nearer */
          for(int w=0;w<2;w++){ real u[3]; for(int i=0;i<3;i++) u[i]=w?-Bk[i]:D[i]; real a=0,q[3],dd=d; for(int it=0;it<8;it++){ a+=(r-dd)>.004?(r-dd):.004; if(a>=best) break; for(int i=0;i<3;i++) q[i]=p[i]+a*u[i]; if(!field(&B,b,q,&dd,0,loc)||dd>=r){ best=a; memcpy(dir,u,sizeof u); break; } } }
          if(best>=.07) continue; soft=best>.045?(.07-best)/.025:1; if(best>hstep*.7) best=hstep*.7; best*=soft; real v[3]={dir[0]*best,dir[1]*best,dir[2]*best}; push(X,W,cor,I,w4,v); hits++; continue; }
        else if(gl<.25||gd<.2*gl){ real e=r-d+.01; if(e>hstep) e=hstep; real v[3]={D[0]*e,D[1]*e,D[2]*e}; push(X,W,cor,I,w4,v); hits++; continue; }
        g[0]/=gl; g[1]/=gl; g[2]/=gl; } }
      real a[3]; carry(&B,b,loc,a); for(int i=0;i<3;i++) a[i]=(p[i]-a[i])/dt; real vn=dot(a,g); if(vn<0) vn=0;
      real e=(r-d)*relax*soft,cap=(vn+most)*dt-dot(cor+3*(size_t)I[0],g); if(e>cap) e=cap; if(e<=0) continue; real v[3]={g[0]*e,g[1]*e,g[2]*e}; push(X,W,cor,I,w4,v); hits++; feel(vel,vw,I,w4,e,a); } }
  return hits; }
/* The skirt and the legs. Cloth leaves a leg by the shortest way as long as that leads clearly outwards (NS: the outside of the cloth, dyn.py: _near); where it does not, the cloth is on the wrong side of the leg and is led along NS until it is clear, so a knee can
   never stay on the wrong side. Soft capsules (cA,cB,cr,cs) are the petticoat, arm: hands and forearms press in. most (m/s): how much faster than the leg itself the cloth is let out: a knee that arrives pushes, it does not kick */
API int dc_skirt(int ns,const int*ix,const real*w,const real*sr,const real*rc,int nb,const float*fd,const int*off,const int*n,const real*org,real h,const real*R,const real*T,const real*Rp,const real*Tp,const real*rad,
  int nc,const real*cA,const real*cB,const real*cr,const real*cs,const real*cgap,int na,const int*arm,const real*agap,real deep,const real*NS,real*X,const real*W,real*cor,real*vel,real*vw,real dt,real most){
  Body B={nb,fd,off,n,org,h,R,T,Rp,Tp,rad}; int hits=0; real cen[3*MAXB],r2[MAXB]; balls(&B,cen,r2); const real none[3]={0,0,0};
  for(int s=0;s<ns;s++){ const int*I=ix+4*s; const real*w4=w+4*s; real p[3],N[3],loc[3],d,g[3],a3[3]; int hit=0; place(X,0,I,w4,none,-1,p); place(NS,0,I,w4,none,-1,N); unit(N);
    for(int b=0;b<nb;b++){ real r=sr[(size_t)s*nb+b]+rad[b]; if(r<-8||far_(cen,r2,b,p)) continue; if(!field(&B,b,p,&d,0,loc)||d>=r) continue; field(&B,b,p,&d,g,loc); carry(&B,b,loc,a3); for(int i=0;i<3;i++) a3[i]=(p[i]-a3[i])/dt;
      real o=r-d,gn=dot(g,N); if(gn<.45){ real a=0,q[3],dd=d; for(int it=0;it<9;it++){ a+=(r-dd)*(it<6?1.:1.6); if(a>deep) break; for(int i=0;i<3;i++) q[i]=p[i]+a*N[i]; if(!field(&B,b,q,&dd,0,loc)||dd>=r-2e-4) break; } if(a>deep) continue; o=a; memcpy(g,N,sizeof g); }
      real vn=dot(a3,g); if(vn<0) vn=0; real cap=(vn+most)*dt; if(o>cap) o=cap; real v[3]={g[0]*o,g[1]*o,g[2]*o}; push(X,W,cor,I,w4,v); feel(vel,vw,I,w4,o,a3); for(int i=0;i<3;i++) p[i]+=v[i]; hit=1; }
    for(int j=0;j<nc;j++){ const real*a=cA+3*j; real ba[3],pa[3]; sub(ba,cB+3*j,a); sub(pa,p,a); real q=dot(pa,ba)/(dot(ba,ba)+1e-12); q=q<0?0:q>1?1:q; real e[3]={pa[0]-q*ba[0],pa[1]-q*ba[1],pa[2]-q*ba[2]},r=cr[2*j]+(cr[2*j+1]-cr[2*j])*q+rc[s]; if(r>cgap[(size_t)s*nc+j]) r=cgap[(size_t)s*nc+j];
      real l=sqrt(dot(e,e))+1e-9; if(l>=r) continue; real en=dot(e,N)/l,k=en>.45?1:0,u[3]; for(int i=0;i<3;i++) u[i]=k?e[i]/l:N[i]; real o=(k?r-l:sqrt(r*r-l*l*(1-en*en))-l*en)*cs[j],cap=(cs[j]<.9?3.:most)*dt; if(o>cap) o=cap; real v[3]={u[0]*o,u[1]*o,u[2]*o}; push(X,W,cor,I,w4,v); for(int i=0;i<3;i++) p[i]+=v[i]; if(cs[j]>.9) hit=1; }
    if(hit){ hits++; continue; }
    real in=0; for(int j=0;j<na;j++){ int b=arm[j]; real gg=agap[(size_t)s*na+j],a=0,q[3]; int hh=0; if(gg<=0||far_(cen,r2,b,p)) continue;          /* a hand outside the cloth presses it in: move against the normal until clear */
      if(!field(&B,b,p,&d,0,loc)||d>=gg) continue; field(&B,b,p,&d,g,loc); if(dot(g,N)>.35) continue;          /* the hand is under the cloth here: leave it */
      for(int it=0;it<6;it++){ for(int i=0;i<3;i++) q[i]=p[i]-a*N[i]; if(!field(&B,b,q,&d,0,loc)||d>=gg-2e-4) break; hh=1; a+=gg-d; if(a>.07) break; }
      if(hh&&a>in&&a<=.07) in=a; }
    if(in>0){ real o=.5*in; if(o>.010) o=.010; real v[3]={-N[0]*o,-N[1]*o,-N[2]*o}; push(X,W,cor,I,w4,v); hits++; } }
  return hits; }

/* ---- sheets: chains side by side (skirt, capelet). ids: chains in order, nv rows of nodes */
API void dc_normals(int K,int C,const real*X,int nu,const int*ids,int nv,int ring,real sgn,real*NS){
  for(int u=0;u<nu;u++){ int l=u>0?ids[u-1]:ring?ids[nu-1]:ids[0],r=u<nu-1?ids[u+1]:ring?ids[0]:ids[nu-1],c=ids[u];
    for(int k=0;k<K;k++){ int kk=k<nv?k:nv-1,a=kk>0?kk-1:0,b=kk<nv-1?kk+1:nv-1; real e[3],f[3],o[3]; sub(e,AT(X,kk,r),AT(X,kk,l)); sub(f,AT(X,b,c),AT(X,a,c)); if(dot(f,f)<1e-18){ f[0]=f[1]=0; f[2]=-1; } unit(e); unit(f); cross(o,f,e); unit(o); real*w=AT(NS,k,c); w[0]=o[0]*sgn; w[1]=o[1]*sgn; w[2]=o[2]*sgn; } } }
static real tri(const real*p,const real*a,const real*b,const real*c,real*w){          /* closest point of a triangle: squared distance and weights (Ericson) */
  real ab[3],ac[3],ap[3]; sub(ab,b,a); sub(ac,c,a); sub(ap,p,a); real d1=dot(ab,ap),d2=dot(ac,ap); real v,u;
  if(d1<=0&&d2<=0){ v=0;u=0; } else { real bp[3]; sub(bp,p,b); real d3=dot(ab,bp),d4=dot(ac,bp); if(d3>=0&&d4<=d3){ v=1;u=0; } else { real vc=d1*d4-d3*d2; if(vc<=0&&d1>=0&&d3<=0){ v=d1/(d1-d3+1e-30);u=0; } else { real cp[3]; sub(cp,p,c); real d5=dot(ab,cp),d6=dot(ac,cp); if(d6>=0&&d5<=d6){ v=0;u=1; } else { real vb=d5*d2-d1*d6; if(vb<=0&&d2>=0&&d6<=0){ v=0;u=d2/(d2-d6+1e-30); } else { real va=d3*d6-d5*d4; if(va<=0&&(d4-d3)>=0&&(d5-d6)>=0){ u=(d4-d3)/((d4-d3)+(d5-d6)+1e-30); v=1-u; } else { real q=1/(va+vb+vc+1e-30); v=vb*q;u=vc*q; } } } } } }
  w[0]=1-v-u; w[1]=v; w[2]=u; real e[3]; for(int i=0;i<3;i++) e[i]=p[i]-(a[i]+v*ab[i]+u*ac[i]); return dot(e,e); }
/* what lies outside a sheet stays outside it. Xp: positions one step ago. over: how far the outer cloth lies above the ribs, per node. near: nearest node of the sheet per sample (u*nv+v), searched anew when find=1 (-2: nothing within 15 cm), otherwise followed. gap: clearance to keep; most (m/s): how fast something that got inside is let out; lat: how far beside the border it still counts */
API int dc_sheet(int C,int ns,const int*ix,const real*w,const real*so,const int*fr,const real*F,const real*gap,const real*flat,const real*up,int*near_,int find,real*measure,int nu,const int*ids,int nv,int ring,const real*NS,const real*over,real*X,const real*Xp,const real*W,real*cor,real*vel,real*vw,real dt,real depth,real lat,real relax,real most,real give){
  int hits=0;
  for(int s=0;s<ns;s++){ const int*I=ix+4*s; const real*w4=w+4*s; real p[3]; place(X,F,I,w4,so+3*s,fr[s],p); if(measure) measure[2*s]=measure[2*s+1]=9;
    if(find||near_[s]==-1){ real best=1e9; int m=-1; for(int v=0;v<nv;v++) for(int u=0;u<nu;u++){ const real*q=AT(X,v,ids[u]); real a=p[0]-q[0],b=p[1]-q[1],e=p[2]-q[2],d=a*a+b*b+e*e; if(d<best){ best=d; m=u*nv+v; } } near_[s]=best<.15*.15?m:-2; }
    if(near_[s]<0) continue; int u=near_[s]/nv,v=near_[s]%nv;
    if(!find) for(int go=0;go<3;go++){ const real*q=AT(X,v,ids[u]); real e[3]; sub(e,p,q); real best=dot(e,e); int bu=u,bv=v; for(int j=0;j<4;j++){ int a=u+(j==0)-(j==1),b=v+(j==2)-(j==3); if(ring) a=(a+nu)%nu; if(a<0||a>=nu||b<0||b>=nv) continue; sub(e,p,AT(X,b,ids[a])); real d=dot(e,e); if(d<best){ best=d; bu=a; bv=b; } } if(bu==u&&bv==v) break; u=bu; v=bv; }
    near_[s]=u*nv+v; if(!measure){ real e[3]; sub(e,p,AT(X,v,ids[u])); real q=gap[s]+.115; if(dot(e,e)>q*q) continue; }
    real bd=1e9,bw[3]={1,0,0}; int bi[3][2]={{u,v},{u,v},{u,v}};
    for(int a=-1;a<=0;a++) for(int b=-1;b<=0;b++){ int u0=u+a,v0=v+b,u1=u0+1; if(ring){ u0=(u0+nu)%nu; u1=(u0+1)%nu; } if(u0<0||u1>=nu||v0<0||v0+1>=nv) continue;
      const real*A=AT(X,v0,ids[u0]),*Bq=AT(X,v0,ids[u1]),*Cq=AT(X,v0+1,ids[u1]),*D=AT(X,v0+1,ids[u0]); real w[3],d=tri(p,A,Bq,Cq,w); if(d<bd){ bd=d; memcpy(bw,w,sizeof w); bi[0][0]=u0;bi[0][1]=v0;bi[1][0]=u1;bi[1][1]=v0;bi[2][0]=u1;bi[2][1]=v0+1; } d=tri(p,A,Cq,D,w); if(d<bd){ bd=d; memcpy(bw,w,sizeof w); bi[0][0]=u0;bi[0][1]=v0;bi[1][0]=u1;bi[1][1]=v0+1;bi[2][0]=u0;bi[2][1]=v0+1; } }
    real q[3]={0,0,0},N[3]={0,0,0},ov=0; for(int j=0;j<3;j++){ ov+=bw[j]*over[(size_t)bi[j][1]*C+ids[bi[j][0]]]; const real*x=AT(X,bi[j][1],ids[bi[j][0]]),*m=AT(NS,bi[j][1],ids[bi[j][0]]); for(int i=0;i<3;i++){ q[i]+=bw[j]*x[i]; N[i]+=bw[j]*m[i]; } } unit(N);
    real e[3]; sub(e,p,q); real hh=dot(e,N),l=dot(e,e)-hh*hh; hh-=ov; if(measure){ measure[2*s]=hh; measure[2*s+1]=l>0?sqrt(l):0; continue; } if(hh>=gap[s]||hh<-depth) continue; l=l>0?sqrt(l):0; real f=l<lat*.4?1.:l>lat?0.:1-(l-lat*.4)/(lat*.6); if(f<=0) continue; f*=hh<-depth*.6?(hh+depth)/(depth*.4):1.;
    real o=(gap[s]-hh)*relax*f; if(flat[s]>0){ real u=dot(N,up); if(u>0){ u*=flat[s]; real M[3]={N[0]-u*up[0],N[1]-u*up[1],N[2]-u*up[2]}; real l=sqrt(dot(M,M)),k=(l-.25)/.15; if(k<=0) continue; if(k<1) o*=k; N[0]=M[0]/l; N[1]=M[1]/l; N[2]=M[2]/l; } }          /* flat 1: a lock in front of the shoulder gives way sideways, the capelet on a raised arm must not lift it. 0: it may lie on the shoulder (in a strong wind) */
    real a[3]={0,0,0}; for(int j=0;j<3;j++){ size_t c3=3*((size_t)bi[j][1]*C+ids[bi[j][0]]); for(int i=0;i<3;i++) a[i]+=bw[j]*(X[c3+i]-Xp[c3+i])/dt; }
    real vn=dot(a,N); if(vn<0) vn=0; real cap=(vn+most)*dt-dot(cor+3*(size_t)I[0],N); if(o>cap) o=cap; if(o<=0) continue;
    real vv[3]={N[0]*o*(1-give),N[1]*o*(1-give),N[2]*o*(1-give)}; push(X,W,cor,I,w4,vv); hits++; feel(vel,vw,I,w4,o,a);          /* what lies on the cloth goes with it (friction) */
    if(give>0) for(int j=0;j<3;j++){ int cc=ids[bi[j][0]],kk=bi[j][1]; if(W[(size_t)kk*C+cc]>0){ real*x=AT(X,kk,cc); for(int i=0;i<3;i++) x[i]-=N[i]*o*give*bw[j]; } } }
  return hits; }

/* neighbours of a sheet: they open against a weak resistance up to m, stop at h, resist being squeezed below sq */
API void dc_lateral(int K,int C,int np,const int*pa,const int*pb,const real*D,const real*M,const real*H,real sq,real soft,real*X,const real*W){
  for(int j=0;j<np;j++){ int a=pa[j],b=pb[j]; for(int k=1;k<K;k++){ size_t i=(size_t)k*np+j; real d0=D[i]; if(d0<=0) continue; real*p=AT(X,k,a),*q=AT(X,k,b),e[3]; sub(e,q,p); real l=sqrt(dot(e,e))+1e-9,m=M[i],h=H[i],f=l>h?(l-h+soft*(h-m))/l:l>m?soft*(l-m)/l:l<d0*sq?.35*(l-d0*sq)/l:0; if(f==0) continue; real wa=.5*W[(size_t)k*C+a]*f,wb=.5*W[(size_t)k*C+b]*f; for(int x=0;x<3;x++){ p[x]+=wa*e[x]; q[x]-=wb*e[x]; } } } }
/* locks that lie side by side move as one: velocities are drawn together. Pairs (node index i, node index j, weight), both ways; amount per chain */
API void dc_cohere(int n,int m,const int*start,const int*nb,const real*w,const int*idx,const real*amount,const real*V,real*O){
  for(int a=0;a<m;a++){ int i=idx[a]; real s[3]={0,0,0},t=0; for(int j=start[a];j<start[a+1];j++){ const real*v=V+3*(size_t)nb[j]; s[0]+=w[j]*v[0]; s[1]+=w[j]*v[1]; s[2]+=w[j]*v[2]; t+=w[j]; } if(t<=0) continue; real f=amount[a]; for(int x=0;x<3;x++) O[3*(size_t)i+x]+=f*(s[x]/t-V[3*(size_t)i+x]); } }
/* and no lock leaves the others: when it is further from the middle of its neighbours than in the rest pose + slack, it is drawn back softly */
API void dc_tether(int m,const int*start,const int*nb,const real*w,const int*idx,const real*d0,real slack,real f,real*X){
  for(int a=0;a<m;a++){ int i=idx[a]; real s[3]={0,0,0},t=0; for(int j=start[a];j<start[a+1];j++){ const real*x=X+3*(size_t)nb[j]; s[0]+=w[j]*x[0]; s[1]+=w[j]*x[1]; s[2]+=w[j]*x[2]; t+=w[j]; } if(t<=.05) continue; real*p=X+3*(size_t)i,e[3]; for(int x=0;x<3;x++) e[x]=s[x]/t-p[x]; real d=sqrt(dot(e,e)),q=d0[a]+slack; if(d<=q) continue; q=f*(1-q/d)*(t<1?t:1); for(int x=0;x<3;x++) p[x]+=q*e[x]; } }
