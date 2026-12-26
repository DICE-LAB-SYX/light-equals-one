from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from typing import Final, NamedTuple, final

from common import gl
from common.kinds import F32, F64, Bools, Floats, Records, f32
from common.size import odd

import cv2
import moderngl
import numpy as np

type Rgb = tuple[float, float, float]
type Value = float | Sequence[float] | F32

LIB: Final[str] = """#version 460
const float PI=3.14159265,TAU=6.28318531;
uvec3 pcg3(uvec3 v){ v=v*1664525u+1013904223u; v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; v^=v>>16u; v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; return v; }
vec3 h3(ivec3 p){ return vec3(pcg3(uvec3(p)))*2.3283064e-10; }
vec4 nd(vec3 x){ // gradient noise (about -.6 .. .6) and its slope
 ivec3 i=ivec3(floor(x)); vec3 w=x-vec3(i),u=w*w*w*(w*(w*6.-15.)+10.),du=30.*w*w*(w*(w-2.)+1.);
 vec3 ga=h3(i)*2.-1.,gb=h3(i+ivec3(1,0,0))*2.-1.,gc=h3(i+ivec3(0,1,0))*2.-1.,gd=h3(i+ivec3(1,1,0))*2.-1.,ge=h3(i+ivec3(0,0,1))*2.-1.,gf=h3(i+ivec3(1,0,1))*2.-1.,gg=h3(i+ivec3(0,1,1))*2.-1.,gh=h3(i+ivec3(1,1,1))*2.-1.;
 float va=dot(ga,w),vb=dot(gb,w-vec3(1,0,0)),vc=dot(gc,w-vec3(0,1,0)),vd=dot(gd,w-vec3(1,1,0)),ve=dot(ge,w-vec3(0,0,1)),vf=dot(gf,w-vec3(1,0,1)),vg=dot(gg,w-vec3(0,1,1)),vh=dot(gh,w-vec3(1,1,1));
 float k4=va-vb-vc+vd,k5=va-vc-ve+vg,k6=va-vb-ve+vf,k7=-va+vb+vc-vd+ve-vf-vg+vh;
 return vec4(va+u.x*(vb-va)+u.y*(vc-va)+u.z*(ve-va)+u.x*u.y*k4+u.y*u.z*k5+u.z*u.x*k6+u.x*u.y*u.z*k7,
  ga+u.x*(gb-ga)+u.y*(gc-ga)+u.z*(ge-ga)+u.x*u.y*(ga-gb-gc+gd)+u.y*u.z*(ga-gc-ge+gg)+u.z*u.x*(ga-gb-ge+gf)+(-ga+gb+gc-gd+ge-gf-gg+gh)*u.x*u.y*u.z+du*(vec3(vb,vc,ve)-va+u.yzx*vec3(k4,k5,k6)+u.zxy*vec3(k6,k4,k5)+u.yzx*u.zxy*k7)); }
float ns(vec3 x){ return nd(x).x; }
float ss(float a,float b,float x){ float u=clamp((x-a)/(b-a),0.,1.); return u*u*(3.-2.*u); }
"""
SHEET: Final[str] = """
struct Sheet{ vec4 c; // x, y, height of the source, seconds since the water began to leave
 vec4 r;              // radius of the source, how square it is, number of fingers, seed
 vec4 u;              // height of the longest finger (m), share of it that the rim has everywhere, how far it goes out (m), how long water leaves (s)
 vec4 k;              // time in which the air brakes the burst, time in which the way out is used up, how much the water gathers in ribs (m), how much the air tears at it
 vec4 f;              // size of the big holes (m), size of the small ones as a share of it, seconds until the film opens, seconds it takes to open
 vec4 g;              // thickness as it leaves (m), white water 0..1, seconds until the last thread is gone, kind: 0 crown, 1 veil from a ledge
 vec4 l;              // drift with the wind x, y (m/s), scale of rims, gravity
 vec4 e;              // veil: petals of the ledge, seconds of the column's way at t=0, height of the column, first splash upwards (m/s) ; crown: e.x how much it leans, e.y direction of the lean, e.z how strongly it folds across its way (rolls), e.w how far its tongues sway (m)
 ivec4 n; };          // points round, points along, first vertex, -
layout(std430,binding=0) readonly buffer S_{ Sheet S[]; };
"""
MOVE: Final[str] = """
float fing(float ph,int n,float sd){ // the rim: few tongues go high, most stay low, their flanks are hollow ; more than 100: a ring of n-100 strings, long and short in turn
 if(n>100){ float x=ph*float(n-100)/TAU,d=abs(fract(x)-.5)*2.; return (mod(floor(x),2.)<.5?1.:.66)*(1.-.8*d*d); }
 float F=0.; int q=int(sd*131.); for(int i=0;i<n;i++){ vec3 h=h3(ivec3(i,q,5)); float a=.15+.75*pow(h.z,2.8); if(i==int(sd*float(n))||i==int(fract(sd*7.31+.41)*float(n))||i==int(fract(sd*3.17+.73)*float(n))) a=max(a,.72+.28*h.y); float c=(float(i)+.5+.95*(h.x-.5))/float(n)*TAU,d=abs(mod(ph-c+PI,TAU)-PI),w=(.40+.34*h.y)*mix(1.,.66,a)*TAU/float(n); F=max(F,a*exp(-pow(d/w,1.35))); }
 int m=n*3; for(int i=0;i<m;i++){ vec3 h=h3(ivec3(i,q,9)); float c=(float(i)+.5+.9*(h.x-.5))/float(m)*TAU,d=abs(mod(ph-c+PI,TAU)-PI),w=(.22+.30*h.y)*TAU/float(m); F+=.17*h.z*exp(-pow(d/w,1.5)); } return F; }
float spring(float t){ if(t<=0.) return 0.; const float w=TAU/.55,z=.70,wd=w*sqrt(1.-z*z); return 1.-exp(-z*w*t)*(cos(wd*t)+z*w/wd*sin(wd*t)); }
float sq(float p,float k){ float s=1./max(abs(cos(p)),abs(sin(p))); return 1.+(min(s,1.30)-1.)*k; }
vec3 n3(vec3 x){ return vec3(ns(x),ns(x.yzx*1.013+31.7),ns(x.zxy*.987+67.3)); }
vec3 place(Sheet s,float ph,float ta,float t,out float speed){ // where the water is now that left in direction ph at the moment ta
 float a=max(t-ta,0.),sg=clamp(ta/s.u.w,0.,1.),up=1.-sg,sd=s.r.w; vec3 d=vec3(cos(ph),sin(ph),0.),P; float rad,z,tow; vec3 q0=vec3(d.xy*s.r.x*.85,sg*s.u.w*7.)+sd;
 float wob=.075*ns(vec3(d.xy*3.,ta*9.+sd))+.035*ns(vec3(d.xy*8.,ta*22.+sd)),F=fing(ph+wob,int(s.r.z),sd),B=.5+.75*ns(d*1.25+sd*7.3);
 float gat=ns(vec3(d.xy*(s.r.x/.78),sg*1.4+sd*3.1))+.45*ns(vec3(d.xy*(s.r.x/.30),sg*2.2+sd*5.7));          // neighbours run together: ribs with thin film between them
 vec2 lean=vec2(0); float rib_=ns(vec3(d.xy*(s.r.x/.30),ta*4.+sd*2.))+.45*ns(vec3(d.xy*(s.r.x/.11),ta*9.+sd*4.)),sway=0.;
 if(s.g.w<.5){
  // the source beats: water that leaves a little later is now faster, now slower, now wider, now narrower. So the sheet does not rise as a smooth cone but in rolls, and later it overtakes itself and curls
  float wv=TAU*(sg*2.6+1.15*ns(vec3(d.xy*1.4,sd*4.))+.40*ns(vec3(d.xy*4.1,sd*6.))),ga=1.-exp(-a/.24),rag=ns(vec3(d.xy*7.,sg*2.5+sd)),H=s.u.x*(s.u.y*(.45+B)+(1.-s.u.y)*F)*pow(up,1.35)*(1.+.30*rag)*(1.+.095*s.e.z*sin(wv)),O=s.u.z*(.30+.70*up)*(1.-.30*F)*(1.+.60*ns(d*2.1+vec3(0,0,sg*1.3)+sd*3.)); float e=1.-exp(-a/s.k.x);
  rad=s.r.x*sq(ph,s.r.y)+1.9*sqrt(ta)*s.l.z+O*(1.-exp(-a/s.k.y))+s.e.z*ga*cos(wv)*(.20+.50*up); z=s.c.z+H*1.16*e-.5*s.l.w*a*a; speed=length(vec2(H*1.16/s.k.x,O/s.k.y))+.6; tow=1.-exp(-a/.34); lean=vec2(cos(s.e.y),sin(s.e.y))*s.e.x*H/max(s.u.x,.1)*(1.-exp(-a/.5));
  float gb=s.e.w*(1.-exp(-a/.42)); sway=gb*(ns(vec3(d.xy*1.7,ta*11.+sd*5.))+.55*ns(vec3(d.xy*3.9,ta*25.+sd*8.))); rad+=.75*gb*(ns(vec3(d.xy*1.6+7.,ta*10.+sd*3.))+.55*ns(vec3(d.xy*4.1+3.,ta*23.+sd*2.))); }          // tongues are not straight: the way of the water sways while it leaves
 else { float e24=.5+.5*cos(ph*s.e.x),lp=.5+.5*cos(ph*s.e.x*.5),upw=s.e.w*exp(-ta/.085)*(.35+.9*F),ou=s.u.z*exp(-ta/.12)*(.5+.8*B)+(.55+.75*B)*exp(-ta*.35)+.35*e24; float zc=s.c.z-s.e.z*(1.-spring(s.e.y+ta));
  rad=s.r.x*(1.+.045*e24+.035*lp)+ou*.95*(1.-exp(-a/.95)); z=zc+upw*.42*(1.-exp(-a/.42))-.5*s.l.w*a*a; speed=length(vec2(ou,upw))+.35; tow=min(a*1.5,1.); }
 rad+=.22*rib_*tow*s.l.z; float ag=ph+(gat*s.k.z*tow+sway)/max(rad,.6); P=vec3(s.c.xy+vec2(cos(ag),sin(ag))*rad+lean,z); float w=s.k.w*(1.-exp(-a*a/.10)); P+=w*vec3(ns(q0+vec3(0,0,t*.7)),ns(q0.yzx+vec3(5.,t*.7,0)),.6*ns(q0.zxy+vec3(t*.7,9.,0)))+w*.42*vec3(ns(q0*3.1+t),ns(q0.yzx*3.1+t+4.),.7*ns(q0.zxy*3.1+t+8.)); P.xy+=s.l.xy*(a-.9*(1.-exp(-a/.9))); return P; }
"""
# ---- every sheet of the frame is worked out once: place, speed, normal, thickness
CS: Final[str] = (
    LIB
    + SHEET
    + """layout(local_size_x=8,local_size_y=8) in; struct Vx{ vec4 p,v,n,q; }; layout(std430,binding=1) writeonly buffer V_{ Vx X[]; }; uniform int id;
"""
    + MOVE
    + """
vec3 patt(Sheet s,float ph,float ta){ float q; return s.g.w<.5?place(s,ph,ta,max(s.u.w*1.12,ta+.02),q)-vec3(s.c.xy,0.):vec3(cos(ph)*s.r.x*1.25,sin(ph)*s.r.x*1.25,ta*5.2); } // the pattern of holes is laid over the sheet in the shape it has when it tears: so the holes are round, however far the water is drawn out
void main(){ Sheet s=S[id]; ivec2 g=ivec2(gl_GlobalInvocationID.xy); if(g.x>=s.n.x||g.y>=s.n.y) return; float t=s.c.w,ph=TAU*float(g.x)/float(s.n.x),y=float(g.y)/float(s.n.y-1),full=min(t,s.u.w),ta=full*(1.-pow(y,.80)),sp,q; vec3 P=place(s,ph,ta,t,sp); float dp=TAU/float(s.n.x)*.6,dt=max(s.u.w/float(s.n.y)*.6,2e-4); bool back=ta-dt>=0.; vec3 A=place(s,ph+dp,ta,t,q)-P,B=back?P-place(s,ph,ta-dt,t,q):place(s,ph,ta+dt,t,q)-P,W=(place(s,ph,ta,t+.004,q)-P)/.004; vec3 N=cross(A,B); float J=length(N)/(dp*dt),m=s.g.x*s.r.x*sp*(.35+1.3*clamp(.5+ns(vec3(cos(ph)*5.,sin(ph)*5.,ta*4.+s.r.w)),0.,1.)); vec3 Q=patt(s,ph,ta); float J0=length(cross(patt(s,ph+dp,ta)-Q,back?Q-patt(s,ph,ta-dt):patt(s,ph,ta+dt)-Q))/(dp*dt); X[s.n.z+g.x*s.n.y+g.y]=Vx(vec4(P,min(m/max(J,1e-4),1.2)),vec4(W,t-ta),vec4(length(N)>1e-12?normalize(N):vec3(0,0,1),ta),vec4(Q,clamp(sqrt(J/max(J0,1e-4)),.45,2.6))); }"""
)
VIEW: Final[
    str
] = """uniform vec2 slab; uniform mat4 VM; uniform vec4 pj; uniform vec2 px,jit,zjit; uniform float dt,mir; uniform vec3 eye,sun;
vec4 proj(vec3 p){ vec3 e=(VM*vec4(p,1.)).xyz; float z=-e.z; return vec4(pj.x*e.x+pj.z*z+jit.x*px.x*2.*z,pj.y*e.y+pj.w*z+jit.y*px.y*2.*z,z-.5,z); }"""
VS: Final[str] = (
    LIB
    + SHEET
    + """struct Vx{ vec4 p,v,n,q; }; layout(std430,binding=1) readonly buffer V_{ Vx X[]; }; uniform int id,first; uniform float away;
"""
    + VIEW
    + """
out vec3 P,N; out vec4 q,Q; out vec2 m; flat out int I;
void main(){ Sheet s=S[id]; int k=first+gl_InstanceID,j=gl_VertexID/6,c=gl_VertexID%6,side=(k&1)==0?1:-1,i=int(round(away/TAU*float(s.n.x)))+side*((k+1)/2); // strips from the far side of the ring to the near one: what lies in front is drawn later
 int di=(c==1||c==2||c==4)?1:0,dj=(c==2||c==4||c==5)?1:0; i=(i+di+4*s.n.x)%s.n.x; int J=j+dj; Vx x=X[s.n.z+i*s.n.y+J]; P=x.p.xyz+x.v.xyz*dt; N=x.n.xyz; if(mir>0.){ P.z=-P.z; N.z=-N.z; } float ph=TAU*float(i)/float(s.n.x); if(i==0&&di==1) ph=TAU; q=vec4(x.p.w,x.v.w,x.n.w,float(J)/float(s.n.y-1)); Q=x.q; m=vec2(ph*s.r.x,x.n.w*(s.g.w<.5?s.u.x*.495/s.u.w:4.5)); I=id; gl_Position=proj(P); }"""
)
LIGHT: Final[
    str
] = """uniform sampler2D plate,Z; uniform vec3 S_col,A_sky,A_low,A_fill,E_glow,E_core,K_dir,K_col,glint,down; uniform float milk; uniform vec4 cols[80]; uniform int ncol; uniform vec4 envk;
float hg(float c,float g){ return (1.-g*g)/pow(1.+g*g-2.*g*c,1.5); }
vec3 env(vec3 d){ // the world round the water, as a lens of water sees it: amber glow towards the sun, aubergine behind us
 float c=clamp(dot(d,sun),-1.,1.),th=acos(c); vec3 k=mix(A_low,A_sky,exp(-th*th/(.62*.62)))+E_glow*exp(-th*th/(.24*.24))+E_core*exp(-th*th/(.075*.075)); float kc=max(dot(d,K_dir),0.); k+=K_col*(3.5*pow(kc,60.)+.30*pow(kc,4.)); return k*mix(1.,.45,ss(0.,-.30,d.z))+down*ss(.05,-.35,d.z); }
vec3 seen(vec3 d,float lod){ // a ray that leaves the water: inside the picture it finds the rendered frame, outside the picture the world above
 vec3 e=(VM*vec4(d,0.)).xyz; vec3 k=env(d); if(e.z>-.05) return k; float z=-e.z; vec2 u=vec2(pj.x*e.x+pj.z*z,pj.y*e.y+pj.w*z)/z*.5+.5; vec2 b=min(u,1.-u); float w=ss(0.,.05,min(b.x,b.y)); return w<=0.?k:mix(k,textureLod(plate,u,lod).rgb,w); }
float shade(vec3 p){ // the rows of columns stand between the water and the sun: 1 in the light, 0 behind a shaft
 float k=1.; vec2 h=normalize(sun.xy); for(int i=0;i<ncol;i++){ float D=dot(cols[i].xy-p.xy,h); if(D<.3) continue; float x=abs(dot(cols[i].xy-p.xy,vec2(-h.y,h.x))),pen=.10+.032*D; if(x>cols[i].z+pen) continue; float top=ss(cols[i].w+1.,cols[i].w-1.,p.z+D*sun.z/length(sun.xy)); k*=1.-top*(1.-ss(cols[i].z-pen,cols[i].z+pen,x)); } return k; }
bool behind(vec3 p){ // for the mirror in the sea, which has no depth picture: does a shaft stand between the eye and p
 vec2 a=eye.xy,b=p.xy-a; float L=length(b); b/=L; for(int i=0;i<ncol;i++){ vec2 c=cols[i].xy-a; float t=dot(c,b); if(t<.5||t>L) continue; float x=abs(c.x*b.y-c.y*b.x); if(x<cols[i].z) return true; } return false; }
vec3 rod(vec3 n,vec3 v,float lod){ // a thread or a drop is a strong lens: it shows the world upside down, dark at its rim, with one hot point
 float c=clamp(dot(n,v),0.,1.),s=sqrt(1.-c*c),de=2.*(asin(s)-asin(s/1.333)); vec3 a=n-c*v; float la=length(a); a=la>1e-4?a/la:vec3(0); vec3 t=cos(de)*(-v)-sin(de)*a; float F=.02+.98*pow(1.-c,5.); return seen(t,lod)*(1.-F)*(1.-F)+env(reflect(-v,n))*F; }
vec3 white(vec3 n,vec3 v,float tau,float sh,float thru){ // water full of air: light that comes through (much, when we look towards the sun), light that falls on it
 float c=dot(-v,sun),ph=min(.80*hg(c,.74)+.20*hg(c,.25),7.),l=dot(n,sun),full=1.-exp(-tau*2.6); return S_col*ph*sh*thru*full*exp(-tau*.95)+S_col*envk.x*sh*max(l*.75+.25,0.)*full+K_col*(max(dot(n,K_dir)*.72+.28,0.)+.10*exp(-tau))*full+(A_fill*(.70+.30*n.z)+A_sky*.10*max(l*.5+.5,0.)+down*(.55-.35*n.z))*full; }
"""
FS: Final[str] = (
    LIB
    + SHEET
    + VIEW
    + LIGHT
    + """in vec3 P,N; in vec4 q,Q; in vec2 m; flat in int I; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform float near_;
struct Net{ float e,r; vec3 d; };
Net net(vec3 p,int sd){ // round cells in space, cut by the sheet: distance to the border between two cells (rounded where three meet), way to that border, number of the cell
 ivec3 i=ivec3(floor(p)); vec3 f=p-vec3(i),pa,G[27]; float a=9.; Net c; int k=0; for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ ivec3 g=ivec3(x,y,z); vec3 h=h3(i+g+ivec3(sd,sd*3,sd*7)),r=vec3(g)+.10+.80*h-f; float d=dot(r,r); G[k++]=r; if(d<a){ a=d; pa=r; c.r=fract(h.x*7.+h.z*3.); } }
 float s=0.; vec3 D=vec3(0); for(k=0;k<27;k++){ vec3 u=G[k]-pa; float l=length(u); if(l<1e-4) continue; u/=l; float w=exp(-15.*dot(.5*(pa+G[k]),u)); s+=w; D+=w*u; } c.e=-log(s)/15.; c.d=normalize(D+1e-6); return c; }
void main(){
 Sheet s=S[I]; vec3 e=(VM*vec4(P,1.)).xyz; float dist=-e.z; ivec2 tp=clamp(ivec2(gl_FragCoord.xy+zjit),ivec2(0),textureSize(Z,0)-1); if(dist<slab.x||dist>slab.y) discard; if(mir<=0.){ if(dist>texelFetch(Z,tp,0).r||P.z<0.) discard; } else if(P.z>0.||behind(P)) discard;
 float h=q.x,a=q.y,ta=q.z,y=q.w,sd=s.r.w,H0=s.g.x,kind=s.g.w; vec3 V=normalize(eye-P),n=normalize(N); if(dot(n,V)<0.) n=-n; vec2 uv=gl_FragCoord.xy*px; float sh=shade(vec3(P.xy,abs(P.z))),hz=(1.-exp(-dist/envk.y))*.8;
 vec3 d1=dFdx(P),d2=dFdy(P); vec2 u1=dFdx(m),u2=dFdy(m); float det=u1.x*u2.y-u1.y*u2.x; det=abs(det)<1e-12?1e-12:det; vec3 Tx=(d1*u2.y-d2*u1.y)/det,Ty=(d2*u1.x-d1*u2.x)/det; float lx=clamp(length(Tx),.05,40.),ly=clamp(length(Ty),.05,40.); Tx=normalize(Tx+1e-9)*lx; Ty=normalize(Ty+1e-9)*ly;
 float thin=clamp(h/(H0*.55),.05,2.5),rk=s.l.z,end=s.g.z,str=Q.w,h1=s.f.x,h2=h1*s.f.y,sg=clamp(ta/s.u.w,0.,1.),tip=ss(.62,.06,kind<.5?sg:1.-sg*.6);
 // the film tears: first at its upper end, where it is thin, hole by hole; what is left between the holes are threads of uneven thickness, then crumbs of them
 vec4 wp=nd(Q.xyz*(1.05/h1)+sd*3.),wq=nd(Q.xyz*(2.7/h1)+sd*5.); Net A=net(Q.xyz/h1+wp.yzw*.17,int(sd*977.)),C=net(Q.xyz/h2+wq.yzw*.13,int(sd*577.)+3); float n2=ns(Q.xyz*(6.1/h1)+sd*7.),qs=ss(.50,1.,str); wq*=qs; n2*=qs;
 float op1=ss(0.,1.,(a+.26*tip-s.f.z-.16*(A.r-.5)-.10*(thin-.5))/s.f.w),op2=ss(0.,1.,(a+.34*tip-s.f.z*.6-.18*(C.r-.5)-.10*(thin-.5))/(s.f.w*.75)),late=ss(.42*end,end,a+.22*end*(A.r-.5)),mid=ss(.20*end,.62*end,a+.20*end*(C.r-.5));
 float w1=mix(.85,.120,op1)+(.10+.08*op1)*wp.x+.09*wq.x*op1-.33*late-.16*tip*ss(.06,.32,a),w2=mix(.85,.095,op2)+(.10+.09*op2)*wq.x+.09*n2*op2-.42*mid-.15*tip*ss(.03,.26,a);
 float b1=(w1-A.e)*h1*str,b2=(w2-C.e)*h2*str,b,hw,op; vec3 D; if(b1>=b2){ b=b1; hw=max(w1,.02)*h1*str; D=-A.d; op=op1; } else { b=b2; hw=max(w2,.02)*h2*str; D=-C.d; op=op2; } D=normalize(D-n*dot(D,n)+1e-6);
 // the upper edge of the sheet is torn, not cut: no smooth rim along it
 float br=(ta-(kind<.5?.030:.020)*(.75+1.7*ns(vec3(m.x*2.1,sd,a*1.5))+1.3*ns(vec3(m.x*5.7,sd,a*2.))+.7*ns(vec3(m.x*15.,sd,a*2.)))*(1.+2.*a))*ly*(kind<.5?s.u.x*.495/s.u.w:4.5); if(br<b){ b=br; D=normalize(-Ty); hw=max(min(hw,.05*rk),.012); }
 float aa=max(fwidth(b),1e-4),cov=clamp(b/aa+.5,0.,1.)*ss(end*1.12,end*.90,a); if(cov<=.003) discard;
 float r=min(hw,mix((.022+.016*thin)*rk,.32*h1,ss(.45,1.,op))),v=clamp((r-b)/max(r,1e-3),-3.,1.),flat_=ss(-.6,-1.9,v)*(1.-.75*op); v=clamp(v,-1.,1.);          // v: -1 on the film side of a rim, 0 on its ridge, 1 at the hole; a thread has both sides
 vec3 nt=normalize(n*sqrt(max(1.-v*v,.0004))+D*v*(1.-flat_));
 // small waves on it: across the way of the water where it is pulled, in all directions where it is broken
 vec4 r1=nd(P*vec3(1.6,1.6,1.1)/rk+vec3(0,0,-s.c.w*2.)+sd),r2=nd(P*vec3(4.6,4.6,3.6)/rk+vec3(0,0,-s.c.w*5.)+sd*2.),r3=nd(P*vec3(11.,11.,13.)/rk+vec3(0,0,-s.c.w*9.)+sd*3.); vec3 g3=r1.yzw*.42+r2.yzw*.40+r3.yzw*.30; g3-=n*dot(g3,n); vec3 nb=normalize(n-g3); nt=normalize(nt-.55*g3);
 // how white: air in the water, most of it low down, in the folds and in what is about to break
 float low=kind<.5?ss(.45,.98,sg)*ss(.04,.22,s.c.w):0.,wh=clamp(s.g.y*(.62+.55*low)+.75*wp.x+.70*wq.x+.45*n2+.20*ss(.9,2.4,thin)-.30*flat_*ss(1.1,.25,thin)+.30*op*(1.-late)+.25*late,0.,1.)*milk;
 float tau=clamp(h/(H0*.55)*(.45+.9*wh),.0,3.)*exp(1.3*wq.x+1.2*n2+.8*wp.x); tau=max(tau,.35*(1.-flat_));
 float c=clamp(dot(nb,V),0.,1.),F=.02+.98*pow(1.-c,5.); vec3 nv=nb-V*dot(nb,V); vec3 vn=(VM*vec4(nv,0.)).xyz; vec2 bend=vec2(vn.x,-vn.y*px.y/px.x)*.050*min(1.,18./dist)*(1.-wh)*flat_;
 float hot=pow(max(dot(normalize(-V-.60*nv),sun),0.),240.),lens=mix(.05,.70,ss(.35,2.3,thin+.9*dot(nv,nv))); vec3 tr=normalize(-V-mix(.55,1.35,ss(.2,1.6,thin))*nv); vec3 film_c=env(reflect(-V,nb))*F+E_core*hot*.6*sh+seen(tr,2.)*exp(-.22*thin)*lens*(1.-F); float film_a=F+lens*(1.-F);
 vec3 rod_c=rod(nt,V,1.5),wc=white(normalize(nt-.35*g3),V,tau,sh,near_); float wa=1.-exp(-tau*2.6);
 vec3 col=mix(rod_c,film_c,flat_); float al=mix(1.,film_a,flat_); col=mix(col,wc,wh); al=mix(al,wa,wh); col=mix(col,al*textureLod(plate,uv,5.).rgb,hz);
 o0=vec4(col,al)*cov; o1=vec4(dist*al,bend,al)*cov; }"""
)
# ---- strands: what a tongue becomes at its upper end. A bent thread of water, thinner towards its tip, that beads and breaks into pieces of different size
STR: Final[
    str
] = """struct Sr{ vec4 a,b; }; // a: sheet, direction, the moments between which its water left (tip, root) ; b: radius, number of beads, share of the height of its tongue, number
struct Tv{ vec4 p,v; };
"""
CST: Final[str] = (
    LIB
    + SHEET
    + STR
    + """layout(local_size_x=4,local_size_y=16) in; layout(std430,binding=4) readonly buffer R_{ Sr R[]; }; layout(std430,binding=5) writeonly buffer T_{ Tv T[]; }; uniform int count,M;
"""
    + MOVE
    + """
vec3 own(Sheet s,Sr d,float ta,float t){ float q,a=max(t-ta,0.),id=d.b.w*.731,g=(1.-exp(-a/.50))*(s.g.w<.5?s.e.w:.55); vec3 P=place(s,d.a.y,ta,t,q); if(s.g.w<.5) P.z*=1.+.36*(fract(id*7.13)-.40); return P+g*.62*vec3(ns(vec3(id,ta*7.,3.)),ns(vec3(id,ta*7.,9.)),.35*ns(vec3(id,ta*7.,15.)))+g*.16*vec3(ns(vec3(id,ta*22.,5.)),ns(vec3(id,ta*22.,11.)),.5*ns(vec3(id,ta*22.,19.))); }
void main(){ int i=int(gl_GlobalInvocationID.x),j=int(gl_GlobalInvocationID.y); if(i>=count||j>=M) return; Sr d=R[i]; Sheet s=S[int(d.a.x)]; float t=s.c.w,u=float(j)/float(M-1),ta=mix(d.a.z,d.a.w,u),a=t-ta,id=d.b.w*.731,life=s.g.z*(1.05+.35*fract(id*3.7)); T[i*M+j]=Tv(vec4(0),vec4(0)); if(a<=0.) return; if(s.g.w<.5&&fing(d.a.y,int(s.r.z),s.r.w)<d.b.z) return;
 vec3 P=own(s,d,ta,t),W=(own(s,d,ta,t+.004)-P)/.004; float gr=ss(.06,.42,a),k=u*d.b.y,e=1.-1.25*gr*ss(.14,.80,a)+gr*(2.9*ns(vec3(id*3.,k*.55,29.))+1.3*ns(vec3(id*5.,k*1.7,41.))+.7*ns(vec3(id*7.,k*4.1,53.)));
 T[i*M+j]=Tv(vec4(P,d.b.x*(.26+.74*ss(0.,.60,u))*pow(1.+a/.35,-.45)*sqrt(clamp(e,0.,2.4))*ss(0.,.05,u)*ss(1.,.90,u)*ss(life,life*.55,a)),vec4(W,a)); }"""
)
VST: Final[str] = (
    LIB
    + STR
    + VIEW
    + """layout(std430,binding=5) readonly buffer T_{ Tv T[]; }; uniform int M,first; uniform float Fp,coc,focus; out vec4 x; out vec3 W,B_,G_; flat out float id;
void main(){ int i=first+gl_InstanceID,j=gl_VertexID/6,c=gl_VertexID%6,J=j+((c==2||c==4||c==5)?1:0); float sd=(c==1||c==2||c==4)?1.:-1.; Tv A=T[i*M+J],B=T[i*M+max(J-1,0)],C=T[i*M+min(J+1,M-1)]; gl_Position=vec4(2.,2.,2.,1.); x=vec4(0); W=B_=G_=vec3(0); id=fract(float(i)*.61803); if(A.p.w<=0.&&B.p.w<=0.&&C.p.w<=0.) return;
 vec3 p=A.p.xyz+A.v.xyz*dt,g=C.p.xyz-B.p.xyz+(C.v.xyz-B.v.xyz)*dt; if(mir>0.){ p.z=-p.z; g.z=-g.z; } float lg=max(length(g),1e-5); vec3 v=normalize(eye-p),b=cross(g,v); b/=max(length(b),1e-6); vec4 q=proj(p); if(q.w<.4) return; float R=A.p.w*Fp/q.w,bl=coc*abs(1./q.w-1./focus),E=max(sqrt(R*R+bl*bl),.55),wd=A.p.w>0.?(E+1.)/Fp*q.w:0.; x=vec4(sd*(E+1.)/E,E,min(R/E,1.),q.w); W=p; B_=b; G_=g/lg*clamp((C.p.w-B.p.w)/lg,-1.2,1.2); gl_Position=proj(p+b*sd*wd); }"""
)
FST: Final[str] = (
    LIB
    + VIEW
    + LIGHT
    + """in vec4 x; in vec3 W,B_,G_; flat in float id; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform float near_;
void main(){ float d=abs(x.x); if(d>1.+1./max(x.y,.1)||x.w<slab.x||x.w>slab.y) discard; ivec2 tp=clamp(ivec2(gl_FragCoord.xy+zjit),ivec2(0),textureSize(Z,0)-1); if(mir<=0.){ if(x.w>texelFetch(Z,tp,0).r||W.z<0.) discard; } else if(W.z>0.||behind(W)) discard;
 float cv=clamp((1.-d)*x.y+.5,0.,1.)*x.z; if(cv<.003) discard; vec3 V=normalize(eye-W); float c=clamp(x.x,-.985,.985),sh=shade(vec3(W.xy,abs(W.z))); vec3 n=normalize(normalize(B_)*c+V*sqrt(1.-c*c)-G_),col=vec3(0); if(x.y<2.) for(int i=0;i<4;i++){ float k=(float(i)-1.5)*.55; col+=.25*rod(normalize(normalize(B_)*k+V*sqrt(1.-k*k)-G_),V,2.); } else col=rod(n,V,1.5);
 col=mix(col,white(n,V,.75,sh,1.),.22+.40*id*id)+S_col*sh*.55; float hz=(1.-exp(-x.w/envk.y))*.8; col=mix(col,textureLod(plate,gl_FragCoord.xy*px,5.).rgb,hz); o0=vec4(col,1.)*cv; o1=vec4(x.w,0.,0.,1.)*cv; }"""
)
# ---- drops
DROP: Final[
    str
] = """struct Dr{ vec4 a,b; }; // a: sheet, direction, moment it left, age at which it comes free ; b: radius, kick, share of its place in the finger, number
struct Dv{ vec4 p,v; };
"""
CSD: Final[str] = (
    LIB
    + SHEET
    + DROP
    + """layout(local_size_x=64) in; layout(std430,binding=2) readonly buffer D_{ Dr D[]; }; layout(std430,binding=3) writeonly buffer E_{ Dv E[]; }; uniform int count;
"""
    + MOVE
    + """
void main(){ int i=int(gl_GlobalInvocationID.x); if(i>=count) return; Dr d=D[i]; Sheet s=S[int(d.a.x)]; E[i]=Dv(vec4(0),vec4(0)); float t=s.c.w,b=t-d.a.z-d.a.w,q; if(b<0.) return; if(s.g.w<.5&&fing(d.a.y,int(s.r.z),s.r.w)<d.b.z) return;
 vec3 p=place(s,d.a.y,d.a.z,d.a.z+d.a.w,q),v=(place(s,d.a.y,d.a.z,d.a.z+d.a.w+.012,q)-p)/.012,h=h3(ivec3(int(d.b.w),7,3))*2.-1.; float own=fract(d.a.y*417.31+d.a.z*911.7+d.b.x*7919.); vec3 h2=h3(ivec3(int(own*4e6),8,3))*2.-1.;          // own: a number that belongs to the drop, whatever its place in the list is in this frame
  v=v*(1.+.10*h.x+.07*h2.y)+(h*.45+h2*.85)*d.b.y; float r=d.b.x,k=.22+.0045/r,e=exp(-k*b),e1=(1.-e)/k; vec3 w=vec3(s.l.xy,-s.l.w/k); p+=w*b+(v-w)*e1; v=w+(v-w)*e; float life=.62+r*72.; if(p.z<.0||b>life) return; E[i]=Dv(vec4(p,r*ss(0.,.04,b)*ss(life,life*.55,b)),vec4(v,1.+own*.999)); }"""
)
VSD: Final[str] = (
    LIB
    + DROP
    + VIEW
    + """layout(std430,binding=3) readonly buffer E_{ Dv E[]; }; uniform float Fp,coc,focus,least,big,own_; out vec2 c; flat out vec4 k; flat out vec3 W; flat out vec2 ax; flat out float tw;
void main(){ Dv d=E[gl_InstanceID]; gl_Position=vec4(2.,2.,2.,1.); if(d.p.w<=0.) return; vec3 p=d.p.xyz+d.v.xyz*dt*own_; if(mir>0.) p.z=-p.z; vec4 g=proj(p); if(g.w<.35) return; float r=d.p.w*Fp/g.w,bl=coc*abs(1./g.w-1./focus),R=min(sqrt(r*r+bl*bl),big); float Q=max(R,least); vec3 vv=d.v.xyz; if(mir>0.) vv.z=-vv.z; vec4 g2=proj(p+vv*.01); vec2 dir=(g2.xy/g2.w-g.xy/g.w)/px; float l=length(dir); dir=l>1e-4?dir/l:vec2(1,0); float st=1.+.45*fract(d.v.w*7.31)*ss(3.,1.,bl/max(r,.01)); vec2 o=vec2(gl_VertexID==1||gl_VertexID==2||gl_VertexID==4?1.:-1.,gl_VertexID==2||gl_VertexID==4||gl_VertexID==5?1.:-1.)*(1.+1./Q);
 tw=fract(d.v.w); c=o; k=vec4(0.,Q,g.w,bl/max(Q,.01)); k.x=min(r*r/(Q*Q),1.); W=p; ax=dir; vec2 of=dir*o.x*Q*st+vec2(-dir.y,dir.x)*o.y*Q/sqrt(st); gl_Position=vec4((g.xy/g.w+of*px*2.)*1.,0.,1.); }"""
)
FSD: Final[str] = (
    LIB
    + VIEW
    + LIGHT
    + """in vec2 c; flat in vec4 k; flat in vec3 W; flat in vec2 ax; flat in float tw; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform float spark;
void main(){ float ry=k.y*px.x*1920.,an=atan(c.y,c.x),d=length(c)*(1.+(1.-ss(.3,.8,k.w))*ss(1.2,3.,ry)*(.26+.15*sin(an*2.+tw*61.)+.10*sin(an*3.+tw*97.)+.05*sin(an*5.+tw*131.))); if(d>1.+1./k.y||k.z<slab.x||k.z>slab.y) discard; /* the long factor in d: a clump of water is no ball */ ivec2 tp=clamp(ivec2(gl_FragCoord.xy+zjit*max(1.,k.y*.75)),ivec2(0),textureSize(Z,0)-1); if(mir<=0.){ if(k.z>texelFetch(Z,tp,0).r) discard; } else if(behind(W)) discard;
 float cv=clamp((1.-d)*k.y+.5,0.,1.),sh=shade(vec3(W.xy,abs(W.z))); vec3 V=normalize(eye-W); vec4 R=vec4(inverse(mat3(VM))[0],0.),U=vec4(inverse(mat3(VM))[1],0.); vec2 s=c.x*ax+c.y*vec2(-ax.y,ax.x); s.y=-s.y; float soft=ss(.35,.9,k.w); vec3 col=vec3(0); int M=k.y<2.5||soft>.5?5:1; for(int i=0;i<M;i++){ vec2 g=M==1?s:vec2(cos(float(i)*2.4),sin(float(i)*2.4))*sqrt((float(i)+.5)/5.)*.96; float l=min(dot(g,g),.985); vec3 n=normalize(R.xyz*g.x+U.xyz*g.y+V*sqrt(1.-l)); col+=rod(n,V,2.5); } col/=float(M);
 float cs=dot(-V,sun),ph=min(.80*hg(cs,.74)+.20*hg(cs,.25),7.); col+=S_col*sh*(ph*spark+envk.z)*mix(1.,.30,ss(1.3,3.5,ry)*(1.-soft)); vec3 rr=h3(ivec3(int(k.w*0.+W.x*0.)+int(floor(tw*4096.)),11,2)); col+=glint*soft*min(ry*ry/140.,1.3)*(.015+pow(rr.x,8.))*(.65+.35*sin(rr.y*6.28+rr.z*3.)); float al=k.x*cv*mix(1.,.88+.30*ss(.60,.97,d),soft*ss(3.,8.,ry)); float hz=(1.-exp(-k.z/envk.y))*.8; col=mix(col,textureLod(plate,gl_FragCoord.xy*px,5.).rgb,hz); o0=vec4(col,1.)*al; o1=vec4(k.z,0.,0.,1.)*al; }"""
)
VSK: Final[str] = (
    LIB
    + VIEW
    + """struct Sp{ vec4 a,b; }; layout(std430,binding=4) readonly buffer K_{ Sp K[]; }; uniform float t,Fp,coc,focus; out vec2 c; flat out vec4 k;
void main(){ Sp q=K[gl_InstanceID]; k=vec4(0.); gl_Position=vec4(2.,2.,2.,1.); float a=t-q.a.w+dt; if(a<0.||a>q.b.w) return; const float kd=1.7; float e=(1.-exp(-kd*a))/kd; vec3 p=q.a.xyz+q.b.xyz*e+vec3(-.05*a,-.35*a,-4.6*a*a*.82); if(p.z<0.) return; vec4 g=proj(p); if(g.w<.4) return; float u=a/q.b.w,h=fract(q.b.w*917.3),r=(.011+.016*h*h)*Fp/g.w,bl=coc*abs(1./g.w-1./focus),R=max(sqrt(r*r+bl*bl),.80); vec2 o=vec2(gl_VertexID==1||gl_VertexID==2||gl_VertexID==4?1.:-1.,gl_VertexID==2||gl_VertexID==4||gl_VertexID==5?1.:-1.); c=o*1.35; float I=(r*r)/(R*R)*pow(1.-u,1.6)*(.55+.45*sin(a*(40.+60.*h)+h*40.))*ss(0.,.02,a); k=vec4(mix(vec3(1.,.34,.07),vec3(1.,.80,.42),pow(1.-u,1.5))*I,g.w); gl_Position=vec4(g.xy/g.w+c*R*px*2.,0.,1.); }"""
)
FSK: Final[str] = (
    LIB
    + VIEW
    + """in vec2 c; flat in vec4 k; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform sampler2D Z; uniform float gain; void main(){ ivec2 tp=clamp(ivec2(gl_FragCoord.xy+zjit),ivec2(0),textureSize(Z,0)-1); if(k.w>texelFetch(Z,tp,0).r||k.w<slab.x||k.w>slab.y) discard; float d=dot(c,c); o0=vec4(k.rgb*gain*exp(-d*2.6),0.); o1=vec4(0.); }"""
)
# ---- mist: soft, low, carried by the burst; the light of the sun stands in it, the columns throw their shadow through it
QUAD: Final[str] = """#version 460
out vec2 uv; void main(){ uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2); gl_Position=vec4(uv*2.-1.,0.,1.); }"""
FSM: Final[str] = (
    LIB
    + VIEW
    + LIGHT
    + """in vec2 uv; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform mat4 IV; uniform vec4 src[40],src2[40]; uniform int nsrc; uniform sampler2D W_; uniform float seed;
float dens(vec3 p){ float d=0.; for(int i=0;i<nsrc;i++){ vec4 s=src[i],k=src2[i]; vec3 q=p-vec3(s.xy,0.); float r=length(q.xy); if(r>k.x*1.6||p.z>k.y*3.2) continue; float e=exp(-2.2*r*r/(k.x*k.x))*exp(-p.z/k.y)*(.25+.75*ss(2.,8.,abs(p.x))); vec3 w=vec3(q.xy*(1.-.12*s.w),p.z-s.w*.9)*.55/k.w+s.w*.15; float n=ns(w+float(i)*3.7)*1.1+.55*ns(w*2.3+1.7)+.28*ns(w*5.1+4.); d+=max(e*(1.+2.1*n)-.10,0.)*s.z; } return d; }
// where a ray meets the sea it goes on upwards again (fr: how much the sea mirrors at that angle), so the mist stands in the water too
void main(){ vec2 c=vec2((uv.x*2.-1.-pj.z)/pj.x,(uv.y*2.-1.-pj.w)/pj.y); vec3 dir=(IV*vec4(c,-1.,0.)).xyz; float len=length(dir); dir/=len; ivec2 tp=clamp(ivec2(uv/px),ivec2(0),textureSize(Z,0)-1); float zb=min(texelFetch(Z,tp,0).r,400.),far=zb*len,wat=texelFetch(W_,tp,0).r*len,fr=0.; if(dir.z<-1e-4){ float L0=-eye.z/dir.z; bool sea=abs(eye.z+dir.z*far)<.15+.005*zb; fr=sea?.02+.98*pow(1.+dir.z,5.):0.; far=sea?L0+70.:min(far,L0); } vec4 F=vec4(0.,0.,0.,1.),B=F; float cs=dot(dir,sun),ph=min(.75*hg(cs,.72)+.25*hg(cs,.2),7.); float j=h3(ivec3(ivec2(gl_FragCoord.xy),int(seed))).x; vec3 amb=A_fill*.8+A_sky*.16;
 for(int i=0;i<nsrc;i++){} float t0=1e9,t1=0.; for(int i=0;i<nsrc;i++){ float d=length(src[i].xy-eye.xy); t0=min(t0,d-src2[i].x*1.6); t1=max(t1,d+src2[i].x*1.6); } t0=max(t0,.6); t1=min(t1,far); const int NS=44; if(t1>t0) for(int i=0;i<NS;i++){ float a=(float(i)+j)/float(NS),t=t0*pow(t1/t0,a),st=t*log(t1/t0)/float(NS); vec3 p=eye+dir*t; float k=1.; if(p.z<0.){ if(fr<.01) break; p.z=-p.z; k=fr; } float d=dens(p); if(d<=0.||(k<1.&&behind(p))) continue; float T=1.-k*(1.-exp(-d*st)); vec3 L=(S_col*ph*shade(p)*envk.w+amb)*(1.-T); if(t<wat){ F.rgb+=F.a*L; F.a*=T; } else { B.rgb+=B.a*L; B.a*=T; } }
 o0=vec4(F.rgb,1.-F.a); o1=vec4(B.rgb,1.-B.a); }"""
)
# ---- the foot: white water that rolls outwards, a volume with its own shadow
FSF: Final[str] = (
    LIB
    + VIEW
    + LIGHT
    + """in vec2 uv; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform mat4 IV; uniform vec4 fo[40],fp[40]; uniform int nfo; uniform sampler2D W_; uniform float seed,sigma;
float bil(vec3 p){ return abs(ns(p))*1.05+abs(ns(p*2.13+3.))*.52+abs(ns(p*4.4+7.))*.27; } // round heads with sharp folds between them
float fd(int i,vec3 p){ vec4 s=fo[i],k=fp[i]; vec2 q=p.xy-s.xy; if(p.z>k.z*2.4||max(abs(q.x),abs(q.y))>k.x+k.y*2.2) return 0.; float l=length(q),L=mix(l,max(abs(q.x),abs(q.y))*1.08,.55*exp(-s.z*2.)),u=(L-k.x)/k.y,pr=u>0.?max(1.-u*u,0.):mix(1.,.30,ss(0.,1.9,-u)); if(pr<=0.) return 0.; vec2 o=q/max(l,.1); // k: radius, width, height, how thick it still is
 vec3 w=vec3(p.xy-o*(k.x-2.6*s.w)*.80,p.z*1.15-s.z*1.5)*(1.55/s.w)+float(i)*7.3; float big=ns(vec3(o*2.4,float(i)*3.1+s.z*.8)),b=bil(w),h=k.z*pr*max(.18+.80*b+.95*big,.04); float d=(h-p.z)/max(k.z*.62,.14)+.80*(bil(w*2.9+9.)-.44)+.42*ns(w*9.+5.)-(1.-k.w)*1.1-.10; return ss(0.,.30,d)*ss(0.,.25,k.w); }
void main(){ vec2 c=vec2((uv.x*2.-1.-pj.z)/pj.x,(uv.y*2.-1.-pj.w)/pj.y); vec3 dir=(IV*vec4(c,-1.,0.)).xyz; float len=length(dir); dir/=len; ivec2 tp=clamp(ivec2(uv/px),ivec2(0),textureSize(Z,0)-1); float zb=min(texelFetch(Z,tp,0).r,400.),far=zb*len,wat=texelFetch(W_,tp,0).r*len,fr=0.; if(dir.z<-1e-4){ float L0=-eye.z/dir.z; bool sea=abs(eye.z+dir.z*far)<.15+.005*zb; fr=sea?.02+.98*pow(1.+dir.z,5.):0.; far=sea?L0+40.:min(far,L0); }
 float Lh=dir.z<-1e-4?-eye.z/dir.z:1e9; vec3 ref=vec3(dir.xy,-dir.z); if(fr>.01){ vec2 hp=eye.xy+dir.xy*Lh; float nw=seed/24.; vec4 ra=nd(vec3(hp*vec2(.55,.75),nw*.55)),rb=nd(vec3(hp*vec2(1.7,2.3),nw+5.)),rc=nd(vec3(hp*vec2(5.5,6.5),nw*1.9+9.)); vec2 sl=ra.yz*.030+rb.yz*.022+rc.yz*.014; ref=reflect(dir,normalize(vec3(-sl,1.))); ref.z=abs(ref.z); }
 vec4 F=vec4(0.,0.,0.,1.),B=F; o0=o1=vec4(0.); float cs=dot(dir,sun),p1=min(hg(cs,.62),6.),p2=hg(cs,.15); float j=h3(ivec3(ivec2(gl_FragCoord.xy),int(seed)+77)).x; vec3 amb=A_fill*1.25+A_sky*.22;
 for(int i=0;i<nfo;i++){ // one burst after the other, the nearest first
  vec4 s=fo[i],k=fp[i]; vec2 q=s.xy-eye.xy; float R=k.x+k.y*2.2,dl=length(dir.xy),tc=dot(q,dir.xy)/(dl*dl),m2=dot(q,q)-tc*tc*dl*dl; if(m2>R*R*1.3) continue; float hw=sqrt(R*R*1.3-m2)/dl,t0=max(tc-hw,.4),t1=min(tc+hw,far); if(t1<=t0) continue;
  float zl=eye.z+dir.z*t0; if(dir.z>0.&&zl>k.z*2.4) continue; const int NS=60; float st=(t1-t0)/float(NS); for(int n=0;n<NS;n++){ float t=t0+(float(n)+j)*st; vec3 p=eye+dir*t; float kk=1.; if(t>Lh){ if(fr<.01) break; p=eye+dir*Lh+ref*(t-Lh); kk=fr*.8; } if(p.z>k.z*2.4) continue; float d=fd(i,p); if(d<=.01||(kk<1.&&behind(p))) continue;
   float ta=0.; for(int m=0;m<4;m++){ float x=.12+.34*float(m*m); ta+=fd(i,p+sun*x)*(.20+.34*float(m)); } ta*=sigma; vec3 L=S_col*shade(p)*(p1*exp(-ta)*.95+p2*1.7*exp(-ta*.33)+.42*exp(-ta*.10))+amb*(.45+.55*ss(0.,k.z,p.z))+K_col*.30*exp(-ta*.2)+down*.4; float al=(1.-exp(-d*sigma*st))*kk; if(t<wat){ F.rgb+=F.a*L*al; F.a*=1.-al; } else { B.rgb+=B.a*L*al; B.a*=1.-al; } if(F.a<.01) break; } if(F.a<.01) break; }
 vec3 far_=textureLod(plate,uv,5.).rgb; o0=vec4(F.rgb,1.-F.a); o1=vec4(B.rgb,1.-B.a); }"""
)
FSR: Final[str] = (
    LIB
    + VIEW
    + LIGHT
    + """in vec2 uv; layout(location=0) out vec4 o0; layout(location=1) out vec4 o1; uniform mat4 IV; uniform sampler2D R0,R1; uniform vec4 stone[80]; uniform int nst; uniform float now,rough;
void main(){ vec2 c=vec2((uv.x*2.-1.-pj.z)/pj.x,(uv.y*2.-1.-pj.w)/pj.y); vec3 dir=(IV*vec4(c,-1.,0.)).xyz; o0=o1=vec4(0.); if(dir.z>-.0015) return; float d=-eye.z/dir.z; ivec2 tp=clamp(ivec2(uv/px),ivec2(0),textureSize(Z,0)-1); float zb=min(texelFetch(Z,tp,0).r,1e4),w=eye.z+dir.z*zb,sea=1.-ss(.7,1.,abs(w)/(.15+.005*zb)); vec2 P=eye.xy+dir.xy*d; for(int i=0;i<nst;i++){ vec2 q=abs(P-stone[i].xy); if(max(q.x,q.y)<stone[i].z) sea=0.; } if(sea<=0.) return;
 vec3 u=normalize(dir); vec2 foot=vec2(d*px.x/pj.x*2.,d*d*abs(px.y/pj.y)*2./max(eye.z,.1)),ahead=normalize(dir.xy); vec4 S=vec4(0); vec4 Q=vec4(0); const int M=16; float calm=mix(.45,1.,ss(2.,7.,abs(P.x)));
 for(int i=0;i<M;i++){ vec3 h=h3(ivec3(tp,i)); vec2 p=P+ahead*(h.x-.5)*foot.y+vec2(-ahead.y,ahead.x)*(h.y-.5)*foot.x; vec4 a=nd(vec3(p*vec2(.55,.75),now*.55)),b=nd(vec3(p*vec2(1.7,2.3),now*1.0+5.)),e=nd(vec3(p*vec2(5.5,6.5),now*1.9+9.)); vec2 sl=(a.yz*.030+b.yz*.020+e.yz*.012)*rough*calm; vec3 r=reflect(u,normalize(vec3(-sl,1.))); r.z=-abs(r.z); vec3 g=(VM*vec4(r,0.)).xyz; if(g.z>-.02) continue; vec2 t=vec2(pj.x*g.x+pj.z*-g.z,pj.y*g.y+pj.w*-g.z)/-g.z*.5+.5; if(min(min(t.x,t.y),min(1.-t.x,1.-t.y))<0.) t=clamp(t,vec2(.001),vec2(.999)); float F=.02+.98*pow(1.-clamp(-dot(u,normalize(vec3(-sl,1.))),0.,1.),5.); S+=texture(R0,t)*F; }
 o0=S/float(M)*sea; }"""
)
ADD: Final[str] = """#version 460
in vec2 uv; layout(location=0) out vec4 a; layout(location=1) out vec4 b; uniform sampler2D t0,t1,plate; uniform float k; void main(){ ivec2 p=ivec2(gl_FragCoord.xy); vec4 c=texelFetch(t0,p,0),d=texelFetch(t1,p,0); vec2 q=clamp(d.yz,-.09,.09); float w=smoothstep(0.,.0045,length(q))*(1.-c.a); if(w>0.){ c.rgb+=w*textureLod(plate,clamp(uv-q,0.,1.),.5).rgb; c.a+=w; } a=c*k; b=vec4(d.x,d.w,0.,0.)*k; }"""

@final
class Cam:
    """the camera table written by Blender, read as core.Cam does it (that module would start Warp): frames -> [16
    numbers of matrix_world, lens, sensor, shift_x, shift_y, fstop or 0, focus distance]"""

    def __init__(self, path: str, width: int, height: int, shutter: float = 0.5) -> None:
        with open(path) as h:
            rows: dict[str, list[float]] = json.load(h)
        self.poses: dict[int, list[float]] = {int(k): v for k, v in rows.items()}
        self.width: int = width
        self.height: int = height
        self.sh: float = shutter
        self.lo: int = min(self.poses)
        self.hi: int = max(self.poses)

    def raw(self, f: float) -> F64:
        f = min(max(f, self.lo), self.hi)
        i = math.floor(f)
        a = np.array(self.poses[i], float)
        if f == i:
            return a
        u = f - i
        o = a * (1 - u) + np.array(self.poses[i + 1], float) * u
        m = o[:16].reshape(4, 4)
        x = m[:3, :3]
        q = np.linalg.qr(x)[0]
        q *= np.sign((q * x).sum(0))
        m[:3, :3] = q
        o[:16] = m.ravel()
        return o

    def view(self, f: float) -> F64:
        return np.linalg.inv(self.raw(f)[:16].reshape(4, 4))

    def fpx(self, f: float) -> float:
        r = self.raw(f)
        return r[16] / r[17] * self.width

    def centre(self, f: float) -> tuple[float, float]:
        r = self.raw(f)
        return self.width * (0.5 - r[18]), self.height * 0.5 + self.width * r[19]

    def pos(self, f: float) -> F64:
        return self.raw(f)[:16].reshape(4, 4)[:3, 3]

    def blur(self, f: float, fstop: float) -> tuple[float, float]:
        """circle of confusion (pixels, for a point at the distance of 1 m) and focus distance"""
        r = self.raw(f)
        return float((r[16] * 1e-3) ** 2 / fstop / (r[17] * 1e-3) * self.width * 0.5), float(max(r[21], 0.1))

    def samples(self, f: float, n: int) -> F32:
        """the open shutter: a straight way through the place at f. The table knows whole frames only; following it
        from f-.2 to f+.2 would bend every streak in the middle"""
        c, d = self.raw(f)[:16], (self.raw(f + 0.5 * self.sh) - self.raw(f - 0.5 * self.sh))[:16]
        ls: list[F64] = []
        for k in range(n):
            m = (c + ((k + 0.5) / n - 0.5) * d).reshape(4, 4)
            x = m[:3, :3]
            q = np.linalg.qr(x)[0]
            q *= np.sign((q * x).sum(0))
            m[:3, :3] = q
            ls.append(np.linalg.inv(m))
        return np.array(ls, "f4")

SHEET_DT: Final[np.dtype[np.void]] = np.dtype([(k, "4f4") for k in "crukfgle"] + [("n", "4i4")])

@final
@dataclass(slots=True, kw_only=True)
class Sheet:
    """one sheet of water in numbers; see struct Sheet"""

    r0: float
    seed: float = 0.0
    z: float = 0.0
    square: float = 0.55
    fingers: int = 13
    height: float = 8.0
    low: float = 0.30
    out: float = 3.0
    te: float = 0.42
    brake: float = 0.15
    way: float = 0.42
    ribs: float = 0.8
    torn: float = 0.55
    hole: tuple[float, float] = (1.0, 0.42)
    holds: float = 0.06
    opens: float = 0.30
    thick: float = 0.16
    white: float = 0.35
    end: float = 1.35
    kind: int = 0
    drift: tuple[float, float] = (0.0, -0.6)
    scale: float = 1.0
    g: float = 9.0
    petals: float = 24.0
    since: float = 0.0
    col: float = 0.0
    jump: float = 0.0
    waves: float = 0.0
    sway: float = 0.0
    n: tuple[int, int] = (1024, 192)

    def record(self, x: float, y: float, t: float) -> Records:
        """as the shaders read it, t seconds after the water began to leave"""
        a = np.zeros((), SHEET_DT)
        a["c"] = (x, y, self.z, t)
        a["r"] = (self.r0, self.square, self.fingers, self.seed)
        a["u"] = (self.height, self.low, self.out, self.te)
        a["k"] = (self.brake, self.way, self.ribs, self.torn)
        a["f"] = (*self.hole, self.holds, self.opens)
        a["g"] = (self.thick, self.white, self.end, self.kind)
        a["l"] = (*self.drift, self.scale, self.g)
        a["e"] = (self.petals, self.since, *((self.col, self.jump) if self.kind else (self.waves, self.sway)))
        a["n"][:2] = [max(int(q) // 8 * 8, 16) for q in self.n]
        return a

@final
@dataclass(frozen=True, slots=True, kw_only=True)
class Lamps:
    """the light of a frame: down: from below, out of the sun in the floor; key: a lamp with its direction; glint: its
    small bright mirror pictures; milk: how white broken water is; sky, low, fill: light from all around; glow, core: the
    sun behind the water and the air round it; env: the surroundings that the water mirrors"""

    down: Rgb = (0.0, 0.0, 0.0)
    key_dir: Rgb = (0.0, 0.0, 1.0)
    key: Rgb = (0.0, 0.0, 0.0)
    glint: Rgb = (0.0, 0.0, 0.0)
    milk: float = 1.0
    sun: Rgb = (0.0, 1.0, 0.0)
    sun_col: Rgb = (0.0, 0.0, 0.0)
    sky: Rgb = (0.0, 0.0, 0.0)
    low: Rgb = (0.0, 0.0, 0.0)
    fill: Rgb = (0.0, 0.0, 0.0)
    glow: Rgb = (0.0, 0.0, 0.0)
    core: Rgb = (0.0, 0.0, 0.0)
    env: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    def uniforms(self) -> dict[str, Value]:
        """under the names that they have in the shaders"""
        return {
            "down": self.down,
            "K_dir": self.key_dir,
            "K_col": self.key,
            "glint": self.glint,
            "milk": self.milk,
            "sun": self.sun,
            "S_col": self.sun_col,
            "A_sky": self.sky,
            "A_low": self.low,
            "A_fill": self.fill,
            "E_glow": self.glow,
            "E_core": self.core,
            "envk": self.env,
        }

class Fog(NamedTuple):
    """one bank of mist"""

    x: float
    y: float
    dens: float  # per metre
    age: float
    radius: float
    height: float
    free: float  # the shader does not read it
    size: float  # of the billows

class Foam(NamedTuple):
    """one ring of white water round a foot"""

    x: float
    y: float
    age: float
    scale: float
    radius: float
    width: float
    height: float
    thick: float  # how thick it still is, 0..1

@final
class Store:
    """a buffer on the card that grows when more is asked of it"""

    def __init__(self, c: moderngl.Context) -> None:
        self.c: moderngl.Context = c
        self.b: moderngl.Buffer | None = None

    def room(self, n: int) -> moderngl.Buffer:
        if self.b is None or self.b.size < n:
            if self.b is not None:
                self.b.release()
            self.b = self.c.buffer(reserve=int(n * 1.3) + 4096)
        return self.b

    def fill(self, rows: F32 | Records) -> moderngl.Buffer:
        b = self.room(rows.nbytes)
        b.write(rows.tobytes())
        return b

@final
class Pass:
    """a pair of shaders that make their points themselves"""

    def __init__(self, c: moderngl.Context, vert: str, frag: str) -> None:
        self.prog: moderngl.Program = c.program(vertex_shader=vert, fragment_shader=frag)
        self.va: moderngl.VertexArray = gl.vertex_array(c, self.prog, [])

    def set(self, **values: Value) -> None:
        """uniforms by name; what the shaders do not use is passed over"""
        for n, v in values.items():
            if n in self.prog:
                self.prog[n] = [tuple(map(float, r)) for r in v] if isinstance(v, np.ndarray) else v

    def matrix(self, n: str, m: Floats) -> None:
        if n not in self.prog:
            return
        u = self.prog[n]
        if not isinstance(u, moderngl.Uniform):
            raise TypeError(f"{n} is no uniform")
        u.write(m.T.astype("f4").tobytes())  # a shader takes its columns

def renumbered(rows: F32, o: list[int]) -> F32:
    """rows whose first number points to a sheet, in the order o in which the sheets are drawn"""
    out = np.asarray(rows, "f4").copy()
    inv = np.zeros(len(o), "f4")
    inv[o] = np.arange(len(o))
    out[:, 0] = inv[out[:, 0].astype(int)]
    return out[np.argsort(out[:, 0], kind="stable")]

def halves(src: F32) -> tuple[F32, F32]:
    """rows of 8 numbers as the two lists of 40 vectors that the shaders take"""
    a, b = np.zeros((40, 4), "f4"), np.zeros((40, 4), "f4")
    a[: len(src)] = src[:, :4]
    b[: len(src)] = src[:, 4:8]
    return a, b

@final
class Splash:
    """draws the water of one frame"""

    def __init__(self, cam: Cam, moments: int = 24) -> None:
        c = moderngl.create_standalone_context(require=460)
        self.c: moderngl.Context = c
        self.cam: Cam = cam
        self.width: int = cam.width
        self.height: int = cam.height
        self.moments: int = moments
        self.cs: moderngl.ComputeShader = c.compute_shader(CS)
        self.csd: moderngl.ComputeShader = c.compute_shader(CSD)
        self.film: Pass = Pass(c, VS, FS)
        self.drop: Pass = Pass(c, VSD, FSD)
        self.mist: Pass = Pass(c, QUAD, FSM)
        self.add: Pass = Pass(c, QUAD, ADD)
        self.sea: Pass = Pass(c, QUAD, FSR)
        self.spk: Pass = Pass(c, VSK, FSK)
        self.cst: moderngl.ComputeShader = c.compute_shader(CST)
        self.strand: Pass = Pass(c, VST, FST)
        self.fo: Pass = Pass(c, QUAD, FSF)

        def t(n: int, d: str, part: int = 1) -> moderngl.Texture:
            return c.texture((self.width // part, self.height // part), n, dtype=d)

        self.t0: moderngl.Texture = t(4, "f2")
        self.t1: moderngl.Texture = t(4, "f4")
        self.a0: moderngl.Texture = t(4, "f4")
        self.a1: moderngl.Texture = t(4, "f4")
        self.sub: moderngl.Framebuffer = c.framebuffer([self.t0, self.t1])
        self.acc: moderngl.Framebuffer = c.framebuffer([self.a0, self.a1])
        self.plate: moderngl.Texture = t(4, "f2")
        self.zt: moderngl.Texture = t(1, "f4")
        self.wt: moderngl.Texture = t(1, "f4")
        self.m0: moderngl.Texture = t(4, "f4", 2)
        self.m1: moderngl.Texture = t(4, "f4", 2)
        self.mfb: moderngl.Framebuffer = c.framebuffer([self.m0, self.m1])
        self.r0: moderngl.Texture = t(4, "f4")
        self.r1: moderngl.Texture = t(4, "f4")
        self.rfb: moderngl.Framebuffer = c.framebuffer([self.r0, self.r1])
        # points of the sheets, the sheets, the drops and where they are, the strands and their points, the sparks
        self.b_points: Store = Store(c)
        self.b_sheets: Store = Store(c)
        self.b_drops: Store = Store(c)
        self.b_flying: Store = Store(c)
        self.b_strands: Store = Store(c)
        self.b_threads: Store = Store(c)
        self.b_sparks: Store = Store(c)
        self.slab: tuple[float, float] = (0.0, 1e9)  # only water between these two distances is drawn
        # the frame, see scene()
        self.f: int = 0
        self.eye: F64 = np.zeros(3)
        self.pj: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self.fp: float = 0.0  # focal length in pixels
        self.look: Lamps = Lamps()
        self.cc: F32 = np.zeros((80, 4), "f4")
        self.nc: int = 0

    def scene(self, f: int, plate: F32, z: F32, look: Lamps, cols: F32) -> None:
        """what stands behind the water: plate (H,W,3) the picture without her, z (H,W) its depth ; look: colours of
        the light ; cols: columns that shade the water, (x,y,radius,top)"""
        gl.enter(self.c)
        w, h = self.width, self.height
        self.f = f
        self.eye = self.cam.pos(f).astype(float)
        fs = float(self.cam.fpx(f))
        cx, cy = self.cam.centre(f)
        self.pj = (2 * fs / w, -2 * fs / h, 2 * cx / w - 1, 2 * cy / h - 1)
        self.fp = fs
        self.look = look
        self.cc = np.zeros((80, 4), "f4")
        self.nc = min(len(cols), 80)
        self.cc[: self.nc] = cols[:80]
        self.plate.write(np.concatenate([np.clip(plate, 0, 24), np.ones((h, w, 1), "f4")], -1).astype("f2").tobytes())
        self.plate.build_mipmaps()
        self.plate.filter = (self.c.LINEAR_MIPMAP_LINEAR, self.c.LINEAR)
        self.plate.repeat_x = self.plate.repeat_y = False
        self.zt.write(np.ascontiguousarray(z.astype("f4")).tobytes())
        self.zt.filter = self.wt.filter = (self.c.NEAREST, self.c.NEAREST)

    def base(self, p: Pass, mirror: bool = False) -> None:
        p.set(
            slab=self.slab,
            pj=self.pj,
            px=(1 / self.width, 1 / self.height),
            eye=tuple(map(float, self.eye)),
            plate=0,
            Z=1,
            cols=self.cc,
            ncol=self.nc,
            mir=float(mirror),
            **self.look.uniforms(),
        )

    def water(
        self,
        sheets: list[Records],
        drops: F32 | None = None,
        mirror: bool = False,
        moments: int | None = None,
        fstop: float = 0.0,
        big: float = 60.0,  # for a picture 1920 wide
        spark: float = 0.5,
        least: float = 0.62,
        only: str | None = None,
        strands: F32 | None = None,
        points: int = 96,
        own: float = 0.5,
    ) -> tuple[F32, F32]:
        """sheets: records of Sheet in any order ; drops (n,8): see struct Dr, strands (n,8): see struct Sr, the
        first number points into `sheets` ; own: share of the open shutter in which drops move by themselves (they
        keep their shape, the lens still moves over them) -> premultiplied RGBA (H,W,4), distance of the water (H,W),
        0 where there is none"""
        c = self.c
        ws, h = self.width, self.height
        eye = self.eye
        ks = moments or self.moments
        vm = self.cam.samples(self.f, ks)
        self.acc.use()
        self.acc.clear()
        if len(sheets) == 0:
            return np.zeros((h, ws, 4), "f4"), np.zeros((h, ws), "f4")
        far = [math.hypot(a["c"][0] - eye[0], a["c"][1] - eye[1]) for a in sheets]
        o = sorted(range(len(sheets)), key=lambda i: (-round(far[i], 1), -float(sheets[i]["r"][0] + sheets[i]["u"][2])))
        a_all: Records = np.array([sheets[i] for i in o], SHEET_DT)
        at = 0
        for a in a_all:
            a["n"][2] = at
            at += int(a["n"][0] * a["n"][1])
        vb = self.b_points.room(at * 64)
        self.b_sheets.fill(a_all).bind_to_storage_buffer(0)
        vb.bind_to_storage_buffer(1)
        for i, a in enumerate(a_all):
            self.cs["id"] = i
            self.cs.run((int(a["n"][0]) + 7) // 8, (int(a["n"][1]) + 7) // 8)
        ds = np.zeros((0, 8), "f4")
        if drops is not None and len(drops):
            ds = renumbered(drops, o)
            self.b_drops.fill(ds).bind_to_storage_buffer(2)
            self.b_flying.room(len(ds) * 32).bind_to_storage_buffer(3)
            self.csd["count"] = len(ds)
            self.csd.run((len(ds) + 63) // 64)
        us = np.zeros((0, 8), "f4")
        sm = (points + 15) // 16 * 16
        if strands is not None and len(strands):
            us = renumbered(strands, o)
            self.b_strands.fill(us).bind_to_storage_buffer(4)
            self.b_threads.room(len(us) * sm * 32).bind_to_storage_buffer(5)
            self.cst["count"] = len(us)
            self.cst["M"] = sm
            self.cst.run((len(us) + 3) // 4, sm // 16)
        c.memory_barrier()
        self.base(self.film, mirror)
        self.base(self.drop, mirror)
        self.base(self.strand, mirror)
        coc = self.cam.blur(self.f, fstop)[0] if fstop else 0.0
        focus = self.cam.blur(self.f, 1.0)[1]
        self.drop.set(
            Fp=self.fp, coc=coc, focus=focus, least=least, big=big * max(1.0, self.width / 1920), spark=float(spark), own_=float(own)
        )
        self.strand.set(Fp=self.fp, coc=coc, focus=focus, M=sm, first=0)
        self.plate.use(0)
        self.zt.use(1)
        r = np.random.default_rng(3)
        jx = (np.arange(ks) + 0.5) / ks - 0.5
        jy = np.array([((i * 0.6180339887) % 1.0) - 0.5 for i in range(ks)])
        an = r.uniform(0, 6.28, ks)
        rr = 1.3 * np.sqrt((np.arange(ks) + 0.5) / ks)[r.permutation(ks)]
        gs: list[list[int]] = []  # sheets that stand round the same foot
        for i in range(len(a_all)):
            if gs and np.hypot(*(a_all[i]["c"][:2] - a_all[gs[-1][0]]["c"][:2])) < 0.6:
                gs[-1].append(i)
            else:
                gs.append([i])
        # where the drops and the strands of each sheet begin
        cut = np.searchsorted(ds[:, 0], np.arange(len(a_all) + 1))
        cu2 = np.searchsorted(us[:, 0], np.arange(len(a_all) + 1))
        aw = [float(math.atan2(a["c"][1] - eye[1], a["c"][0] - eye[0]) % (2 * math.pi)) for a in a_all]
        ns = a_all["n"]
        c.enable(c.BLEND)
        for k in range(ks):
            self.sub.use()
            self.sub.clear()
            c.blend_func = (c.ONE, c.ONE_MINUS_SRC_ALPHA)
            for p in (self.film, self.drop, self.strand):
                p.matrix("VM", vm[k])
                p.set(
                    dt=float(((k + 0.5) / ks - 0.5) * self.cam.sh / 24),
                    jit=(float(jx[k]), float(jy[k])),
                    zjit=(float(rr[k] * math.cos(an[k])), float(rr[k] * math.sin(an[k]))),
                )
            for g in gs:
                for half in () if only == "drops" else (0, 1):
                    # far half of the ring from the outer sheet to the inner one, near half from the inner one outwards
                    for i in g if half == 0 else g[::-1]:
                        n = int(ns[i][0])
                        self.film.set(
                            id=i, first=0 if half == 0 else n // 2, away=aw[i], near_=1.0 if half == 0 else 0.72
                        )
                        self.film.va.render(
                            mode=c.TRIANGLES,
                            vertices=6 * (int(ns[i][1]) - 1),
                            instances=n // 2 if half == 0 else n - n // 2,
                        )
                a0, a1 = int(cu2[g[0]]), int(cu2[g[-1] + 1])
                if a1 > a0:
                    self.strand.set(first=a0)
                    self.strand.va.render(c.TRIANGLES, vertices=6 * (sm - 1), instances=a1 - a0)
                a0, a1 = int(cut[g[0]]), int(cut[g[-1] + 1])
                if a1 > a0:
                    self.some(a0, a1 - a0)
            self.acc.use()
            c.blend_func = (c.ONE, c.ONE)
            self.t0.use(2)
            self.t1.use(3)
            self.add.set(t0=2, t1=3, plate=0, k=1.0 / ks)
            self.add.va.render(c.TRIANGLES, vertices=3)
        c.disable(c.BLEND)
        xs = np.frombuffer(self.a0.read(), "f4").reshape(h, ws, 4).copy()
        ys = np.frombuffer(self.a1.read(), "f4").reshape(h, ws, 4)
        return xs, np.where(ys[..., 1] > 0.004, ys[..., 0] / np.maximum(ys[..., 1], 1e-5), 0.0).astype("f4")

    def some(self, at: int, n: int) -> None:
        """drops at .. at+n: their buffer is bound with an offset, because gl_InstanceID starts at 0"""
        b = self.b_flying.room(0)
        if at:
            b.bind_to_storage_buffer(3, offset=at * 32, size=n * 32)
        self.drop.va.render(self.c.TRIANGLES, vertices=6, instances=n)
        if at:
            b.bind_to_storage_buffer(3)

    def sparks(self, ks: F32, gain: float = 60.0, fstop: float = 2.2) -> F32:
        """ks (n,8): place, birth (s) ; velocity, life (s). The clock of births is film time in seconds -> light to
        add, (H,W,4) with A = 0"""
        c = self.c
        n = len(ks)
        self.acc.use()
        self.acc.clear()
        if not n:
            return np.zeros((self.height, self.width, 4), "f4")
        vm = self.cam.samples(self.f, self.moments)
        self.b_sparks.fill(np.asarray(ks, "f4")).bind_to_storage_buffer(4)
        coc, focus = self.cam.blur(self.f, fstop)
        self.base(self.spk)
        self.spk.set(t=float(self.f) / 24.0, Fp=self.fp, coc=coc, focus=focus, gain=float(gain) / self.moments)
        self.zt.use(1)
        self.acc.use()
        c.enable(c.BLEND)
        c.blend_func = (c.ONE, c.ONE)
        r = np.random.default_rng(5)
        for i in range(self.moments):
            self.spk.matrix("VM", vm[i])
            self.spk.set(
                dt=float(((i + 0.5) / self.moments - 0.5) * self.cam.sh / 24),
                jit=tuple(map(float, r.random(2) - 0.5)),
                zjit=tuple(map(float, r.normal(0, 1.0, 2))),
            )
            self.spk.va.render(c.TRIANGLES, vertices=6, instances=n)
        c.disable(c.BLEND)
        xs = np.frombuffer(self.a0.read(), "f4").reshape(self.height, self.width, 4).copy()
        xs[..., 3] = 0
        return xs

    def looking(self, p: Pass) -> None:
        """the view of the middle of the frame and its inverse"""
        v = self.cam.view(self.f)
        p.matrix("VM", v)
        p.matrix("IV", np.linalg.inv(v))

    def fog(self, src: Sequence[Fog], dist: F32) -> tuple[F32, F32]:
        """dist: distance of the water -> mist before it and behind it, both premultiplied RGBA"""
        w, h = self.width, self.height
        if len(src) == 0:
            z = np.zeros((h, w, 4), "f4")
            return z, z
        rows = np.asarray(src, "f4")[:40]
        a, b = halves(rows)
        self.wt.write(np.where(dist > 0, dist, 1e6).astype("f4").tobytes())
        self.base(self.mist)
        self.looking(self.mist)
        self.mist.set(src=a, src2=b, nsrc=len(rows), W_=4, seed=float(self.f))
        self.plate.use(0)
        self.zt.use(1)
        self.wt.use(4)
        self.mfb.use()
        self.mfb.clear()
        self.mist.va.render(self.c.TRIANGLES, vertices=3)

        def up(t: moderngl.Texture) -> F32:
            a = cv2.GaussianBlur(np.frombuffer(t.read(), "f4").reshape(h // 2, w // 2, 4), (0, 0), 1.3)
            return f32(cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR))

        return up(self.m0), up(self.m1)

    def foam(self, src: Sequence[Foam], dist: F32, sigma: float = 5.0) -> tuple[F32, F32]:
        """dist: distance of the water -> foam before it and behind it, both premultiplied RGBA"""
        w, h = self.width, self.height
        if len(src) == 0:
            z = np.zeros((h, w, 4), "f4")
            return z, z
        rows = np.asarray(src, "f4")
        rows = rows[np.argsort(np.hypot(rows[:, 0] - self.eye[0], rows[:, 1] - self.eye[1]))][:40]
        a, b = halves(rows)
        self.wt.write(np.where(dist > 0, dist, 1e6).astype("f4").tobytes())
        self.base(self.fo)
        self.looking(self.fo)
        self.fo.set(fo=a, fp=b, nfo=len(rows), W_=4, seed=float(self.f), sigma=float(sigma))
        self.plate.use(0)
        self.zt.use(1)
        self.wt.use(4)
        self.acc.use()
        self.acc.clear()
        self.fo.va.render(self.c.TRIANGLES, vertices=3)

        def g(t: moderngl.Texture) -> F32:
            return f32(cv2.GaussianBlur(np.frombuffer(t.read(), "f4").reshape(h, w, 4), (0, 0), 0.7))

        return g(self.a0), g(self.a1)

    def mirror(self, xs: F32, stones: F32, rough: float = 1.0) -> F32:
        """xs: the water drawn with mirror=True ; stones: (x,y,half width) that stand in the sea -> what the sea shows
        of it, broken by its ripples"""
        c = self.c
        self.t0.write(xs.astype("f2").tobytes())
        self.t0.repeat_x = self.t0.repeat_y = False
        self.t0.filter = (c.LINEAR, c.LINEAR)
        self.base(self.sea)
        self.looking(self.sea)
        q = np.zeros((80, 4), "f4")
        n = min(len(stones), 80)
        q[:n, :3] = np.asarray(stones, "f4")[:n]
        self.sea.set(stone=q, nst=n, now=float(self.f) / 24.0, rough=float(rough), R0=2)
        self.t0.use(2)
        self.zt.use(1)
        self.plate.use(0)
        self.rfb.use()
        self.rfb.clear()
        self.sea.va.render(c.TRIANGLES, vertices=3)
        return np.frombuffer(self.r0.read(), "f4").reshape(self.height, self.width, 4).copy()

# ---------------------------------------------------------------- what a Blender frame has to offer
def nearest(src: F32, ok: Bools) -> tuple[F32, F32]:
    """every pixel takes the value of the nearest pixel where ok"""
    d, labels = cv2.distanceTransformWithLabels((~ok).astype("u1"), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ls = np.asarray(labels, np.int32)
    t = np.zeros(int(ls.max()) + 1, np.int64)
    t[ls[ok]] = np.flatnonzero(ok)
    return src.reshape(-1, *src.shape[2:])[t[ls]], f32(d)

def scene_depth(z: Floats, m: F32, rate: float = 0.0145, soft: float = 0.0) -> F32:
    """depth of the scene without her and without the salt that the haze leaves in it. A sample that ends in the air
    leaves no depth (1e10): with the distance more and more pixels are empty (1-exp(-rate*metres)), a pixel of the
    open sky always. So a place belongs to a surface when at least half as many of its neighbours have a depth as a
    solid surface at that distance would show.
    soft: how many pixels the lens blurs the distance. There the edge of a moving column is a wide cloud of single
    samples, and the majority within the size of the blur decides; or the edge would scratch the discs of light behind
    it"""
    z = np.nan_to_num(np.asarray(z, "f4"), nan=1e10, posinf=1e10)
    ok = z < 1e9
    if not ok.any():
        return np.full_like(z, 1e9)
    n, d = nearest(z, ok)
    k = max(1.0, z.shape[1] / 1920)
    fr = cv2.boxFilter(ok.astype("f4"), -1, (odd(7 * k), odd(7 * k)))
    on = (fr > 0.5 * np.exp(-rate * np.minimum(n, 150.0))) & (d < 8 * k)
    w = 2 * int(min(1.2 * soft, 14 * k)) + 1
    on = cv2.boxFilter(on.astype("f4"), -1, (w, w)) > 0.5 if w >= 7 else on
    q = np.where(on, n, 1e9).astype("f4")
    q = f32(cv2.medianBlur(cv2.medianBlur(q, 5), 5))
    if (m > 0.004).any():
        h = cv2.dilate((m > 0.004).astype("u1"), np.ones((odd(9 * k), odd(9 * k)), "u1")) > 0
        q = np.where(h, nearest(q, ~h)[0], q)
    return q

def clean(pic: Floats, k: F32) -> F32:
    """the picture without her: what stands beside her goes on behind her"""
    r = np.asarray(pic, "f4")
    s = max(1, r.shape[1] // 1920)
    h = cv2.dilate((k > 0.004).astype("u1"), np.ones((odd(7 * s), odd(7 * s)), "u1")) > 0
    v = (~h).astype("f4")

    def up(q: F32) -> F32:
        return f32(cv2.resize(q, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_LINEAR))

    def beside(n: int, sigma: float) -> tuple[Floats, Floats]:
        """what stands round her, blurred, and how far it can be trusted"""
        a = cv2.resize(r * v[..., None], None, fx=1 / n, fy=1 / n, interpolation=cv2.INTER_AREA)
        b = cv2.resize(v, None, fx=1 / n, fy=1 / n, interpolation=cv2.INTER_AREA)
        a, b = up(f32(cv2.GaussianBlur(a, (0, 0), sigma))), up(f32(cv2.GaussianBlur(b, (0, 0), sigma)))
        return a / np.maximum(b, 1e-4)[..., None], np.clip(b * 6, 0, 1)[..., None]

    es = beside(8 * s, 7.0)[0]
    for n, sigma in ((4, 5.0), (2, 3.0)):
        e, t = beside(n * s, sigma)
        es = es * (1 - t) + e * t
    return np.where(h[..., None], es, r).astype("f4", copy=False)

# ---------------------------------------------------------------- put together
def lens(xs: F32, r: float) -> F32:
    """the open lens: every point of the layer becomes a disc of radius r (pixels), a little brighter at its edge"""
    if r < 0.6:
        return xs
    n = math.ceil(r + 1)
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    d = np.hypot(x, y)
    k = np.clip(r + 0.5 - d, 0, 1) * (1 + 0.35 * np.clip((d / r - 0.55) / 0.45, 0, 1))
    return f32(cv2.filter2D(xs, -1, (k / k.sum()).astype("f4"), borderType=cv2.BORDER_REPLICATE))

def over(a: F32, b: F32) -> F32:
    return (a + b * (1 - a[..., 3:])).astype("f4", copy=False)
