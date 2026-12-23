from __future__ import annotations

from typing import Final

VS: Final[str] = """#version 430
in vec2 p; out vec2 uv; void main(){ uv=p*.5+.5; gl_Position=vec4(p,0,1); }"""
HEAD: Final[str] = """#version 430
in vec2 uv; out vec4 o; uniform vec2 px;
float luma(vec3 c){ return dot(c,vec3(.2126,.7152,.0722)); }
"""
ENC: Final[
    str
] = """vec3 enc(vec3 c){ return sqrt(max(c,0.)/(1.+max(c,0.))); } vec3 dec(vec3 c){ c=min(c*c,vec3(.9995)); return c/(1.-c); }
"""
BIC: Final[
    str
] = """vec4 bic(sampler2D s,vec2 u){ vec2 z=vec2(textureSize(s,0)); u=u*z-.5; vec2 f=fract(u),i=u-f; vec2 w0=((3.-f)*f-3.)*f+1.,w1=(3.*f-6.)*f*f+4.,w2=((3.-3.*f)*f+3.)*f+1.,w3=f*f*f,g0=w0+w1,g1=w2+w3,h0=(i-.5+w1/g0)/z,h1=(i+1.5+w3/g1)/z; g0/=6.; g1/=6.;
 return g0.y*(g0.x*texture(s,h0)+g1.x*texture(s,vec2(h1.x,h0.y)))+g1.y*(g0.x*texture(s,vec2(h0.x,h1.y))+g1.x*texture(s,h1)); }
"""
# ---- brush: where do the strokes run (structure tensor), then eight smooth sectors of an ellipse laid along them (Kyprianidis, Semmo, Kang, Doellner 2010; written from the paper).
# What the filter takes away is given back if it is small: stone, weave and grain of a surface stay, only strong
# clutter (far windows, leaves, glitter) melts into strokes.
TENS: Final[str] = (
    HEAD
    + ENC
    + """uniform sampler2D t; vec3 S(float x,float y){ return enc(texture(t,uv+vec2(x,y)*px).rgb); }
void main(){ vec3 a=S(-1,-1),b=S(0,-1),c=S(1,-1),d=S(-1,0),e=S(1,0),f=S(-1,1),g=S(0,1),h=S(1,1); vec3 u=(c+2.*e+h-a-2.*d-f)*.25,v=(f+2.*g+h-a-2.*b-c)*.25; o=vec4(dot(u,u),dot(v,v),dot(u,v),1); }"""
)
GAU: Final[str] = (
    HEAD
    + """uniform sampler2D t; uniform vec2 dir; uniform float sg; void main(){ vec4 a=vec4(0); float w=0.; int r=int(ceil(2.5*sg)); for(int i=-r;i<=r;i++){ float g=exp(-.5*float(i*i)/(sg*sg)); a+=texture(t,uv+dir*px*float(i))*g; w+=g; } o=a/w; }"""
)
BRUSH: Final[str] = (
    HEAD
    + ENC
    + """uniform sampler2D t; uniform sampler2D m; uniform sampler2D st; uniform sampler2D z; uniform float rad,amt,near,fk; uniform vec2 pz,keep;
void main(){ vec3 s0=texture(t,uv).rgb; float w=smoothstep(pz.x,pz.y,texture(z,uv).r),k=amt*(1.-smoothstep(.02,.25,texture(m,uv).r))*mix(near,1.,w); vec2 kp=keep*mix(1.,fk,w);          // far away the hand takes over, close by the material
 if(k<=.004||rad<1.){ o=vec4(s0,1); return; }
 vec3 c0=enc(s0); vec3 T=texture(st,uv).xyz; float D=sqrt((T.x-T.y)*(T.x-T.y)+4.*T.z*T.z),l1=.5*(T.x+T.y+D),l2=.5*(T.x+T.y-D); vec2 e=vec2(l1-T.x,-T.z); e=dot(e,e)>1e-14?normalize(e):vec2(0,1); float A=l1+l2>1e-7?(l1-l2)/(l1+l2):0.; float a=rad*clamp(1.+A,1.,2.),b=rad*clamp(1./(1.+A),.5,1.);
 vec3 M[8]; vec3 Q[8]; float W[8]; for(int i=0;i<8;i++){ M[i]=vec3(0); Q[i]=vec3(0); W[i]=0.; } int r=int(ceil(a));
 for(int y=-r;y<=r;y++)for(int x=-r;x<=r;x++){ vec2 p=vec2(x,y); vec2 v=vec2(dot(p,e)/a,dot(p,vec2(-e.y,e.x))/b); float l=dot(v,v); if(l>1.) continue; vec2 u=uv+p*px; vec3 c=enc(texture(t,u).rgb); float g=exp(-2.*l)*(1.-.98*texture(m,u).r); float q8[8]; float sum=0.; vec2 q=v;
   for(int i=0;i<8;i++){ float f=max(0.,q.x+.33-3.4*q.y*q.y); q8[i]=f*f; sum+=q8[i]; q=vec2(q.x+q.y,q.y-q.x)*.70710678; }
   if(sum<=0.) continue; g/=sum; for(int i=0;i<8;i++){ float f=q8[i]*g; M[i]+=c*f; Q[i]+=c*c*f; W[i]+=f; } }
 vec3 s=vec3(0); float ws=0.; for(int i=0;i<8;i++){ if(W[i]<1e-5) continue; vec3 n=M[i]/W[i]; vec3 v=abs(Q[i]/W[i]-n*n); float q=1./(1.+pow(700.*(v.r+v.g+v.b),4.)); s+=n*q; ws+=q; }
 vec3 p=ws>0.?s/ws:c0,d=c0-p; float back=1.-smoothstep(kp.x,kp.y,length(d)); o=vec4(mix(s0,dec(max(p+d*back,0.)),k),1); }"""
)
# ---- seat: she and the world in one light
PREM: Final[str] = (
    HEAD
    + """uniform sampler2D t; uniform sampler2D m; uniform sampler2D z; uniform vec2 az; uniform int far; void main(){ float a=1.-smoothstep(0.,.6,texture(m,uv).r); if(far==1) a*=smoothstep(az.x,az.x+az.y*2.,texture(z,uv).r); o=vec4(min(texture(t,uv).rgb,vec3(4.))*a,a); }"""
)
DOWN4: Final[str] = (
    HEAD
    + """uniform sampler2D t; vec4 S(float x,float y){ return texture(t,uv+vec2(x,y)*px); }
void main(){ o=S(0,0)*.125+(S(-2,-2)+S(2,-2)+S(-2,2)+S(2,2))*.03125+(S(0,-2)+S(0,2)+S(-2,0)+S(2,0))*.0625+(S(-1,-1)+S(1,-1)+S(-1,1)+S(1,1))*.125; }"""
)
SEAT: Final[str] = (
    HEAD
    + BIC
    + """uniform sampler2D t; uniform sampler2D m; uniform sampler2D z; uniform sampler2D c1; uniform sampler2D c2; uniform sampler2D c3; uniform sampler2D c4; uniform sampler2D c5; uniform sampler2D fa; uniform sampler2D tc;
uniform float wrap,amb,contact,trace,air,scl,asp,airs,sun_a,sun_g,sun_z; uniform vec2 az; uniform vec3 airc,sun_c,rim_c; uniform vec4 sun,rim; uniform int hasz;
vec4 un(vec4 a){ return vec4(a.rgb/max(a.a,1e-3),a.a); }
float fog(float d){ return air*(1.-exp(-max(d-az.x,0.)/az.y)); }
void main(){ vec3 c=texture(t,uv).rgb; float k=clamp(texture(m,uv).r,0.,1.); float d=texture(z,uv).r; vec2 q=px*scl;
 if(k>.01){ float big=smoothstep(.08,.42,1.-bic(c4,uv).a);          // a figure of a few pixels must not dissolve in the light behind her
  if(trace>0.){ float l=luma(c); vec3 nb=vec3(0); float vb=0.; for(int i=0;i<4;i++){ float a=float(i)*.785398; vec2 v=vec2(cos(a),sin(a))*q*2.1; vec3 a1=texture(t,uv+v).rgb,a2=texture(t,uv-v).rgb; float b=min(luma(a1),luma(a2)); if(b>vb){ vb=b; nb=.5*(a1+a2); } }
   float ln=smoothstep(.62,.22,l/max(vb,1e-4))*smoothstep(.02,.10,vb)*k*big; vec3 hue=nb/max(max(nb.r,max(nb.g,nb.b)),1e-4); c=mix(c,max(c,min(nb,vec3(1.))*hue*hue*.30),trace*ln); }
  if(amb>0.){ vec4 e=un(bic(c5,uv)); vec3 h=e.rgb/max(luma(e.rgb),1e-3); h=mix(vec3(1),min(h,vec3(2.2)),.75); float sh=1.-smoothstep(.10,.60,luma(c)); c*=mix(vec3(1),h,amb*sh*k); c+=e.rgb*amb*.06*k*sh; }
  if(rim.z>0.){ vec2 v=rim.xy*vec2(1.,asp)*rim.w/1920.; vec2 pv=vec2(-rim.y,rim.x)*vec2(1.,asp)*.9/1920.; float e=0.,in_=1.; for(int i=0;i<4;i++){ vec2 a=uv+v*(.45+.36*float(i)),b=uv-v*(.6+.7*float(i)); e+=1.-(texture(m,a).r*.4+(texture(m,a+pv).r+texture(m,a-pv).r)*.3); in_=min(in_,texture(m,b).r*.4+(texture(m,b+pv).r+texture(m,b-pv).r)*.3); } e*=.25; float w=bic(c2,uv+v*4.).a;          // only a body with some width behind the edge takes it: single hairs would turn into dotted lines
   vec3 u=texture(t,uv-v*1.2).rgb,h=u/max(max(u.r,max(u.g,u.b)),.04); c+=rim_c*(.15+.85*h)*rim.z*big*k*smoothstep(.25,.95,in_)*(e*e+.16*w*w); }
  if(wrap>0.){ vec4 a=bic(c1,uv),b=bic(c3,uv); vec3 ca=un(bic(c2,uv)).rgb,cb=un(bic(c4,uv)).rgb; float w1=k*big*smoothstep(.04,.75,a.a),w2=k*big*big*b.a; vec3 L=min(ca,vec3(1.6)); c=mix(c,L,wrap*.22*w1); c+=max(L-.25*c,0.)*wrap*.30*w1*w1+min(cb,vec3(1.6))*wrap*.10*w2; }
 }
 if(hasz==1){
  if(contact>0.) c*=1.-contact*(1.-k)*texture(tc,uv).r;
  if(air>0.){ float f=0.; for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){ float dd=texture(z,uv+vec2(x,y)*q*1.2).r; f+=(dd>9e4?airs*air:fog(dd))*(2.-abs(float(x)))*(2.-abs(float(y))); } f/=16.; vec4 a=bic(fa,uv); vec3 A=mix(vec3(luma(c)),a.rgb/max(a.a,1e-3),smoothstep(.0,.06,a.a))*airc; c=mix(c,A,f); }
 }
 // the air itself: light of the sun scattered towards the camera, more where one looks into it (Henyey-Greenstein), more where there is more air in between
 if(sun_a>0.){ vec3 r=normalize(vec3((uv.x-.5)*2.*sun.w,(uv.y-.5)*2.*sun.w/asp,-1.)); float g=sun_g,ph=(1.-g*g)/pow(1.+g*g-2.*g*dot(r,normalize(sun.xyz)),1.5); c+=sun_c*sun_a*min(ph,2.6)*(1.-exp(-d/sun_z))*(1.-.5*k); }
 o=vec4(max(c,0.),1); }"""
)
TOUCH: Final[str] = (
    HEAD
    + """uniform sampler2D m; uniform sampler2D z; uniform float cr,asp; uniform vec2 zp;
void main(){ float d=texture(z,uv).r,lo=d,hi=d; for(int i=0;i<8;i++){ float a=float(i)*.785398; float q=texture(z,uv+vec2(cos(a),sin(a))*1.6*zp).r; lo=min(lo,q); hi=max(hi,q); } float ok=1.-smoothstep(.03,.14,(hi-lo)/max(lo,.05)); if(d>4000.||ok<=0.){ o=vec4(0); return; }
 float R=clamp(cr/max(d,.3),.0012,.07),s=0.,w=0.; for(int i=0;i<56;i++){ float f=(float(i)+.5)/56.,a=float(i)*2.39996323,r=sqrt(f)*R; vec2 v=vec2(cos(a),sin(a)*.62+.45)*r*vec2(1.,asp); float dd=texture(z,uv+v).r-d,g=1.-.6*f; s+=texture(m,uv+v).r*g*exp(-dd*dd/(.05+.0009*d*d)); w+=g; } o=vec4(smoothstep(0.,.55,s/w)*ok); }"""
)
# ---- glow
DOWN: Final[str] = (
    HEAD
    + """uniform sampler2D t; uniform float thr; uniform float knee; uniform int first; uniform float cap;
vec4 S(vec2 d){ return vec4(min(texture(t,uv+d*px).rgb,vec3(cap)),1); } vec4 K(vec4 a){ return first==1?a/(1.+.35*luma(a.rgb)):a; }
void main(){ vec4 A=S(vec2(-2,-2)),B=S(vec2(0,-2)),C=S(vec2(2,-2)),D=S(vec2(-2,0)),E=S(vec2(0)),F=S(vec2(2,0)),G=S(vec2(-2,2)),H=S(vec2(0,2)),I=S(vec2(2,2)); vec4 q=K((S(vec2(-1,-1))+S(vec2(1,-1))+S(vec2(-1,1))+S(vec2(1,1)))*.25)*.5+K((A+B+D+E)*.25)*.125+K((B+C+E+F)*.25)*.125+K((D+E+G+H)*.25)*.125+K((E+F+H+I)*.25)*.125; vec3 c=q.rgb/q.a;
 if(first==1){ float l=max(c.r,max(c.g,c.b)); float s=clamp(l-thr+knee,0.,2.*knee); s=s*s/(4.*knee+1e-4); c*=max(s,l-thr)/max(l,1e-4); } o=vec4(max(c,0.),1); }"""
)
UP: Final[str] = (
    HEAD
    + """uniform sampler2D t; uniform sampler2D b; uniform float r; uniform vec3 w; uniform vec3 wt;
void main(){ vec3 c=texture(t,uv).rgb*4.; c+=(texture(t,uv+vec2(px.x,0)*r).rgb+texture(t,uv-vec2(px.x,0)*r).rgb+texture(t,uv+vec2(0,px.y)*r).rgb+texture(t,uv-vec2(0,px.y)*r).rgb)*2.; c+=texture(t,uv+px*r).rgb+texture(t,uv-px*r).rgb+texture(t,uv+vec2(px.x,-px.y)*r).rgb+texture(t,uv+vec2(-px.x,px.y)*r).rgb; o=vec4(texture(b,uv).rgb*w+c/16.*wt,1); }"""
)
MIX: Final[str] = (
    HEAD
    + BIC
    + """uniform sampler2D a; uniform sampler2D b; uniform sampler2D c; uniform vec3 wa,wb,wc; void main(){ vec3 q=bic(a,uv).rgb*wa; if(wb.x+wb.y+wb.z>0.) q+=bic(b,uv).rgb*wb; if(wc.x+wc.y+wc.z>0.) q+=bic(c,uv).rgb*wc; o=vec4(q,1); }"""
)
STREAK: Final[str] = (
    HEAD
    + """uniform sampler2D t; uniform float st,at; void main(){ vec3 c=vec3(0); float w=0.; for(int i=-4;i<=4;i++){ float g=pow(at,abs(float(i))*st); c+=texture(t,uv+vec2(float(i)*st*px.x,0)).rgb*g; w+=g; } o=vec4(c/w,1); }"""
)
MOVE: Final[str] = (
    HEAD
    + """uniform sampler2D t; uniform sampler2D m; uniform vec4 xf; uniform float rot; uniform vec3 radial; uniform vec2 dirb; uniform int n; uniform float asp;
// xf: offset.xy zoom  ; radial: centre.xy amount ; dirb: directional blur in uv ; the matte of the heroine goes along in alpha
vec2 T(vec2 u){ u-=.5; u.x*=asp; float c=cos(rot),s=sin(rot); u=mat2(c,s,-s,c)*u; u/=xf.z; u.x/=asp; u+=.5-xf.xy; return u; }
float h(vec2 p){ return fract(sin(dot(p,vec2(12.9898,78.233)))*43758.5453); } vec4 S(vec2 u){ return vec4(texture(t,u).rgb,texture(m,u).r); }
void main(){ if(abs(radial.z)+length(dirb)<1e-5){ o=S(T(uv)); return; } vec4 c=vec4(0); float j=h(gl_FragCoord.xy)-.5;
 for(int i=0;i<n;i++){ float k=(float(i)+.5+j)/float(n)-.5; vec2 u=radial.xy+(uv-radial.xy)*(1.+k*radial.z)+dirb*k; c+=min(S(T(u)),vec4(24.)); } o=c/float(n); }"""
)
FINAL: Final[str] = (
    HEAD
    + BIC
    + """uniform sampler2D t; uniform sampler2D bl; uniform sampler2D ha; uniform sampler2D sk; uniform sampler2D cl; uniform sampler2D df_; uniform sampler2D lw; uniform sampler2D du; uniform sampler2D gr; uniform sampler2D ov; uniform int hasov;
uniform float expo,bloom,hal,streak,dust,ca,sat,con,vig,grain,flash,inv,fade,scope,oasp,shoulder,desat_hi,roll,acu,clar,burn,veil,df,sat_hi,sat_sh,dens,env_o,her_o,tex,scl,flare_her,hold; uniform vec3 wb,lift,gain,flashc,fadec,shadt,hight,streak_c,para_c,flare_c,para_g; uniform vec4 para,flare,pool,gof; uniform vec2 res,sh_ab,hi_ab;
float h(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float ns(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y); }
float sh(float x){ float a=shoulder; if(x<=a) return x; float u=(x-a)/(1.-a),T=(12.-a)/(1.-a); return a+(1.-a)*mix(1.-exp(-u),min(u*(1.+u/(T*T))/(1.+u),1.),roll); }
vec3 curve(vec3 c){ float m=max(c.r,max(c.g,c.b)); if(m<=0.) return vec3(0); return mix(c*(sh(m)/m),vec3(sh(c.r),sh(c.g),sh(c.b)),desat_hi); }
vec3 srgb(vec3 c){ return mix(12.92*c,1.055*pow(max(c,1e-6),vec3(1./2.4))-.055,step(.0031308,c)); } vec3 lin(vec3 e){ return mix(e/12.92,pow((max(e,0.)+.055)/1.055,vec3(2.4)),step(.04045,e)); }
vec3 lab(vec3 c){ vec3 q=vec3(dot(c,vec3(.4122214708,.5363325363,.0514459929)),dot(c,vec3(.2119034982,.6806995451,.1073969566)),dot(c,vec3(.0883024619,.2817188376,.6299787005))); q=pow(max(q,0.),vec3(1./3.)); return vec3(dot(q,vec3(.2104542553,.7936177850,-.0040720468)),dot(q,vec3(1.9779984951,-2.4285922050,.4505937099)),dot(q,vec3(.0259040371,.7827717662,-.8086757660))); }
vec3 unlab(vec3 v){ vec3 q=vec3(v.x+.3963377774*v.y+.2158037573*v.z,v.x-.1055613458*v.y-.0638541728*v.z,v.x-.0894841775*v.y-1.2914855480*v.z); q=q*q*q; return vec3(dot(q,vec3(4.0767416621,-3.3077115913,.2309699292)),dot(q,vec3(-1.2684380046,2.6097574011,-.3413193965)),dot(q,vec3(-.0041960863,-.7034186147,1.7076147010))); }
// contrast like a print: a power on both sides of the pivot, steep in the middle, never cuts off a black or a white
float s1(float e,float g){ const float p=.44; e=clamp(e,0.,1.); return e<p?p*pow(e/p,g):1.-(1.-p)*pow((1.-e)/(1.-p),g); }
vec3 print(vec3 e,float m,vec3 was){ vec3 v=lab(lin(e)),v0=lab(was); float L=v.x,C=length(v.yz); vec2 u=C>1e-5?v.yz/C:vec2(1,0),u0=length(v0.yz)>1e-5?normalize(v0.yz):u; u=normalize(mix(u,u0,hold*smoothstep(.01,.04,C)*(1.-smoothstep(.60,.84,L)))+1e-6); float H=atan(u.y,u.x); /* the curve bends orange towards yellow. Right for a flame, wrong for hair: hold gives the hue of the scene back, except to what is really bright (held there it would turn salmon) */
 float dark=smoothstep(.02,.15,L)*(1.-smoothstep(.20,.48,L)),high=smoothstep(.62,.95,L);
 float or_=exp(-pow((H-.80)/.30,2.))*smoothstep(.085,.165,C); float S=sat*mix(1.,sat_hi,smoothstep(.66,.97,L))*mix(sat_sh,1.,smoothstep(.05,.32,L)); S=mix(S,max(S,1.),m*.92); S*=1.+or_*mix(-env_o,her_o,m); H-=.10*env_o*or_*(1.-m);
 L*=1.-dens*smoothstep(.02,.20,C)*(1.-smoothstep(.72,.98,L))*mix(1.,.45,m)-.10*env_o*or_*(1.-m)*(1.-high); C*=S; C=mix(C,min(C,.165+(C-.165)*.45),m*step(.165,C)); v=vec3(L,C*vec2(cos(H),sin(H))); v.yz+=sh_ab*dark*(1.-.85*smoothstep(.035,.105,C))*mix(1.,.6,m)+hi_ab*high*mix(1.,.3,m);
 vec3 c=unlab(v); float y=clamp(luma(c),0.,1.); float lo=min(c.r,min(c.g,c.b)),hi=max(c.r,max(c.g,c.b)); float k=1.; if(lo<0.) k=min(k,y/max(y-lo,1e-5)); if(hi>1.) k=min(k,(1.-y)/max(hi-y,1e-5)); return srgb(clamp(mix(vec3(y),c,k),0.,1.)); }
void main(){ vec2 d=uv-.5; vec2 k=d*dot(d,d)*4.*ca/3840.; vec4 P=texture(t,uv); float m=clamp(P.a,0.,1.); vec3 c=ca>.05?vec3(texture(t,uv+k).r,P.g,texture(t,uv-k).b):P.rgb;
 if(acu>0.){ vec2 q=px*scl,w=q*2.4,v=q*1.7; vec3 n=(texture(t,uv+vec2(q.x,0)).rgb+texture(t,uv-vec2(q.x,0)).rgb+texture(t,uv+vec2(0,q.y)).rgb+texture(t,uv-vec2(0,q.y)).rgb)*.25,f=(texture(t,uv+vec2(w.x,0)).rgb+texture(t,uv-vec2(w.x,0)).rgb+texture(t,uv+vec2(0,w.y)).rgb+texture(t,uv-vec2(0,w.y)).rgb+texture(t,uv+v).rgb+texture(t,uv-v).rgb+texture(t,uv+vec2(v.x,-v.y)).rgb+texture(t,uv+vec2(-v.x,v.y)).rgb)*.125;
  float r=log2((luma(mix(c,n,.55))+.010)/(luma(f)+.010)); c*=exp2(clamp(r*acu*smoothstep(.004,.050,abs(r)),-.30,.30)*mix(1.,.30,m)); }        // like the edge effect of a developer: lifts structures of 3-8 px, leaves the single noisy pixel alone
 if(clar!=0.){ float x=log2((luma(c)+.012)/(luma(bic(cl,uv).rgb)+.012)); c*=exp2(clar*x*exp(-.55*x*x)*mix(1.,.30,m)); }
 vec3 W=bic(lw,uv).rgb; if(burn!=0.) c*=clamp(pow((luma(W)*expo+.03)/.21,burn),.55,1.6);
 c*=expo; if(df>0.){ vec3 b=bic(df_,uv).rgb*expo; c=c*(1.-.22*df)+b*b/(b+.30)*df*.62; } c+=W*expo*veil;
 vec3 g=bic(bl,uv).rgb*bloom; c+=g+bic(ha,uv).rgb*hal; if(streak>0.) c+=bic(sk,uv).rgb*streak_c*streak; if(dust>0.) c+=texture(du,uv).r*(bic(bl,uv).rgb*.10+W*expo*.05)*dust;
 vec2 as=vec2(1.,1./oasp); if(para.x>0.){ float r=length((uv-para.yz)*as*2.); c*=mix(vec3(1),mix(para_c,vec3(luma(para_c)),m),para.x*mix(1.,.65,m)*smoothstep(para.w*1.6,para.w*.15,r)); } if(pool.x!=0.){ float r=length((uv-pool.yz)*as*2.)/pool.w; c*=1.+pool.x*exp(-r*r*2.2)*(1.-.88*m); } if(flare.x>0.){ float r=length((uv-flare.yz)*as*2.)/flare.w; c+=flare_c*flare.x*(.7*exp(-r*r*2.6)+.3*exp(-r*2.2))*mix(1.,flare_her,m); }
 vec2 v=d*vec2(1.,.82); c*=pow(1.-vig*smoothstep(.22,.85,length(v)*1.25),2.2); c*=wb; vec3 was=max(c,0.); was/=max(1.,max(was.r,max(was.g,was.b))); c=curve(max(c,0.)); vec3 e=srgb(clamp(c,0.,1.)); if(con!=1.){ float G=1.+(con-1.)*1.7; e=vec3(s1(e.r,G),s1(e.g,G),s1(e.b,G)); } e=print(e,m,was);
 e=e*gain+lift*(1.-e); float l=clamp(luma(e),0.,1.); e+=shadt*pow(1.-l,2.)*.5+hight*l*l*.5;
 if(tex>0.){ vec2 q=uv*res/scl; float f=ns(q*vec2(.62,.11))+ns(q*vec2(.10,.66)+7.)+.5*ns(q*.022+3.)-1.25; e*=1.+f*tex*(1.-m); }
 e=mix(e,1.-e,inv); e=mix(e,flashc,flash);
 float hh=.5*oasp/scope; bool bar=abs(uv.y-.5)>hh; if(bar) e=vec3(0);
 e=mix(e,fadec,fade);
 if(hasov==1){ vec4 q=texture(ov,vec2(uv.x,uv.y)); e=e*(1.-q.a)+q.rgb; }
 if(!bar&&grain>0.){ l=clamp(luma(e),0.,1.); vec2 gp=uv*res/(scl*vec2(textureSize(gr,0))); vec4 n=texture(gr,gp+gof.xy); if(scl>1.3) n=mix(n,texture(gr,gp*scl+gof.zw),.45)*1.25; float w=(.40+.62*exp(-pow((l-.36)/.27,2.)))*mix(1.,.42,smoothstep(.62,1.,l)); e+=(n.a*.80+(n.rgb-.0)*vec3(.42,.34,.58))*grain*w; }
 e+=(h(gl_FragCoord.xy+gof.xy*977.)+h(gl_FragCoord.yx+gof.zw*613.)-1.)*.6/255.; o=vec4(clamp(e,0.,1.),1); }"""
)
COPY: Final[str] = (
    HEAD
    + "uniform sampler2D t; uniform vec2 fit; void main(){ o=texture(t,vec2(uv.x,clamp((uv.y-fit.x)*fit.y,0.,1.))); }"
)
PROGRAMS: Final[dict[str, str]] = {
    "tens": TENS,
    "gau": GAU,
    "brush": BRUSH,
    "prem": PREM,
    "down4": DOWN4,
    "touch": TOUCH,
    "seat": SEAT,
    "down": DOWN,
    "up": UP,
    "mix": MIX,
    "streak": STREAK,
    "move": MOVE,
    "final": FINAL,
    "copy": COPY,
}
