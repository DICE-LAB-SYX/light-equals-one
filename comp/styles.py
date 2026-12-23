from __future__ import annotations

from typing import Final

from comp.shaders import HEAD

COMMON: Final[str] = (
    HEAD
    + """uniform sampler2D t; uniform sampler2D m; uniform float seed; uniform vec2 sz; uniform vec3 paper,ink,acc; uniform float k0,k1,k2;
float h(vec2 p){ vec3 q=fract(vec3(p.xyx)*.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }
float ns(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f); return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y); }
float fb(vec2 p){ float a=0.,w=.5; for(int i=0;i<5;i++){ a+=w*ns(p); p=p*2.03+17.1; w*=.5; } return a; }
vec3 enc(vec3 c){ c=clamp(c,0.,1.); return mix(12.92*c,1.055*pow(max(c,1e-6),vec3(1./2.4))-.055,step(.0031308,c)); } vec3 dec(vec3 c){ return mix(c/12.92,pow((c+.055)/1.055,vec3(2.4)),step(.04045,c)); }
vec3 P(vec2 u){ return enc(texture(t,u).rgb); } float Lm(vec2 u){ return luma(P(u)); }
float sat_(vec3 c){ float a=max(c.r,max(c.g,c.b)),b=min(c.r,min(c.g,c.b)); return a<=0.?0.:(a-b)/a; }
float paperg(vec2 px_){ return fb(px_*.011)*.5+fb(px_*.07+9.)*.35+h(px_)*.15; }
float line_(vec2 u,float r){ // dark thin strokes: pixel clearly darker than its neighbourhood, plus colour edges
 float c=Lm(u); float mx=0.; vec3 a=vec3(0),b=vec3(0); for(int i=0;i<8;i++){ float g=float(i)*.785398; vec2 d=vec2(cos(g),sin(g))*r*px; mx+=Lm(u+d*2.2); } mx/=8.; float dk=smoothstep(.06,.20,mx-c)*smoothstep(.62,.35,c);
 vec3 gx=P(u+vec2(r,0)*px)-P(u-vec2(r,0)*px),gy=P(u+vec2(0,r)*px)-P(u-vec2(0,r)*px); float e=smoothstep(.22,.55,length(gx)+length(gy)); return max(dk,e*.85); }
"""
)
SRC: Final[dict[str, str]] = {
    "ink": COMMON
    + """void main(){ vec2 w=uv+(vec2(fb(uv*sz*.02+floor(seed/2.)*3.1),fb(uv*sz*.02+50.+floor(seed/2.)*2.3))-.5)*1.6*px; float l=Lm(w); float s=sz.x/2560.; float ln=line_(w,1.25*s); float pg=paperg(uv*sz/s); vec2 q=uv*sz/s;
 float ht=0.; float shd=smoothstep(.60,.30,l); float a=abs(fract((q.x+q.y)*.085+fb(q*.02)*.6)-.5)*2.; ht=smoothstep(1.-shd*.62,1.-shd*.62+.18,a)*step(.02,shd); float b=abs(fract((q.x-q.y)*.085)-.5)*2.; ht=max(ht,smoothstep(1.-smoothstep(.34,.12,l)*.7,1.-smoothstep(.34,.12,l)*.7+.15,b)*smoothstep(.36,.2,l)); float solid=smoothstep(.16,.07,l);
 float k=max(max(ln,ht*.75),solid); if(k1>0.) k=mix(k,1.-dec(vec3(Lm(uv))).r,k1*(1.-smoothstep(.25,.75,texture(m,uv).r))); k*=.86+.28*pg; vec3 c=paper*(.97+.05*pg); vec3 col=P(uv); float ora=smoothstep(.45,.62,sat_(col))*smoothstep(.12,.0,abs(col.g-mix(col.b,col.r,.38))); c=mix(c,mix(c,acc,.0),ora); c=mix(c,ink,clamp(k,0.,1.)); o=vec4(dec(c),1); }""",
    "print": COMMON
    + """float dotscr(vec2 q,float ang,float per,float v){ float c=cos(ang),s=sin(ang); q=mat2(c,s,-s,c)*q/per; vec2 g=fract(q)-.5; return smoothstep(.06,-.06,length(g)-sqrt(clamp(v,0.,1.))*.70); }
void main(){ float s=sz.x/2560.; vec2 q=uv*sz/s; vec2 o1=vec2(3.2,-2.0)*px*s,o2=vec2(-2.4,2.6)*px*s; vec3 c1=P(uv+o1),c2=P(uv+o2),c0=P(uv); float pg=paperg(q);
 float l1=luma(c1),l2=luma(c2); float org=smoothstep(.34,.60,sat_(c1))*smoothstep(.02,.16,c1.r-c1.b); float v1=max(org,smoothstep(.62,.34,l1)*.75); float O=v1>.93?1.:dotscr(q,.45,7.5,v1*.95); float v2=smoothstep(.40,.13,l2); float K=v2>.92?1.:dotscr(q,1.18,6.5,v2); K=max(K,line_(uv+o2,1.4*s));
 float wear=smoothstep(.30,.46,pg+.12*h(q)); vec3 c=paper*(.96+.06*pg); c=mix(c,c*acc*1.06,O*(.82+.18*wear)); c=mix(c,ink,K*(.90+.1*wear)); o=vec4(dec(clamp(c,0.,1.)),1); }""",
    "pixel": COMMON
    + """const int B[16]=int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);
void main(){ float n=k0; vec2 g=vec2(n,floor(n*sz.y/sz.x+.5)); vec2 c=floor(uv*g); vec2 u=(c+.5)/g; vec3 a=vec3(0); for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++) a+=P(u+vec2(x,y)*.3/g); a/=9.; ivec2 ic=ivec2(c); float d=(float(B[(ic.x&3)+(ic.y&3)*4])+.5)/16.-.5; a=(a-.5)*1.12+.5; a+=d*.16;
 vec3 pal[14]=vec3[14](vec3(.055,.043,.06),vec3(.13,.085,.10),vec3(.24,.15,.16),vec3(.42,.17,.12),vec3(.62,.24,.12),vec3(.80,.33,.15),vec3(.91,.47,.22),vec3(.98,.66,.36),vec3(.99,.82,.58),vec3(.99,.94,.86),vec3(.86,.77,.74),vec3(.62,.54,.55),vec3(.40,.35,.40),vec3(.99,.88,.80)); float bd=9.; vec3 bc=a; for(int i=0;i<14;i++){ vec3 e=a-pal[i]; float dd=dot(e*e,vec3(.35,.45,.2)); if(dd<bd){bd=dd;bc=pal[i];} }
 vec2 f=fract(uv*g); float gr=smoothstep(0.,.07,min(min(f.x,1.-f.x),min(f.y,1.-f.y))); float ob=smoothstep(.05,.16,distance(a,paper)); o=vec4(dec(bc)*mix(1.-.20*ob,1.,gr),1); }""",
    "water": COMMON
    + """void main(){ float s=sz.x/2560.; vec2 q=uv*sz/s; float st=floor(seed/3.); vec2 w=(vec2(fb(q*.012+st),fb(q*.012+31.+st))-.5)*13.*px*s+(vec2(fb(q*.06),fb(q*.06+7.))-.5)*5.*px*s; vec2 u=uv+w; vec3 c=vec3(0); float W=0.; for(int i=0;i<12;i++){ float a=float(i)*2.39996,r=sqrt(float(i)+.5)*1.9*s; vec3 e=P(u+vec2(cos(a),sin(a))*r*px); float g=1.; c+=e*g; W+=g; } c/=W;
 float l=luma(c); float bl=0.; for(int i=0;i<10;i++){ float a=float(i)*.628318; bl+=luma(P(u+vec2(cos(a),sin(a))*9.*s*px)); } bl/=10.; float edge=clamp((bl-l)*2.6,0.,.5); float pg=paperg(q); float pig=fb(q*.022+3.)*.5+fb(q*.11)*.5; vec3 d=1.-c; d*=mix(.80,.62,k1)+mix(.93,1.35,k1)*(pig-.5); d+=edge*(1.-c)*mix(1.1,2.1,k1); d=mix(d,vec3(dot(d,vec3(.333))),.10*k1); d*=1.+.35*(pg-.5); float dry=smoothstep(mix(.78,.70,k1),mix(.93,.90,k1),l+mix(.16,.26,k1)*(pg-.5)+.20*k1*(pig-.5)); d*=1.-dry*mix(.8,.85,k1); float ln=line_(uv+w*.35,1.1*s); d=clamp(d,0.,1.); d-=k1*.17*d*d*d; vec3 r=mix(paper,vec3(.955,.948,.930),k1)*(1.-d*vec3(.96,.98,1.)); r=mix(r,r*mix(vec3(.36,.24,.22),vec3(.42,.30,.27),k1),ln*mix(.72,.35+.55*pig,k1)); r*=.965+.07*pg; o=vec4(dec(clamp(r,0.,1.)),1); }""",
    "blue": COMMON
    + """void main(){ float s=sz.x/2560.; vec2 q=uv*sz/s; float ln=line_(uv,1.2*s); vec2 g=abs(fract(q/64.)-.5)*64.; float gr=smoothstep(1.,.2,32.-max(g.x,g.y)); vec3 c=mix(paper,acc,.03+.12*gr); c=mix(c,acc,ln*.9); o=vec4(dec(c*(.97+.05*paperg(q))),1); }""",
}
