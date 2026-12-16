// The cinematic scene renders into the default WebGL canvas in one pass.
// Sky, surface and the satellite layers share a camera in Earth radii.
const skyFragment = `
precision highp float;
precision highp sampler3D;
uniform sampler2D localMap, heightMap, dayMap, nightMap, reliefMap, swath, terrain;
uniform sampler3D detail;
uniform vec3 eye, fw, up, right, sun;
uniform vec2 lens, shift, localCentre;
uniform float localWeight;
uniform sampler2D cityMap, nightEast;
uniform float nightSpan;
uniform vec2 cityCentre, cityScale;
uniform float cityWeight, pixelAngle;
uniform float magnify, aerosols, clouds, lights, smoke, fast, raised, realSun;
varying vec2 vUv;
const float pi=3.14159265;

float hash(vec2 p){
  vec3 r=fract(p.xyx*vec3(.1031,.103,.0973));
  r+=dot(r,r.yzx+33.33);
  return fract((r.x+r.y)*r.z);
}
vec2 mapUV(vec3 n){
  return vec2(atan(-n.z,n.x)*(.5/pi),asin(clamp(n.y,-1.,1.))/pi)+.5;
}
// The topographic grid maps 0..1 to 0..6.4 km. Intersect its outer
// shell first, then advance to the first crossing, including at the limb.
float mountain(vec2 uv,float lod){
  return textureLod(heightMap,uv,lod).r*6.4;
}
float clearance(vec3 p,float scale,float lod){
  float r=length(p);
  return r-1.-mountain(mapUV(p/r),lod)*scale;
}
float findGround(vec3 dir,float t0,float impact){
  if(t0<=0.)return -1.;
  float scale=magnify*raised;
  float bound=1.+6.4*scale;
  if(impact>=bound)return -1.;
  float sea=sqrt(max(0.,1.-impact*impact));
  if(scale==0.)return t0-sea;
  float span=sqrt(bound*bound-impact*impact);
  float start=t0-span,end=impact<1.?t0-sea:t0+span;
  float count=mix(6.,52.,1.-smoothstep(.03,.34,sea));
  if(fast>.5)count=ceil(count*.24);
  count=ceil(count);
  float stepT=(end-start)/count;
  float lod=fast>.5?1.:clamp(log2(max(.01,t0-sea)*1.65),0.,3.);
  float lo=start,above=6.4*scale;
  for(int i=1;i<=52;i++){
    float hi=start+float(i)*stepT;
    float below=clearance(eye+dir*hi,scale,lod);
    if(below<=0. || (float(i)==count && impact<1.)){
      // Refine the crossing before looking up land colour. A final
      // interpolated step avoids terracing even with the cheaper preview.
      for(int j=0;j<6;j++){
        if(fast>.5 && j>=1)break;
        float mid=(lo+hi)*.5;
        float d=clearance(eye+dir*mid,scale,lod);
        if(d>0.){lo=mid;above=d;}else{hi=mid;below=d;}
      }
      return mix(lo,hi,clamp(above/max(above-below,1.e-8),0.,1.));
    }
    if(float(i)>=count)break;
    above=below;
    lo=hi;
  }
  return -1.;
}

// Differentiate height along east and north. A longitude texel spans
// a shorter distance toward the poles. Light follows the sunlight slider.
float hillshade(vec2 uv,vec3 n,vec3 light,float incidence,float tGround,vec2 patchUV,float blend){
  if(raised<.5)return 1.;
  vec2 size=vec2(textureSize(heightMap,0));
  float lod=clamp(log2(max(.001,tGround)*size.x/6200.),0.,3.)+fast*.7;
  vec2 stepUV=exp2(lod)/size;
  float dx=mountain(uv+vec2(stepUV.x,0.),lod)-mountain(uv-vec2(stepUV.x,0.),lod);
  float dy=mountain(uv+vec2(0.,stepUV.y),lod)-mountain(uv-vec2(0.,stepUV.y),lod);
  if(blend>0. && fast<.5){
    // Derivatives in north-up tile coordinates. Convert to the angular
    // spacing used for the global grid before blending the two resolutions.
    vec2 dxUV=vec2(1./1800.,0.);
    float fx=textureLod(localMap,patchUV+dxUV,0.).a-textureLod(localMap,patchUV-dxUV,0.).a;
    float fy=textureLod(localMap,patchUV-dxUV.yx,0.).a-textureLod(localMap,patchUV+dxUV.yx,0.).a;
    float factor=6.4*21600.*stepUV.x;
    dx=mix(dx,fx*factor,blend*.74);
    dy=mix(dy,fy*factor,blend*.74);
  }
  float c=max(.08,length(n.xz));
  vec3 east=vec3(n.z,0.,-n.x)/c,north=cross(n,east);
  vec3 slope=east*dx/c+north*dy;
  vec3 normal=normalize(n-slope*min(magnify,.0024)/(4.*pi*stepUV.x));
  float direct=dot(light,normal);
  float diffuse=(.19+max(.0,direct+.14))/(.19+max(.0,incidence+.14));
  return clamp(mix(1.,diffuse,.72),.43,1.68);
}

float noiseAt(vec3 p){return textureLod(detail,p,0.).r;}
vec3 starLayer(vec2 p,float scale,float threshold){
  vec2 tile=floor(p*scale);
  float id=hash(tile);
  vec2 xy=fract(p*scale)-.12-.76*vec2(hash(tile*.42),hash(tile+.3));
  float size=dot(xy,xy);
  float k=(id-threshold)/(1.-threshold);
  float strength=exp(-size*(180.-k*118.))+.04*exp(-size*9.);
  return mix(vec3(.55,.72,1.),vec3(1.,.89,.75),hash(tile*9.1))*strength*pow(max(k,0.),3.);
}
vec3 space(vec3 dir){
  vec3 p=abs(dir);
  vec2 sky=p.x>p.y && p.x>p.z?dir.zy/p.x:(p.y>p.z?dir.xz/p.y:dir.xy/p.z);
  sky*=.28;
  float milky=exp(-abs(dot(dir,vec3(.52,-.83,.27))-.05)*7.);
  float dust=noiseAt(dir*1.3)*.65+noiseAt(dir*3.)*.35;
  vec3 bg=vec3(.009,.018,.041)+vec3(.042,.087,.145)*(.22+milky*dust);
  return bg+starLayer(sky,455.,.9)*.52+starLayer(sky,196.,.96)*.63;
}
vec3 glow(vec3 dir, float d, float edge, float along){
  float forwardLight=exp(-d*d*7.);
  float rim=exp(-max(edge,0.)*108.);
  vec3 rayleigh=mix(vec3(.045,.27,.78),vec3(.23,.68,1.2),smoothstep(-.32,.25,along));
  vec3 color=rayleigh*(.92*rim+.19*exp(-max(edge,0.)*26.));
  color+=vec3(.34,.83,1.)*exp(-max(edge,0.)*340.);
  color=mix(color,vec3(1.,.345,.065)*(1.5*rim+.63*exp(-max(edge,0.)*48.)),forwardLight);
  return color*(.21+.79*smoothstep(-.54,.1,along));
}
vec3 sunlight(float h){
  return mix(vec3(1.30,.72,.46),vec3(1.,.98,.94),smoothstep(-.13,.47,h));
}
// Compute a pixel footprint on the sphere so individual lights merge into
// a continuous glow at orbital distances. Mip levels supply the wider halos.
vec3 lightLevels(sampler2D grid,vec2 p,float footprint){
  float lod=max(0.,log2(max(.001,footprint))-.38);
  float core=textureLod(grid,p,lod).r;
  float nearGlow=textureLod(grid,p,lod+1.45).r;
  float farGlow=textureLod(grid,p,lod+3.96).r;
  return vec3(core,nearGlow,farGlow);
}
vec3 nightLights(vec2 uv,float distanceToLand,float facing){
  float footprint=distanceToLand*pixelAngle/(2.*pi*sqrt(facing+.055));
  float worldWidth=float(textureSize(nightMap,0).x);
  vec3 v;
  if(nightSpan<1.){
    vec2 p=vec2((fract(uv.x*2.)-.5)*nightSpan+.5,uv.y);
    float span=footprint*worldWidth*nightSpan*2.;
    if(uv.x<.5)v=lightLevels(nightMap,p,span);
    else v=lightLevels(nightEast,p,span);
  }else v=lightLevels(nightMap,uv,footprint*worldWidth);
  if(cityWeight>0.){
    vec2 delta=uv-cityCentre;
    delta.x=fract(delta.x+.5)-.5;
    vec2 region=delta*cityScale;
    float weight=cityWeight*(1.-smoothstep(.37,.495,max(abs(region.x),abs(region.y))));
    if(weight>0.){
      float width=float(textureSize(cityMap,0).x)*cityScale.x;
      vec3 local=lightLevels(cityMap,region+.5,footprint*width);
      v=mix(v,local,weight);
    }
  }
  if(v.r+v.g+v.b<=0.)return vec3(0.);
  // Preserve small isolated lights. Reduce exposure over broad saturated
  // areas, where the source grid has already clipped the dynamic range.
  float diffuse=.56*v.g+.44*v.b;
  float peak=max(0.,v.r+.30*(v.r-v.g));
  float core=peak*mix(.065,1.37,smoothstep(.066,.39,peak))/(1.+1.85*diffuse);
  float halo=.15*sqrt(v.g)+.29*sqrt(v.b);
  vec3 lamp=mix(vec3(1.48,.84,.40),vec3(1.41,1.27,1.02),smoothstep(.24,1.08,core));
  // Sub-pixel scintillation is illustrative. Keep it attached to the
  // illuminated surface and fade before it can shimmer in a distant view.
  float close=1.-smoothstep(.48,1.75,footprint*86400.);
  if(close>0. && fast<.5){
    vec2 cell=uv*vec2(124000.,62000.);
    vec2 block=floor(cell);
    float glint=hash(block);
    vec2 jitter=vec2(hash(block+17.),hash(block+61.))-.5;
    vec2 offset=fract(cell)-.5-.52*jitter;
    float micro=exp(-9.*dot(offset,offset));
    float variation=hash(floor(cell*.14));
    float strength=close*smoothstep(.035,.46,v.r);
    core*=mix(1.,.20+(.12+3.7*glint*glint)*micro+.37*variation,strength);
    lamp*=mix(vec3(1.),vec3(1.,.81+variation*.62,.55+variation*1.63),strength);
  }
  float gain=1.+.25*smoothstep(.09,.20,distanceToLand);
  return lights*gain*(lamp*pow(core,.79)+vec3(.66,.304,.142)*halo);
}
void main(){
  vec3 dir=normalize(fw+((vUv.x-.5)*2.-shift.x)*lens.x*right+((vUv.y-.5)*2.-shift.y)*lens.y*up);
  float t0=-dot(eye,dir);
  vec3 tangent=eye+dir*t0;
  float impact=length(tangent);
  float edge=impact-1.;
  float dist=length(dir-sun);
  float glare=exp(-dist*4.);
  vec3 warm=vec3(1.,.50,.16);
  vec3 litSun=realSun>.5 ? normalize(sun) : normalize(sun+normalize(eye)*.36+right*.28);
  float sunAtEdge=dot(normalize(tangent),litSun);
  vec3 color;
  float tGround=findGround(dir,t0,impact);
  bool surface=tGround>=0.;
  vec3 point=eye+dir*tGround;
  float rim=0.;
  if(surface){
    vec3 n=normalize(point);
    float facing=clamp(dot(n,-dir),.0,1.);
    float incidence=dot(n,litSun);
    float daylight=smoothstep(-.32,.21,incidence);
    float direct=.33+.77*sqrt(max(0.,incidence+.14));
    vec2 uv=mapUV(n);
    float lod=max(0.,log2(tGround*float(textureSize(dayMap,0).x)/(5000.*sqrt(facing+.08))));
    vec3 land=textureLod(dayMap,uv,lod).rgb;
    vec2 offset=uv-localCentre;
    offset.x=fract(offset.x+.5)-.5;
    vec2 patchUV=offset*vec2(12.,-6.)+.5;
    vec2 centre=abs(patchUV-.5);
    float blend=localWeight*(1.-smoothstep(.34,.499,max(centre.x,centre.y)));
    if(blend>0.)land=mix(land,textureLod(localMap,patchUV,max(0.,lod+1.4+log2(min(1.,tGround*2.)))).rgb,blend);
    vec3 relief=texture2D(reliefMap,uv).rgb;
    float water=1.-smoothstep(.18,.62,relief.g);
    // The higher-resolution colour grid also resolves lakes and narrow coasts.
    float blue=smoothstep(.025,.14,land.b-land.r);
    water=mix(water,blue,.75);
    float grain=noiseAt(n*37.);
    float shade=hillshade(uv,n,litSun,incidence,tGround,patchUV,blend);
    vec3 soil=pow(land,vec3(.88))*vec3(1.10,1.085,1.025)*shade;
    // Let the light catch exposed slopes through the warmer haze.
    soil+=vec3(.19,.15,.11)*max(0.,shade-1.)*daylight;
    vec3 sea=vec3(.008,.057,.118)+land*vec3(.34,.54,.75);
    vec3 reflected=reflect(dir,n);
    float glint=length(reflected-litSun);
    sea+=vec3(.96,.75,.49)*(.11*exp(-glint*4.)+.63*exp(-glint*13.))*(.56+.85*grain);
    vec3 bed=mix(soil,sea,water);
    vec3 ink=vec3(.006,.018,.042)+bed*vec3(.061,.115,.21);
    vec3 city=lights>0. && daylight<1. ? nightLights(uv,tGround,facing) : vec3(0.);
    color=mix(ink+city,bed*direct*sunlight(incidence),daylight);
    // A cooler surface and soft shadows separate airborne material from land.
    float focus=texture2D(swath,uv).r*aerosols;
    color=mix(color,vec3(.053,.12,.194)*(.48+daylight*.65),daylight*.115+focus*.215);
    // The background cloud map gives the rest of Earth a weather texture.
    // The swath supplies the independent measured cloud and aerosol fields.
    vec3 wind=litSun-n*dot(litSun,n);
    vec2 q=mapUV(normalize(n+wind*magnify*6.));
    vec4 cover=texture2D(swath,q);
    float shadow=clouds*(.39*cover.b+.57*texture2D(reliefMap,mapUV(normalize(n+wind*.006))).b);
    color*=1.-min(.78,(shadow+.48*cover.r*aerosols));
    vec3 at=normalize(point-dir*min(.046,.003/(facing+.025)));
    vec2 cUv=mapUV(at);
    float mist=texture2D(reliefMap,cUv).b;
    float dent=texture2D(reliefMap,cUv+vec2(-.00033,.00041)).b;
    float fold=noiseAt(at*19.);
    float veil=smoothstep(.08,.94,mist*(.87+.31*fold));
    vec3 vapor=mix(vec3(.075,.136,.222),sunlight(incidence)*(.67+.35*direct),daylight);
    vapor*=clamp(1.+(mist-dent)*1.2+.29*(fold-.5),.46,1.22);
    color=mix(color,vapor,clouds*veil*.38);
    rim=pow(1.-facing,3.);
  }else{
    color=space(dir);
    if(t0>0.)color+=glow(dir,dist,edge,sunAtEdge);
  }

  // Integrate soft, vertically distributed densities around retrieved
  // aerosol mid-heights and beneath the reported cloud tops.
  float outer=1.+magnify*16.;
  if(t0>0. && impact<outer && (clouds>0. || aerosols>0.)){
    float entry=max(.0,t0-sqrt(max(0.,outer*outer-impact*impact)));
    float exitT=surface?tGround:t0+sqrt(max(0.,outer*outer-impact*impact));
    float count=fast>.5?8.:22.;
    // Grazing rays cross many kilometres of haze. Ease the display
    // opacity on close passes so the illuminated slopes stay visible.
    float hazeGain=mix(mix(.245,.57,smoke),1.,smoothstep(.145,.56,length(eye)-1.));
    float dt=(exitT-entry)/count;
    float t=exitT-dt*(.28+.44*hash(gl_FragCoord.xy));
    for(int k=0;k<22;k++){
      if(float(k)>=count)break;
      vec3 p=eye+dir*t;
      t-=dt;
      float r=length(p), h=(r-1.)/magnify;
      vec3 n=p/r;
      vec2 uv=mapUV(n);
      vec4 met=textureLod(swath,uv,0.);
      if(max(met.r*aerosols,met.b*clouds)<.009)continue;
      float plumeCentre=met.g*15.;
      float cloudTop=met.a*18.;
      // Both the globe intersection and the air column use the same
      // sea-level datum. The orbit surface grid is a fallback for missing DEM.
      float ground=raised>.5 ? mountain(uv,0.) : textureLod(terrain,uv,0.).r*8.;
      float clearance=max(.0,plumeCentre-ground);
      // Low plumes can reach the terrain. A detached layer leaves clear air beneath it.
      float width=.64+min(.92,.22*clearance);
      float da=(h-plumeCentre)/width;
      float dc=(h-cloudTop+.72)/(.86+.11*cloudTop);
      if(abs(da)>2.6 && abs(dc)>2.6)continue;
      float inc=dot(n,litSun);
      float day=smoothstep(-.34,.22,inc);
      float texture1=noiseAt(n*5.4+p*2.);
      float texture2=noiseAt(n*27.+p*3.1+texture1*.047);
      float small=fast>.5?texture2:noiseAt(p*82.+texture2*.044);
      float volume=texture1*.37+texture2*.38+small*.25;
      dc+=.8-volume*1.6;
      float c=met.b*clouds*exp(-dc*dc*1.46)*smoothstep(.21,.78,volume)*.82;
      float eddy=noiseAt(vec3(n.x*14.,n.y*42.,n.z*11.)+texture1*.08);
      float fineHaze=clamp(.48+1.1*(eddy-.5)+.74*(volume-.5),.03,1.);
      float band=da+.58*(eddy-.5);
      float falloff=exp(-band*band*1.19);
      float a=pow(met.r,1.12)*aerosols*falloff*(.44+fineHaze*1.12)*1.24;
      a*=hazeGain*smoothstep(-.05,.08,h-ground);
      vec3 cloud=mix(vec3(.09,.16,.24),vec3(.75,.81,.9)*(.77+.37*volume+.17*dc),day);
      vec3 hue=mix(vec3(1.08,.734,.39),vec3(.91,.708,.574),smoke);
      vec3 umber=mix(vec3(.51,.26,.115),vec3(.34,.229,.19),smoke);
      float scatter=smoothstep(-.4,.3,inc);
      float lit=clamp(.49+.31*band+.72*(eddy-.45)+.32*(volume-.48),0.,1.);
      vec3 dust=mix(umber,hue,lit)*(.49+.61*scatter);
      dust+=vec3(1.,.63,.34)*(.145*scatter+.36*glare)*(.53+lit);
      dust+=vec3(.28,.32,.42)*(1.-day)*.2;
      float density=(a+c)*min(2.2,dt/magnify);
      color=mix(color,(cloud*c+dust*a)/max(.00001,c+a),(1.-exp(-density*.93))*(1.-smoothstep(.0,.013,edge)));
    }
  }
  if(surface){
    float sunSide=exp(-dist*dist*7.);
    vec3 air=mix(vec3(.105,.44,.9),vec3(1.36,.48,.095),sunSide);
    float scattering=.025+.55*rim;
    color=mix(color,air,scattering*(.20+.8*smoothstep(-.53,.2,sunAtEdge)));
    // Peaks protruding above sea level attenuate the atmospheric rim.
    float altitude=max(0.,length(point)-1.);
    color+=glow(dir,dist,0.,sunAtEdge)*exp(min(0.,edge-altitude)*112.)*.57;
  }
  // Solar aureole, white core and a subtle horizontal optical streak.
  float elevation=length(cross(eye,sun))-1.;
  float sunVisible=dot(eye,sun)>0.?1.:smoothstep(-.036,.024,elevation);
  if(surface)sunVisible*=.14;
  float line=exp(-abs(dot(dir,up)/max(.1,dot(dir,fw))-dot(sun,up)/max(.1,dot(sun,fw)))*510.);
  color+=sunVisible*(warm*(.19*glare+1.05*exp(-dist*21.)+.4*line*exp(-dist*5.))
                    +vec3(1.,.84,.62)*(2.7*exp(-dist*86.)+1.8*(1.-smoothstep(.008,.009,dist))));
  color+=warm*glare*.095;
  // Film-like contrast and soft shoulder, keeping small bright highlights.
  color=max(color,vec3(0.));
  color=pow(color,vec3(1.04,1.015,.985));
  color=min(color,vec3(.69))+.31*(1.-exp(-max(color-.69,0.)/.31));
  color+=(hash(gl_FragCoord.xy)-.5)*.006;
  gl_FragColor=vec4(color,1.);
}`;
