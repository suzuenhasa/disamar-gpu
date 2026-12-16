// The section uses local samples from a strip either side of a parallel.
// Each marker reports one exported sample, independent of the rendered haze.
const sections={
  // Latitude, west and east longitudes, starting longitude
  '40181':[27,-15,7,-3],
  '39588':[54,-99,-76,-87],
  '39589':[54,-119,-96,-114],
  'mosaic':[54,-121,-76,-87],
  'blacksummer':[-37,143,176,154]
};
const columns=512,rows=256,ceiling=16;
let sideOn=false;
let sectionSamples=[],seaY,pxPerKm,sectionTop;
function airGap(sample){
  if(sample.ground==null)return '';
  const metres=Math.round((sample.km-sample.ground)*1000);
  return (metres>=1000?(metres/1000).toFixed(2)+' km':metres+' m')+' above ground';
}

function buildProfile(picked=null){
  const [parallel,west,east,start]=sections[activeOrbitId];
  const lat=picked?.lat??parallel;
  const centre=picked?.lon??(west+east)/2;
  const width=picked?22:east-west;
  sectionOptics.pathUV.value.set(.5+centre/360,.5+lat/180,width/360);
  const title=picked?'Particle layer':views[activeOrbitId].title;
  $('section-name').textContent=title+'  ·  '+Math.abs(lat).toFixed(picked?2:0)+'° '+(lat<0?'S':'N');
  sectionTop=Math.max(8,Math.ceil((picked?.km??0)/2)*2);
  const strip=Array.from({length:columns},()=>[]);
  const density=new Float32Array(columns*rows);
  const data=new Uint8Array(columns*rows*4);
  const radius=columns*.074;
  const xFor=lon=>.5+((lon-centre+540)%360-180)/width;
  const kernel=new Float32Array(rows);
  const total=new Float32Array(columns);
  const land=new Float32Array(columns),landWeight=new Float32Array(columns);
  // Each sample contributes independently, so low and lofted plumes can
  // coexist. The vertical spread is illustrated. ALH gives the centre.
  for(const entry of sources){
    const attr=entry.meshes.ours_5band.geometry.attributes;
    const geo=attr.aGeo.array, met=attr.aMetrics.array;
    for(let i=0;i<geo.length;i+=3){
      const y=geo[i], lon=geo[i+1], km=geo[i+2];
      if(Math.abs(y-lat)>.6)continue;
      const x=xFor(lon);
      if(x<0||x>1)continue;
      const ground=entry.ground?entry.ground[i/3]/1000:null;
      const strength=hazeStrength(met[i],met[i+1]);
      const sample={x,lat:y,lon,km,ground,strength};
      const mid=x*(columns-1);
      const spread=.64+Math.min(.92,.22*(km-(ground??0)));
      const lo=Math.max(0,Math.floor(Math.max(ground??0,km-2.6*spread)*rows/ceiling));
      const hi=Math.min(rows,Math.ceil((km+2.6*spread)*rows/ceiling));
      for(let j=lo;j<hi;j++){
        const d=((j+.5)*ceiling/rows-km)/spread;
        kernel[j]=strength*Math.exp(-1.19*d*d);
      }
      for(let c=Math.max(0,Math.ceil(mid-radius));c<=Math.min(mid+radius,columns-1);c++){
        const w=(1-((c-mid)/radius)**2)**2;
        total[c]+=w;
        const local=w**16;
        landWeight[c]+=local;
        land[c]+=local*(ground??0);
        for(let j=lo;j<hi;j++)density[j*columns+c]+=w*kernel[j];
        if(Math.abs(mid-c)*width/(columns-1)<.55)strip[c].push(sample);
      }
    }
  }
  sectionSamples=strip.map((points,c)=>{
    const fallback=landWeight[c]?land[c]/landWeight[c]:0;
    const ground=optics.heightMap.value.image.width>1
      ? groundKm(lat,centre+(c/(columns-1)-.5)*width) : fallback;
    let peak=0;
    for(let j=0;j<rows;j++){
      const k=j*columns+c;
      data[k*4]=Math.min(255,Math.round(density[k]*255/(total[c]+6)));
      data[k*4+1]=limit(Math.round(ground*255/6.4),0,255);
      if(j*ceiling/rows<sectionTop && density[k]>density[peak*columns+c])peak=j;
    }
    // Select a real retrieval near the locally strongest part of the band.
    let best=null,score=0;
    for(const s of points){
      if(s.km>sectionTop)continue;
      const dx=(s.x*(columns-1)-c)/radius;
      const fit=(1-dx*dx)**80*s.strength/(1+((s.km-peak*ceiling/rows)*2.2)**2);
      if(fit>score){best=s;score=fit}
    }
    return best;
  });
  // Keep the original point under the cursor when changing perspective.
  const pin=picked??samples[0];
  const target=pin && !pin.cloud && Math.abs(pin.lat-lat)<.6 && pin.km<=sectionTop
    ? {...pin,x:xFor(pin.lon)} : null;
  const initial=limit(Math.round((target?.x??xFor(start))*(columns-1)),0,columns-1);
  if(target)sectionSamples[initial]=target;
  const texture=new THREE.DataTexture(data,columns,rows);
  texture.minFilter=texture.magFilter=THREE.LinearFilter;
  texture.needsUpdate=true;
  sectionOptics.strip.value?.dispose();
  sectionOptics.strip.value=texture;
  $('cross-sample').value=initial;
}

const sectionOptics={
  pathUV:{value:vec()}, heightMap:optics.heightMap,
  strip:{value:null}, detail:optics.detail, smoke:optics.smoke,
  scale:{value:1}, base:{value:0}, aspect:{value:1}, daylight:{value:.5}
};
const sectionMaterial=new THREE.ShaderMaterial({
  uniforms:sectionOptics,depthTest:false,depthWrite:false,
  vertexShader:worldMaterial.vertexShader,
  fragmentShader:`
  precision highp float;
  precision highp sampler3D;
  uniform sampler3D detail;
  uniform sampler2D strip, heightMap;
  uniform vec3 pathUV;
  uniform float scale,base,aspect,daylight,smoke;
  varying vec2 vUv;
  float cloudlet(vec3 p){return textureLod(detail,p,0.).r;}
  float grain(vec2 p){
    vec3 r=fract(p.xyx*vec3(.1031,.103,.0973));
    r+=dot(r,r.yzx+33.33);
    return fract((r.x+r.y)*r.z);
  }
  void main(){
    float x=vUv.x,h=(vUv.y-base)*scale;
    vec2 transect=pathUV.xy+vec2((x-.5)*pathUV.z,0.);
    float g=texture2D(strip,vec2(x,.5)).g*6.4;
    float day=smoothstep(.12,.8,daylight);
    float dusk=1.-abs(daylight-.48)*1.9;
    float lit=smoothstep(.14,.47,daylight);
    vec2 lightOffset=vec2((x-.825)*aspect,(h-(daylight-.28)*15.)/scale);
    float r=length(lightOffset);
    float glow=exp(-r*6.4);
    float t=exp(-max(0.,h)*.32);
    vec3 zenith=mix(vec3(.018,.037,.084),vec3(.012,.065,.157),day);
    vec3 sky=mix(zenith,vec3(.165,.64,.965)*(.22+.78*lit),t*1.17);
    vec3 horizon=mix(vec3(.153,.28,.48),mix(vec3(.94,.65,.348),vec3(.84,.926,1.),day),lit);
    sky=mix(sky,horizon,exp(-max(0.,h)*.32));
    sky+=vec3(1.,.47,.19)*glow*dusk*.65;
    sky+=vec3(1.,.819,.555)*lit*(.52*exp(-r*19.)+1.5*exp(-r*53.)+1.-smoothstep(.014,.016,r));
    float random=grain(gl_FragCoord.xy);
    sky+=smoothstep(.998,1.,random)*.6*(1.-lit)*smoothstep(2.,10.,h);
    // Layer the aerosol texture along the line of sight. Small eddies
    // modulate opacity and forward scattering, never the sample readout.
    vec3 col=sky;
    if(h>=g-.06){
      vec3 p=vec3(x*.88,h*.235,0.);
      float curl=cloudlet(p*.83)-.5;
      float warp=cloudlet(p*2.4+curl*.21)-.5;
      p.y+=curl*.19+warp*.036;
      for(int j=0;j<6;j++){
        p.z=float(j)*.17;
        float a=cloudlet(p);
        float b=cloudlet(p*3.3+vec3(0.,a*.18,0.));
        float fine=cloudlet(p*8.1+vec3(a,b,b)*.19);
        float fold=(a-.5)*.53+(b-.5)*.32+(fine-.5)*.15;
        vec2 uv=vec2(x+fold*.052+curl*.065+warp*.018,(h+fold*.88+curl*.76+warp*.38)/${ceiling}.);
        uv.y=max(uv.y,(g+.09)/${ceiling}.);
        float mass=textureLod(strip,uv,0.).r;
        float above=textureLod(strip,uv+vec2(.018,.044),0.).r;
        float scatter=clamp(.5+fold*1.11+(mass-above)*1.55,0.,1.);
        vec3 shade=mix(vec3(.30,.117,.065),vec3(.175,.138,.165),smoke);
        vec3 sunlit=mix(vec3(1.11,.696,.358),vec3(.97,.701,.494),smoke);
        vec3 dust=mix(shade,sunlit,scatter)*(.58+.45*lit);
        dust+=vec3(1.,.77,.49)*glow*dusk*(.09+scatter*.38);
        dust+=vec3(.06,.12,.21)*(1.-lit)*scatter;
        float opacity=mass*max(.04,1.19+3.35*fold)*smoothstep(.0,.089,mass);
        col=mix(col,dust,1.-exp(-opacity));
      }
    }
    // Adjacent parallels within the swath give the foreground its contours.
    // Their vertical offsets convey depth. The cursor uses the original pixel.
    if(h<g+.04){
      float fog=exp(min(0.,h-g)*1.36);
      vec3 land=mix(vec3(.038,.076,.126),vec3(.42,.30,.23),day*.65);
      land+=vec3(1.,.58,.23)*glow*dusk*.39;
      land=mix(land,sky,.24);
      for(int j=1;j<=3;j++){
        float k=float(j);
        float ridge=textureLod(heightMap,transect-vec2(0.,k*.2/180.),0.).r*6.4;
        float silhouette=min(g-.035,ridge-k*.22);
        land=mix(land,land*.44+vec3(.002,.022,.049),1.-smoothstep(silhouette-.018,silhouette+.018,h));
      }
      land=mix(vec3(.015,.032,.062),land,fog);
      col=mix(land,col,smoothstep(g-.02,g+.02,h));
    }
    col=min(col,vec3(.79))+.21*(1.-exp(-max(col-.79,0.)/.21));
    col+=(random-.5)*.011;
    gl_FragColor=vec4(col,1.);
  }`
});

function readSection(){
  const input=$('cross-sample'),index=+input.value,s=sectionSamples[index];
  const x=(s?s.x:index/(columns-1))*innerWidth;
  const y=seaY-(s?s.km:3)*pxPerKm;
  const guide=$('guide'),card=$('probe-card');
  guide.style.left=x+'px';
  guide.style.top=y+'px';
  guide.style.height=(seaY-y-(s?.ground??0)*pxPerKm)+'px';
  guide.hidden=!s;
  $('foot').hidden=s?.ground==null;
  $('probe-location').textContent=s?'Midpoint  ·  '+Math.abs(s.lat).toFixed(2)+'° '+(s.lat<0?'S':'N')+'  ·  '+Math.abs(s.lon).toFixed(2)+'° '+(s.lon<0?'W':'E'):'';
  $('probe-height').textContent=s?s.km.toFixed(2)+' km above sea level':'No nearby sample';
  $('probe-air').textContent=s?airGap(s):'';
  input.setAttribute('aria-valuetext',card.innerText.split('\n').join(', '));
  const top=$('cross-head').getBoundingClientRect().bottom+4;
  const fitsAbove=y-22-card.offsetHeight>top;
  const left=fitsAbove?x-card.offsetWidth/2:(x<innerWidth/2?x+25:x-card.offsetWidth-25);
  const below=!fitsAbove && (left<10 || left>innerWidth-card.offsetWidth-10);
  card.style.left=limit(below?x-card.offsetWidth/2:left,10,innerWidth-card.offsetWidth-10)+'px';
  card.style.top=(below?y+22:Math.max(top,y-(fitsAbove?22+card.offsetHeight:card.offsetHeight/2)))+'px';
}
function drawProfile(){
  const u=sectionOptics;
  seaY=document.querySelector('footer').getBoundingClientRect().top-Math.min(56,.064*innerHeight);
  const top=$('cross-head').getBoundingClientRect().bottom;
  pxPerKm=Math.max(1,(seaY-top-18)/sectionTop);
  u.base.value=1-seaY/innerHeight;
  u.scale.value=innerHeight/pxPerKm;
  u.aspect.value=innerWidth/innerHeight;
  u.daylight.value=light/100;
  quad.material=sectionMaterial;
  renderer.render(landscape,lensCamera);
  $('ruler').replaceChildren();
  for(let i=0;i<=sectionTop;i+=pxPerKm<21?4:2){
    const mark=document.createElement('div');
    mark.textContent=i?i+' km':'Sea level';
    mark.style.top=(seaY-i*pxPerKm)+'px';
    $('ruler').appendChild(mark);
  }
  readSection();
}
function showProfile(enable,sample=null){
  if(!pose)return;
  const keyboard=document.activeElement.matches(':focus-visible');
  stopMotion();sheet();
  sideOn=enable;
  document.body.classList.toggle('side-on',enable);
  $('profile').hidden=!enable;
  if(enable){
    buildProfile(sample);
    if(keyboard)$('cross-sample').focus({preventScroll:true});
  }else $('side').focus({preventScroll:true});
  drawWorld();
}
$('side').onclick=()=>showProfile(true);
$('sample-side').onclick=()=>showProfile(true,selected);
$('back').onclick=()=>showProfile(false);
$('cross-sample').oninput=readSection;
$('cross-sample').onpointerdown=()=>sheet();
