// Only use a surface record if the sample order and heights still match.
async function groundHeights(orbit,positions){
  const record=window.surfaceRecords?.[orbit];
  if(!record||!window.DecompressionStream)return null;
  let a=1,b=0;
  const data=new Uint8Array(positions.buffer,positions.byteOffset,positions.byteLength);
  for(const value of data){
    a=(a+value)%65521;
    b=(b+a)%65521;
  }
  if(b*65536+a!==record.checksum)return null;
  try{
    const bytes=Uint8Array.from(atob(record.metres),v=>v.charCodeAt(0));
    const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
    const metres=new Int16Array(await new Response(stream).arrayBuffer());
    return metres.length===positions.length/3?metres:null;
  }catch(error){
    console.warn('Surface elevations unavailable for orbit '+orbit,error);
    return null;
  }
}

function hazeStrength(aod,aai){
  return (.19+.86*(1-Math.exp(-Math.max(0,aai)*.86)))*(1-Math.exp(-Math.max(0,aod)*1.65));
}

// Grid the two active retrievals once per orbit selection. The point view
// keeps the original Float32 arrays, including the reference products.
function atmosphereField(entries){
  const W=2048,H=W/2,N=W*H;
  const pixels=new Uint8Array(N*4);
  const sum=new Float32Array(N), weight=new Float32Array(N), height=new Float32Array(N);
  const surface=new Uint8Array(N);
  const elevation=new Float32Array(N);
  for(const channel of [0,2]){
    weight.fill(0); sum.fill(0); height.fill(0);
    for(const entry of entries){
      const mesh=entry.meshes[channel?'esa_clouds':'ours_5band'];
      const pos=mesh.geometry.attributes.aGeo.array, met=mesh.geometry.attributes.aMetrics.array;
      for(let i=0;i<pos.length;i+=3){
        const x=(pos[i+1]/360+.5)*W-.5,y=(pos[i]/180+.5)*H-.5;
        const z=pos[i+2],aod=met[i],aai=met[i+1];
        const strength=channel ? Math.min(1,aod) : hazeStrength(aod,aai);
        if(!(z>0 && strength>.01))continue;
        const X=Math.floor(x),Y=Math.floor(y);
        for(let dy=-2;dy<=3;dy++)for(let dx=-2;dx<=3;dx++){
          const yy=Y+dy;
          if(yy<0||yy>=H)continue;
          const d2=(X+dx-x)**2+(yy-y)**2;
          if(d2>=9)continue;
          const w=(1.-d2/9)**3,j=yy*W+((X+dx+W)%W);
          weight[j]+=w;
          sum[j]+=strength*w;
          height[j]+=strength*w*z;
          if(!channel && entry.ground)elevation[j]+=strength*w*entry.ground[i/3];
        }
      }
    }
    for(let i=0;i<N;i++)if(weight[i]){
      const k=i*4+channel;
      pixels[k]=Math.min(255,Math.round(255*sum[i]/(weight[i]+(channel ? .85 : .55))));
      if(!channel)surface[i]=limit(Math.round(elevation[i]/sum[i]*255/8000),0,255);
      pixels[k+1]=Math.min(255,Math.round(255*height[i]/sum[i]/(channel?18:15)));
    }
  }
  // Ease down the opacity along the swath edges. Use a neighborhood
  // coverage estimate only where samples exist, never extrapolate outward.
  const integral=new Uint32Array(N);
  for(let y=0;y<H;y++){
    let row=0;
    for(let x=0;x<W;x++){
      const i=y*W+x;
      if(pixels[4*i]||pixels[4*i+2])row++;
      integral[i]=row+(y?integral[i-W]:0);
    }
  }
  const pad=13;
  for(let y=pad;y<H-pad;y++)for(let x=pad;x<W-pad;x++){
    const p=(y*W+x)*4;
    if(!(pixels[p]||pixels[p+2]))continue;
    const a=(y-pad)*W+x,b=(y+pad)*W+x;
    const area=integral[b+pad]-integral[b-pad]-integral[a+pad]+integral[a-pad];
    const t=limit((area/(4*pad*pad)-.46)/.41,0,1);
    const fade=.1+.9*t*t*(3-2*t);
    pixels[p]=Math.round(pixels[p]*fade);
    pixels[p+2]=Math.round(pixels[p+2]*fade);
  }
  const map=new THREE.DataTexture(pixels,W,H);
  map.wrapS=THREE.RepeatWrapping;
  map.minFilter=map.magFilter=THREE.LinearFilter;
  map.needsUpdate=true;
  const terrain=new THREE.DataTexture(surface,W,H,THREE.RedFormat);
  terrain.wrapS=THREE.RepeatWrapping;
  terrain.minFilter=terrain.magFilter=THREE.LinearFilter;
  terrain.needsUpdate=true;
  optics.terrain.value?.dispose();
  optics.terrain.value=terrain;
  return map;
}

// Repeating fractal detail softens the rasterized boundaries. It does not
// contribute to the heights reported by the point sampler.
function makeBillows(){
  const n=64, buffer=new Float32Array(n**3);
  let seed=154;
  const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296-.5);
  for(let s=4;s<=n;s*=2){
    const table=Float32Array.from({length:s**3},random);
    const axis=Array.from({length:n},(_,i)=>{
      const t=i*s/n,k=Math.floor(t),a=t-k;
      return [k,(k+1)%s,a*a*(3-2*a)];
    });
    let i=0;
    const mix=(a,b,t)=>a+(b-a)*t;
    const scale=(4/s)**.55;
    for(const [z,Z,c] of axis)for(const [y,Y,b] of axis){
      const i0=(z*s+y)*s,i1=(z*s+Y)*s,j0=(Z*s+y)*s,j1=(Z*s+Y)*s;
      for(const [x,X,a] of axis){
        const bottom=mix(mix(table[i0+x],table[i0+X],a),mix(table[i1+x],table[i1+X],a),b);
        const top=mix(mix(table[j0+x],table[j0+X],a),mix(table[j1+x],table[j1+X],a),b);
        buffer[i++]+=scale*mix(bottom,top,c);
      }
    }
  }
  const tex=new THREE.Data3DTexture(Uint8Array.from(buffer,v=>Math.min(255,Math.max(0,128+v*178))),n,n,n);
  tex.format=THREE.RedFormat;
  tex.wrapS=tex.wrapT=tex.wrapR=THREE.RepeatWrapping;
  tex.magFilter=tex.minFilter=THREE.LinearFilter;
  tex.needsUpdate=true;
  return tex;
}

const views={
 '40181':{title:'Saharan dust',region:'Sahara',date:'15 Jul 2025',doy:196,utc:13.55,type:'Dust',line:'Follow the dust beyond the Atlas Mountains.',
   pose:[30.1,-5.7,134,.12,1,-10],light:51,spots:[[27,-3,'Dust'],[20,-9,'Cloud deck',1],[32,3,'Eastern fringe']]},
 '39588':{title:'Boreal smoke',region:'East Canada',date:'03 Jun 2025',doy:154,utc:18.64,type:'Smoke',line:'Wildfire smoke hangs above the forests of eastern Canada.',
   pose:[53,-86,65,.255,.98,-9],light:54,spots:[[54,-87,'Smoke'],[49,-84,'Cloud deck',1],[61,-90,'Hudson Bay']]},
 '39589':{title:'Alberta fires',region:'Alberta',date:'03 Jun 2025',doy:154,utc:20.33,type:'Smoke',line:'Trace suspended smoke above western Canada.',
   pose:[54,-114,340,.126,.99,-10],light:68,spots:[[54,-114,'Smoke'],[61,-115,'Cloud deck',1],[51,-105,'Prairie haze']]},
 'mosaic':{title:'Coast to coast',region:'Canada mosaic',date:'03 Jun 2025',doy:154,utc:19.48,type:'Smoke',line:'Two satellite passes follow the smoke across Canada.',
   pose:[54,-97,5,1.32,.52,-8],light:88,spots:[[54,-87,'Smoke'],[55,-111,'Western plume'],[46,-78,'Cloud deck',1]]},
 'blacksummer':{title:'Black Summer',region:'Australia',date:'28 Dec – 06 Jan 2020',doy:365,utc:3.5,type:'Smoke',line:'Ten days of Australian mega-fire smoke crossing the Tasman Sea.',
   pose:[-36.5,155.5,24,.34,.90,-8],light:62,spots:[[-36.5,149.8,'NSW pyroCb'],[-38.0,162.0,'Tasman plume'],[-41.5,173.0,'New Zealand']]}
};
// Exact astronomical subsolar coordinates (NOAA / Spencer declination + Equation of Time)
function subsolarLatLon(doy, utcHours){
  const g = (2 * Math.PI / 365) * (doy - 1 + (utcHours - 12) / 24);
  const decl = 0.006918 - 0.399912*Math.cos(g) + 0.070257*Math.sin(g)
             - 0.006758*Math.cos(2*g) + 0.000907*Math.sin(2*g)
             - 0.002697*Math.cos(3*g) + 0.001480*Math.sin(3*g);
  const eot = 229.18 * (0.000075 + 0.001868*Math.cos(g) - 0.032077*Math.sin(g)
            - 0.014615*Math.cos(2*g) - 0.040849*Math.sin(2*g));
  const lat = decl / rad;
  const lon = ((180 - 15 * (utcHours + eot / 60)) % 360 + 540) % 360 - 180;
  return { lat, lon };
}
let realSunOn = false, realSunDoy = 154, realSunUtc = 19.48;
const $=id=>document.getElementById(id);
const rad=Math.PI/180;
const limit=(x,a,b)=>Math.max(a,Math.min(x,b));
const vec=(x=0,y=0,z=0)=>new THREE.Vector3(x,y,z);
const geo=(lat,lon)=>latLonAltToVec3(lat,lon,0,1).normalize();
const landscape=new THREE.Scene(),lensCamera=new THREE.OrthographicCamera(-1,1,1,-1,0,1);
const optics={
  eye:{value:vec()},fw:{value:vec()},right:{value:vec()},up:{value:vec()},sun:{value:vec()},
  lens:{value:new THREE.Vector2()},shift:{value:new THREE.Vector2()},
  nightEast:{value:null},nightSpan:{value:1},
  cityMap:{value:null},cityCentre:{value:new THREE.Vector2()},cityScale:{value:new THREE.Vector2()},
  cityWeight:{value:0},pixelAngle:{value:0},
  localMap:{value:null},localCentre:{value:new THREE.Vector2()},localWeight:{value:0},
  heightMap:{value:null},raised:{value:1},dayMap:{value:null},nightMap:{value:null},reliefMap:{value:null},
  detail:{value:makeBillows()},swath:{value:null},terrain:{value:null},
  magnify:{value:10/6371},fast:{value:0},aerosols:{value:1},clouds:{value:.12},lights:{value:1},smoke:{value:0},realSun:{value:0}
};
const worldMaterial=new THREE.ShaderMaterial({
  uniforms:optics,depthTest:false,depthWrite:false,
  vertexShader:'varying vec2 vUv; void main(){ vUv=uv; gl_Position=vec4(position.xy,0.,1.); }',
  fragmentShader:skyFragment
});
const quad=new THREE.Mesh(new THREE.PlaneGeometry(2,2),worldMaterial);
quad.frustumCulled=false;
landscape.add(quad);
// Elevation is a scalar field in km, separate from the RGB weather map
// and from the surface altitude paired with each DISAMAR observation.
async function worldElevation(source,limitSize){
  let w=1,h=1,data=new Uint8Array(1);
  if(source && window.DecompressionStream){
    try{
      const raw=atob(source.elevation),bytes=new Uint8Array(raw.length);
      for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
      const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
      const heights=new Uint8Array(await new Response(stream).arrayBuffer());
      if(heights.length!==source.width*source.height)throw Error('Incomplete topography');
      const scale=Math.ceil(source.width/limitSize);
      w=Math.floor(source.width/scale);h=Math.floor(source.height/scale);
      if(scale===1)data=heights;
      else{
        data=new Uint8Array(w*h);
        for(let y=0;y<h;y++)for(let x=0;x<w;x++){
          let sum=0;
          for(let j=0;j<scale;j++)for(let i=0;i<scale;i++)sum+=heights[(y*scale+j)*source.width+x*scale+i];
          data[y*w+x]=Math.round(sum/(scale*scale));
        }
      }
    }catch(e){console.warn('Falling back to the smooth globe.',e)}
  }
  const map=new THREE.DataTexture(data,w,h,THREE.RedFormat);
  map.wrapS=THREE.RepeatWrapping;
  map.generateMipmaps=true;
  map.minFilter=THREE.LinearMipmapLinearFilter;
  map.magFilter=THREE.LinearFilter;
  map.needsUpdate=true;
  return map;
}

async function prepareEarth(){
  const loader=new THREE.TextureLoader(),hd=window.earthDetail;
  const maxSize=renderer.capabilities.maxTextureSize;
  const large=hd && maxSize>=hd.width && !(navigator.deviceMemory<=2);
  const urls=window.earthMaps;
  const [height,day,night,relief]=await Promise.all([
    worldElevation(hd,large?maxSize:Math.min(maxSize,4096)),
    large?loader.loadAsync(hd.day).catch(()=>loader.loadAsync(urls[0])):loader.loadAsync(urls[0]),
    prepareNight(loader,urls[1]),loader.loadAsync(urls[2])
  ]);
  for(const map of [day,night,relief]){
    map.wrapS=THREE.RepeatWrapping;
    if(map!==night)map.anisotropy=Math.min(map===day?8:4,renderer.capabilities.getMaxAnisotropy());
  }
  earthMat.uniforms.baseMap.value=day;
  earthMat.uniforms.heights.value=height;
  if(earthMat.uniforms.nightMap)earthMat.uniforms.nightMap.value=night;
  if(earthMat.uniforms.nightEast)earthMat.uniforms.nightEast.value=optics.nightEast.value||night;
  if(earthMat.uniforms.nightSpan)earthMat.uniforms.nightSpan.value=optics.nightSpan.value;
  optics.dayMap.value=day;
  optics.nightMap.value=night;
  optics.reliefMap.value=relief;
  optics.heightMap.value=height;
  if(height.image.width===1){
    $('relief').checked=false;
    $('relief').disabled=true;
    optics.raised.value=0;
  }
  delete window.earthMaps;
  delete window.earthDetail;
}

// Bilinear interpolation of the same south-to-north grid used on the GPU.
function groundKm(lat,lon){
  const {data,width:w,height:h}=optics.heightMap.value.image;
  const u=((lon/360+.5)%1+1)%1*w-.5;
  const v=limit((lat/180+.5)*h-.5,0,h-1);
  const x=Math.floor(u),y=Math.floor(v),a=(x+w)%w,b=(x+1)%w;
  const row=i=>data[i*w+a]*(1-u+x)+data[i*w+b]*(u-x);
  return (row(y)*(1-v+y)+row(Math.min(h-1,y+1))*(v-y))*6.4/255;
}

// Find the front of the terrain under the pointer, including peaks beyond
// the sea-level horizon. This only selects a location for the raw sampler.
function groundPoint(origin,dir){
  const near=-origin.dot(dir),d2=origin.lengthSq()-near*near;
  const scale=optics.raised.value*optics.magnify.value;
  const outer=1+scale*6.4;
  if(near<=0 || d2>outer*outer)return null;
  const span=Math.sqrt(outer*outer-d2),start=near-span;
  const end=d2<1?near-Math.sqrt(1-d2):near+span;
  const p=vec();
  const point=t=>p.copy(origin).addScaledVector(dir,t).normalize();
  if(!scale)return point(end);
  function inside(t){
    const n=point(t);
    const km=groundKm(Math.asin(n.y)/rad,Math.atan2(-n.z,n.x)/rad);
    return d2+(near-t)**2<=(1+scale*km)**2;
  }
  let lo=start;
  for(let j=1;j<=96;j++){
    let hi=start+(end-start)*j/96;
    if(inside(hi)){
      for(let k=0;k<10;k++){
        const m=(hi+lo)/2;
        if(inside(m))hi=m;else lo=m;
      }
      return point(hi);
    }
    lo=hi;
  }
  return d2<=1?point(end):null;
}

let pose, selected, samples=[], sources=[], cinema=true, light=49;
let quick=false;
let animation=null, queued=false, renderTimer, running=false, tourStart=0, tourTime=0;
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)');
const targetCanvas=renderer.domElement;

function cameraBasis(){
  const [lat,lon,heading,alt,tilt,bank]=pose;
  const fov=Math.tan(23*rad), aspect=innerWidth/innerHeight;
  const centre=geo(lat,lon),east=vec(-Math.sin(lon*rad),0,-Math.cos(lon*rad));
  const north=vec().crossVectors(centre,east);
  const travel=north.multiplyScalar(Math.cos(heading*rad)).addScaledVector(east,Math.sin(heading*rad));
  const radius=1+alt, horizon=Math.asin(1/radius);
  const pitch=Math.max(0,horizon-7.5*rad)*tilt*limit((2.1-alt)/1.26,0,1);
  const delta=Math.asin(Math.min(1,radius*Math.sin(pitch)))-pitch;
  const n=centre.clone().multiplyScalar(Math.cos(delta)).addScaledVector(travel,-Math.sin(delta));
  const head=travel.multiplyScalar(Math.cos(delta)).addScaledVector(centre,Math.sin(delta));
  const side=vec().crossVectors(head,n);
  const fw=optics.fw.value.copy(head).multiplyScalar(Math.sin(pitch)).addScaledVector(n,-Math.cos(pitch));
  const up=vec().crossVectors(side,fw);
  const roll=bank*rad*tilt;
  optics.right.value.copy(side).multiplyScalar(Math.cos(roll)).addScaledVector(up,Math.sin(roll));
  optics.up.value.copy(up).multiplyScalar(Math.cos(roll)).addScaledVector(side,-Math.sin(roll));
  optics.eye.value.copy(n).multiplyScalar(radius);
  optics.lens.value.set(fov*aspect,fov);
  optics.shift.value.set(aspect<.92?0:Math.min(.21,.31/aspect),aspect<.92?-.255:0);
  if(realSunOn){
    const ss=subsolarLatLon(realSunDoy, realSunUtc);
    optics.sun.value.copy(geo(ss.lat, ss.lon));
    optics.realSun.value=1;
  } else {
    optics.realSun.value=0;
    // A movable sunrise for exploring shadows, independent of observation time.
    // At global distances the apparent horizon contracts toward the
    // centre of the disc. Give daylight enough travel to light this side.
    const globe=smooth(limit((alt-1.35)/1.15,0,1));
    const angle=horizon+(light-46)*.014+globe*Math.max(0,light-46)*.023;
    const yaw=limit(aspect*.19,.17,.39);
    const tangent=head.multiplyScalar(Math.cos(yaw)).addScaledVector(side,Math.sin(yaw));
    optics.sun.value.copy(tangent).multiplyScalar(Math.sin(angle)).addScaledVector(n,-Math.cos(angle));
  }
}

function drawWorld(preview=false){
  if(!cinema || !pose || !optics.swath.value)return;
  cameraBasis();
  const budget=preview ? 740 : 1920;
  const ratio=Math.min(devicePixelRatio||1,budget/Math.max(innerWidth,innerHeight),1.7);
  const w=Math.max(1,Math.round(innerWidth*ratio)),h=Math.max(1,Math.round(innerHeight*ratio));
  if(targetCanvas.width!==w || targetCanvas.height!==h)renderer.setSize(w,h,false);
  if(sideOn){drawProfile();return}
  if(!preview){requestLand();requestNight()}
  optics.pixelAngle.value=2*optics.lens.value.y/h;
  optics.cityWeight.value=nightView.active?1-smooth(limit((pose[3]-.28)/.28,0,1)):0;
  optics.localWeight.value=closeLand.active?(1-smooth(limit((pose[3]-.28)/.2,0,1))):0;
  quad.material=worldMaterial;
  optics.fast.value=preview?1:0;
  renderer.render(landscape,lensCamera);
  updatePins();
}
function requestWorld(preview=false){
  if(!cinema)return;
  quick=preview;
  clearTimeout(renderTimer);
  if(preview)renderTimer=setTimeout(()=>requestWorld(false),160);
  if(queued||running||animation)return;
  queued=true;
  requestAnimationFrame(()=>{
    queued=false;
    if(!animation&&!running)drawWorld(quick);
  });
}
