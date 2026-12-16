// NASA Black Marble. Keep one global texture and one movable close-up.
// Coordinates on disk start in the northwest. Texture v increases northward.
const nightView={ready:false,active:null,target:null,busy:false};
const nightPackets=new Map();
function loadNightGrid(packet){
  nightPackets.set(packet.key||'world',packet);
  if(nightPackets.size>6)nightPackets.delete(nightPackets.keys().next().value);
}
async function nightPacket(key){
  if(!nightPackets.has(key)){
    await new Promise((resolve,reject)=>{
      const el=document.createElement('script');
      el.src='globe/lights/'+key+'.js';
      el.onload=()=>{el.remove();resolve()};
      el.onerror=()=>{el.remove();reject(Error('Missing night grid '+key))};
      document.head.appendChild(el);
    });
  }
  return nightPackets.get(key);
}
async function nightWorld(){
  const world=await nightPacket('world');
  nightPackets.delete('world');
  return world;
}
function nightWindow(lat,lon){
  // Snap to 6° steps so small camera movements reuse the same texture.
  const x=Math.round((lon+180)/6)*1440-2880;
  const y=limit(Math.round((90-lat)/6)*1440-2160,0,43200-4320);
  const tiles=[];
  for(let j=Math.floor(y/7200);j*7200<y+4320;j++){
    for(let i=Math.floor(x/7200);i*7200<x+5760;i++){
      tiles.push({id:((i%12+12)%12)+'-'+j,dx:i*7200-x,dy:j*7200-y});
    }
  }
  return {key:x+','+y,w:5760,h:4320,lon:(x+2880)/240-180,lat:90-(y+2160)/240,tiles};
}

// Each code holds a brightness level and a run of dark cells. Long gaps
// spill into first a byte and then a 32-bit stream. Decode only the part of
// each tile in the window, without building a full 86400 x 43200 texture.
async function addNightCells(out,w,h,scale,packet,dx=0,dy=0){
  const {data,count,runs}=packet;
  if(!count)return;
  const raw=atob(data),packed=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)packed[i]=raw.charCodeAt(i);
  const stream=new Blob([packed]).stream().pipeThrough(new DecompressionStream('deflate'));
  const buf=await new Response(stream).arrayBuffer();
  const codes=new Uint8Array(buf),long=new DataView(buf);
  let run=count,extra=count+runs,at=-1;
  for(let i=0;i<count;i++){
    const code=codes[i],gap=code&15;
    at+=1+gap;
    if(gap===15){
      const n=codes[run++];at+=n;
      if(n===255){at+=long.getUint32(extra,true);extra+=4}
    }
    const x=Math.floor((at%packet.w+dx)/scale);
    const y=Math.floor((Math.floor(at/packet.w)+dy)/scale);
    if(x<0||x>=w||y<0||y>=h)continue;
    const dest=(h-1-y)*w+x;
    out[dest]=Math.max(out[dest],(code>>4)*17);
  }
  if(at>=packet.w*packet.h||run!==count+runs||extra!==buf.byteLength)throw Error('Bad night grid');
}
function nightTexture(data,w,h){
  const map=new THREE.DataTexture(data,w,h,THREE.RedFormat);
  map.generateMipmaps=true;
  map.minFilter=THREE.LinearMipmapLinearFilter;
  map.magFilter=THREE.LinearFilter;
  map.needsUpdate=true;
  return map;
}
function nightScale(w,h){
  const max=renderer.capabilities.maxTextureSize;
  const budget=navigator.deviceMemory<=2?4096:max;
  return Math.ceil(Math.max(w,h)/Math.min(max,budget));
}
async function prepareNight(loader,fallback){
  try{
    if(!window.DecompressionStream)throw Error('Inflate unavailable');
    const grid=await nightWorld();
    // Two hemispheres keep the original 3 km grid on 8192-limited GPUs.
    // Pad each longitude edge for linear filtering across the seam.
    const pad=12;
    const scale=nightScale(grid.w/2+2*pad,grid.h);
    const w=Math.ceil(grid.w/2/scale),h=Math.ceil(grid.h/scale);
    const cells=new Uint8Array(2*w*h);
    await addNightCells(cells,2*w,h,scale,grid);
    function hemisphere(i){
      const stride=w+2*pad;
      const pixels=new Uint8Array(stride*h);
      for(let y=0;y<h;y++){
        const base=(2*y+i)*w,other=(2*y+1-i)*w;
        pixels.set(cells.subarray(other+w-pad,other+w),y*stride);
        pixels.set(cells.subarray(base,base+w),y*stride+pad);
        pixels.set(cells.subarray(other,other+pad),y*stride+pad+w);
      }
      return nightTexture(pixels,stride,h);
    }
    optics.nightEast.value=hemisphere(1);
    optics.nightSpan.value=w/(w+2*pad);
    nightView.ready=true;
    return hemisphere(0);
  }catch(e){
    console.warn('Using fallback night lights.',e);
    return loader.loadAsync(fallback);
  }
}
function requestNight(){
  if(!nightView.ready||!optics.lights.value||pose[3]>.56||(!realSunOn&&light>62)){
    nightView.target=null;
    return;
  }
  const next=nightWindow(pose[0],pose[1]);
  if(nightView.target?.key===next?.key)return;
  nightView.target=next;
  if(next&&!nightView.busy&&next.key!==nightView.active)refreshNight(next);
}
async function refreshNight(target){
  nightView.busy=true;
  try{
    const scale=nightScale(target.w,target.h);
    const w=Math.ceil(target.w/scale),h=Math.ceil(target.h/scale);
    const cells=new Uint8Array(w*h);
    for(const tile of target.tiles){
      const grid=tile.grid||await nightPacket(tile.id);
      if(target!==nightView.target)return;
      await addNightCells(cells,w,h,scale,grid,tile.dx,tile.dy);
    }
    if(target!==nightView.target)return;
    optics.cityMap.value?.dispose();
    optics.cityMap.value=nightTexture(cells,w,h);
    optics.cityCentre.value.set(.5+target.lon/360,.5+target.lat/180);
    optics.cityScale.value.set(86400/target.w,43200/target.h);
    nightView.active=target.key;
    if(cinema&&!sideOn&&!running&&!animation)requestWorld();
  }catch(e){
    console.warn('Using global night lights.',e);
  }finally{
    nightView.busy=false;
    const next=nightView.target;
    if(next&&target!==next&&next.key!==nightView.active)refreshNight(next);
  }
}
