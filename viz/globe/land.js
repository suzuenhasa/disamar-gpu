// The native map would require more than 900 MB as a single RGBA texture.
// Keep one 30° window on the GPU. Its RGB channels are the land colour and
// alpha contains finer elevation for shading. World geometry stays stable
// across window changes, with the same height grid used for picking.
const tileCache=new Map();
function earthTile(key,colour,height){
  tileCache.set(key,[colour,height]);
  if(tileCache.size>4)tileCache.delete(tileCache.keys().next().value);
}

async function readTile(key){
  if(!tileCache.has(key)){
    // Script packets also work when the viewer is opened directly from disk.
    const script=document.createElement('script');
    script.src='globe/tiles/'+key+'.js';
    try{
      await new Promise((resolve,reject)=>{
        script.onload=resolve;
        script.onerror=()=>reject(Error('Missing Earth tile '+key));
        document.head.appendChild(script);
      });
    }finally{script.remove()}
  }
  return tileCache.get(key);
}
async function unpackRegion(encoded,x,y,w,h){
  const raw=atob(encoded),bytes=new Uint8Array(raw.length);
  for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
  return createImageBitmap(new Blob([bytes],{type:'image/jpeg'}),x,y,w,h);
}

const closeLand={target:null,active:null,busy:false,timer:0};
function requestLand(){
  const zoom=pose[3]<.48 && optics.heightMap.value.image.width>4096 && window.createImageBitmap;
  if(!zoom){closeLand.target=null;return}
  // 60 pixels per degree. Wrap across the date line and clamp at the poles.
  const x=Math.round((pose[1]+180)/10)*600-900;
  const y=limit(Math.round((90-pose[0])/10)*600-900,0,9000);
  const key=x+','+y;
  if(closeLand.target?.key===key)return;
  closeLand.target={x,y,key};
  clearTimeout(closeLand.timer);
  if(closeLand.active!==key)closeLand.timer=setTimeout(prepareLand,120);
}

async function prepareLand(){
  const target=closeLand.target;
  if(closeLand.busy||!target||target.key===closeLand.active)return;
  closeLand.busy=true;
  try{
    const {x,y,key}=target;
    const canvas=document.createElement('canvas');
    const size=canvas.width=canvas.height=1800;
    const ctx=canvas.getContext('2d',{willReadFrequently:true});
    const pieces=[];
    for(let v=y;v<y+size;v+=3600-v%3600){
      for(let u=x;u<x+size;u+=3600-(u+21600)%3600){
        const col=(u+21600)%21600;
        const id=Math.floor(col/3600)+'-'+Math.floor(v/3600);
        const pack=await readTile(id);
        if(closeLand.target!==target)return;
        pieces.push({pack,u,v,x0:col%3600,y0:v%3600});
      }
    }
    let pixels;
    for(let channel=0;channel<2;channel++){
      for(const {pack,u,v,x0,y0} of pieces){
        const w=Math.min(3600-x0,x+size-u),h=Math.min(3600-y0,y+size-v);
        const crop=await unpackRegion(pack[channel],x0,y0,w,h);
        ctx.drawImage(crop,u-x,v-y);
        crop.close();
        if(closeLand.target!==target)return;
      }
      const rgba=ctx.getImageData(0,0,size,size).data;
      if(!channel)pixels=new Uint8Array(rgba.buffer);
      else for(let i=0;i<rgba.length;i+=4)pixels[i+3]=rgba[i];
    }
    const map=new THREE.DataTexture(pixels,size,size);
    map.generateMipmaps=true;
    map.minFilter=THREE.LinearMipmapLinearFilter;
    map.magFilter=THREE.LinearFilter;
    map.needsUpdate=true;
    optics.localMap.value?.dispose();
    optics.localMap.value=map;
    optics.localCentre.value.set((x+900)/21600,1-(y+900)/10800);
    closeLand.active=key;
    if(cinema&&!sideOn&&!running&&!animation)requestWorld();
  }catch(error){
    console.warn('Using the global land map.',error);
  }finally{
    closeLand.busy=false;
    if(closeLand.target!==target)prepareLand();
  }
}
