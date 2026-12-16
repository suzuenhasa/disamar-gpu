const icons={
  cinema:'M3 4h18v16H3zM7 4v16M17 4v16M3 9h4m10 0h4M3 15h4m10 0h4M7 12h10',
  points:'M6 5a1 1 0 1 0-2 0 1 1 0 1 0 2 0M13 5a1 1 0 1 0-2 0 1 1 0 1 0 2 0M20 5a1 1 0 1 0-2 0 1 1 0 1 0 2 0M6 12a1 1 0 1 0-2 0 1 1 0 1 0 2 0M13 12a1 1 0 1 0-2 0 1 1 0 1 0 2 0M20 12a1 1 0 1 0-2 0 1 1 0 1 0 2 0M6 19a1 1 0 1 0-2 0 1 1 0 1 0 2 0M13 19a1 1 0 1 0-2 0 1 1 0 1 0 2 0M20 19a1 1 0 1 0-2 0 1 1 0 1 0 2 0',
  layers:'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  info:'M22 12a10 10 0 1 0-20 0 10 10 0 1 0 20 0M12 11v5m0-9v.6',
  full:'M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5',
  play:'M6 4q0-2 2-1l13 8q1 1 0 2L8 21Q6 22 6 20Z',
  pause:'M5 4h4v16H5zM15 4h4v16h-4z',
  reset:'M3 5v6h6M3.5 10a8.5 8.5 0 1 1 1.4 7',
  plus:'M4 12h16M12 4v16',minus:'M4 12h16',
  close:'M5 5l14 14M5 19L19 5',
  globe:'M22 12a10 10 0 1 0-20 0 10 10 0 1 0 20 0M2 12h20M12 2Q3 12 12 22Q21 12 12 2',
  horizon:'M2 16h20M6 20h12M6 16a6 6 0 0 1 12 0M12 3v3M3 7l2 2m16-2-2 2',
  mouse:'M5 9a7 7 0 1 1 14 0v6a7 7 0 1 1-14 0ZM12 6v4',
  moon:'M21.4 14A9.5 9.5 0 0 1 10 2.6a9.55 9.55 0 1 0 11.4 11.4Z',
  sun:'M17 12a5 5 0 1 0-10 0 5 5 0 1 0 10 0M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2',
  focus:'M3 9V4h5m8 0h5v5M3 15v5h5m8 0h5v-5M15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0',
  eye:'M2 12q10-16 20 0-10 16-20 0M15 12a3 3 0 1 0-6 0 3 3 0 1 0 6 0'
};
const icon=name=>'<svg aria-hidden="true" viewBox="0 0 24 24"><path d="'+icons[name]+'"/></svg>';
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)));
const pressed=(button,on)=>button.setAttribute('aria-pressed',String(on));
let idleNotice;
function message(text){
  $('notice').hidden=false;
  $('notice').textContent=text;
  clearTimeout(idleNotice);
  idleNotice=setTimeout(()=>$('notice').hidden=true,2600);
}
function sheet(id){
  for(const name of ['settings','about','sample'])$(name).hidden=id!==name;
  $('layers').setAttribute('aria-expanded',String(id==='settings'));
  $('info').setAttribute('aria-expanded',String(id==='about'));
  if(id!=='sample'){selected=null;$('position').hidden=true}
}
function clean(value){
  sheet();
  document.body.classList.toggle('clean',value);
  $('show').hidden=!value;
}
$('layers').onclick=()=>sheet($('settings').hidden?'settings':null);
$('info').onclick=()=>sheet($('about').hidden?'about':null);
$('clean').onclick=()=>clean(true);
$('show').onclick=()=>clean(false);
document.querySelectorAll('.dismiss').forEach(b=>b.onclick=()=>sheet());
$('full').hidden=!document.fullscreenEnabled;
$('full').onclick=async()=>{
  try{
    if(document.fullscreenElement)await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  }catch{message('Fullscreen is unavailable in this window.')}
};
function sunlight(value){
  light=limit(value,0,100);
  $('light').value=light;
  $('phase').textContent=light<23?'Night':light<45?'Twilight':light<57?'Golden hour':light<76?'Morning':'Daylight';
}
$('light').oninput=e=>{stopMotion();sheet();sunlight(+e.target.value);requestWorld(true)};
$('day').onclick=()=>moveTo(pose,100,1000);
$('night').onclick=()=>moveTo(pose,0,1000);
for(const [id,name,div,unit] of [['mist','aerosols',100,'%'],['weather','clouds',100,'%'],['stretch','magnify',6371,'×']]){
  const slider=$(id);
  function sync(){
    const value=+slider.value;
    slider.style.setProperty('--val',100*(value-slider.min)/(slider.max-slider.min)+'%');
    slider.previousElementSibling.textContent=value+unit;
    optics[name].value=value/div;
  }
  slider.oninput=()=>{sync();requestWorld(true)};
  sync();
}
$('relief').onchange=()=>{optics.raised.value=$('relief').checked?1:0;requestWorld()};
$('cities').onchange=()=>{optics.lights.value=$('cities').checked?1:0;requestWorld()};
$('markers').onchange=()=>{$('pins').hidden=!$('markers').checked;updatePins()};

// Pick from the raw orbit export. No measurement is inferred from a
// rendered color or from the interpolated atmospheric grids.
function closest(lat,lon,cloud,maxDistance=5,absorbing=false){
  const c=Math.cos(lat*rad);
  let d2=maxDistance*maxDistance, result=null;
  for(const entry of sources){
    const mesh=entry.meshes[cloud?'esa_clouds':'ours_5band'];
    const pos=mesh.geometry.attributes.aGeo.array, met=mesh.geometry.attributes.aMetrics.array;
    for(let i=0;i<pos.length;i+=3){
      const dy=pos[i]-lat;
      if(dy*dy>d2 || (absorbing && (met[i+1]<1 || met[i]<.5)))continue;
      const dlon=Math.abs(pos[i+1]-lon);
      const dx=Math.min(dlon,360-dlon)*c;
      const d=dx*dx+dy*dy;
      if(d<d2){
        d2=d;
        const ground=(!cloud && entry.ground)?entry.ground[i/3]/1000:null;
        result={cloud,ground,lat:pos[i],lon:pos[i+1],km:pos[i+2],value:met[i],index:met[i+1],orbit:entry.meta.orbit,d2};
      }
    }
  }
  return result;
}
function choose(sample){
  stopMotion();
  selected=sample;
  const {cloud,lat,lon,km,value,orbit,land}=sample;
  $('sample-type').textContent=land?'Terrain elevation':cloud?'Cloud top':'Aerosol midpoint';
  $('sample-side').hidden=!!(cloud||land);
  $('reading').textContent=km.toFixed(2)+' km';
  $('measurement').textContent=land?'NASA topography · approximate':cloud?'Cloud fraction '+Math.round(value*100)+'%':airGap(sample);
  const known=sample.ground!=null;
  const ground=known?sample.ground:groundKm(lat,lon);
  $('ground-reading').textContent=land || (!known && $('relief').disabled)?'':
    'Ground elevation '+(known?'':'≈ ')+Math.round(ground*1000).toLocaleString('en-US')+' m';
  $('depth').textContent=cloud||land?'':'Aerosol optical depth '+value.toFixed(2);
  $('site').textContent=Math.abs(lat).toFixed(2)+'°'+(lat<0?'S':'N')+'  '+Math.abs(lon).toFixed(2)+'°'+(lon<0?'W':'E')+(land?'':'  ·  Orbit '+orbit);
  sheet('sample');
  updatePins();
}
function probe(x,y){
  cameraBasis();
  const {fw,eye,right,up,lens,shift}=optics;
  const ray=fw.value.clone()
    .addScaledVector(right.value,(2*x/innerWidth-1-shift.value.x)*lens.value.x)
    .addScaledVector(up.value,(1-2*y/innerHeight-shift.value.y)*lens.value.y).normalize();
  const location=groundPoint(eye.value,ray);
  if(!location)return;
  const lat=Math.asin(location.y)/rad,lon=Math.atan2(-location.z,location.x)/rad;
  const limitDegrees=Math.min(2.3,.42+pose[3]*1.4);
  const a=optics.aerosols.value?closest(lat,lon,false,limitDegrees):null;
  const sample=a || (optics.clouds.value?closest(lat,lon,true,limitDegrees):null);
  if(sample)choose(sample);
  else if(!$('relief').disabled)choose({land:true,lat,lon,km:groundKm(lat,lon)});
  else message('No nearby samples in the visible layers. Try a marker.');
}
function makePins(){
  $('pins').replaceChildren();
  samples=[];
  for(const [lat,lon,name,cloud] of views[activeOrbitId].spots){
    const s=closest(lat,lon,!!cloud,5,!cloud);
    if(!s)continue;
    const btn=document.createElement('button');
    btn.className='pin'+(cloud?' cloud':'');
    const height=airGap(s)||s.km.toFixed(2)+' km above sea level';
    btn.setAttribute('aria-label',name+' at '+height);
    btn.innerHTML='<i></i><span>'+name+' · '+height+icon('plus')+'</span>';
    btn.onclick=()=>choose(s);
    $('pins').appendChild(btn);
    samples.push({...s,btn,n:geo(s.lat,s.lon)});
  }
}
function updatePins(){
  const {eye,fw,up,right,lens,shift,magnify}=optics;
  const taken=[];
  const story=$('story').getBoundingClientRect();
  const foot=document.querySelector('footer').getBoundingClientRect().top;
  const keys=document.querySelector('.viewkeys').getBoundingClientRect();
  const narrow=innerWidth<=700;
  if(running)return;
  if(selected){
    const p=geo(selected.lat,selected.lon).multiplyScalar(1+selected.km*magnify.value*(selected.land?optics.raised.value:1)).sub(eye.value);
    const depth=fw.value.dot(p);
    const x=(p.dot(right.value)/depth/lens.value.x+shift.value.x+1)*.5*innerWidth;
    const y=(1-shift.value.y-p.dot(up.value)/depth/lens.value.y)*.5*innerHeight;
    $('position').hidden=depth<=0;
    $('position').style.transform='translate('+(x-7.5)+'px,'+(y-7.5)+'px)';
  }
  const showCloudPins=optics.clouds.value>=.25 || (optics.clouds.value>0 && !optics.aerosols.value);
  for(const {n,km,btn,cloud} of samples){
    const p=n.clone().multiplyScalar(1+km*magnify.value).sub(eye.value);
    const depth=fw.value.dot(p);
    const x=(p.dot(right.value)/depth/lens.value.x+shift.value.x+1)*.5*innerWidth;
    const y=(1-shift.value.y-p.dot(up.value)/depth/lens.value.y)*.5*innerHeight;
    const nearKeys=y>keys.top-56 && y<keys.bottom+24;
    const labelOffset=limit(x,116,(nearKeys?keys.left:innerWidth)-116)-x;
    btn.style.setProperty('--offset',labelOffset+'px');
    btn.hidden=!(cloud?showCloudPins:optics.aerosols.value)||depth<.01||p.dot(n)>0||
      x<25||x>(nearKeys?keys.left-20:innerWidth-25)||y<76||y>foot-(narrow?82:30)||
      (x<story.right+20 && y<story.bottom+20 && y>story.top-(narrow?77:20))||
      taken.some(([a,b])=>Math.hypot(x-a,y-b)<55 || (Math.abs(y-b)<35&&Math.abs(x-a)<180));
    if(btn.hidden)continue;
    taken.push([x,y]);
    btn.style.transform='translate('+Math.round(x-18)+'px,'+Math.round(y-18)+'px)';
    const mirror=x>(nearKeys?keys.left:innerWidth)-266 && x>innerWidth/2;
    btn.classList.toggle('mirror',mirror);
    // Keep the ring usable if a moving label would cover the controls.
    const left=narrow?x+labelOffset-112:(mirror?x-260:x+30);
    const crowded=left<story.right+5 && (narrow?y+24:y-17)<story.bottom+6;
    btn.classList.toggle('dot-only',crowded);
  }
}
$('visit').onclick=()=>{
  const {lat,lon}=selected;sheet();
  moveTo([lat,lon,pose[2],Math.min(.092,Math.max(.048,pose[3]*.66)),.94,-8],Math.max(light,59));
};

function stopMotion(){
  const active=!!animation||running;
  cancelAnimationFrame(animation);
  animation=null;
  if(running)tourTime=performance.now()-tourStart;
  running=false;
  document.body.classList.remove('touring');
  $('play-text').textContent=tourTime?'Resume flyover':'Play flyover';
  $('tour-icon').innerHTML=icon('play');
  if(active&&pose&&cinema)requestWorld();
}
const interpolate=(a,b,t)=>a.map((v,i)=>v+(b[i]-v)*t);
const smooth=t=>t*t*(3-2*t);
function moveTo(goal,brightness=light,duration=1100){
  stopMotion();sheet();
  const start=pose.slice(),l=light,time=performance.now();
  goal=goal.slice();
  for(const i of [1,2])goal[i]=start[i]+((goal[i]-start[i])%360+540)%360-180;
  function frame(now){
    const t=reduceMotion.matches?1:limit((now-time)/duration,0,1);
    pose=interpolate(start,goal,smooth(t));sunlight(l+(brightness-l)*smooth(t));
    drawWorld(t<1);
    animation=t<1?requestAnimationFrame(frame):null;
  }
  animation=requestAnimationFrame(frame);
}
let path=[];
function tour(){
  if(!pose)return;
  if(running){stopMotion();return}
  stopMotion();sheet();
  if(!tourTime){
    const [lat,lon,heading]=views[activeOrbitId].pose;
    path=[[...pose,light],
      [lat+2,lon-2,heading+26,.22,1,-6,54],
      [lat,lon+4,heading+74,.119,.96,10,68],
      [lat-3,lon+1,heading+116,.37,.84,6,86],
      [lat,lon,heading+160,1.38,.46,-9,76],
      [lat,lon,heading+224,.62,.97,-12,40],
      [lat,lon,heading+298,.31,1,-14,46],
      [...views[activeOrbitId].pose,views[activeOrbitId].light]];
    for(let k=1;k<path.length;k++)for(const i of [1,2]){
      const last=path[k-1][i];
      path[k][i]=last+((path[k][i]-last)%360+540)%360-180;
    }
  }
  tourStart=performance.now()-tourTime;
  running=true;
  $('play-text').textContent='Pause flyover';
  $('tour-icon').innerHTML=icon('pause');
  document.body.classList.add('touring');
  function advance(now){
    const u=limit((now-tourStart)/6200,0,path.length-1);
    const k=Math.min(path.length-2,Math.floor(u)),t=u-k;
    // Cubic interpolation keeps velocity continuous across camera keys.
    const a=path[Math.max(0,k-1)],b=path[k],c=path[k+1],d=path[Math.min(path.length-1,k+2)];
    const values=b.map((v,i)=>v+(c[i]-v)*smooth(t)+.36*t*(1-t)*((c[i]-a[i])*(1-t)-(d[i]-v)*t));
    pose=values.slice(0,6);pose[3]=Math.max(.08,pose[3]);sunlight(values[6]);
    if(u>=path.length-1){
      running=false;tourTime=0;stopMotion();return;
    }
    drawWorld(true);
    animation=requestAnimationFrame(advance);
  }
  animation=requestAnimationFrame(advance);
}
$('tour').onclick=tour;
function resetScene(){
  if(!pose)return;
  tourTime=0;running=false;stopMotion();sheet();
  for(const id of ['mist','weather','stretch']){
    $(id).value=$(id).defaultValue;$(id).oninput();
  }
  for(const id of ['markers','cities','relief']){
    if(!$(id).disabled){$(id).checked=true;$(id).onchange()}
  }
  const view=views[activeOrbitId];
  moveTo(view.pose,view.light);
}
$('reset').onclick=resetScene;
$('global').onclick=()=>{moveTo([pose[0],pose[1],0,innerWidth<innerHeight?Math.min(7,2.85*innerHeight/innerWidth):2.55,0,0],Math.max(82,light))}
$('horizon').onclick=()=>{moveTo([pose[0],pose[1],pose[2],.24,1,-13],48)}
$('near').onclick=()=>moveTo([...pose.slice(0,3),Math.max(.048,pose[3]*.64),pose[4],pose[5]],light,480);
$('far').onclick=()=>moveTo([...pose.slice(0,3),Math.min(7,pose[3]*1.56),pose[4],pose[5]],light,480);

const contacts=new Map();
let startPointer;
function pan(dx,dy,angle){
  if(angle){
    pose[2]-=dx*.28;
    pose[4]=limit(pose[4]+dy*.002,0,1.1);
    return;
  }
  const a=(pose[2]-pose[5]*pose[4])*rad;
  const degrees=limit(pose[3]*70,4,180)/innerHeight;
  pose[0]=limit(pose[0]+(dx*Math.sin(a)+dy*Math.cos(a))*degrees,-86,86);
  pose[1]+=(-dx*Math.cos(a)+dy*Math.sin(a))*degrees/Math.max(.32,Math.cos(pose[0]*rad));
  pose[1]=(pose[1]+540)%360-180;
}
targetCanvas.addEventListener('contextmenu',e=>e.preventDefault());
targetCanvas.addEventListener('pointerdown',e=>{
  if(!cinema)return;
  const menuOpen=!$('settings').hidden||!$('about').hidden||!$('sample').hidden;
  const wasTouring=running;
  stopMotion();sheet();
  targetCanvas.setPointerCapture(e.pointerId);
  contacts.set(e.pointerId,e);
  startPointer=contacts.size===1&&e.button===0&&!menuOpen&&!wasTouring?e:null;
});
targetCanvas.addEventListener('pointermove',e=>{
  const last=contacts.get(e.pointerId);
  if(!cinema||!last)return;
  if(startPointer&&Math.hypot(startPointer.clientX-e.clientX,startPointer.clientY-e.clientY)>5)startPointer=null;
  const dx=e.clientX-last.clientX,dy=e.clientY-last.clientY;
  if(contacts.size===1)pan(dx,dy,e.shiftKey||e.buttons===2);
  else{
    const other=[...contacts.values()].find(p=>p.pointerId!==e.pointerId);
    const separation=p=>Math.max(1,Math.hypot(p.clientX-other.clientX,p.clientY-other.clientY));
    pose[3]=limit(pose[3]*separation(last)/separation(e),.048,7);
    pan(dx/2,dy/2,false);
  }
  contacts.set(e.pointerId,e);requestWorld(true);
});
targetCanvas.addEventListener('pointerup',e=>{
  if(cinema&&startPointer&&e.pointerId===startPointer.pointerId)probe(e.clientX,e.clientY);
  startPointer=null;
});
targetCanvas.addEventListener('lostpointercapture',e=>contacts.delete(e.pointerId));
targetCanvas.addEventListener('wheel',e=>{
  if(!cinema)return;
  e.preventDefault();stopMotion();sheet();
  pose[3]=limit(pose[3]*Math.exp(limit(e.deltaY*(e.deltaMode ? .045 : .0015),-.32,.32)),.048,7);
  requestWorld(true);
},{passive:false});
document.addEventListener('keydown',e=>{
  if(!pose)return;
  if(e.key==='Escape'){
    if(sideOn&&$('about').hidden)showProfile(false);
    clean(false);stopMotion();return;
  }
  if(sideOn)return;
  if(!cinema||e.target.matches('input,select,textarea')||e.ctrlKey||e.metaKey||e.altKey)return;
  if(e.key==='h')clean(!document.body.classList.contains('clean'));
  if(e.key==='Home')resetScene();
  if(e.key==='+'||e.key==='=')$('near').click();
  if(e.key==='-')$('far').click();
  if(e.key.startsWith('Arrow')){
    e.preventDefault();stopMotion();sheet();
    pan(24*((e.key==='ArrowLeft')-(e.key==='ArrowRight')),24*((e.key==='ArrowUp')-(e.key==='ArrowDown')),e.shiftKey);
    requestWorld(true);
  }
});
function openLandscape(key,entries){
  const view=views[key];
  sources=entries;
  pose=view.pose.slice();
  sunlight(view.light);
  $('place').textContent=view.title;
  $('description').textContent=view.line;
  $('stamp').textContent=view.date;
  $('record').textContent=key==='mosaic'?'Orbits 39588 + 39589':(key==='blacksummer'?'40 Orbits · 10 Days':'Orbit '+key);
  $('particles').textContent=view.type;
  document.querySelectorAll('[data-orbit]').forEach(b=>pressed(b,b.dataset.orbit===key));
  optics.swath.value?.dispose();
  optics.swath.value=atmosphereField(entries);
  optics.smoke.value=key==='40181'?0:1;
  makePins();
  if(sideOn)buildProfile();
  drawWorld();
}
let busy=false;
async function switchOrbit(id){
  if(busy||!pose)return;
  if(id===activeOrbitId){
    if(sideOn){buildProfile();drawWorld()}
    else if(cinema)resetScene();
    else flyToPreset(CAMERA_PRESETS[id][0]);
    return;
  }
  busy=true;
  running=false;tourTime=0;stopMotion();sheet();
  try{await loadOrbit(id)}
  catch(err){
    $('loading').style.display='none';message(err.message);
    console.error(err);
  }finally{busy=false}
}
document.querySelectorAll('[data-orbit]').forEach(b=>b.onclick=()=>switchOrbit(b.dataset.orbit));

let scienceFrame=0, prevTime=0, coastlineReady=false, scienceOrbit=null;
function requestPoints(){
  if(!cinema&&!scienceFrame)scienceFrame=requestAnimationFrame(renderPoints);
}
controls.addEventListener('change',requestPoints);
for(const evt of ['input','change','click'])$('science').addEventListener(evt,requestPoints);
function resize(){
  if(cinema){requestWorld();return}
  camera.aspect=innerWidth/innerHeight;
  camera.updateProjectionMatrix();
  const ratio=Math.min(devicePixelRatio,1.65,2200/Math.max(innerWidth,innerHeight));
  renderer.setSize(Math.round(innerWidth*ratio),Math.round(innerHeight*ratio),false);
  requestPoints();
}
function renderPoints(now){
  scienceFrame=0;
  if(cinema)return;
  if(flyAnim){
    flyAnim.t+=Math.min(.18,(now-prevTime)*.001);
    const u=Math.min(1,flyAnim.t/flyAnim.dur);
    camera.position.lerpVectors(flyAnim.startPos,flyAnim.endPos,smooth(u));
    controls.target.lerpVectors(flyAnim.startLook,flyAnim.endLook,smooth(u));
    if(u===1)flyAnim=null;
  }
  prevTime=now;
  controls.update();
  renderer.render(scene,camera);
  if(flyAnim)requestPoints();
}
function mode(isCinema){
  if(sideOn)showProfile(false);
  if(cinema===isCinema||!pose)return;
  stopMotion();clean(false);
  cinema=isCinema;
  contacts.clear();
  controls.enabled=!cinema;
  $('science').hidden=cinema;
  $('experience').hidden=!cinema;
  $('layers').hidden=!cinema;
  pressed($('cinema'),cinema);
  pressed($('pinpoint'),!cinema);
  cancelAnimationFrame(scienceFrame);scienceFrame=0;
  resize();
  if(!cinema){
    if(!coastlineReady){
      coastlineReady=true;
      loadCoastlines().then(requestPoints).catch(()=>{coastlineReady=false;message('Coastlines could not be loaded.')});
    }
    if(scienceOrbit!==activeOrbitId){
      scienceOrbit=activeOrbitId;
      const view=CAMERA_PRESETS[activeOrbitId][0];
      camera.position.copy(geo(view.lat,view.lon)).multiplyScalar(view.dist);
      controls.target.copy(geo(view.tLat,view.tLon)).multiplyScalar(EARTH_R*.32);
      flyAnim=null;
    }
    prevTime=performance.now();
    requestPoints();
  }
}
$('cinema').onclick=()=>mode(true);
$('pinpoint').onclick=()=>mode(false);
window.addEventListener('resize',resize);
targetCanvas.setAttribute('aria-label','Orbit view. Drag to turn the globe. Scroll to zoom. Tap to sample.');
targetCanvas.tabIndex=0;
targetCanvas.addEventListener('webglcontextlost',e=>{e.preventDefault();message('Waiting for graphics to recover…')});
targetCanvas.addEventListener('webglcontextrestored',()=>location.reload());
prepareEarth().then(()=>loadOrbit('40181')).catch(error=>{
  document.body.classList.add('failed');
  $('loading-msg').textContent=error.message;
  document.querySelector('.spinner').hidden=true;
  console.error(error);
});
