import * as T from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const el=id=>document.getElementById(id), data=JSON.parse(el('sceneData').textContent);
el('sceneData').remove();
const view=el('view'), stage=el('stage'), bg=el('background'), shadows=el('shadows');
const looks=[[-82,40,3.7,5450,1.18,0],[82,40,3.7,5450,1.18,0],
  [-79,23,4.9,3350,.74,0],[0,51,0,6700,3.02,0]];
const specs=[
  ['azimuth','方位角',-180,180,1,'°'],['altitude','高度角',3,89,1,'°'],
  ['power','阳光强度',0,8,.05,''],['temperature','色温',2400,8500,50,' K'],
  ['ambient','环境光',0,5,.05,''],['ev','曝光',-2,2,.05,' EV']];
const vals=[],slides=[],outputs=[],presets=Array.from(document.querySelectorAll('[data-look]'));
const V=(...a)=>new T.Vector3(...a), rad=x=>T.MathUtils.degToRad(x), clamp=T.MathUtils.clamp;
let renderer,controls,model,extra,sun,sky,loading=true,orbit=false,mode3D=true,currentLook=0;
let aim=V(0,data.scene?0:.72,0),pivot=aim.clone(),from=V(0,0,1);
let radius=1,custom=false,matching=true,views=data.cams;
const pageTitle=(data.title||'Garden').slice(0,28);
el('brand').textContent=pageTitle;
document.title=pageTitle+' · 重打光';
if(data.scene)el('loading').lastElementChild.textContent='正在载入模型…';
let warning,framePending=false,angleStart=null,points=new Map(),baseDistance=1,baseZoom=1;
const camera=new T.PerspectiveCamera(49,1,.016,100), scene=new T.Scene();
const manager=new T.LoadingManager();
manager.setURLModifier(url=>{
  if(url.startsWith('blob:')||url.startsWith('data:'))return url;
  throw Error('Only embedded resources are allowed');
});
const loader=new GLTFLoader(manager);
const decode=text=>{
  if(Array.isArray(text)) {
    const size=text.reduce((v,q)=>v+q.length*3/4-(q.endsWith('==')?2:q.endsWith('=')?1:0),0);
    const bytes=new Uint8Array(size);
    let offset=0;
    for(const part of text){
      const b=atob(part);
      for(let i=0;i<b.length;i++)bytes[offset++]=b.charCodeAt(i);
    }
    return bytes.buffer;
  }
  const b=atob(text),a=new Uint8Array(b.length);
  for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);
  return a.buffer;
};
function notify(s,delay=3400) {
  const box=el('message');box.hidden=false;box.textContent=s;
  clearTimeout(warning);warning=setTimeout(()=>box.hidden=true,delay);
}
function active(button,value) {
  button.classList.toggle('active',value);
  button.setAttribute('aria-pressed',String(value));
}
function sync(preset=-1) {
  presets.forEach((b,i)=>active(b,i===preset));
  specs.forEach(([key,label,min,max,step,suffix],i)=>{
    slides[i].value=vals[i];
    vals[i]=+slides[i].value;
    slides[i].style.setProperty('--t',100*(vals[i]-min)/(max-min)+'%');
    outputs[i].textContent=(step<1?vals[i].toFixed(2):vals[i])+suffix;
  });
  if(mode3D)draw();
}
function applyLook(i) {
  currentLook=i;
  vals.splice(0,6,...looks[i]);
  sync(i);
  if(!mode3D && data.stills)el('still').src='data:image/png;base64,'+data.stills[i];
}
specs.forEach(([key,title,min,max,step],i)=>{
  const label=document.createElement('label'),row=document.createElement('span');
  const out=document.createElement('output'),input=document.createElement('input');
  label.className='param';row.className='row';row.textContent=title;out.htmlFor=key;
  input.type='range';Object.assign(input,{min,max,step,id:key});input.setAttribute('aria-label',title);
  input.oninput=()=>{
    vals[i]=+input.value;
    if(!vals[2] && [0,1,3].includes(i))vals[2]=3.5;
    sync();
  };
  row.appendChild(out);label.append(row,input);el('sliders').append(label);
  slides.push(input);outputs.push(out);
});
presets.forEach((b,i)=>b.onclick=()=>applyLook(i));
function kelvin(k) {
  // Linear RGB samples for an artist's white balance control.
  const colors=[[2400,1,.29,.060],[3350,1,.53,.23],[4500,1,.74,.5],
                [5450,1,.89,.75],[6500,1,1,1],[8500,.71,.84,1]];
  let j=1;
  while(j<colors.length-1 && k>colors[j][0])j++;
  const a=colors[j-1],b=colors[j];
  const c=q=>new T.Color(q[1],q[2],q[3]);
  return c(a).lerp(c(b),(k-a[0])/(b[0]-a[0]));
}
function draw() {
  if(framePending||!renderer||!mode3D||!sun)return;
  framePending=true;
  requestAnimationFrame(()=>{framePending=false;render()});
}
function render() {
  if(!renderer||!mode3D||!sun)return;
  const [az,h,power,temp,ambient,ev]=vals;
  const gain=2**ev;
  const l=from.clone().applyAxisAngle(V(0,1,0),rad(az)).multiplyScalar(Math.cos(rad(h)));
  l.y=Math.sin(rad(h));
  sun.position.copy(pivot).addScaledVector(l,radius*17);
  sun.target.position.copy(pivot);
  sun.color.copy(kelvin(temp));sun.intensity=power*gain;
  sky.intensity=ambient*gain;
  sky.color.setRGB(.86,.93,1.0);
  sky.groundColor.setRGB(.56,.52,.43);
  sun.castShadow=shadows.checked && power>0;
  if(extra)extra.visible=bg.checked && matching;
  scene.background=new T.Color(.45,.60,.7).multiplyScalar(ambient*gain*.34+.1);
  renderer.render(scene,camera);
}
function resize() {
  if(!renderer||!mode3D)return;
  const w=stage.clientWidth,h=stage.clientHeight;
  if(!w||!h)return;
  renderer.setSize(w,h,false);
  camera.aspect=w/h;
  camera.fov=T.MathUtils.radToDeg(2*Math.atan(Math.tan(rad(camera.userData.lens||48)/2)*
             clamp(Math.sqrt(1.54/camera.aspect),1,1.38)));
  camera.updateProjectionMatrix();draw();
}
function pickView(i) {
  if(!controls||!mode3D)return;
  const c=views[i];
  if(custom) {
    camera.position.copy(pivot).addScaledVector(V(.35,.42,1).normalize(),radius*2.25);
    controls.target.copy(pivot);camera.userData.lens=50;
    from=V(.35,0,1).normalize();
  } else {
    camera.position.set(...c.pos);
    controls.target.set(...c.target);
    camera.userData.lens=c.fov;
    if(i===0)from=V(c.pos[0]-c.target[0],0,c.pos[2]-c.target[2]).normalize();
  }
  camera.zoom=1;camera.up.set(0,1,0);
  camera.near=radius*.012;camera.far=radius*100;
  controls.minDistance=radius*.35;controls.maxDistance=radius*(custom?8:4.9);
  controls.maxPolarAngle=Math.PI*(custom?.98:.595);
  controls.update();resize();
  Array.from(el('cams').children).forEach((b,j)=>active(b,i===j));
}
function navigation(useCamera) {
  orbit=useCamera;
  if(controls)controls.enabled=orbit;
  active(el('lightMode'),!orbit);active(el('cameraMode'),orbit);
  el('hint').textContent=orbit?'拖动旋转视角，滚轮或双指缩放':'左右拖动改变光向，上下拖动调整高度';
}
function reset() {
  bg.checked=shadows.checked=true;
  applyLook(0);pickView(0);navigation(false);
}
function pointers() {
  view.addEventListener('pointerdown',e=>{
    if(orbit||!mode3D||loading)return;
    view.setPointerCapture(e.pointerId);
    points.set(e.pointerId,[e.clientX,e.clientY]);
    if(points.size===1)angleStart=[e.clientX,e.clientY,vals[0],vals[1]];
    else if(points.size===2){
      const [a,b]=[...points.values()];
      baseZoom=camera.zoom;baseDistance=Math.max(2,Math.hypot(a[0]-b[0],a[1]-b[1]));
      angleStart=null;
    }
  });
  view.addEventListener('pointermove',e=>{
    if(orbit||!points.has(e.pointerId))return;
    points.set(e.pointerId,[e.clientX,e.clientY]);
    if(angleStart){
      const [x,y,az,h]=angleStart;
      vals[0]=Math.round(((az+(e.clientX-x)/view.clientWidth*340+540)%360+360)%360-180);
      vals[1]=clamp(Math.round(h-(e.clientY-y)/view.clientHeight*120),3,89);
      if(!vals[2])vals[2]=3.5;
      sync();
    }else if(points.size===2){
      const [a,b]=[...points.values()];
      camera.zoom=clamp(baseZoom*Math.hypot(a[0]-b[0],a[1]-b[1])/baseDistance,.61,4.5);
      camera.updateProjectionMatrix();draw();
    }
  });
  for(const t of ['pointerup','pointercancel','lostpointercapture'])
    view.addEventListener(t,e=>{points.delete(e.pointerId);angleStart=null});
  view.addEventListener('wheel',e=>{
    if(orbit)return;
    e.preventDefault();
    camera.zoom=clamp(camera.zoom*Math.exp(-.001*e.deltaY),.61,4.5);
    camera.updateProjectionMatrix();draw();
  },{passive:false});
}
function tune(root,background=false) {
  root.traverse(o=>{
    if(!o.isMesh)return;
    o.frustumCulled=true;o.castShadow=o.receiveShadow=!background;
    if(background)o.material=new T.MeshLambertMaterial({map:o.material.map,side:T.FrontSide});
    for(const m of Array.isArray(o.material)?o.material:[o.material]){
      if(m.map)m.map.anisotropy=Math.min(4,renderer.capabilities.getMaxAnisotropy());
      if(!background)m.shadowSide=T.DoubleSide;
    }
  });
}
function placeLight() {
  const c=sun.shadow.camera,r=radius;
  c.left=c.bottom=-r*4.15;c.right=c.top=r*4.15;
  c.near=(data.scene?14.25:.02)*r;c.far=36*r;c.updateProjectionMatrix();
  sun.shadow.normalBias=.004*r;sun.shadow.bias=-.00006;
}
function stats() {
  let tri=0;
  model.traverse(o=>{if(o.isMesh)tri+=(o.geometry.index||o.geometry.attributes.position).count/3});
  el('status').textContent='本地实时渲染 · '+Math.round(tri).toLocaleString('en-US')+' 个三角面';
}
function clearObject(root) {
  root.traverse(o=>{
    if(o.geometry)o.geometry.dispose();
    if(!o.material)return;
    for(const m of Array.isArray(o.material)?o.material:[o.material]){
      for(const v of Object.values(m))if(v && v.isTexture)v.dispose();
      m.dispose();
    }
  });
}
async function openModel(file) {
  if(!file||loading||!mode3D)return;
  loading=true;
  try {
    if(file.size>450*1024*1024)throw Error('请使用小于 450 MB 的自包含 GLB。');
    const raw=await file.arrayBuffer();
    const bytes=new DataView(raw);
    if(bytes.getUint32(0,true)!==0x46546c67)throw Error('需要 GLB 文件。');
    const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(raw,20,bytes.getUint32(12,true))));
    if([...(doc.buffers||[]),...(doc.images||[])].some(q=>q.uri&&!q.uri.startsWith('data:')))
      throw Error('请先把材质和网格打包到同一个 GLB 文件。');
    if(doc.materials?.some(m=>m.extensions?.KHR_materials_unlit))
      throw Error('这是原貌版材质。请打开文件名含 Relight 的打光版。');
    const root=(await loader.parseAsync(raw,'')).scene;
    const box=new T.Box3().setFromObject(root);
    const r=box.getSize(V()).length()/2;
    if(!(r>0&&isFinite(r)))throw Error('没有可显示的网格。');
    const garden=doc.asset.extras?.assumed_table_height_m===.75 && doc.nodes?.some(n=>n.name==='Table');
    const imported=doc.asset.extras?.views;
    const valid=Array.isArray(imported)&&imported.length===4&&imported.every(c=>
      c?.pos?.length===3&&c?.target?.length===3&&[...c.pos,...c.target,c.fov].every(Number.isFinite)
      &&c.fov>1&&c.fov<175);
    matching=garden && !data.scene;
    views=valid?imported:data.cams;
    custom=!valid && !matching;
    tune(root);
    scene.remove(model);
    clearObject(model);
    model=root;scene.add(model);
    radius=custom?r:1;pivot=custom?box.getCenter(V()):(valid?V():aim.clone());
    const title=typeof doc.asset.extras?.title==='string'?doc.asset.extras.title.slice(0,24):
                (garden?'Garden':file.name.split('.')[0].slice(0,20));
    el('brand').textContent=title;document.title=title+' · 重打光';
    makeCameras();
    el('bglabel').hidden=!matching;
    el('cams').hidden=custom;
    el('note').textContent=!matching?'显示本机 GLB。重置恢复初始视角，重新打开页面可返回内置模型。':originalNote;
    placeLight();pickView(0);stats();draw();notify('已载入 '+file.name);
  }catch(e){notify(e.message.length>90?'无法打开此文件，请使用自包含的 PBR 网格 GLB。':e.message,5500)}
  finally{loading=false}
}
if(data.count)el('note').textContent='本页来自 '+data.count+' 张照片的快速重建。光照和材质均为估计，关闭远景可查看网格缺口。';
const originalNote=el('note').textContent;
function fallback(e) {
  console.warn('Using still renders',e);
  mode3D=false;
  view.hidden=el('loading').hidden=el('mode').hidden=el('cams').hidden=el('hint').hidden=true;
  if(!data.stills){
    el('status').textContent='需要 WebGL 2';
    el('loading').hidden=false;
    el('loading').textContent='请在桌面浏览器启用图形加速，或在 Blender 中打开同目录的 relight.glb。';
    for(const q of document.querySelectorAll('button,input'))q.disabled=true;
    return;
  }
  el('still').hidden=false;
  for(const q of [el('openFile'),shadows,bg,...slides])q.disabled=true;
  el('status').textContent='预览模式 · Blender 渲染图';
  el('note').textContent='实时渲染需要 WebGL 2。当前可切换四张预渲染图。在桌面浏览器启用图形加速后重新打开。';
  applyLook(0);
}
function makeCameras(){
  el('cams').replaceChildren();
  views.forEach((c,i)=>{
    const b=document.createElement('button');b.textContent=String(c.name).slice(0,6);
    b.onclick=()=>pickView(i);el('cams').append(b);
  });
}
async function init(){
  const gl=view.getContext('webgl2',{antialias:true,alpha:false,preserveDrawingBuffer:true});
  if(!gl)throw Error('WebGL 2 unavailable');
  renderer=new T.WebGLRenderer({canvas:view,context:gl,antialias:true,preserveDrawingBuffer:true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.75));
  renderer.outputColorSpace=T.SRGBColorSpace;
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=T.PCFSoftShadowMap;
  sun=new T.DirectionalLight(0xffffff,3.6);
  const size=Math.min(renderer.capabilities.maxTextureSize,2048);
  sun.shadow.mapSize.set(size,size);
  sky=new T.HemisphereLight(0xe4f0ff,0xb7aa98,1.1);
  scene.add(sky,sun,sun.target);
  placeLight();
  const [garden,back]=await Promise.all([data.glb,data.extra].map(x=>loader.parseAsync(decode(x),'')));
  delete data.glb;delete data.extra;
  model=garden.scene;extra=back.scene;
  tune(model);tune(extra,true);scene.add(model,extra);
  controls=new OrbitControls(camera,view);
  controls.enableDamping=false;controls.screenSpacePanning=true;
  controls.addEventListener('change',draw);
  makeCameras();
  el('lightMode').onclick=()=>navigation(false);
  el('cameraMode').onclick=()=>navigation(true);
  shadows.onchange=bg.onchange=draw;
  pointers();
  view.addEventListener('webglcontextlost',e=>{e.preventDefault();fallback('Context lost')});
  reset();stats();render();
  el('loading').hidden=true;
  new ResizeObserver(resize).observe(stage);
}
el('export').onclick=()=>{
  const a=document.createElement('a');
  try{
    if(mode3D){render();a.href=view.toDataURL('image/png')}
    else a.href=el('still').src;
    a.download=pageTitle+'_az'+Math.round(vals[0])+'deg-'+vals[3]+'K.png';a.click();
  }catch(e){notify('保存失败，请尝试在桌面浏览器中打开。')}
};
el('openFile').onclick=()=>el('picker').click();
el('picker').onchange=e=>{openModel(e.target.files[0]);e.target.value=''};
el('reset').onclick=()=>{if(mode3D)reset();else applyLook(0)};
el('full').onclick=async()=>{
  try{if(document.fullscreenElement)await document.exitFullscreen();else await stage.requestFullscreen()}
  catch(e){notify('当前浏览器不支持全屏。')}
};
document.addEventListener('keydown',e=>{
  if(e.target.matches('input')||e.ctrlKey||e.metaKey||e.altKey)return;
  if('1234'.includes(e.key))applyLook(+e.key-1);
  if(e.key.toLowerCase()==='r')el('reset').click();
});
applyLook(0);
init().catch(fallback).finally(()=>loading=false);
