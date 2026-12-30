// Bundle entirely offline. The resulting HTML needs neither npm nor a server.
const fs=require('node:fs'),path=require('node:path'),esbuild=require('esbuild');
const template=process.argv[2]==='--template';
const [root,poses,out,font]=template?[null,null,process.argv[3],process.argv[4]]:process.argv.slice(2);
if(!out)throw Error('Usage: node build.cjs ASSET_FOLDER CAMERA_FOLDER OUTPUT.html [SUBSET.woff]');
const read=(file,enc='utf8')=>fs.readFileSync(file,enc);
const scene=file=>read(path.join(root,file),'base64');
let content='__SCENE__';
if(!template){
const frame=JSON.parse(read(path.join(poses,'transform.json')));
const views=JSON.parse(read(path.join(poses,'cameras.json')));
const {rotation:A,origin:O,meters_per_unit:scale}=frame;
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const cams=[55,0,159,35].map((idx,i)=>{
  const {R,C,K,height}=views[idx];
  const pos=A.map(row=>dot(row,C.map((x,k)=>x-O[k]))*scale);
  const dir=A.map(row=>dot(row,R[2]));
  const dist=dot(dir,pos.map((x,k)=>[0,.76,0][k]-x));
  return {name:['正面','反向','俯视','侧面'][i],pos,target:pos.map((x,k)=>x+dir[k]*dist),
    fov:Math.atan(height/(2*K[1][1]))*360/Math.PI};
});
content=JSON.stringify({cams,glb:scene('Garden_Relight_LOD1.glb'),extra:scene('Backdrop.glb'),
  stills:['Light_Left','Light_Right','Golden','Overcast'].map(f=>scene('Previews/'+f+'.png'))});
}
const js=esbuild.buildSync({entryPoints:[path.join(__dirname,'app.js')],bundle:true,
  nodePaths:(process.env.NODE_PATH||'').split(path.delimiter).filter(Boolean),
  format:'iife',platform:'browser',target:'es2020',minify:true,write:false,legalComments:'inline'}).outputFiles[0].text;
const license=read(path.resolve(require.resolve('three'),'../../LICENSE'));
let css='',licenses=license;
if(font){
  css="@font-face{font-family:'Garden SC';src:url(data:font/woff;base64,"+read(font,'base64')+") format('woff');font-display:swap}";
  licenses+='\n'+read(path.join(__dirname,'../FONT-LICENSE.txt'));
}
let html=read(path.join(__dirname,'index.html')).replace('/* FONT */',()=>css)
 .replace('__JS__',()=>js).replace('__SCENE__',()=>content)
 .replace('</body>',()=>'<!--\n'+licenses.replaceAll('--','–')+'\n-->\n</body>');
fs.writeFileSync(out,html);
console.log(out,fs.statSync(out).size,'bytes');
