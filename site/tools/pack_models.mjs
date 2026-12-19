import {NodeIO,Logger} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {dedup,prune,weld,simplify,resample,meshopt,textureCompress} from '@gltf-transform/functions';
import {MeshoptEncoder,MeshoptDecoder,MeshoptSimplifier} from 'meshoptimizer';
import sharp from 'sharp'; import fs from 'fs'; import path from 'path';
await Promise.all([MeshoptEncoder.ready,MeshoptDecoder.ready,MeshoptSimplifier.ready]);
const io=new NodeIO().setLogger(new Logger(Logger.Verbosity.ERROR)).registerExtensions(ALL_EXTENSIONS).registerDependencies({'meshopt.encoder':MeshoptEncoder,'meshopt.decoder':MeshoptDecoder});
const R='C:/Users/utopi/Pipelines-Plugin-main/room-3d/', out=R+'site/models/';
fs.mkdirSync(out+'characters',{recursive:true}); fs.mkdirSync(out+'props',{recursive:true});
const tris=d=>d.getRoot().listMeshes().reduce((s,m)=>s+m.listPrimitives().reduce((t,p)=>t+(p.getIndices()||p.getAttribute('POSITION')).getCount()/3,0),0);
const jobs=[];
for(const f of fs.readdirSync('../raw')) jobs.push(['../raw/'+f, out+(f=='rifle.glb'?'props/':'characters/')+f, f=='rifle.glb'?60000:1e9, f=='rifle.glb'?1024:2048]);
const skip=new Set(['pine_tree','feast','floor_candelabra','plate_armour','throne_chair']);
for(const d of ['blender/sets/props/','blender/assets/props/']) for(const f of fs.readdirSync(R+d)){ if(!f.endsWith('.glb'))continue; const n=f.slice(0,-4); if(skip.has(n))continue; jobs.push([R+d+f,out+'props/'+n.replace('_v2','')+'.glb',90000,1024]); }
jobs.push([R+'blender/assets/industrial_chair.glb',out+'props/industrial_chair.glb',90000,1024]);
const stats={}; const pick=process.argv[2];
for(const [src,dst,max,tex] of jobs){ if(pick&&!dst.includes(pick))continue;
  const d=await io.read(src); const full=Math.round(tris(d));
  // the glow map of these models is blank or near blank; three.js needs it only where it carries light
  const t=[dedup(),weld()];
  if(full>max) t.push(simplify({simplifier:MeshoptSimplifier,ratio:max/full,error:0.01}));
  t.push(resample(),prune(),textureCompress({encoder:sharp,targetFormat:'webp',resize:[tex,tex],quality:82}),meshopt({encoder:MeshoptEncoder,level:'medium'}));
  await d.transform(...t); await io.write(dst,d);
  const k=path.basename(dst,'.glb'); stats[k]={full,shown:Math.round(tris(d)),bytes:fs.statSync(dst).size,clips:d.getRoot().listAnimations().map(a=>[a.getName(),+Math.max(0,...a.listSamplers().map(s=>s.getInput().getMaxNormalized([])[0])).toFixed(2)])};
  console.log(k,JSON.stringify(stats[k]));
}
if(!pick) fs.writeFileSync('../stats.json',JSON.stringify(stats,null,1));
