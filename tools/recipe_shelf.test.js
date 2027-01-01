"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const shelf = require("../static/recipe-shelf.js");
const store = () => { const data = new Map(); return {getItem:k => data.get(k) ?? null, setItem:(k,v) => data.set(k,v)}; };
const recipe = {version:1, steps:[{op:"invert",params:{},enabled:true}]};
test("named recipes are independent copies; normalization prevents silent duplicate replacement", () => {
  const s = store();
  shelf.add(s," e\u0301 ",recipe);
  assert.throws(() => shelf.add(s,"é",{version:1,steps:[]}), /已存在/);
  const x = shelf.read(s); x[0].recipe.steps.length = 0;
  assert.deepEqual(shelf.read(s), [{name:"é",recipe}]);
  assert.throws(() => shelf.remove(s,x[0]), /变动/);
  shelf.remove(s,shelf.read(s)[0]); assert.deepEqual(shelf.read(s), []);
});
test("malformed storage is not silently overwritten", () => {
  for(const raw of ["oops", "null", '[{"name":"a","recipe":{"version":1,"steps":[]},"image":"extra"}]']) {
    const s = store(); s.setItem(shelf.key,raw);
    assert.throws(() => shelf.add(s,"test",recipe),/不会覆盖/);
    assert.equal(s.getItem(shelf.key),raw);
  }
});
test("records, bytes, names, version and top-level image fields are bounded", () => {
  const s=store(); for(let i=0;i<16;i++) shelf.add(s,"a"+i,recipe);
  assert.throws(() => shelf.add(s,"next",recipe), /16/);
  const blank=store(); assert.throws(()=>shelf.add(blank," ",recipe));
  assert.throws(()=>shelf.add(blank,"x",{...recipe,token:"private"}));
  const big={version:1,steps:[{op:"paint_mask",enabled:true,params:{x:"s".repeat(60000)}}]};
  for(let i=0;i<8;i++) shelf.add(blank,"test"+i,big);
  assert.throws(()=>shelf.add(blank,"large",big), /512/);
  assert.equal(shelf.read(blank).length,8);
});
const validate = async r => { if (r.steps.some(s => s.op !== "invert")) throw Error("unknown"); return r; };
test("portable backup is compact, versioned, and excludes other browser keys", async () => {
  const src=store(); src.setItem("session", "ignored-source.png"); shelf.add(src,"one",recipe);
  const raw=await shelf.backup(src,validate), rows=shelf.parseBackup(raw), dst=store();
  assert.equal(raw,JSON.stringify(JSON.parse(raw))); assert.ok(!raw.includes("ignored-source"));
  assert.equal(await shelf.merge(dst,rows,validate,()=>true),1);
  assert.deepEqual(shelf.read(dst),shelf.read(src));
  for (const bad of ["{","[]",raw.replace('"version":1','"version":2')," ".repeat(shelf.backupLimit+1),
    raw.replace('"recipes":','"image":"extra","recipes":'),raw.replace('"one"','" "'),
    raw.replace('"enabled":true','"enabled":1')]) assert.throws(()=>shelf.parseBackup(bad));
  const b=JSON.parse(raw); b.recipes.push(b.recipes[0]); assert.throws(()=>shelf.parseBackup(JSON.stringify(b)), /重复/);
});
test("all-or-nothing merge: conflicts, invalid later recipe, quota, cancel and invalid target",async()=>{
  const s=store(); shelf.add(s,"old",recipe); const before=s.getItem(shelf.key), row={name:"new",recipe};
  const badRow={name:"invalid",recipe:{...recipe,steps:[{...recipe.steps[0],op:"invalid"}]}};
  for (const incoming of [[row,{name:"old",recipe}],[row,badRow],Array.from({length:16},(_,i)=>({name:"r"+i,recipe}))]){
    await assert.rejects(shelf.merge(s,incoming,validate,()=>true)); assert.equal(s.getItem(shelf.key),before);
  }
  await shelf.merge(s,[row],validate,()=>false); assert.equal(s.getItem(shelf.key),before);
  const blocked={...s,setItem(){throw Error("denied");}};
  await assert.rejects(shelf.merge(blocked,[row],validate,()=>true),/denied/); assert.equal(s.getItem(shelf.key),before);
  for(const corrupt of ["{", JSON.stringify([badRow])]){
    s.setItem(shelf.key,corrupt); await assert.rejects(shelf.merge(s,[row],validate,()=>true)); assert.equal(s.getItem(shelf.key),corrupt);
  }
});
test("multi-recipe merge preserves existing order and uses exactly one storage write", async()=>{
  const s=store(); shelf.add(s,"old",recipe); let writes=0;
  const counted={getItem:s.getItem,setItem:(k,v)=>{writes++;s.setItem(k,v);}};
  const incoming=[{name:"two",recipe},{name:"three",recipe:{version:1,steps:[]}}];
  assert.equal(await shelf.merge(counted,incoming,validate,()=>true),2);
  assert.equal(writes,1); assert.deepEqual(shelf.read(s),[{name:"old",recipe},...incoming]);
});
