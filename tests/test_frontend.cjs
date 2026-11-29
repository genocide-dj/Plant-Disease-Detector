const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
function element() {
  return {style: {}, textContent: '', disabled: false, value: '', children: [], listeners: {},
    addEventListener(k, f) { this.listeners[k] = f; },
    append(...items) { this.children.push(...items); },
    replaceChildren() { this.children = []; }, removeAttribute(k) { delete this[k]; }, click() {}};
}
const nodes = new Map();
const node = id => { if (!nodes.has(id)) nodes.set(id, element()); return nodes.get(id); };
const context = vm.createContext({
  document: {getElementById: node, createElement: element},
  URL: {createObjectURL: () => 'blob:test', revokeObjectURL() {}},
  FormData: class { append() {} }, AbortController, setTimeout, clearTimeout,
  fetch: async () => ({ok: false, json: async () => ({error: 'Invalid image from server'})})
});
vm.runInContext(fs.readFileSync('static/app.js', 'utf8'), context);
const call = source => vm.runInContext(source, context);
(async () => {
  call("selectFile({type:'image/gif',size:10})");
  assert.equal(node('predictBtn').disabled, true);
  assert.match(node('uploadError').textContent, /JPEG or PNG/);
  call("selectFile({type:'image/png',size:10*1024*1024+1})");
  assert.equal(node('predictBtn').disabled, true);
  node('uploadBox').listeners.drop({dataTransfer: {files: [{type:'image/png',size:100}]}});
  assert.equal(node('predictBtn').disabled, false);
  await call('predict()');
  assert.equal(node('uploadError').textContent, 'Invalid image from server');
  assert.equal(node('fileInput').disabled, false);
  context.fetch = async () => ({ok:false,json:async()=>{throw Error('HTML error page');}});
  await call('predict()');
  assert.match(node('uploadError').textContent, /invalid response/);
  context.fetch = async () => ({ok:true,json:async()=>({uncertain:true,predictions:[{display_name:'Test',confidence:20}],
    message:'Uncertain',disclaimer:'Experimental',original:'jpeg',gradcam:null,disease_info:null})});
  await call('predict()');
  assert.equal(node('topConfidence').textContent, 'No diagnosis');
  assert.match(node('treatment').textContent, /No disease-specific advice/);
  assert.equal(node('gradcamImg').style.display, 'none');
  context.fetch = async () => ({ok:true,json:async()=>({uncertain:false,predictions:[{display_name:'Test',confidence:90}],
    message:'Experimental',original:'crop',gradcam:'heatmap',disease_info:{symptoms:'s',cause:'c',treatment:'t',prevention:'p'}})});
  await call('predict()');
  assert.equal(node('treatment').textContent, 't');
  assert.equal(node('originalImg').src, 'data:image/jpeg;base64,crop');
  assert.equal(node('gradcamImg').style.display, 'block');
  assert.equal(node('predictBtn').disabled, false);
  console.log('Frontend checks passed: type/size validation, drop selection, API errors, non-JSON errors, uncertain and accepted results.');
})().catch(error => {console.error(error); process.exitCode=1;});
