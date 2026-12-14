/* Exercise the local viewer's state transitions without opening a browser. */
"use strict";
const vm = require("node:vm");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const html = fs.readFileSync(0, "utf8");
const encoded = html.split('id="data">')[1].split("</script>")[0];
const script = html.split("<script>")[1].split("</script>")[0];
class Element {
  constructor(tag) {
    this.tag=tag;this.textContent="";this.children=[];this.style={};this.dataset={};
  }
  append(...children){for(const c of children){c.parent=this;this.children.push(c)}}
  remove(){this.parent.children=this.parent.children.filter(c=>c!==this)}
  replaceChildren(){this.children=[]}
  setAttribute(k,v){this[k]=v}
  querySelectorAll(q){return this.children.filter(c=>c.tag===q||"."+c.className===q)}
}
const nodes=Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element(m[1])]));
nodes.data.textContent=encoded;
const document={getElementById:id=>nodes[id],createElement:tag=>new Element(tag)};
vm.runInNewContext(script,{document},{timeout:2000});
assert.equal(nodes.hits.children.length,2);
assert.equal(nodes.hits.children[1]["aria-pressed"],"true");
assert.equal(nodes.sheet.children.length,2);
nodes.hits.children[0].onclick();
assert.equal(nodes.sheet.children.length,1);
assert.match(nodes.details.textContent,/12,5,813,46/);
nodes.q.value="absent";
nodes.q.oninput();
assert.equal(nodes.hits.children.length,0);
assert.equal(nodes.evidence.hidden,true);
nodes.examples.children[2].onclick();
assert.equal(nodes.evidence.hidden,false);
assert.equal(nodes.hits.children.length,1);
assert.equal(nodes.sheet.children.length,2);
assert.equal(nodes.hits.children[0].dataset.entry,"A2");
