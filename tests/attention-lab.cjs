const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.argv[2]||'docs/attention-lab.html','utf8').split('<script>')[1].split('</script>')[0];
let count=0;
for(const lang of ['en','zh'])for(const lab of [1,2,3]){
 const nodes={},get=id=>nodes[id]??={setAttribute(){}};
 vm.runInNewContext(source,{document:{documentElement:{},getElementById:get,querySelector:get},URLSearchParams,location:{search:'?lang='+lang+'&lab='+lab}});
 for(let t=+nodes.temp.min;t<=+nodes.temp.max;t++){
  nodes.temp.value=t; nodes.temp.oninput();
  for(let m=0;m<2;m++){
   const p=[...nodes.bars.innerHTML.matchAll(/>([0-9.]+)%/g)].map(x=>+x[1]);
   assert.equal(p.length,4);
   assert.ok(Math.abs(p.reduce((a,b)=>a+b)-100)<.021);
   if(lab===1&&t===4)assert.equal(p[2],m?91.84:.67);
   if(lab===2)assert.ok(Math.abs(p[3]-100/(1+[2,1.5,1].reduce((a,x)=>a+Math.exp(-x*(m?1:2**(t/2))),0)))<.006);
   if(lab===3){assert.equal(p[3],50);assert.equal(Number(nodes.result.textContent.split(' = ')[1]),m?1:1+t/2)}
   nodes.mask.onclick();count++;
  }
 }
 nodes.reset.onclick();nodes.lang.onclick();nodes.three.onclick();nodes.mask.onclick();nodes.one.onclick();assert.equal(nodes.temp.disabled,false);
}
console.log(count+' checks passed');
