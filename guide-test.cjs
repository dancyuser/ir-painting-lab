// Run with node guide-test.cjs
const fs=require('node:fs'),assert=require('node:assert/strict')
const {advise,nearest,times}=new Function(fs.readFileSync('docs/light.js','utf8')+';return {advise,nearest,times}')()
const chart=(end,edge=0)=>Array(4).fill({end,edge})
assert.equal(advise(null,10).hold,true)
assert.equal(advise(chart(88),30).delta,0)
assert.equal(advise(chart(55),30).delta,2)
assert.equal(advise(chart(100,.95),30).delta,-2)
assert.equal(advise(chart(100,.95),0).hold,true)
assert.equal(advise(chart(70),30,[{index:31,delta:-1}]).delta,0)
assert.equal(times[nearest(.5)-2],1/3)
console.log('Exposure checks passed')


const {makePlan,schedule,parseIds}=new Function(['light','plan'].map(n=>fs.readFileSync('docs/'+n+'.js','utf8')).join('\n')+';return {makePlan,schedule,parseIds}')()

const g={w:49,h:38.5,f:50,dist:149,a:5.6,r:112,angle:45,portrait:false}

for(const lamps of [1,2])for(const mode of ['quick','standard','deep']){

 const plan=makePlan(g,{lamps,mode,range:'wide',overlap:35})

 const tiles=plan.steps.filter(s=>s.tile)

 assert.equal(tiles.length,mode==='quick'?0:plan.rows*plan.cols*(lamps===1?2:1))

 if(lamps===1)assert(!plan.steps.some(s=>s.light==='both'))

 plan.steps.forEach((s,i)=>assert(s.base==null||s.base<i))

 for(const s of tiles){

   const next=tiles.find(v=>v.light===s.light&&v.row===s.row&&v.col===s.col+1)

   if(next)assert(Math.abs(s.x-next.x)<plan.field85[0]*.65)

 }

}

assert.deepEqual(parseIds('0071 – 0073, DSC_0076'),[71,72,73,76])

assert.equal(parseIds('3-1'),null)

const test={repeats:3,bracket:true}

assert.deepEqual(schedule(test,33,'wide').map(v=>v.seconds),[.5,.5,.5,.25,2])

assert.equal(schedule(test,51,'wide').length,4)

assert.equal(schedule(test,0,'safe').length,3)

console.log('Plan checks passed')


const manual=new Function(fs.readFileSync('docs/light.js','utf8')+';return manualAdvice')()
assert.equal(manual('space',20).delta,1)
assert.equal(manual('near',20).delta,0)
assert.equal(manual('low',20,[{index:21,delta:-1}]).delta,0)
assert.equal(manual('clip',0).hold,true)

const triple=makePlan(g,{lamps:2,mode:'standard',range:'safe',triplets:true,overlap:35})
for(const [i,s] of triple.steps.entries()){
 if(s.base!=null)assert(s.base<i)
 if(s.light!=='both')continue
 const set=triple.steps.slice(i,i+3)
 assert.deepEqual(set.map(v=>v.light),['both','L','R'])
 assert(set.every(v=>v.x===s.x&&v.y===s.y&&v.pair===i))
 assert(set.slice(1).every(v=>v.base===i&&!v.meter&&!v.bracket))
}
