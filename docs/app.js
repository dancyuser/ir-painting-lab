const $=id=>document.getElementById(id),round=Math.round
let saved={}
try{saved=JSON.parse(localStorage.irLab2||'{}')}catch{}
const inputs=[...$('setup').querySelectorAll('input,select')]
for(let el of inputs)if(saved.cfg?.[el.id]!=null)el.value=saved.cfg[el.id]
let pos=saved.pos||0,book=saved.book||{},steps=[],G,plan,tab=0
function persist(){
 try{localStorage.irLab2=JSON.stringify({cfg:Object.fromEntries(inputs.map(x=>[x.id,x.value])),pos,book})}
 catch{$('online').textContent='Без сохранения'}
}
function calculate(){
 const n=id=>+$(id).value
 let w=n('width'),h=n('height'),f=n('lens'),z=n('level'),a=n('ap'),portrait=h>w
 const sx=portrait?15.4:23.2,sy=portrait?23.2:15.4
 const k=Math.max(w*10/sx,h*10/sy)/(1-n('margin')*.02)
 const dist=Math.max(40,Math.ceil(f*(2+k+1/k)/10))
 const r=n('reach')||Math.ceil(Math.hypot(w,h)*1.8)
 const angle=n('angle')||($('finish').selectedIndex>=2?55:45)
 G={w,h,f,z,a,dist,r,angle,portrait}
 const problems=[]
 if(dist>n('depth'))problems.push('Камера не помещается. Выберите меньшее фокусное или увеличьте глубину.')
 if(z<h/2)problems.push('Нижний край окажется ниже пола. Поднимите центр.')
 if(w>n('room')||r*Math.sin(75*Math.PI/180)*2>n('room'))problems.push('Проверьте ширину для скользящего света. Если места мало, пропустите эти два шага.')
 if(2*r*Math.sin(angle*Math.PI/180)>n('room')||r*Math.cos(angle*Math.PI/180)>n('depth'))problems.push('Для основных ламп мало места. Измените расстояние или угол.')
 if(r<Math.hypot(w,h))problems.push('Свет близко. Сравните яркость по краям при смене стороны.')
 $('warn').textContent=problems.join(' ')
 $('distance').textContent=dist+' см до матрицы'
 $('summary').textContent=f+' мм · '+(portrait?'вертикально':'горизонтально')+' · ось на высоте '+z+' см. Оставьте место за штативом.'
 $('material').innerHTML='<h2>Перед первым кадром</h2><p>'+[
 'Проверьте блеск и рельеф холста в боковом свете.',
 'Следите за изгибом основы и резкостью в углах.',
 'Не прижимайте и не выравнивайте поверхность механически.',
 'Минимизируйте время освещения и снимайте без контакта с листом.',
 'Начните с короткой пробы. Свойства материалов по снимку заранее неизвестны.'
 ][$('medium').selectedIndex]+' '+['Проверьте блики на лаке.','Проверьте яркость четырёх углов.','Если есть блики, увеличьте угол обеих ламп на 5°.','Проверьте отражение камеры в стекле. Затемните пространство за камерой.'][$('finish').selectedIndex]+'</p>Материал влияет на проверку света. Дистанцию определяют размер и кадрирование.'
 G.options={mode:$('mode').value,lamps:Math.min(2,n('lamps')),triplets:n('lamps')===3,range:$('range').value,overlap:n('overlap'),tileDist:n('tileDist')||dist}
 plan=makePlan(G,G.options)
 steps=plan.steps
 if(plan.blocked)problems.push(plan.blocked)
 if(steps.some(s=>s.dist>n('depth')))problems.push('Дистанция деталей превышает глубину помещения.')
 $('warn').textContent=problems.join(' ')
 pos=Math.min(pos,steps.length-1)
 $('phase').innerHTML=steps.map((s,i)=>s.meter?'<option value="'+i+'">'+s.name+'</option>':'').join('')
 $('scheme').innerHTML=diagram(steps[2],$('view').selectedIndex)
 $('coords').innerHTML=placement(steps[2])
 render()
}
function lamp(s){
 let theta=s.angle*Math.PI/180
 return [round(G.r*Math.sin(theta)),round(G.r*Math.cos(theta))]
}
function placement(s){
 const [x,y]=lamp(s),side=s.light==='L'?'Слева':s.light==='R'?'Справа':'Слева и справа'
 return '<p><b>Камера</b> · '+s.dist+' см от картины, высота '+Math.round((G.z+s.y)*10)/10+' см, '+(s.x?Math.abs(s.x)+' см '+(s.x<0?'левее':'правее')+' центра':'по центру ширины')+'.</p><p><b>Лампы</b> · '+(s.light==='off'?'выключены':side+' от центра по горизонтали '+x+' см, от плоскости вперёд '+y+' см, высота '+G.z+' см. Направьте на центр. По лучу '+G.r+' см, угол '+s.angle+'° от оси камеры.')+'</p>'
}
function diagram(s,v){
 const [x,y]=lamp(s),on=s.light!=='off',front=v===1,side=v===2
 const scale=Math.min(215/Math.max(G.w/2,x,1),215/Math.max(s.dist,y,G.h,1))
 const cx=280,cy=front?161:side?Math.max(52,G.h*scale/2+25):46
 const P=(a,b,c)=>[cx+scale*(side?b:a),cy+scale*(front||side?-c:b)]
 const line=(a,b,col,dash='')=>'<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+col+'" stroke-width="2" stroke-dasharray="'+dash+'"/>'
 const label=(p,t,c='#153941')=>'<text x="'+p[0]+'" y="'+p[1]+'" text-anchor="middle" font-size="16" font-weight="600" fill="'+c+'">'+t+'</text>'
 let mid=P(0,0,0),cam=P(s.x,s.dist,s.y)
 let body='<rect x="'+(cx-(side?3:G.w*scale/2))+'" y="'+(cy-(front||side?G.h*scale/2:3))+'" width="'+(side?6:G.w*scale)+'" height="'+(front||side?G.h*scale:6)+'" fill="#90ada6" stroke="#25444b"/>'
 body+=label([cx,front?23:side?cy-G.h*scale/2-6:26],G.w+' × '+G.h+' см')
 if(!front)body+=line(cam,P(s.x,0,s.y),'#274d58','5 4')
 for(let sign of [-1,1]){
   if(side&&sign===-1)continue
   if(!side&&G.options.lamps===1&&sign!==(s.light==="R"?1:-1))continue
   let p=P(x*sign,y,0),lit=on&&(side||s.light==='both'||s.light===(sign<0?'L':'R')),c=lit?'#c04c20':'#889597'
   if(lit)body+=line(mid,p,c,'5 3')
   body+='<circle cx="'+p[0]+'" cy="'+p[1]+'" r="11" fill="'+c+'"/>'
   body+=label([p[0],p[1]-(side?25:18)],(side?'Свет':sign<0?'Л':'П')+(lit?' · '+(front?x:side?y:G.r)+' см':' выкл.'),c)
 }
 body+='<rect x="'+(cam[0]-15)+'" y="'+(cam[1]-10)+'" width="30" height="20" rx="5" fill="#123746"/><circle cx="'+cam[0]+'" cy="'+cam[1]+'" r="6" fill="#f9f4e5"/>'
 body+=label([Math.min(cam[0],475),cam[1]+33],front?'Камера':s.dist+' см')
 return '<svg viewBox="0 0 560 '+(side?Math.max(170,cy+G.h*scale/2+48):316)+'" role="img" aria-label="Проекция расположения оборудования"><defs><pattern id="grid'+v+'" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M20 0 H0 V20" fill="none" stroke="#dae5de"/></pattern></defs><rect width="100%" height="100%" fill="url(#grid'+v+')"/>'+body+'</svg>'
}
function record(i){return book[i]??=( {log:[]} )}
function exposure(i){
 let r=record(i),s=steps[i]
 if(s.kind==='paired')return exposure(s.base)
 if(r.lock!=null||r.current!=null)return r.lock??r.current
 if(s.base!=null)return Math.min(times.length-1,exposure(s.base)+(s.shift||0))
 return s.idx
}
function settings(i){
 let s=steps[i]
 return '<div class="params">M　·　'+s.f+' мм　·　f/'+G.a+'　·　ISO 100'+(i?'　·　'+fmt(times[exposure(i)])+' с':'')+'</div><p>NEF + JPEG Fine · VR выкл. · MF · таймер 2 с · авто-ISO выкл. '+(i>=2?'850R · фиксированный ББ «Солнце» · D-Lighting выкл.':'Без ИК-фильтра.')+'</p>'
}
function updatePlan(){
 const counts={},tiles=steps.filter(s=>s.tile)
 let count=0,done=0,seconds=0
 for(const [i,s] of steps.entries()){
   const r=record(i)
   if(s.kind==='paired'&&(!record(s.base).done||r.current!==exposure(s.base)))r.done=false
   s.defaultRepeats??=s.repeats
   s.repeats=r.repeat??s.defaultRepeats
   s.range=r.localRange??(s.bracket?plan.range:'none')
   s.frames=schedule({...s,bracket:s.range!=='none'},exposure(i),s.range)
   s.shots=s.frames.length
   count+=s.shots
   if(record(i).done)done+=s.shots
   for(const frame of s.frames)seconds+=frame.seconds
   const group=s.tile?'85 мм':{paired:'Раздельно',setup:'',visible:'Цвет',overview:'Общий ИК',relief:'Рельеф',dark:'Темновые',side:'По одной',tile:'85 мм'}[s.kind]
   if(group)counts[group]=(counts[group]||0)+s.shots
 }
 const density=field=>( (G.portrait?4000:6000)/(field[0]*10)).toFixed(1)
 $('lightHelp').innerHTML=G.options.triplets?'<p class="ok">На каждой позиции снимите 3 серии. Сначала включите обе лампы, затем оставьте только левую, потом только правую. Выключайте лампы по очереди, стойки и камеру не двигайте. Выдержка одна для всех трёх серий, кроме дополнительных кадров с обеими лампами.</p>':G.options.lamps===2?'<p>На общем плане проверьте обе стороны отдельно. Детали на 85 мм снимайте с двумя включёнными лампами.</p>':'<p>Переносите одну лампу с левой стороны на правую. Проверяйте гистограмму после перестановки.</p>'
 $('budget').innerHTML='<small>БЕЗ ПРОБ И ПЕРЕСЪЁМОК</small><h2>Кадры · '+count+'　Файлы · '+count*2+'</h2><p>'+Object.entries(counts).map(([k,v])=>k+' × '+v).join('　')+'</p><p>Сумма выдержек ≈ '+Math.ceil(seconds)+' с. Добавьте время на перестановку, таймер и запись.</p><p>Общий план · '+density(plan.general)+' пикс./мм.'+(tiles.length?' Детали · '+density(plan.field85)+' пикс./мм. Поле '+plan.field85.map(v=>v.toFixed(1)).join(' × ')+' см, сетка '+plan.cols+' × '+plan.rows+' на каждое освещение.':'')+' Это расчётная выборка. Проверьте фактическую резкость при увеличении.</p><p>Если детали в тенях теряются при сохранённых светах, выберите расширенный диапазон до начала серии. При смазе исправьте фокус или штатив. Повторы помогают при случайном шуме.</p>'
 if(G.options.triplets)$('budget').innerHTML+='<p class="ok">Две лампы · обе → левая → правая. В каждой позиции сохраните одну базовую выдержку. Вилку снимайте только с обеими лампами. Переходите дальше после всех трёх состояний.</p>'
 $('remaining').textContent='По отметкам снято '+done+' из '+count+' · осталось '+(count-done)
}
function recipe(s){
 if(!s.shots)return ''
 const names={highlights:'Света −1 EV',shadows:'Тени +2 EV'}
 let list=['База × '+s.repeats+' · '+fmt(s.frames[0].seconds)+' с',...s.frames.slice(s.repeats).map(f=>names[f.kind]+' · '+fmt(f.seconds)+' с')]
 if(list.length<({none:1,safe:2,wide:3}[s.range]))list.push('Часть вилки вне диапазона затвора и исключена.')
 return '<ol><li>'+list.join('</li><li>')+'</li></ol>'+(list.length>1?'Верните базовую выдержку. Света в длинном кадре могут выбиться. Убедитесь, что они сохранены в коротком.':'')
}
function validateFiles(){
 const ids=parseIds($('files').value),used=new Set(steps.flatMap((_,i)=>i===pos?[]:parseIds(record(i).files||'')||[]))
 const msg=!$('files').value.trim()?'':!ids?'Проверьте формат номеров':ids.length!==steps[pos].shots?'Нужно '+steps[pos].shots+', указано '+ids.length:new Set(ids).size!==ids.length||ids.some(id=>used.has(id))?'Повтор номера':''
 $('fileStatus').textContent=msg
 return msg
}
function render(){
 updatePlan()

 const s=steps[pos],r=record(pos)
 $('progress').textContent=steps.filter((_,i)=>record(i).done).length+' / '+steps.length
 $('list').innerHTML=steps.map((s,i)=>'<button class="'+(pos===i?'on':'')+'" data-pos="'+i+'">'+(record(i).done?'✓':i+1)+'　'+s.name+'</button>').join('')
 $('step').innerHTML='<small>ШАГ '+(pos+1)+' / '+steps.length+'　·　'+s.shots+' КАДР.</small><h2>'+s.name+'</h2>'+settings(pos)+recipe(s)+'<p>'+s.action+'</p>'+(s.meter?'<button class="cta" id="check">Проверить гистограмму →</button><p>'+(r.lock!=null?'Выдержка закреплена':'Проверьте выдержку на пробе')+'</p>':'')
 $('drawing').innerHTML=diagram(s,$('projection').selectedIndex)
 $('placement').innerHTML=placement(s)
 $('tiles').innerHTML=s.tile?'<small>ВИД СПЕРЕДИ · УЧАСТКИ</small><div class="grid" style="grid-template-columns:repeat('+plan.cols+',minmax(42px,1fr))">'+steps.map((v,i)=>v.tile&&v.light===s.light?'<button style="grid-area:'+(v.row+1)+'/'+(v.col+1)+'" data-pos="'+i+'" class="'+(pos===i?'cta':'')+'">'+(record(i).done?'✓':'')+v.tile+'</button>':'').join('')+'</div>':''
 if(s.pair!=null){
   const group=steps.slice(s.pair,s.pair+3)
   const counts=group.map(v=>v.shots)
   const groupSize=counts.reduce((a,b)=>a+b,0)
   $('step').insertAdjacentHTML('afterbegin','<p><b>Кадров на позиции · '+counts.join(' + ')+' = '+groupSize+' кадр.</b> Готово '+group.filter((v,k)=>record(s.pair+k).done).length+' из 3 серий. '+(s.light==='both'?'Для раздельного света сохраните базовую выдержку.':s.light==='L'?'Выключите правую лампу.':'Выключите левую и включите правую.')+'</p><div class="trio">'+group.map((v,k)=>'<button class="'+(s===v?'cta':'')+'" data-pos="'+(s.pair+k)+'">'+(record(s.pair+k).done?'✓ ':'')+['Обе','Левая','Правая'][k]+' × '+v.shots+'</button>').join('')+'</div>')
   if(s.kind==='paired'&&!record(s.base).done)$('step').insertAdjacentHTML('afterbegin','<p class="note">Сначала закрепите выдержку и снимите картину с двумя включёнными лампами.</p>')
 }
 $('fieldCheck').hidden=!s.meter
 $('inspection').value=r.inspection||''
 $('repeat').value=s.repeats
 $('localRange').value=s.range
 $('fieldAdvice').textContent=checks[r.inspection]||'Проверьте один и тот же мелкий штрих на двух повторах. Если он резкий в обоих и диапазон покрыт, переходите дальше.'
 $('prev').disabled=pos===0
 $('next').textContent=s.pair===pos&&r.lock==null?'Закрепить базу →':pos===steps.length-1?'Завершить серию':'Готово, далее →'
 $('files').value=r.files||'';validateFiles();$('files').parentElement.hidden=!s.shots
 persist()
}
function go(n){
 if(n&&!$('setup').reportValidity())return
 tab=n
 ;['prep','walk','meter'].forEach((id,i)=>$(id).hidden=i!==n)
 document.querySelectorAll('nav button').forEach((b,i)=>b.classList.toggle('on',i===n))
 if(n===2){$('phase').value=steps[pos].pair??(steps[pos].meter?pos:2);resetTrial()}
 if(n===1)render()
 if(n===0)updatePlan()
 window.scrollTo(0,0)
}
document.addEventListener('click',e=>{
 let b=e.target
 if(b.dataset.tab!=null)go(+b.dataset.tab)
 if(b.dataset.pos!=null){pos=+b.dataset.pos;go(1)}
 if(b.id==='check')go(2)
})
const checks={
 blur:'Остановитесь. Проверьте штатив, VR, таймер, параллельность и ИК-фокус. Переснимите пробу. Повторы не исправят смаз.',
 glare:'Переместите источник, проверьте отражение с противоположной стороны. После изменения света сбросьте подбор и переснимите всю группу.',
 noise:'Запланировано не менее 5 одинаковых кадров для усреднения. Если шум мешает и после проверки экспозиции, сохраните штатив и мощность неизменными.',
 shadow:'Добавлена вилка. На длинной выдержке проверьте именно тени, на короткой — света. Если тени всё ещё пусты, проверьте освещение и повторите пробу.',
 good:'Снимите указанный набор. Если на двух повторах совпадают резкие детали и нет потери светов или теней, переходите дальше.'
}
function revise(key,value){
 const r=record(pos)
 if((r.files||r.done)&&!confirm('Номера останутся. Перепроверить этот этап с изменённым планом?'))return render()
 r.done=false
 r[key]=value
 if(key==='inspection'){
   if(value==='noise')r.repeat=Math.max(5,steps[pos].repeats)
   if(value==='shadow')r.localRange='wide'
   if(value==='glare'||value==='blur'){delete r.lock;delete r.current;r.log=[]}
 }
 render()
}
$('inspection').onchange=e=>revise('inspection',e.target.value)
$('repeat').onchange=e=>revise('repeat',+e.target.value)
$('localRange').onchange=e=>revise('localRange',e.target.value)
$('prev').onclick=()=>{pos--;go(1)}
$('next').onclick=()=>{
 if(['blur','glare'].includes(record(pos).inspection)){alert('После исправления повторно оцените кадр и выберите новое наблюдение.');return}
 if(steps[pos].kind==='paired'&&!record(steps[pos].base).done){pos=steps[pos].base;go(1);return}
 const msg=validateFiles()
 if(msg&&!confirm(msg+'. Отметить без полной сверки?'))return
 if(steps[pos].pair===pos&&record(pos).lock==null){go(2);return}
 if(steps[pos].meter&&record(pos).lock==null&&!confirm('Гистограмма не закреплена. Использовать показанные выдержки как план?'))return
 if(steps[pos].pair===pos&&record(pos).previous!==exposure(pos)){
   for(const i of [pos+1,pos+2])record(i).done=false
   record(pos).previous=exposure(pos)
 }
 record(pos).current=exposure(pos)
 record(pos).done=true;if(pos<steps.length-1)pos++;else alert('Этапы отмечены. Проверьте пропуски в списке и скачайте журнал.');go(1)}
$('files').oninput=e=>{record(pos).files=e.target.value;record(pos).done=false;validateFiles();persist()}
$('clear').onclick=()=>{if(confirm('Очистить отметки и историю этой серии?')){book={};pos=0;render()}}
$('view').onchange=()=>{$('scheme').innerHTML=diagram(steps[2],$('view').selectedIndex)}
$('projection').onchange=render
$('setup').onsubmit=e=>e.preventDefault()
$('setup').onchange=e=>{
 if(!$('setup').reportValidity())return
 if(Object.values(book).some(r=>r.done||r.files||r.log.length||r.inspection||r.repeat||r.localRange)&&!confirm('Изменение схемы начнёт новую серию. Предыдущий журнал будет очищен. Продолжить?')){
   e.target.value=JSON.parse(localStorage.irLab2).cfg[e.target.id];return
 }
 book={};pos=0;calculate()
}
$('download').onclick=()=>{
 const blob=new Blob([JSON.stringify({geometry:G,medium:$('medium').value,finish:$('finish').value,steps:steps.map((s,i)=>({...s,...record(i),seconds:times[exposure(i)],lampXY:lamp(s)}))},null,2)],{type:'application/json'})
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ir-session.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
$('print').onclick=()=>{
 updatePlan()
 $('paper').innerHTML='<h2>Nikon D3200 · '+G.w+' × '+G.h+' см · ISO 100 · f/'+G.a+'</h2>'+diagram(steps[2],0)+steps.map((s,i)=>'<div><b>□ '+(i+1)+'. '+s.name+' · '+s.f+' мм · '+fmt(times[exposure(i)])+' с · ×'+s.shots+'</b>'+placement(s)+recipe(s)+'<p>'+s.action+'</p></div>').join('')
 print()
}
calculate();go(0)
if('serviceWorker' in navigator&&location.protocol!=='file:')navigator.serviceWorker.register('./sw.js').then(()=>navigator.serviceWorker.ready).then(()=>{$('online').textContent='Доступно офлайн'}).catch(()=>{$('online').textContent='Без офлайн-кеша'})
