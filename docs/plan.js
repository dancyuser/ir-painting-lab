function makePlan(g,options){
 const {w,h,f,dist,a,r,angle,portrait}=g
 const {lamps,mode,overlap,range}=options
 const paired=options.triplets&&lamps===2
 const two=lamps===2, deep=mode==='deep', quick=mode==='quick'
 const sides=two?['both']:['L','R']
 const label={L:'слева',R:'справа',both:'обе лампы'}
 const initial=nearest(1/6*(a/5.6)**2*(r/112)**2)
 const steps=[]
 function add(kind,name,light,action,repeats,idx,extra={}){
   const s={kind,name,light,action,repeats,idx:Math.min(times.length-1,idx),f,x:0,y:0,angle,dist,
            meter:!['setup','dark'].includes(kind),...extra}
   steps.push(s)
   return steps.length-1
 }
 add('setup','Установка','off','Камера параллельна картине. Сверьте края и поля, закрепите штатив. Отметьте положение стоек и мощность. Следите за временем освещения.',0,initial)
 add('visible','Видимый свет','off','Без 850R, при ровном видимом свете. Проверьте центр и четыре угла при увеличении. Снимите с той же точки для сравнения с ИК. Сохраните кадрирование.',2,nearest(1/30))
 const bases={}
 function overview(side){
   bases[side]=add('overview','Общий ИК · '+label[side],side,
   'Поставьте 850R, выключите видимый свет. Наведите резкость в ИК заново по увеличению Live View. Проверьте мелкие детали в центре и углах. Закрепите выдержку по пробе. Между повторами не трогайте фокус и свет.',
   deep?5:quick?2:3,initial,{bracket:true})
 }
 sides.forEach(overview)
 if(two&&!paired)for(const side of ['L','R'])
   add('side','По одной · '+label[side],side,'Вторую выключите. Проверьте блики на этой стороне. Оставьте мощность и положение штатива прежними.',deep?3:2,initial+3,{base:bases.both,shift:3})
 if(!quick)for(const side of ['L','R'])
   add('relief','Рельеф · '+label[side],side,'Поставьте один источник под 15° к плоскости. Сохраните масштаб, проверьте тени рамы. Сравните направление теней с противоположной стороной. Это контроль фактуры, исключите из основного HDR.',2,initial+4,{base:bases[sides[0]],shift:4,angle:75})
 for(const base of Object.values(bases)){
   if(steps.some(s=>s.kind==='dark'&&s.base===base))continue
   add('dark','Крышка · '+label[steps[base].light],'off','Закройте объектив крышкой. Повторите базовую выдержку соответствующего общего плана. Это контроль шума. Перед продолжением снимите крышку.',2,initial,{base})
 }
 const sensor=portrait?[15.4,23.2]:[23.2,15.4]
 function field(mm,d){
   const q=d*10/mm-2
   return sensor.map(v=>v*(q+Math.sqrt(q*q-4))/20)
 }
 const general=field(f,dist)
 const tileDist=options.tileDist||dist
 const field85=field(85,tileDist)
 function axis(length,span){
   const usable=span*.94
   const count=1+Math.max(0,Math.ceil((length-usable)/(usable*(1-overlap/100))))
   return Array.from({length:count},(_,i)=>count===1?0:Math.round((length-usable)*(i/(count-1)-.5)*10)/10)
 }
 const xs=axis(w,field85[0]),ys=axis(h,field85[1]).reverse()
 const total=xs.length*ys.length
 const blocked=quick?'':total>200?'Более 200 участков. Увеличьте дистанцию до камеры.':field85[0]>=general[0]?'При этой дистанции 85 мм не даст более крупный масштаб. Уменьшите дистанцию деталей.':''
 if(!quick&&!blocked)for(const side of sides.slice().reverse()){
   let base=bases[side]
   for(let row=0;row<ys.length;row++)for(let j=0;j<xs.length;j++){
     const col=row%2?xs.length-1-j:j
     const tile=row*xs.length+col+1
     base=add('tile','85 мм · '+tile+'/'+total+' · '+label[side],side,
       'Снимите крышку. Верните основной угол и мощность, направьте свет в центр картины. На 85 мм проверьте ИК-фокус. Передвигайте камеру параллельно плоскости. Сверьте общие детали соседних кадров и гистограмму этого участка.',
       deep?4:2,initial,{base,tile,row,col,x:xs[col],y:ys[row],f:85,dist:tileDist,bracket:deep})
   }
 }
 if(paired){
   const sequence=[],mapping=[]
   for(const [i,s] of steps.entries()){
     if(s.base!=null)s.base=mapping[s.base]
     const anchor=mapping[i]=sequence.length
     sequence.push(s)
     if(s.light!=='both')continue
     s.pair=anchor
     s.action+=' Обе лампы на равной мощности и расстоянии. Подберите базу по обеим, проверьте блики по краям. Затем снимите стороны отдельно, не перемещая камеру.'
     for(const light of ['L','R']){
       sequence.push({...s,light,name:(s.tile?'85 мм · '+s.tile+'/'+total:'Общий ИК')+' · '+label[light],
         kind:'paired',base:anchor,meter:false,bracket:false,repeats:deep?3:2,
         action:'Оставьте включённой только '+(light==='L'?'левую':'правую')+' лампу. Верните базовую выдержку совместного кадра. Сохраните мощность, фокус и положение обеих стоек. Более тёмный кадр ожидаем. При пересвете или сдвиге повторите все три серии этой позиции.'})
     }
   }
   return {steps:sequence,cols:xs.length,rows:ys.length,field85,general,blocked,range}
 }
 return {steps,cols:xs.length,rows:ys.length,field85,general,blocked,range}
}
function schedule(s,index,range){
 const frames=Array.from({length:s.repeats},()=>({kind:'base',seconds:times[index]}))
 if(s.bracket&&range!=='none'){
   if(index>=3)frames.push({kind:'highlights',seconds:times[index-3]})
   if(range==='wide'&&index+6<times.length)frames.push({kind:'shadows',seconds:times[index+6]})
 }
 return frames
}
function parseIds(text){
 const result=[]
 for(const token of text.trim().replace(/\s*[-–—]\s*/g,'-').split(/[,;\s]+/).filter(Boolean)){
   const m=token.match(/^(?:DSC_)?(\d{1,4})(?:-(?:DSC_)?(\d{1,4}))?$/i)
   if(!m||+m[1]>+(m[2]||m[1]))return null
   for(let i=+m[1];i<=+(m[2]||m[1]);i++)result.push(i)
 }
 return result
}
