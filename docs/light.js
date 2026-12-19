// D3200 playback. Coordinates go clockwise from upper left.
const times=[1/4000,1/3200,1/2500,1/2000,1/1600,1/1250,1/1000,1/800,1/640,1/500,1/400,1/320,1/250,1/200,1/160,1/125,1/100,1/80,1/60,1/50,1/40,1/30,1/25,1/20,1/15,1/13,1/10,1/8,1/6,1/5,1/4,1/3,.4,.5,1/1.6,1/1.3,1,1.3,1.6,2,2.5,3,4,5,6,8,10,13,15,20,25,30]
const fmt=v=>v<1?'1/'+(Math.round(10/v)/10):v+'″'
const nearest=v=>times.reduce((i,t,j)=>Math.abs(Math.log(t/v))<Math.abs(Math.log(times[i]/v))?j:i,0)
function frame({data:d,width:w,height:h}){
  // Locate the tall yellow selection frame, ignoring the small zoom inset.
  const mask=new Uint8Array(w*h)
  for(let i=0;i<w*h;i++){
    let [r,g,b]=[d[4*i],d[4*i+1],d[4*i+2]]
    mask[i]=r>135&&g>120&&Math.min(r,g)-b>50&&Math.abs(r-g)<100
  }
  let best=0,result=null
  for(let i=0;i<mask.length;i++){
    if(!mask[i])continue
    let q=[i],box=[Infinity,Infinity,-Infinity,-Infinity],pts=[]
    mask[i]=0
    for(let j=0;j<q.length;j++){
      const p=q[j],x=p%w,y=Math.floor(p/w)
      for(const k of [p-1,p+1,p-w,p+w,p-w-1,p+w+1,p-w+1,p+w-1]){
        if(mask[k]){q.push(k);mask[k]=0}
      }
      const scores=[x+y,y-x,x+y,y-x]
      scores.forEach((s,k)=>{
        if(k<2?s<box[k]:s>box[k]){box[k]=s;pts[k]=[x,y]}
      })
    }
    let height=pts[3][1]-pts[0][1],width=pts[1][0]-pts[0][0]
    if(q.length>best&&height>h*.17&&height/width>1.6&&height/width<3&&
       Math.abs(pts[0][0]-pts[3][0])<width*.35){
      best=q.length;result=pts
    }
  }
  return result
}
function decodeChart({data:d,width:w,height:h},points){
  if(!points||points.length!==4)return null
  const [a,b,c,e]=points
  if(b[0]-a[0]<45||e[1]-a[1]<100||c[0]<=e[0]||c[1]<=b[1])return null
  const channels=[]
  for(let k=0;k<4;k++){
    const arr=[]
    for(let j=0;j<120;j++){
      let u=.027+.946*(j+.5)/120,n=0
      for(let l=0;l<80;l++){
        let v=(k+.086+.792*l/79)/4
        const coord=i=>Math.round((1-v)*(a[i]*(1-u)+b[i]*u)+v*(e[i]*(1-u)+c[i]*u))
        const x=coord(0),y=coord(1)
        if(x<0||x>=w||y<0||y>=h)return null
        const i=4*(x+y*w),r=d[i],g=d[i+1],bl=d[i+2]
        if([Math.min(r,g,bl)>125&&Math.max(r,g,bl)-Math.min(r,g,bl)<95,
            r>115&&r-g>55&&r-bl>55,g>95&&g-r>35&&g-bl>30,bl>115&&bl-r>50&&bl-g>40][k])n++
      }
      arr.push(n/80)
    }
    const s=arr.map((_,i)=>Math.min(...arr.slice(Math.max(0,i-1),i+2)))
    const peak=Math.max(...s),end=s.findLastIndex(v=>v>.055)
    if(peak<(k?.36:.24)||s.filter(v=>v>.09).length<4||s.filter(v=>v>.4).length>105)return null
    channels.push({s,peak,end:Math.round(100*(end+1)/120),edge:Math.max(...s.slice(-3)),left:s[0]})
  }
  return channels
}
function advise(channels,index,previous=[]){
  const stop=msg=>({msg,delta:0,hold:true})
  if(!channels)return stop('Не вижу четыре читаемых графика. Уточните углы жёлтой рамки или переснимите дисплей прямо.')
  const rgb=channels.slice(1),end=Math.max(...rgb.map(c=>c.end))
  const edge=Math.max(...channels.map(c=>c.edge))
  const risk=edge>.07||end>=98
  return adjust(index,previous,risk?(edge>.4?-2:-1):end<65?2:end<83?1:0)
}
const observations={clip:'у края',near:'есть зазор',space:'четверть свободна',low:'более трети свободно'}
function manualAdvice(reading,index,previous=[]){
  return adjust(index,previous,({clip:-1,near:0,space:1,low:2})[reading])
}
function adjust(index,previous,delta){
  const risk=delta<0
  const stop=msg=>({msg,delta:0,hold:true})
  // Do not jump over a previously clipped exposure.
  if(delta>0&&previous.some(r=>r.index>index&&r.index<=index+delta&&r.delta<0))
    delta=1
  if(previous.some(r=>r.index===index+delta&&Math.sign(r.delta)===-Math.sign(delta))&&delta>0)
    return {msg:'Следующая ступень уже давала риск пересвета. Оставьте более короткую выдержку и проверьте блики.',delta:0}
  if(index+delta<0||index+delta>=times.length)return stop('Достигнут предел выдержки. Измените мощность освещения и повторите пробу.')
  return {delta,msg:risk?'Сигнал у правой границы. Укоротите выдержку и повторите кадр.':delta?'Справа остаётся запас. Удлините выдержку и повторите кадр.':'Есть запас до правой границы. Проверьте мелкие блики и резкость при увеличении. Если детали сохранены, закрепите настройки.'}
}
