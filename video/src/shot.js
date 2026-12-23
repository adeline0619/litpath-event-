const {chromium}=require('playwright');const fs=require('fs');
(async()=>{const [,,mode,alt,a,b,out]=process.argv;const br=await chromium.launch();const pg=await br.newPage({viewport:{width:1080,height:1920}});
pg.on('pageerror',e=>console.log('ERR',e.message));await pg.goto('file://'+__dirname+'/film.html?alt='+alt);await pg.evaluate(()=>window.ready);
if(mode==='stills'){for(const t of a.split(',')){await pg.evaluate(t=>render(t),+t);await pg.screenshot({path:`stills/${alt}_${String((+t).toFixed(2)).padStart(5,'0')}.png`})}}
else{fs.mkdirSync(out,{recursive:true});for(let f=+a;f<+b;f++){await pg.evaluate(t=>render(t),f/30);await pg.screenshot({path:`${out}/${String(f).padStart(5,'0')}.jpg`,type:'jpeg',quality:96})}}
await br.close()})()
