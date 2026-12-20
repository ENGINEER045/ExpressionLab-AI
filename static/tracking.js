// Only the transparent overlay is painted. Training always reads raw video.
function createTracker(video) {
  const canvas=document.querySelector('#lines'), ctx=canvas.getContext('2d');
  const style=document.querySelector('#style'), status=document.querySelector('#tracking');
  const photo=document.querySelector('#photo');
  const nose=[168,6,197,195,5,4,1,19,94,2,326,327,294,278,344,440,275,4,45,220,115,48,64,98,97,2];
  const bridge=nose.slice(1).map((id,i)=>[nose[i],id]);
  let model,source=null,revision=0,working=false,last=0;
  function draw(points) {
    const w=canvas.width,h=canvas.height;
    ctx.clearRect(0,0,w,h);
    if(!points){status.textContent='Looking for a face';return}
    const unit=Math.max(1,Math.min(w,h)/530);
    function connect(edges,width,color) {
      ctx.beginPath();
      for(const [i,j] of edges){
        const a=points[i],b=points[j];
        ctx.moveTo(w*a.x,h*a.y);ctx.lineTo(w*b.x,h*b.y);
      }
      ctx.strokeStyle=color;ctx.lineWidth=width*unit;ctx.lineCap='round';ctx.stroke();
    }
    if(style.value==='mesh')connect(FACEMESH_TESSELATION,.65,'rgba(36,255,120,.38)');
    for(const edges of [FACEMESH_CONTOURS,bridge]){
      connect(edges,3.2,'rgba(0,42,21,.5)');
      connect(edges,1.65,'#38ff87');
    }
    ctx.fillStyle='#abffbe';
    for(const i of [1,33,133,263,362,61,291,13,14,152,70,300]){
      ctx.beginPath();ctx.arc(points[i].x*w,points[i].y*h,2*unit,0,Math.PI*2);ctx.fill();
    }
    status.textContent='Face tracked';
  }
  let pending;
  async function update(id){
    if(id!==revision||!source||style.value==='off')return;
    if(working){requestAnimationFrame(()=>update(id));return}
    if(source===video && (video.readyState<2||performance.now()-last<48)){
      requestAnimationFrame(()=>update(id));return;
    }
    working=true;last=performance.now();
    try {
      if(!model){
        model=new FaceMesh({locateFile:file=>'/static/mesh/'+file});
        model.setOptions({maxNumFaces:1,refineLandmarks:false,minDetectionConfidence:.5,minTrackingConfidence:.5});
        model.onResults(r=>{if(pending===revision)draw(r.multiFaceLandmarks?.[0])});
      }
      pending=id;
      const w=source.videoWidth||source.naturalWidth,h=source.videoHeight||source.naturalHeight;
      if(w!==canvas.width||h!==canvas.height){canvas.width=w;canvas.height=h}
      await model.send({image:source});
    }catch(e){
      console.error(e);
      if(id===revision)status.textContent='Lines unavailable · try Chrome with graphics acceleration';
      return;
    }finally{working=false}
    if(source===video && id===revision)requestAnimationFrame(()=>update(id));
  }
  function show(input){
    source=input;revision++;
    ctx.clearRect(0,0,canvas.width,canvas.height);
    canvas.style.transform=input===video?'scaleX(-1)':'none';
    photo.hidden=input!==photo;
    status.textContent=style.value==='off'?'Lines off':input?'Starting tracker…':'Camera off';
    if(input)update(revision);
  }
  style.onchange=()=>show(source);
  return {show,async picture(file){
    const url=URL.createObjectURL(file);
    try{photo.src=url;await photo.decode();show(photo)}finally{URL.revokeObjectURL(url)}
  }};
}
