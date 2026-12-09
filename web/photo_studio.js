import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { mountPhotoLayers } from "./photo_layers.js";
import { defaultAdjustment, adjustmentFields } from "./photo_adjustments.js";

const MAX_PIXELS=8388608, MAX_HISTORY=32*1024*1024;
let lastGraphPhoto=null;
function bytes64(raw){const parts=[];for(let j=0;j<raw.length;j+=32768)parts.push(String.fromCharCode(...raw.subarray(j,j+32768)));return btoa(parts.join(""));}
const png=c=>c.toDataURL("image/png").split(",")[1];
function element(tag,text,cls) {
    const e=document.createElement(tag);
    if(text)e.textContent=text;
    if(cls)e.className=cls;
    return e;
}
function decode(src) {
    return new Promise((resolve,reject)=>{
        const i=new Image(); i.onload=()=>resolve(i); i.onerror=()=>reject(new Error("Cannot decode image")); i.src=src;
    });
}
function save(blob,name) {
    const url=URL.createObjectURL(blob), a=element("a");
    a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function render(host) {
    const root=element("section","","porosh-photo-studio");
    const toolbar=element("div","","ps-toolbar"), controls=element("div","","ps-controls");
    const stage=element("div","","ps-stage"), stack=element("div","","ps-stack");
    const image=element("canvas"), overlay=element("canvas","","ps-overlay");
    const draft=element("img","","ps-draft");draft.hidden=true;draft.alt="Reduced resolution adjustment preview";
    const histogram=element("canvas","","ps-histogram");histogram.width=256;histogram.height=84;histogram.setAttribute("aria-label","Image RGB histogram (display preview)");
    const mask=element("canvas"), original=element("canvas");
    const status=element("p","Open a photo to begin.","ps-status");status.setAttribute("role","status");
    const ctx=image.getContext("2d"), sel=mask.getContext("2d",{willReadFrequently:true});
    const ov=overlay.getContext("2d");
    let loaded=false,busy=false,disposed=false,history=[],redo=[],stroke=null,zoom=1,compare=false;
    let originalName="photo",lastRecipe=null,currentPNG=null,originalPNG=null,showSelection=true,referencePNG=null,donorPNG=null,currentSelectionPNG=null;
    const actions=[];
    let layerController=null;
    function documentSnapshot(){return {...snapshot(),layers:layerController?.getState()||null};}
    async function restoreDocument(s){await restore(s);layerController?.setState(s.layers||null);lastRecipe=null;referencePNG=null;donorPNG=null;cloneAnchor=null;}
    function button(label,fn,parent=toolbar) {
        const b=element("button",label);b.type="button";
        b.addEventListener("click",async()=>{if(busy||disposed)return;try{await fn()}catch(e){status.textContent=e.message||String(e)}});
        parent.append(b);actions.push(b);return b;
    }
    function field(label,value,min,max,step) {
        const wrap=element("label",label), input=element("input");
        input.type="number";input.value=value;input.min=min;input.max=max;input.step=step;
        wrap.append(input);controls.append(wrap);return input;
    }
    function requireImage(){if(!loaded)throw new Error("Open a photo first");}
    function setBusy(v){busy=v;for(let i=actions.length-1;i>=0;i--){if(!actions[i].isConnected)actions.splice(i,1);else actions[i].disabled=v;}}
    function size(w,h){
        if(!Number.isInteger(w)||!Number.isInteger(h)||w<1||h<1||w*h>MAX_PIXELS)throw new Error("Photo limit: 8 Mi pixels");
        for(const c of [image,overlay,mask]){c.width=w;c.height=h;}
        stack.style.aspectRatio=w+"/"+h;fit();
    }
    function fit(){stack.style.width=(zoom*100)+"%";}
    function drawHistogram(){
        if(!loaded)return;const c=element("canvas");const scale=Math.min(1,256/Math.max(image.width,image.height));c.width=Math.max(1,Math.round(image.width*scale));c.height=Math.max(1,Math.round(image.height*scale));const p=c.getContext("2d");p.drawImage(image,0,0,c.width,c.height);const pixels=p.getImageData(0,0,c.width,c.height).data;
        const bins=Array.from({length:3},()=>new Float64Array(64));for(let i=0;i<pixels.length;i+=4)for(let k=0;k<3;k++)bins[k][pixels[i+k]>>2]+=pixels[i+3]/255;
        const h=histogram.getContext("2d");h.fillStyle="#242126";h.fillRect(0,0,256,84);const max=Math.max(1,...bins.flatMap(a=>Array.from(a)));for(let k=0;k<3;k++){h.strokeStyle=["#ff7575","#80d89a","#7faaff"][k];h.beginPath();bins[k].forEach((v,i)=>{const x=i*255/63,y=83-v/max*80;if(i)h.lineTo(x,y);else h.moveTo(x,y);});h.stroke();}
    }
    function clearDraft(){draft.hidden=true;draft.removeAttribute("src");image.style.visibility="";}
    function drawOverlay(){
        const p=sel.getImageData(0,0,mask.width,mask.height),out=ov.createImageData(mask.width,mask.height);
        for(let i=0;i<p.data.length;i+=4){out.data[i]=220;out.data[i+1]=78;out.data[i+2]=125;out.data[i+3]=Math.round(p.data[i]*.30);}
        ov.putImageData(out,0,0);overlay.style.opacity=compare||!showSelection?"0":"1";
    }
    function snapshot(){return {image:currentPNG,selection:currentSelectionPNG||png(mask)};}
    function cost(items){return items.reduce((n,x)=>n+x.image.length+x.selection.length+(x.layers?.length||0),0)*2;}
    function record(){
        clearDraft();
        if(!loaded)return;
        const snap=documentSnapshot();redo=[];
        if(cost([snap])>MAX_HISTORY){history=[];status.textContent="Edit history exceeds the memory budget.";return;}
        history.push(snap);while(history.length>1&&cost(history)>MAX_HISTORY)history.shift();
    }
    async function restore(s){
        const [i,m]=await Promise.all([decode("data:image/png;base64,"+s.image),decode("data:image/png;base64,"+s.selection)]);
        if(i.width!==m.width||i.height!==m.height)throw new Error("Project mask mismatch");
        size(i.width,i.height);ctx.drawImage(i,0,0);sel.drawImage(m,0,0);currentPNG=s.image;currentSelectionPNG=s.selection;drawOverlay();loaded=true;clearDraft();drawHistogram();
    }
    async function open(file){
        if(busy)return;
        if(!file||file.size>(file.name.endsWith(".porosh.json")?96:24)*1024*1024)throw new Error("Image limit 24 MiB; project limit 96 MiB");
        setBusy(true);
        try{
            if(file.name.endsWith(".porosh.json")){
                const p=JSON.parse(await file.text());
                if(![1,2].includes(p.version)||typeof p.original!=="string"||!p.current)throw new Error("Unsupported project");
                const o=await decode("data:image/png;base64,"+p.original);
                if(o.width*o.height>MAX_PIXELS)throw new Error("Original exceeds photo limit");
                await restore(p.current);layerController?.setState(p.layers||null);original.width=o.width;original.height=o.height;original.getContext("2d").drawImage(o,0,0);
                originalPNG=p.original;originalName="photo";
            }else{
                const url=URL.createObjectURL(file);
                try{const i=await decode(url);size(i.width,i.height);ctx.drawImage(i,0,0);
                    original.width=i.width;original.height=i.height;original.getContext("2d").drawImage(i,0,0);
                    sel.fillStyle="white";sel.fillRect(0,0,i.width,i.height);currentSelectionPNG=null;drawOverlay();loaded=true;clearDraft();drawHistogram();
                    currentPNG=png(image);
                    // Preserve original straight-alpha PNG bytes, not canvas-premultiplied RGB.
                    const raw=new Uint8Array(await file.arrayBuffer());
                    if(raw.length>=8&&[137,80,78,71,13,10,26,10].every((v,j)=>raw[j]===v)){
                        const parts=[];for(let j=0;j<raw.length;j+=32768)parts.push(String.fromCharCode(...raw.subarray(j,j+32768)));
                        currentPNG=btoa(parts.join(""));
                    }
                    layerController?.setState(null);originalPNG=currentPNG;originalName=file.name.replace(/\.[^.]+$/,"")||"photo";
                }finally{URL.revokeObjectURL(url);}
            }
            history=[];redo=[];lastRecipe=null;referencePNG=null;donorPNG=null;compare=false;image.hidden=false;original.hidden=true;status.textContent=image.width+" × "+image.height+" · CPU";
        }finally{setBusy(false);}
    }
    const input=element("input");input.type="file";input.accept="image/*,.json";input.hidden=true;
    input.addEventListener("change",()=>open(input.files[0]).catch(e=>status.textContent=e.message));
    button("Open",()=>input.click());
    // Explicit transfer from the most recently executed Send node.
    button("Open graph photo",async()=>{
        if(!lastGraphPhoto)throw new Error("Run a Send to Photo Studio node first");
        setBusy(true);try{
            const token=lastGraphPhoto.token;
            async function fetchAsset(suffix){
                const q=new URLSearchParams({filename:token+suffix+".png",subfolder:"porosh_photo",type:"temp"});
                const r=await api.fetchApi("/view?"+q.toString());if(!r.ok)throw new Error("Graph transfer expired; rerun Send");
                return bytes64(new Uint8Array(await r.arrayBuffer()));
            }
            const [photo,selection]=await Promise.all([fetchAsset(""),fetchAsset("_mask")]);
            await restore({image:photo,selection});
            const o=await decode("data:image/png;base64,"+photo);
            original.width=o.width;original.height=o.height;original.getContext("2d").drawImage(o,0,0);
            layerController?.setState(null);originalPNG=photo;originalName="graph_photo";history=[];redo=[];lastRecipe=null;referencePNG=null;donorPNG=null;compare=false;image.hidden=false;original.hidden=true;drawOverlay();
            status.textContent=image.width+" × "+image.height+" · Graph photo loaded";
        }finally{setBusy(false);}
    });
    const transferField=element("input");transferField.type="text";transferField.readOnly=true;transferField.placeholder="Return transfer ID";transferField.setAttribute("aria-label","Photo transfer ID");
    button("Return to graph",async()=>{
        requireImage();setBusy(true);
        try{
            const response=await api.fetchApi("/porosh/photo/return",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(snapshot())});
            const r=await response.json();if(!response.ok)throw new Error(r.error||"Graph return failed");
            transferField.value=r.token;
            const selected=Object.values(app.canvas?.selected_nodes||{}).filter(n=>n.type==="PoroshPhotoReceive"||n.comfyClass==="PoroshPhotoReceive");
            if(selected.length===1){
                const widget=selected[0].widgets?.find(w=>w.name==="transfer_id");
                if(widget){widget.value=r.token;widget.callback?.(r.token);app.graph?.setDirtyCanvas?.(true,true);status.textContent="Returned to selected Receive node. Queue the graph when ready.";return;}
            }
            status.textContent="Photo returned. Copy transfer ID into a Receive from Photo Studio node.";
        }finally{setBusy(false);}
    });toolbar.append(transferField);
    button("Copy ID",async()=>{if(!transferField.value)throw new Error("Return a photo first");await navigator.clipboard.writeText(transferField.value);status.textContent="Transfer ID copied.";});
    const workspace=element("dialog","","ps-workspace");
    workspace.setAttribute("aria-label","Photo Studio full workspace");
    const home=document.createComment("Photo Studio home");
    const fullscreenButton=button("Full workspace",()=>{
        if(workspace.open){workspace.close();return;}
        root.before(home);document.body.append(workspace);workspace.append(root);workspace.showModal();fullscreenButton.textContent="Return to sidebar";
    });
    workspace.addEventListener("close",()=>{if(home.parentNode)home.replaceWith(root);workspace.remove();fullscreenButton.textContent="Full workspace";});
    button("Undo",async()=>{requireImage();if(history.length){setBusy(true);try{const s=history.pop();redo.push(documentSnapshot());while(redo.length>1&&cost(redo)+cost(history)>MAX_HISTORY)redo.shift();await restoreDocument(s);}finally{setBusy(false)}}});
    button("Redo",async()=>{requireImage();if(redo.length){setBusy(true);try{const s=redo.pop();history.push(documentSnapshot());while(history.length>1&&cost(redo)+cost(history)>MAX_HISTORY)history.shift();await restoreDocument(s);}finally{setBusy(false)}}});
    button("Fit",()=>{zoom=1;fit();});button("Zoom +",()=>{zoom=Math.min(4,zoom*1.25);fit();});
    button("Zoom −",()=>{zoom=Math.max(.25,zoom/1.25);fit();});
    button("Original",()=>{requireImage();clearDraft();compare=!compare;image.hidden=compare;original.hidden=!compare;drawOverlay();});
    button("Save project",()=>{requireImage();save(new Blob([JSON.stringify({version:2,original:originalPNG,current:snapshot(),layers:layerController?.getState()||null})],{type:"application/json"}),originalName+".porosh.json");});
    button("PNG",()=>{requireImage();const bytes=Uint8Array.from(atob(currentPNG),c=>c.charCodeAt(0));save(new Blob([bytes],{type:"image/png"}),originalName+"_edited.png");});
    button("JPEG",()=>{requireImage();const c=element("canvas");c.width=image.width;c.height=image.height;const x=c.getContext("2d");x.fillStyle="white";x.fillRect(0,0,c.width,c.height);x.drawImage(image,0,0);c.toBlob(b=>save(b,originalName+"_edited.jpg"),"image/jpeg",.95);});
    button("WebP",()=>{requireImage();image.toBlob(b=>save(b,originalName+"_edited.webp"),"image/webp",.95);});
    button("Mask PNG",()=>{requireImage();mask.toBlob(b=>save(b,originalName+"_selection.png"),"image/png");});
    button("Selection overlay",()=>{requireImage();showSelection=!showSelection;drawOverlay();});
    button("Last operation JSON",()=>{if(!lastRecipe)throw new Error("Apply an operation first");save(new Blob([lastRecipe],{type:"application/json"}),"porosh_recipe.json");});
    // Build portable presets explicitly, rather than recording manual pixel coordinates.
    const presetPanel=element("details","","ps-portrait");presetPanel.append(element("summary","Reusable batch recipe"));
    const policy=element("select");for(const v of ["whole image","per-file masks"])policy.append(element("option",v));
    const recipeCount=element("span","0 operations");let savedOps=[];
    presetPanel.append(policy,recipeCount);
    button("Add last operation to recipe",()=>{
        if(!lastRecipe)throw new Error("Apply an operation first");
        const op=JSON.parse(lastRecipe).ops[0];
        if(!op||["portrait_detail","tone_match","clone","select_rect","select_wand","crop"].includes(op.op)||op.op.startsWith("select_"))throw new Error("This operation needs per-image geometry or reference inputs");
        if(policy.value==="whole image"&&["repair","portrait_retouch","cutout"].includes(op.op))throw new Error("Choose per-file masks");
        if(savedOps.length>=24)throw new Error("Recipe limit: 24 operations");
        savedOps.push(op);recipeCount.textContent=savedOps.length+" operations";
    },presetPanel);
    button("Remove last recipe operation",()=>{savedOps.pop();recipeCount.textContent=savedOps.length+" operations";},presetPanel);
    button("Clear recipe",()=>{savedOps=[];recipeCount.textContent="0 operations";},presetPanel);
    button("Export batch recipe",()=>{
        if(!savedOps.length)throw new Error("Add operations first");
        if(policy.value==="whole image"&&savedOps.some(o=>["repair","portrait_retouch","cutout"].includes(o.op)))throw new Error("Use per-file masks");
        save(new Blob([JSON.stringify({version:1,ops:savedOps},null,2)],{type:"application/json"}),"photo_batch_recipe.json");
        status.textContent="Recipe exported. Use Photo Batch with "+policy.value+"; painted masks are not replayed automatically.";
    },presetPanel);
    controls.append(presetPanel);
    const maskInput=element("input");maskInput.type="file";maskInput.accept="image/*";maskInput.hidden=true;
    maskInput.addEventListener("change",async()=>{try{requireImage();const file=maskInput.files[0];if(!file||file.size>24*1024*1024)throw new Error("Invalid mask file");setBusy(true);const url=URL.createObjectURL(file);try{const m=await decode(url);if(m.width!==mask.width||m.height!==mask.height)throw new Error("Mask must match photo dimensions");record();currentSelectionPNG=null;sel.fillStyle="black";sel.fillRect(0,0,mask.width,mask.height);sel.drawImage(m,0,0);const d=sel.getImageData(0,0,mask.width,mask.height);for(let i=0;i<d.data.length;i+=4){const v=d.data[i];d.data[i]=d.data[i+1]=d.data[i+2]=v;d.data[i+3]=255;}sel.putImageData(d,0,0);drawOverlay();}finally{URL.revokeObjectURL(url);}}catch(e){status.textContent=e.message;}finally{setBusy(false);}});
    button("Import selection mask",()=>{requireImage();maskInput.click();});
    const mode=element("select");for(const x of ["Brush","Erase","Rectangle","Lasso","Wand","Clone source","Clone brush","Healing brush"]){const o=element("option",x);mode.append(o);}controls.append(mode);
    const brush=field("Brush px",24,1,256,1),wandTolerance=field("Wand tolerance",.12,0,1,.01);
    const selectMode=element("select");selectMode.setAttribute("aria-label","Selection mode");for(const m of ["replace","add","subtract"])selectMode.append(element("option",m));controls.append(selectMode);
    button("Select all",()=>{requireImage();record();currentSelectionPNG=null;sel.fillStyle="white";sel.fillRect(0,0,mask.width,mask.height);drawOverlay();},controls);
    button("Clear selection",()=>{requireImage();record();currentSelectionPNG=null;sel.fillStyle="black";sel.fillRect(0,0,mask.width,mask.height);drawOverlay();},controls);
    function coords(e){const r=overlay.getBoundingClientRect();return [(e.clientX-r.left)*mask.width/r.width,(e.clientY-r.top)*mask.height/r.height];}
    let cloneAnchor=null;
    function paint(a,b){
        sel.lineCap="round";sel.lineJoin="round";sel.lineWidth=Math.max(1,Math.min(256,Number(brush.value)||1));
        sel.strokeStyle=mode.value==="Erase"?"black":"white";sel.beginPath();sel.moveTo(...a);sel.lineTo(b[0]+.01,b[1]+.01);sel.stroke();
    }
    overlay.addEventListener("pointerdown",e=>{
        if(!loaded||busy||compare||e.button!==0)return;
        const p=coords(e);
        if(mode.value==="Clone source"){cloneAnchor=p.map(Math.floor);status.textContent="Clone source set; switch to Clone brush.";return;}
        if(["Clone brush","Healing brush"].includes(mode.value)){
            if(mode.value==="Clone brush"&&!cloneAnchor){status.textContent="Choose Clone source first.";return;}
            clearDraft();const old=snapshot();currentSelectionPNG=null;sel.fillStyle="black";sel.fillRect(0,0,mask.width,mask.height);
            stroke={id:e.pointerId,start:p,last:p,points:[p],repairMode:mode.value,old};overlay.setPointerCapture(e.pointerId);paint(p,p);drawOverlay();return;
        }
        if(mode.value==="Wand"){apply({op:"select_wand",x:Math.max(0,Math.min(mask.width-1,Math.floor(p[0]))),y:Math.max(0,Math.min(mask.height-1,Math.floor(p[1]))),tolerance:+wandTolerance.value,mode:selectMode.value}).catch(err=>status.textContent=err.message);return;}
        record();currentSelectionPNG=null;stroke={id:e.pointerId,start:p,last:p,points:[p]};overlay.setPointerCapture(e.pointerId);
        if(["Brush","Erase"].includes(mode.value)){paint(p,p);drawOverlay();}
    });
    overlay.addEventListener("pointermove",e=>{
        if(!stroke||stroke.id!==e.pointerId)return;const p=coords(e);
        if(stroke.repairMode||["Brush","Erase"].includes(mode.value)){paint(stroke.last,p);drawOverlay();}
        else if(mode.value==="Lasso"&&stroke.points.length<8192)stroke.points.push(p);
        stroke.last=p;
    });
    function end(e){
        if(!stroke||stroke.id!==e.pointerId)return;
        const p=coords(e);
        if(stroke.repairMode){const g=stroke;stroke=null;const selection=png(mask);const op=g.repairMode==="Clone brush"?{op:"clone",dx:Math.round(cloneAnchor[0]-g.start[0]),dy:Math.round(cloneAnchor[1]-g.start[1])}:{op:"repair",radius:3};
            setBusy(true);restore(g.old).then(()=>{setBusy(false);return apply(op,{selection},true);}).catch(err=>{setBusy(false);status.textContent=err.message;});return;}
        if(mode.value==="Rectangle"||mode.value==="Lasso"){
            if(selectMode.value==="replace"){sel.fillStyle="black";sel.fillRect(0,0,mask.width,mask.height);}sel.fillStyle=selectMode.value==="subtract"?"black":"white";
            if(mode.value==="Rectangle"){const a=stroke.start;sel.fillRect(Math.min(a[0],p[0]),Math.min(a[1],p[1]),Math.abs(a[0]-p[0]),Math.abs(a[1]-p[1]));}
            else{sel.beginPath();sel.moveTo(...stroke.points[0]);for(const pt of stroke.points)sel.lineTo(...pt);sel.closePath();sel.fill();}
        }
        stroke=null;drawOverlay();
    }
    overlay.addEventListener("pointerup",end);overlay.addEventListener("pointercancel",()=>{const g=stroke;stroke=null;if(g?.old){setBusy(true);restore(g.old).finally(()=>setBusy(false));}else drawOverlay();});
    async function apply(op,refs={},preserveSelection=false){
        requireImage();if(compare)throw new Error("Return to edited image first");
        const recipe=JSON.stringify({version:1,ops:[op]});
        setBusy(true);status.textContent="Applying CPU edit…";
        try{
            const old=snapshot();
            const response=await api.fetchApi("/porosh/photo/apply",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...old,recipe,bits:16,...refs})});
            const result=await response.json();if(!response.ok)throw new Error(result.error||"Edit failed");
            record();if(preserveSelection)result.selection=old.selection;await restore(result);lastRecipe=recipe;if(["crop","resize","rotate90","flip_horizontal","flip_vertical"].includes(op.op)){referencePNG=null;donorPNG=null;}const report=result.reports?.at(-1);status.textContent=report?.status==="unchanged"||report?.mode==="unchanged"?(report.reason||"No change"):(result.width+" × "+result.height+" · Applied "+op.op+(report?.synthetic?" (invented texture)":""));
        }finally{setBusy(false);}
    }
    const bright=field("Brightness",1,0,3,.05),contrast=field("Contrast",1,0,3,.05),sat=field("Saturation",1,0,3,.05),gamma=field("Gamma",1,.1,3,.05),exposure=field("Exposure",0,-4,4,.1),hue=field("Hue",0,-180,180,1),black=field("Black level",0,0,.99,.01),white=field("White level",1,.01,1,.01);
    function currentAdjust(){return {op:"adjust",brightness:+bright.value,contrast:+contrast.value,saturation:+sat.value,gamma:+gamma.value,exposure:+exposure.value,hue:+hue.value,black:+black.value,white:+white.value};}
    async function previewAdjustment(op){
        requireImage();if(compare)throw new Error("Return to edited image first");
        setBusy(true);
        try{
            const scale=Math.min(1,512/Math.max(image.width,image.height));
            function sample(c){const p=element("canvas");p.width=Math.max(1,Math.round(c.width*scale));p.height=Math.max(1,Math.round(c.height*scale));p.getContext("2d").drawImage(c,0,0,p.width,p.height);return png(p);}
            const start=performance.now(),response=await api.fetchApi("/porosh/photo/apply",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({image:sample(image),selection:sample(mask),recipe:JSON.stringify({version:1,ops:[op]}),bits:8})});
            const result=await response.json();if(!response.ok)throw new Error(result.error||"Preview failed");
            draft.src="data:image/png;base64,"+result.image;draft.hidden=false;image.style.visibility="hidden";status.textContent="Draft preview · "+result.width+" × "+result.height+" · "+Math.round(performance.now()-start)+" ms · Apply to commit full resolution.";
        }finally{setBusy(false);}
    }
    controls.append(histogram);
    button("Preview adjustments",()=>previewAdjustment(currentAdjust()),controls);
    button("Cancel preview",()=>{clearDraft();status.textContent="Preview discarded.";},controls);
    button("Apply adjustments",()=>apply(currentAdjust()),controls);
    const advanced=element("details","","ps-portrait");advanced.append(element("summary","Curves & colour balance"));controls.append(advanced);
    for(const [kind,label] of [["curves","Tone curves"],["color_balance","Colour balance"],["filter","Advanced filters"],["lut","LUT grading"],["preset","Finishing presets"]]){
        const panel=element("details","","ps-adjustment");panel.append(element("summary",label));advanced.append(panel);
        const op=defaultAdjustment(kind);
        adjustmentFields({host:panel,element,op,change:()=>{},isBusy:()=>busy||disposed});
        button("Preview "+label.toLowerCase(),()=>previewAdjustment(JSON.parse(JSON.stringify(op))),panel);
        button("Apply "+label.toLowerCase(),()=>apply(JSON.parse(JSON.stringify(op))),panel);
    }
    const fillColor=element("input");fillColor.type="color";fillColor.value="#808080";fillColor.setAttribute("aria-label","Fill colour");advanced.append(fillColor);
    button("Fill selected colour",()=>apply({op:"fill",color:fillColor.value}),advanced);
    const clone=element("details","","ps-portrait");clone.append(element("summary","Clone repair"));controls.append(clone);
    const dx=element("input"),dy=element("input");
    for(const [input,label] of [[dx,"Source offset X"],[dy,"Source offset Y"]]){
        input.type="number";input.value="0";input.step="1";input.min="-8191";input.max="8191";const l=element("label",label);l.append(input);clone.append(l);
    }
    clone.append(element("p","Select a small defect. Offset identifies the source relative to the selected region."));
    button("Clone into selection",()=>apply({op:"clone",dx:+dx.value,dy:+dy.value}),clone);
    const amount=field("Filter strength",.3,0,1,.05),radius=field("Radius",2,.1,32,.1);
    for(const preset of ["grayscale","blur","sharpen"])button(preset,()=>apply({op:"filter",preset,amount:+amount.value,radius:Math.min(16,+radius.value)}),controls);
    button("Invert selection",()=>apply({op:"select_invert"}),controls);
    const grow=field("Grow/shrink px",0,-32,32,1);
    button("Grow/shrink selection",()=>apply({op:"select_grow",pixels:+grow.value}),controls);
    button("Feather selection",()=>apply({op:"select_feather",radius:+radius.value}),controls);
    // Native model execution is opt-in and uses ComfyUI's own queue and memory manager.
    const modelSelect=element("select");modelSelect.setAttribute("aria-label","Background removal model");
    const cpuOption=element("option","CPU cutout (U2Net)");cpuOption.value="porosh_cpu";modelSelect.append(cpuOption);controls.append(modelSelect);
    button("Find background models",async()=>{
        const response=await api.fetchApi("/object_info/LoadBackgroundRemovalModel");
        if(!response.ok)throw new Error("Native background removal is unavailable");
        const data=await response.json(), field=data.LoadBackgroundRemovalModel?.input?.required?.bg_removal_name;
        const names=Array.isArray(field?.[0])?field[0]:field?.[1]?.options;
        modelSelect.replaceChildren(cpuOption);
        for(const name of names||[]){const o=element("option",name);o.value=name;modelSelect.append(o);}
        
        status.textContent=modelSelect.options.length+" local background models";
    },controls);
    button("Auto select subject (AI)",async()=>{
        requireImage();if(compare)throw new Error("Return to edited image first");
        if(!modelSelect.value||modelSelect.value==="Find installed models first")throw new Error("Select an installed native model first");
        setBusy(true);status.textContent="Submitting native background removal…";
        try{
            const data=new FormData(), bytes=Uint8Array.from(atob(currentPNG),c=>c.charCodeAt(0));
            data.append("image",new Blob([bytes],{type:"image/png"}),"photo_"+crypto.randomUUID()+".png");
            data.append("type","temp");data.append("subfolder","porosh_photo");
            const upload=await api.fetchApi("/upload/image",{method:"POST",body:data});
            if(!upload.ok)throw new Error("Photo upload failed");
            const file=await upload.json();
            const ref=[file.subfolder,file.name].filter(Boolean).join("/")+" [temp]";
            const prompt={
                "1":{class_type:"LoadImage",inputs:{image:ref}},
                "2":{class_type:"LoadBackgroundRemovalModel",inputs:{bg_removal_name:modelSelect.value}},
                "3":{class_type:"RemoveBackground",inputs:{bg_removal_model:["2",0],image:["1",0]}},
                "4":{class_type:"MaskToImage",inputs:{mask:["3",0]}},
                "5":{class_type:"PreviewImage",inputs:{images:["4",0]}}
            };
            if(modelSelect.value==="porosh_cpu"){delete prompt["2"];prompt["3"]={class_type:"PoroshPhotoCutout",inputs:{image:["1",0]}};}
            const submitted=await api.fetchApi("/prompt",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt,client_id:api.clientId})});
            const job=await submitted.json();if(!submitted.ok||!job.prompt_id)throw new Error("Native background graph rejected");
            status.textContent="Waiting for native queue; image unchanged.";
            let result;
            // Poll only during this explicitly requested operation; no idle polling.
            for(let i=0;i<180&&!disposed;i++){
                const history=await api.fetchApi("/history/"+encodeURIComponent(job.prompt_id));
                if(!history.ok)throw new Error("Cannot read native job history");
                const entry=(await history.json())[job.prompt_id];
                if(entry){if(entry.status?.status_str!=="success")throw new Error("Native background job failed");result=entry.outputs?.["5"]?.images?.[0];break;}
                await new Promise(resolve=>setTimeout(resolve,1000));
            }
            if(!result)throw new Error("No mask returned; check ComfyUI queue. The job may still be running.");
            const q=new URLSearchParams({filename:result.filename,subfolder:result.subfolder||"",type:result.type||"temp"});
            const response=await api.fetchApi("/view?"+q.toString());if(!response.ok)throw new Error("Could not retrieve mask");
            const url=URL.createObjectURL(await response.blob());
            try{
                const m=await decode(url);if(m.width!==mask.width||m.height!==mask.height)throw new Error("Native mask geometry mismatch");
                record();currentSelectionPNG=null;sel.fillStyle="black";sel.fillRect(0,0,mask.width,mask.height);sel.drawImage(m,0,0);showSelection=true;drawOverlay();
                status.textContent="Review selected subject, then choose Keep selected to remove background.";
            }finally{URL.revokeObjectURL(url);}
        }finally{setBusy(false);}
    },controls);
    button("Keep selected",()=>apply({op:"cutout"}),controls);
    button("Green key",()=>apply({op:"chroma",key:"green",despill:.5}),controls);
    button("Blue key",()=>apply({op:"chroma",key:"blue",despill:.5}),controls);
    const matte=element("select");matte.setAttribute("aria-label","Known matte colour");for(const v of ["none","white","black"])matte.append(element("option",v));controls.append(matte);
    const choke=field("Alpha choke px",0,-16,16,1),feather=field("Alpha feather px",0,0,16,.1),padding=field("Hidden RGB padding",0,0,8,1),despill=field("Edge despill",0,0,1,.05);
    const spillKey=element("select");spillKey.setAttribute("aria-label","Spill colour");for(const v of ["green","blue"])spillKey.append(element("option",v));controls.append(spillKey);
    button("Clean fringe",()=>apply({op:"alpha_polish",strength:+amount.value,matte:matte.value,choke:+choke.value,feather:+feather.value,padding:+padding.value,despill:+despill.value,spill_key:spillKey.value}),controls);
    const portrait=element("details","","ps-portrait");portrait.append(element("summary","Portrait & character finishing"));controls.append(portrait);
    const detailProfile=element("select");detailProfile.setAttribute("aria-label","Detail profile");for(const v of ["photoreal","photoreal_soft","painterly","faceted","faceted_painterly","anime_cel","auto"])detailProfile.append(element("option",v));portrait.append(detailProfile);
    const detailChannels=element("select");detailChannels.setAttribute("aria-label","Detail channels");for(const v of ["luminance","rgb"])detailChannels.append(element("option",v));portrait.append(detailChannels);
    const donorInput=element("input");donorInput.type="file";donorInput.accept="image/*";donorInput.hidden=true;portrait.append(donorInput);
    donorInput.addEventListener("change",async()=>{if(busy)return;try{requireImage();const f=donorInput.files[0];if(!f||f.size>24*1024*1024)throw new Error("Choose an aligned donor image");setBusy(true);const url=URL.createObjectURL(f);try{const d=await decode(url);if(d.width!==image.width||d.height!==image.height)throw new Error("Donor geometry must match");const c=element("canvas");c.width=d.width;c.height=d.height;c.getContext("2d").drawImage(d,0,0);donorPNG=png(c);status.textContent="Aligned donor loaded; confirm subject and region match.";}finally{URL.revokeObjectURL(url);}}catch(e){status.textContent=e.message;}finally{setBusy(false);}});
    button("Load aligned donor",()=>{requireImage();donorInput.click();},portrait);
    button("Restore selected detail",()=>{if(!donorPNG)throw new Error("Load a matching donor first");return apply({op:"portrait_detail",profile:detailProfile.value,channels:detailChannels.value,strength:+amount.value},{donor:donorPNG});},portrait);
    button("Capture tone reference",()=>{requireImage();referencePNG=snapshot().selection;status.textContent="Reference captured; select the target region next.";},portrait);
    button("Match selected tone",()=>{if(!referencePNG)throw new Error("Capture a separate tone reference first");return apply({op:"tone_match",strength:+amount.value,radius:Math.max(.5,+radius.value)},{reference:referencePNG});},portrait);
    for(const [label,mode] of [["Soften tone","soften_tone"],["Dodge","dodge"],["Burn","burn"],["Local contrast","local_contrast"],["Invent microtexture","microtexture"]])button(label,()=>apply({op:"portrait_retouch",mode,strength:+amount.value,radius:Math.max(.5,Math.min(16,+radius.value)),seed:0}),portrait);
    button("Repair selection",()=>apply({op:"repair",radius:Math.max(1,Math.min(16,+radius.value))}),controls);
    button("Rotate 90°",()=>apply({op:"rotate90"}),controls);
    button("Flip H",()=>apply({op:"flip_horizontal"}),controls);button("Flip V",()=>apply({op:"flip_vertical"}),controls);
    button("Crop selection",()=>{requireImage();const p=sel.getImageData(0,0,mask.width,mask.height).data;let l=mask.width,t=mask.height,r=-1,b=-1;for(let y=0;y<mask.height;y++)for(let x=0;x<mask.width;x++)if(p[(y*mask.width+x)*4]>127){l=Math.min(l,x);t=Math.min(t,y);r=Math.max(r,x);b=Math.max(b,y);}if(r<l)throw new Error("Select a crop area");return apply({op:"crop",x:l,y:t,width:r-l+1,height:b-t+1});},controls);
    const nw=field("Width",1024,1,8192,1),nh=field("Height",1024,1,8192,1);
    button("Resize",()=>apply({op:"resize",width:+nw.value,height:+nh.value}),controls);
    layerController=mountPhotoLayers({host:controls,element,button,decode,png,save,requireImage,status,setBusy,isBusy:()=>busy||disposed,
        baseImage:()=>({image:currentPNG,width:image.width,height:image.height}),
        recordDocument:record,undoDocument:()=>actions.find(b=>b.textContent==="Undo")?.click(),redoDocument:()=>actions.find(b=>b.textContent==="Redo")?.click(),
        canvasSelection:()=>{requireImage();return snapshot();},
        loadMaskCanvas:async(source,selection)=>{requireImage();if(compare)throw new Error("Return to edited image first");setBusy(true);try{
            if(!selection){const im=await decode("data:image/png;base64,"+source);const c=element("canvas");c.width=im.width;c.height=im.height;const p=c.getContext("2d");p.fillStyle="white";p.fillRect(0,0,c.width,c.height);selection=png(c);}
            record();await restore({image:source,selection});referencePNG=null;donorPNG=null;lastRecipe=null;showSelection=true;drawOverlay();
        }finally{setBusy(false);}},
        applyComposite:async result=>{requireImage();record();const c=element("canvas");c.width=result.width;c.height=result.height;const p=c.getContext("2d");p.fillStyle="white";p.fillRect(0,0,c.width,c.height);await restore({image:result.image,selection:png(c)});referencePNG=null;donorPNG=null;lastRecipe=null;}
    });
    stage.addEventListener("dragover",e=>e.preventDefault());
    stage.addEventListener("drop",e=>{e.preventDefault();if(!busy)open(e.dataTransfer.files[0]).catch(err=>status.textContent=err.message);});
    root.addEventListener("paste",e=>{const f=[...(e.clipboardData?.files||[])][0];if(f&&!busy){e.preventDefault();open(f).catch(err=>status.textContent=err.message);}});
    const backdrop=element("select");backdrop.setAttribute("aria-label","Preview background");for(const v of ["checkerboard","black","white","#39768a"])backdrop.append(element("option",v));backdrop.addEventListener("change",()=>stage.style.background=backdrop.value==="checkerboard"?"":backdrop.value);toolbar.append(backdrop);
    root.tabIndex=0;
    root.addEventListener("keydown",e=>{if(e.target.matches("input,select,textarea")||busy||!loaded)return;if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="z"){e.preventDefault();const b=actions.find(b=>b.textContent===(e.shiftKey?"Redo":"Undo"));b?.click();}});
    original.hidden=true;stack.append(image,original,draft,overlay);stage.append(stack);
    root.append(element("h2","Photo Studio"),element("p","CPU editing · selection white = edit · native layer tools remain available in the graph."),input,maskInput,toolbar,stage,controls,status);host.replaceChildren(root);
    return ()=>{disposed=true;if(workspace.open)workspace.close();workspace.remove();home.remove();root.remove();};
}
app.registerExtension({name:"Porosh.PhotoStudio",setup(){
    if(typeof app.extensionManager?.registerSidebarTab!=="function")return;
    api.addEventListener("executed",e=>{const t=e.detail?.output?.porosh_photo?.[0];if(t&&/^[a-f0-9]{32}$/.test(t.token))lastGraphPhoto=t;});
    const link=element("link");link.rel="stylesheet";link.href=new URL("./photo_studio.css",import.meta.url).href;document.head.append(link);
    app.extensionManager.registerSidebarTab({id:"porosh-photo-studio",title:"Photo Studio",icon:"porosh-sidebar-icon",type:"custom",render});
}});
