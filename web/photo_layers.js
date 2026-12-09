import { api } from "../../scripts/api.js";
import { adjustmentKinds, defaultAdjustment, adjustmentFields } from "./photo_adjustments.js";

// Native raster composition only. The editor stores a small portable layer document;
// no browser-side blending or duplicate image-processing engine.
export function mountPhotoLayers({host,element,button,decode,png,save,requireImage,baseImage,recordDocument,undoDocument,redoDocument,canvasSelection,loadMaskCanvas,applyComposite,status,setBusy,isBusy}) {
    const panel=element("details","","ps-layer-panel");
    panel.append(element("summary","Layers · native compositor"));
    const tools=element("div","","ps-toolbar"),list=element("div","","ps-layer-list");
    const preview=element("img","","ps-layer-preview");preview.alt="Composite preview";preview.hidden=true;
    const viewport=element("div","","ps-layer-viewport"),guide=element("div","","ps-layer-guide");guide.hidden=true;viewport.append(preview,guide);
    const transform=element("select");transform.setAttribute("aria-label","Canvas transform");for(const v of ["Move","Scale","Rotate"]){transform.append(element("option",v));}tools.append(transform);
    let layers=[],width=0,height=0,revision=0,previewRevision=-1,result=null,selected=-1;
    const MAX_PIXELS=4194304,MAX_TOTAL=8388608;
    function change(){revision++;previewRevision=-1;result=null;preview.hidden=true;guide.hidden=true;}
    function snapshot(){return layers.length?JSON.stringify({width,height,layers,selected}):null;}
    function record(){recordDocument();}
    function restoreState(s){const d=s?JSON.parse(s):{width:0,height:0,layers:[],selected:-1};if(!Array.isArray(d.layers)||d.layers.length>8||d.layers.length&&(!Number.isInteger(d.width)||!Number.isInteger(d.height)||d.width<1||d.height<1||d.width*d.height>MAX_PIXELS))throw new Error("Invalid document layer state");
        if(d.layers.some(l=>!l||typeof l.image!=="string"||typeof l.name!=="string"||typeof l.source_pixels!=="number"||l.source_pixels<1)||d.layers.reduce((n,l)=>n+l.source_pixels,0)>MAX_TOTAL)throw new Error("Invalid document layer budget");
        width=d.width;height=d.height;layers=d.layers;selected=Math.min(layers.length-1,d.selected??layers.length-1);change();render();}
    function undoLayer(){undoDocument();}
    function redoLayer(){redoDocument();}
    function field(row,label,value,type,fn,min,max,step) {
        const l=element("label",label),i=element("input");i.type=type;
        if(type==="checkbox")i.checked=value;else i.value=value;
        if(min!==undefined)i.min=min;if(max!==undefined)i.max=max;if(step!==undefined)i.step=step;
        i.addEventListener("change",()=>{if(isBusy())return;record();fn(type==="checkbox"?i.checked:type==="number"?Number(i.value):i.value);change();});
        l.append(i);row.append(l);
    }
    function localButton(row,label,fn){const a=element("button",label);a.type="button";a.addEventListener("click",()=>{if(isBusy())return;record();fn();change();render();});row.append(a);}
    function render(){
        list.replaceChildren();
        for(let i=layers.length-1;i>=0;i--){
            const layer=layers[i],row=element("details","","ps-layer-row");
            row.open=i===layers.length-1;const heading=element("summary");const thumb=element("img","","ps-layer-thumb");thumb.src="data:image/png;base64,"+layer.image;thumb.alt="";heading.append(thumb,document.createTextNode((i+1)+". "+layer.name));row.append(heading);
            const select=element("button",selected===i?"Selected layer":"Select layer");select.type="button";select.setAttribute("aria-pressed",String(selected===i));select.addEventListener("click",()=>{if(isBusy())return;selected=i;render();});row.append(select);
            const inner=element("div","","ps-layer-fields");
            if(layer.design){
                const d=layer.design,design=element("details");design.append(element("summary","Edit "+d.kind));
                const revise=(key,v)=>{d[key]=v;layer.image=renderDesign(d,layer.source_width,layer.source_height);render();};
                if(d.kind==="text"){field(design,"Text",d.text,"text",v=>revise("text",v.slice(0,200)));field(design,"Font size",d.size,"number",v=>revise("size",Math.max(8,Math.min(512,v))),8,512,1);field(design,"Text colour",d.color,"color",v=>revise("color",v));}
                else{field(design,"Start colour",d.start,"color",v=>revise("start",v));field(design,"End colour",d.end,"color",v=>revise("end",v));field(design,"Angle",d.angle,"number",v=>revise("angle",v),-360,360,1);}
                inner.append(design);
            }
            field(inner,"Name",layer.name,"text",v=>{layer.name=v.slice(0,80);render();});
            field(inner,"Visible",layer.visible,"checkbox",v=>layer.visible=v);
            field(inner,"Opacity",layer.opacity,"number",v=>layer.opacity=v,0,1,.05);
            field(inner,"X",layer.x,"number",v=>layer.x=v,-4096,4096,1);
            field(inner,"Y",layer.y,"number",v=>layer.y=v,-4096,4096,1);
            field(inner,"Width",layer.width,"number",v=>layer.width=v,1,4096,1);
            field(inner,"Height",layer.height,"number",v=>layer.height=v,1,4096,1);
            field(inner,"Rotation",layer.rotation,"number",v=>layer.rotation=v,-360,360,1);
            field(inner,"Flip H",layer.flip_h,"checkbox",v=>layer.flip_h=v);
            field(inner,"Flip V",layer.flip_v,"checkbox",v=>layer.flip_v=v);
            const blend=element("select");blend.setAttribute("aria-label","Layer blend");
            for(const mode of ["normal","multiply","screen","overlay","darken","lighten","difference"]){const o=element("option",mode);o.value=mode;blend.append(o);}
            blend.value=layer.blend;blend.addEventListener("change",()=>{if(isBusy())return;record();layer.blend=blend.value;change();});inner.append(blend);
            localButton(inner,"Move up",()=>{if(i<layers.length-1){[layers[i],layers[i+1]]=[layers[i+1],layers[i]];selected=i+1;}});
            localButton(inner,"Move down",()=>{if(i>0){[layers[i],layers[i-1]]=[layers[i-1],layers[i]];selected=i-1;}});
            localButton(inner,"Remove",()=>{layers.splice(i,1);selected=Math.min(i,layers.length-1);});
            const fx=element("details");fx.append(element("summary","Layer effects"));
            for(const [key,label,def,min,max,step] of [["outline_width","Outline width",0,0,32,1],["shadow_opacity","Shadow opacity",0,0,1,.05],["shadow_x","Shadow X",8,-64,64,1],["shadow_y","Shadow Y",8,-64,64,1],["shadow_blur","Shadow blur",4,0,16,.5]])field(fx,label,layer[key]??def,"number",v=>layer[key]=v,min,max,step);
            field(fx,"Outline colour",layer.outline_color||"#ffffff","color",v=>layer.outline_color=v);
            field(fx,"Shadow colour",layer.shadow_color||"#000000","color",v=>layer.shadow_color=v);
            inner.append(fx);
            const masks=element("details","","ps-layer-masks");masks.append(element("summary","Masks · white keeps / edits"));
            for(const [key,label] of [["layer_mask","Opacity mask"],["adjustment_mask","Adjustment mask"]]){
                const line=element("div","","ps-layer-fields");line.append(element("span",label+(layer[key]?" · attached":" · none")));
                if(layer[key]){const thumb=element("img","","ps-mask-thumb");thumb.src="data:image/png;base64,"+layer[key];thumb.alt=label;line.append(thumb);}
                button("Paint "+label.toLowerCase(),async()=>{await loadMaskCanvas(layer.image,layer[key]||null);status.textContent="Paint selection on this source; then capture it back as "+label.toLowerCase()+".";},line);
                button("Capture "+label.toLowerCase(),()=>{
                    const v=canvasSelection();if(v.image!==layer.image)throw new Error("Load this layer source with Paint mask first; selection must match the source exactly");
                    record();layer[key]=v.selection;change();render();status.textContent=label+" captured without changing source pixels.";
                },line);
                localButton(line,"Clear "+label.toLowerCase(),()=>delete layer[key]);masks.append(line);
            }
            inner.append(masks);
            const adj=element("details","","ps-layer-adjustments");adj.append(element("summary","Editable adjustments · "+(layer.adjustments||[]).length));adj.open=Boolean(layer.adjustments?.length);inner.append(adj);
            layer.adjustments=layer.adjustments||[];
            button("Save colour preset",()=>save(new Blob([JSON.stringify({version:1,adjustments:layer.adjustments})],{type:"application/json"}),"photo.porosh-preset.json"),adj);
            const presetInput=element("input");presetInput.type="file";presetInput.accept=".json";presetInput.hidden=true;adj.append(presetInput);
            button("Load colour preset",()=>presetInput.click(),adj);
            presetInput.addEventListener("change",async()=>{try{const f=presetInput.files[0];if(!f||isBusy())return;if(f.size>4000000)throw new Error("Preset exceeds 4 MB");const d=JSON.parse(await f.text());if(d.version!==1||!Array.isArray(d.adjustments)||d.adjustments.length>8||d.adjustments.some(o=>!o||!adjustmentKinds.includes(o.op)))throw new Error("Invalid colour preset");if(isBusy()||!layers.includes(layer))return;record();layer.adjustments=d.adjustments;change();render();}catch(e){status.textContent=e.message;}finally{presetInput.value="";}});

            const kind=element("select");kind.setAttribute("aria-label","New layer adjustment");for(const v of adjustmentKinds){const o=element("option",v.replaceAll("_"," "));o.value=v;kind.append(o);}adj.append(kind);
            localButton(adj,"Add adjustment",()=>{if(layer.adjustments.length>=8){status.textContent="Eight adjustments per layer";return;}layer.adjustments.push(defaultAdjustment(kind.value));});
            layer.adjustments.forEach((op,j)=>{
                const item=element("details","","ps-adjustment");item.append(element("summary",(j+1)+". "+op.op.replaceAll("_"," ")));item.open=j===layer.adjustments.length-1;
                // Capture the pre-change snapshot before common controls mutate their operation.
                item.addEventListener("change",e=>{if(!isBusy()&&e.target.matches("input,select"))record();},true);
                adjustmentFields({host:item,element,op,change,beforeDrag:record,isBusy});
                localButton(item,"Move adjustment up",()=>{if(j>0)[layer.adjustments[j-1],layer.adjustments[j]]=[op,layer.adjustments[j-1]];});
                localButton(item,"Move adjustment down",()=>{if(j<layer.adjustments.length-1)[layer.adjustments[j+1],layer.adjustments[j]]=[op,layer.adjustments[j+1]];});
                localButton(item,"Remove adjustment",()=>layer.adjustments.splice(j,1));
                adj.append(item);
            });
            row.append(inner);list.append(row);
        }
    }
    function layer(image,name,w,h){return {image,name,width:w,height:h,x:0,y:0,rotation:0,opacity:1,visible:true,blend:"normal",flip_h:false,flip_v:false,source_pixels:w*h,adjustments:[]};}
    function renderDesign(d,w,h){
        const c=element("canvas");c.width=w;c.height=h;const ctx=c.getContext("2d");
        if(d.kind==="text"){ctx.font=d.size+"px sans-serif";ctx.fillStyle=d.color;ctx.textBaseline="middle";ctx.textAlign="center";ctx.fillText(d.text,w/2,h/2,Math.max(1,w-8));}
        else{const a=d.angle*Math.PI/180,dx=Math.cos(a),dy=Math.sin(a),r=(Math.abs(dx)*w+Math.abs(dy)*h)/2;const g=ctx.createLinearGradient(w/2-dx*r,h/2-dy*r,w/2+dx*r,h/2+dy*r);g.addColorStop(0,d.start);g.addColorStop(1,d.end);ctx.fillStyle=g;ctx.fillRect(0,0,w,h);}
        return png(c);
    }
    function addDesign(kind){
        if(!layers.length)throw new Error("Start layer project first");if(layers.length>=8)throw new Error("Layer limit: eight");
        const w=width,h=kind==="text"?Math.min(height,256):height;
        if(layers.reduce((n,l)=>n+l.source_pixels,0)+w*h>MAX_TOTAL)throw new Error("Layer source pixel budget exceeded");
        const design=kind==="text"?{kind,text:"Your text",size:Math.min(72,Math.max(8,Math.floor(h/3))),color:"#ffffff"}:{kind,start:"#000000",end:"#ffffff",angle:0};
        const l={...layer(renderDesign(design,w,h),kind==="text"?"Text":"Gradient",w,h),design,source_width:w,source_height:h};
        record();layers.push(l);selected=layers.length-1;change();render();
    }
    async function parseImage(file){
        if(!file||file.size>24*1024*1024)throw new Error("Choose an image under 24 MiB");
        const url=URL.createObjectURL(file);
        try{
            const im=await decode(url);if(im.width*im.height>MAX_PIXELS)throw new Error("Layer exceeds pixel budget");
            const c=element("canvas");c.width=im.width;c.height=im.height;c.getContext("2d").drawImage(im,0,0);
            const bytes=new Uint8Array(await file.arrayBuffer());let data=png(c);
            if(bytes.length>=8&&[137,80,78,71,13,10,26,10].every((v,i)=>v===bytes[i])){
                const parts=[];for(let j=0;j<bytes.length;j+=32768)parts.push(String.fromCharCode(...bytes.subarray(j,j+32768)));data=btoa(parts.join(""));
            }
            return {...layer(data,file.name.slice(0,80),im.width,im.height),source_pixels:im.width*im.height};
        }finally{URL.revokeObjectURL(url);}
    }
    button("Start layer project",()=>{
        requireImage();const b=baseImage();if(b.width*b.height>MAX_PIXELS)throw new Error("Layer canvas limit: 4 Mi pixels");record();width=b.width;height=b.height;layers=[layer(b.image,"Base",width,height)];selected=0;change();render();
        status.textContent="Layer project started from current photo. Edits are separate until Apply composite.";
    },tools);
    const fileInput=element("input");fileInput.type="file";fileInput.accept="image/*";fileInput.hidden=true;
    fileInput.addEventListener("change",async()=>{if(isBusy())return;try{if(!layers.length)throw new Error("Start layer project first");if(layers.length>=8)throw new Error("Layer limit: eight");setBusy(true);
        const l=await parseImage(fileInput.files[0]);if(layers.reduce((n,x)=>n+x.source_pixels,0)+l.source_pixels>MAX_TOTAL)throw new Error("Layer source pixel budget exceeded");record();layers.push(l);selected=layers.length-1;change();render();
    }catch(e){status.textContent=e.message;}finally{setBusy(false);fileInput.value="";}});
    button("Add raster layer",()=>fileInput.click(),tools);
    button("Add text layer",()=>addDesign("text"),tools);button("Add gradient layer",()=>addDesign("gradient"),tools);
    button("Undo layers",undoLayer,tools);button("Redo layers",redoLayer,tools);
    async function previewLayers(){
        if(!layers.length)throw new Error("Start a layer project first");setBusy(true);
        try{
            const payload={width,height,layers,bits:16};const response=await api.fetchApi("/porosh/photo/compose",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
            const r=await response.json();if(!response.ok)throw new Error(r.error||"Native composition failed");
            result=r;previewRevision=revision;preview.src="data:image/png;base64,"+r.image;preview.hidden=false;status.textContent="Native layer preview ready.";
        }finally{setBusy(false);}
    }
    button("Preview layers",previewLayers,tools);
    let gesture=null;
    function drawGuide(l){
        guide.hidden=false;guide.style.left=(100*l.x/width)+"%";guide.style.top=(100*l.y/height)+"%";
        guide.style.width=(100*l.width/width)+"%";guide.style.height=(100*l.height/height)+"%";guide.style.transform="rotate("+l.rotation+"deg)";
    }
    preview.addEventListener("pointerdown",e=>{
        if(isBusy()||!result||selected<0||!layers[selected]||e.button!==0)return;
        const l=layers[selected],r=preview.getBoundingClientRect();
        gesture={id:e.pointerId,index:selected,startX:e.clientX,startY:e.clientY,sx:width/r.width,sy:height/r.height,original:{...l},draft:{...l},mode:transform.value};
        preview.setPointerCapture(e.pointerId);drawGuide(gesture.draft);e.preventDefault();
    });
    preview.addEventListener("pointermove",e=>{
        if(!gesture||gesture.id!==e.pointerId)return;
        const g=gesture,l=g.original,dx=(e.clientX-g.startX)*g.sx,dy=(e.clientY-g.startY)*g.sy;
        const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
        if(g.mode==="Move"){g.draft.x=Math.round(clamp(l.x+dx,-4096,4096));g.draft.y=Math.round(clamp(l.y+dy,-4096,4096));}
        else if(g.mode==="Scale"){const scale=clamp(1+dx/Math.max(1,l.width),.05,Math.min(4096/l.width,4096/l.height,Math.sqrt(MAX_PIXELS/(l.width*l.height))));g.draft.width=Math.max(1,Math.round(l.width*scale));g.draft.height=Math.max(1,Math.round(l.height*scale));}
        else g.draft.rotation=clamp(Math.round(l.rotation+dx),-360,360);
        drawGuide(g.draft);
    });
    preview.addEventListener("pointerup",async e=>{
        if(!gesture||gesture.id!==e.pointerId)return;
        const g=gesture;gesture=null;guide.hidden=true;
        if(isBusy()||!layers[g.index])return;
        record();Object.assign(layers[g.index],g.draft);change();render();
        try{await previewLayers();}catch(err){status.textContent=err.message;}
    });
    preview.addEventListener("pointercancel",()=>{gesture=null;guide.hidden=true;});
    button("Apply composite",async()=>{
        if(!result||previewRevision!==revision)throw new Error("Preview current layer settings first");
        setBusy(true);try{await applyComposite(result);status.textContent="Composite applied; editable layer project retained.";}finally{setBusy(false);}
    },tools);
    button("Export composite PNG",()=>{if(!result||previewRevision!==revision)throw new Error("Preview current layer settings first");const bytes=Uint8Array.from(atob(result.image),c=>c.charCodeAt(0));save(new Blob([bytes],{type:"image/png"}),"photo_composite.png");},tools);
    button("Save layer project",()=>{if(!layers.length)throw new Error("Start a layer project first");save(new Blob([JSON.stringify({version:2,width,height,layers})],{type:"application/json"}),"photo.porosh-layers.json");},tools);
    const project=element("input");project.type="file";project.accept=".json";project.hidden=true;
    project.addEventListener("change",async()=>{if(isBusy())return;try{const f=project.files[0];if(!f||f.size>48*1024*1024)throw new Error("Invalid layer project size");setBusy(true);
        const data=JSON.parse(await f.text());
        if(![1,2].includes(data.version)||!Number.isInteger(data.width)||!Number.isInteger(data.height)||data.width<1||data.height<1||data.width*data.height>MAX_PIXELS||!Array.isArray(data.layers)||data.layers.length<1||data.layers.length>8)throw new Error("Invalid layer project");
        let total=0;const next=[];
        for(const l of data.layers){if(typeof l.image!=="string"||typeof l.name!=="string")throw new Error("Invalid layer record");const im=await decode("data:image/png;base64,"+l.image);total+=im.width*im.height;if(total>MAX_TOTAL)throw new Error("Layer source pixel budget exceeded");if(l.adjustments!==undefined&&(!Array.isArray(l.adjustments)||l.adjustments.length>8||l.adjustments.some(o=>!o||!adjustmentKinds.includes(o.op))))throw new Error("Invalid layer adjustments");for(const k of ["layer_mask","adjustment_mask"]){if(l[k]!=null){if(typeof l[k]!=="string")throw new Error("Invalid layer mask");const m=await decode("data:image/png;base64,"+l[k]);if(m.width!==im.width||m.height!==im.height)throw new Error("Layer mask geometry mismatch");}}next.push({...layer(l.image,l.name.slice(0,80),im.width,im.height),...l,source_pixels:im.width*im.height});}
        record();width=data.width;height=data.height;layers=next;selected=layers.length-1;change();render();status.textContent="Editable layer project reopened.";
    }catch(e){status.textContent=e.message;}finally{setBusy(false);project.value="";}});
    button("Open layer project",()=>project.click(),tools);
    async function oraRequest(action,payload){
        const response=await api.fetchApi("/porosh/photo/ora/"+action,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
        const r=await response.json();if(!response.ok)throw new Error(r.error||"OpenRaster exchange failed");return r;
    }
    const oraInput=element("input");oraInput.type="file";oraInput.accept=".ora";oraInput.hidden=true;
    button("Export OpenRaster",async()=>{if(!layers.length)throw new Error("Start a layer project first");setBusy(true);try{const r=await oraRequest("export",{width,height,layers,bits:8});save(new Blob([Uint8Array.from(atob(r.ora),c=>c.charCodeAt(0))],{type:"image/openraster"}),"photo.ora");status.textContent="OpenRaster saved; effects and transforms baked into raster layers.";}finally{setBusy(false);}},tools);
    button("Import OpenRaster",()=>oraInput.click(),tools);
    oraInput.addEventListener("change",async()=>{if(isBusy())return;try{const f=oraInput.files[0];if(!f||f.size>48*1024*1024)throw new Error("Choose an ORA under 48 MiB");setBusy(true);const bytes=new Uint8Array(await f.arrayBuffer()),parts=[];for(let i=0;i<bytes.length;i+=32768)parts.push(String.fromCharCode(...bytes.subarray(i,i+32768)));const d=await oraRequest("import",{ora:btoa(parts.join(""))});record();width=d.width;height=d.height;layers=d.layers;selected=layers.length-1;change();render();status.textContent="OpenRaster imported as editable raster layers.";}catch(e){status.textContent=e.message;}finally{setBusy(false);oraInput.value="";}});
    panel.append(tools,fileInput,project,oraInput,list,viewport);host.append(panel);
    return {getState:snapshot,setState:restoreState};
}
