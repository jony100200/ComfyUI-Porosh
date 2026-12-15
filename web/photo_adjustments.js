// Common controls for direct photo edits and non-destructive layer adjustments.
// No image-processing logic in the browser.
export const filterKinds=["grayscale","blur","sharpen","invert","posterize","bilateral","high_pass_soft","vignette","bloom","vibrance","temperature","tint","kuwahara","anisotropic_smooth","edge_boost","channel_mixer","auto_levels","levels"];
export const finishingPresets=["portrait_polish_v1","texture_cleanup_v1","texture_color_variation_v1","bg_cutout_finish_v1","sprite_readability_v1","pbr_prep_v1","gmic_kuwahara_paint_v1","gmic_sharp_abstract_v1","gmic_vector_painting_v1","gmic_smooth_bilateral_v1","gmic_anisotropic_paint_v1","repair_seam_cleanup_v1","repair_patch_cleanup_v1","art_sprite_stylize_v1","art_sprite_poster_v1","gmic_dreamy_glow_v1","gmic_dramatic_vignette_v1","graphite_pro_portrait_v1"];
export const adjustmentKinds=["adjust","curves","color_balance","filter","lut","preset"];
export function defaultAdjustment(kind){
    if(kind==="preset")return {op:kind,name:finishingPresets[0]};
    if(kind==="adjust")return {op:kind,brightness:1,contrast:1,saturation:1,gamma:1,exposure:0,hue:0};
    if(kind==="curves")return {op:kind,channel:"rgb",points:[[0,0],[.25,.25],[.5,.5],[.75,.75],[1,1]],strength:1};
    if(kind==="color_balance")return {op:kind,shadows:[0,0,0],midtones:[0,0,0],highlights:[0,0,0],preserve_luma:true,strength:1};
    if(kind==="lut")return {op:kind,cube:"LUT_3D_SIZE 2\n0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n0 1 1\n1 1 1".replaceAll("\n","\n"),strength:1};
    return {op:"filter",preset:"sharpen",amount:0,radius:1};
}
export function adjustmentFields({host,element,op,change,beforeDrag=()=>{},isBusy=()=>false}){
    function number(label,value,min,max,step,onChange){
        const wrap=element("label",label),input=element("input");
        input.type="number";input.min=min;input.max=max;input.step=step;input.value=value;
        input.addEventListener("change",()=>{if(isBusy()){input.value=value;return;}
            const n=Number(input.value);if(!input.value||!Number.isFinite(n)||n<min||n>max){input.value=value;return;}
            value=n;onChange(n);change();});
        wrap.append(input);host.append(wrap);return input;
    }
    function choice(label,values,value,onChange){
        const wrap=element("label",label),input=element("select");
        for(const v of values){const o=element("option",v);o.value=v;input.append(o);}
        input.value=value;input.addEventListener("change",()=>{if(isBusy()){input.value=value;return;}value=input.value;onChange(value);change();});wrap.append(input);host.append(wrap);
    }
    if(op.op==="adjust"){
        for(const [key,label,def,min,max,step] of [
            ["brightness","Brightness",1,0,3,.05],["contrast","Contrast",1,0,3,.05],
            ["saturation","Saturation",1,0,3,.05],["gamma","Gamma",1,.1,3,.05],
            ["exposure","Exposure",0,-4,4,.1],["hue","Hue",0,-180,180,1],
            ["black","Black level",0,0,.99,.01],["white","White level",1,.01,1,.01],
            ["strength","Strength",1,0,1,.05]
        ])number(label,op[key]??def,min,max,step,v=>op[key]=v);
    }else if(op.op==="curves"){
        choice("Curve channel",["rgb","red","green","blue"],op.channel||"rgb",v=>op.channel=v);
        if(!Array.isArray(op.points))op.points=defaultAdjustment("curves").points;
        const c=element("canvas","","ps-curve");c.width=256;c.height=160;c.setAttribute("role","img");c.setAttribute("aria-label","Tone curve preview");host.append(c);
        function paint(){
            const p=c.getContext("2d");p.fillStyle="#242126";p.fillRect(0,0,c.width,c.height);p.strokeStyle="#524752";
            for(let i=1;i<4;i++){p.beginPath();p.moveTo(i*c.width/4,0);p.lineTo(i*c.width/4,c.height);p.stroke();p.beginPath();p.moveTo(0,i*c.height/4);p.lineTo(c.width,i*c.height/4);p.stroke();}
            p.strokeStyle="#777";p.beginPath();p.moveTo(0,c.height);p.lineTo(c.width,0);p.stroke();
            p.strokeStyle="#e1a6be";p.lineWidth=2;p.beginPath();op.points.forEach(([x,y],i)=>{if(i)p.lineTo(x*(c.width-1),(1-y)*(c.height-1));else p.moveTo(x*(c.width-1),(1-y)*(c.height-1));});p.stroke();
            p.fillStyle="#e1a6be";for(const [x,y] of op.points){p.beginPath();p.arc(x*(c.width-1),(1-y)*(c.height-1),4,0,2*Math.PI);p.fill();}
        }
        const inputs=op.points.map((pt,i)=>number("Curve "+Math.round(pt[0]*100)+"%",pt[1],0,1,.01,v=>{op.points[i][1]=v;paint();}));
        number("Strength",op.strength??1,0,1,.05,v=>op.strength=v);paint();
        let drag=null;
        function coords(e){const r=c.getBoundingClientRect();return [Math.max(0,Math.min(1,(e.clientX-r.left)/r.width)),Math.max(0,Math.min(1,1-(e.clientY-r.top)/r.height))];}
        c.addEventListener("pointerdown",e=>{if(isBusy()||e.button!==0)return;const [x,y]=coords(e);
            let index=0;for(let i=1;i<op.points.length;i++)if(Math.abs(op.points[i][0]-x)<Math.abs(op.points[index][0]-x))index=i;
            beforeDrag();drag={id:e.pointerId,index,old:op.points[index][1]};c.setPointerCapture(e.pointerId);
            op.points[index][1]=Math.round(y*100)/100;inputs[index].value=op.points[index][1];paint();e.preventDefault();
        });
        c.addEventListener("pointermove",e=>{if(drag?.id!==e.pointerId)return;op.points[drag.index][1]=Math.round(coords(e)[1]*100)/100;inputs[drag.index].value=op.points[drag.index][1];paint();});
        c.addEventListener("pointerup",e=>{if(drag?.id!==e.pointerId)return;drag=null;change();});
        c.addEventListener("pointercancel",()=>{if(!drag)return;op.points[drag.index][1]=drag.old;inputs[drag.index].value=drag.old;drag=null;paint();});
    }else if(op.op==="color_balance"){
        for(const range of ["shadows","midtones","highlights"]){
            if(!Array.isArray(op[range]))op[range]=[0,0,0];
            ["R","G","B"].forEach((c,i)=>number(range+" "+c,op[range][i],-.25,.25,.01,v=>op[range][i]=v));
        }
        const label=element("label","Preserve luminance"),check=element("input");check.type="checkbox";check.checked=op.preserve_luma!==false;
        check.addEventListener("change",()=>{if(isBusy()){check.checked=op.preserve_luma!==false;return;}op.preserve_luma=check.checked;change();});label.append(check);host.append(label);
        number("Strength",op.strength??1,0,1,.05,v=>op.strength=v);
    }else if(op.op==="lut"){
        const label=element("label","Load 3D .cube LUT"),input=element("input"),info=element("span",op.name||"Identity LUT");input.type="file";input.accept=".cube";label.append(input,info);host.append(label);
        input.addEventListener("change",async()=>{const f=input.files[0];if(!f||isBusy())return;if(f.size>2000000){info.textContent="LUT exceeds 2 MB";return;}const cube=await f.text();if(isBusy())return;beforeDrag();op.cube=cube;op.name=f.name.slice(0,80);info.textContent=op.name;change();});
        number("Strength",op.strength??1,0,1,.05,v=>op.strength=v);
    }else if(op.op==="preset"){
        choice("Finishing preset",finishingPresets,op.name||finishingPresets[0],v=>op.name=v);
        number("Preset strength",op.strength??1,0,1,.05,v=>op.strength=v);
    }else if(op.op==="filter"){
        choice("Filter",filterKinds,op.preset||"sharpen",v=>op.preset=v);
        number("Amount",op.amount??0,0,1,.05,v=>op.amount=v);
        number("Radius",op.radius??1,.1,16,.1,v=>op.radius=v);
        number("Posterize levels",op.levels??8,2,256,1,v=>op.levels=v);
        number("Bilateral colour sigma",op.sigma_color??.12,.001,1,.01,v=>op.sigma_color=v);
        number("Bloom threshold",op.threshold??.7,0,.99,.01,v=>op.threshold=v);
        number("Temperature / tint shift",op.shift??0,-.25,.25,.01,v=>op.shift=v);
        number("Diffusion iterations",op.iterations??4,1,8,1,v=>op.iterations=v);
        for(const [k,label,d,min,max] of [["black","Black",0,0,.99],["white","White",1,.01,1],["gamma","Midtones",1,.1,3],["out_min","Output minimum",0,0,1],["out_max","Output maximum",1,0,1]])number(label,op[k]??d,min,max,.01,v=>op[k]=v);
        for(let r=0;r<3;r++)for(let c=0;c<3;c++)number("Mixer "+"RGB"[r]+" from "+"RGB"[c],op.matrix?.[r]?.[c]??(r===c?1:0),-2,2,.01,v=>{op.matrix??=[[1,0,0],[0,1,0],[0,0,1]];op.matrix[r][c]=v;});
    }
}
