"""Bounded standard 3D .cube LUT parsing and trilinear RGB grading."""
import numpy as np

def parse_cube(text):
    if not isinstance(text,str) or len(text)>2_000_000:
        raise ValueError("LUT must be .cube text under 2 MB")
    size=None; low=[0.,0.,0.]; high=[1.,1.,1.]; rows=[]
    for line in text.splitlines():
        line=line.split("#",1)[0].strip()
        if not line:continue
        key,*v=line.split()
        if key=="TITLE":continue
        if key=="LUT_3D_SIZE":
            if size is not None or len(v)!=1 or rows:raise ValueError("Invalid LUT size declaration")
            size=int(v[0])
            if not 2<=size<=33:raise ValueError("Supported 3D LUT sizes: 2..33")
        elif key in ("DOMAIN_MIN","DOMAIN_MAX"):
            if len(v)!=3 or rows:raise ValueError("Invalid LUT domain")
            if key=="DOMAIN_MIN":low=list(map(float,v))
            else:high=list(map(float,v))
        else:
            if size is None or len(v)!=2 or len(rows)>=size**3:raise ValueError("Invalid 3D LUT data")
            rows.append([float(key),float(v[0]),float(v[1])])
    if size is None or len(rows)!=size**3:raise ValueError("Incomplete 3D LUT")
    low=np.asarray(low,np.float32);high=np.asarray(high,np.float32)
    table=np.asarray(rows,np.float32).reshape(size,size,size,3)
    if not np.isfinite(table).all() or not np.isfinite(low).all() or not np.isfinite(high).all() or not (high>low).all():
        raise ValueError("Invalid LUT values or domain")
    return table,low,high

def grade(rgb,text):
    table,low,high=parse_cube(text)
    n=table.shape[0]-1
    out=np.empty_like(rgb)
    for y in range(0,rgb.shape[0],max(1,65536//rgb.shape[1])):
        step=max(1,65536//rgb.shape[1])
        v=np.clip((rgb[y:y+step]-low)/(high-low),0,1)*n
        i=v.astype(np.int32);j=np.minimum(i+1,n);f=v-i
        r,g,b=np.moveaxis(i,-1,0);R,G,B=np.moveaxis(j,-1,0)
        x,z,w=np.moveaxis(f,-1,0)
        x=x[...,None];z=z[...,None];w=w[...,None]
        a=table[b,g,r]*(1-x)+table[b,g,R]*x
        c=table[b,G,r]*(1-x)+table[b,G,R]*x
        d=table[B,g,r]*(1-x)+table[B,g,R]*x
        e=table[B,G,r]*(1-x)+table[B,G,R]*x
        out[y:y+step]=np.clip((a*(1-z)+c*z)*(1-w)+(d*(1-z)+e*z)*w,0,1)
    return out
