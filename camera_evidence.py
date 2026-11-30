"""Bounded global image-motion estimates and shot-aware frame selection."""
import math
import cv2
import numpy as np

def pair_motion(a,b,dt):
    if a.shape!=b.shape or min(a.shape)<24 or dt<=0:return None
    h,w=a.shape
    pts=cv2.goodFeaturesToTrack(a,maxCorners=96,qualityLevel=.015,minDistance=6,blockSize=5)
    if pts is None or len(pts)<12:return None
    nxt,ok,_=cv2.calcOpticalFlowPyrLK(a,b,pts,None,winSize=(15,15),maxLevel=2)
    if nxt is None or ok is None:return None
    back,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,winSize=(15,15),maxLevel=2)
    if back is None or ok2 is None:return None
    mask=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm((back-pts).reshape(-1,2),axis=1)<1.2)
    x=pts.reshape(-1,2)[mask];y=nxt.reshape(-1,2)[mask]
    if len(x)<12:return None
    mat,inliers=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=1.5,maxIters=200,confidence=.98,refineIters=5)
    if mat is None or inliers is None or not np.isfinite(mat).all():return None
    good=inliers.ravel()>0
    if good.sum()<12 or good.mean()<.65:return None
    support=x[good]
    # Reject a fit based only on one small moving object.
    span=np.ptp(support,axis=0)/np.array([w,h])
    bins=np.clip((support/np.array([w,h])*3).astype(int),0,2)
    cells=len(set(map(tuple,bins)))
    if min(span)<.45 or cells<5:return None
    scale=math.hypot(mat[0,0],mat[1,0])
    if not .7<=scale<=1.4:return None
    center=np.array([w/2,h/2]);delta=mat[:,:2]@center+mat[:,2]-center
    return {"x_rate":float(delta[0]/w/dt),"y_rate":float(delta[1]/h/dt),
            "zoom_rate":math.log(scale)/dt,"rotation_deg_rate":math.degrees(math.atan2(mat[1,0],mat[0,0]))/dt,
            "support":float(good.sum()/len(pts)),"cells":cells}

def summarize_motion(shot,pairs):
    lo,hi=shot["start_frame"],shot["end_frame_exclusive"]
    attempted=[p for p in pairs if lo<=p[0]<p[1]<hi]
    good=[p[2] for p in attempted if p[2] is not None]
    if len(good)<2 or len(good)<.5*len(attempted):
        return {"label":"unknown","valid_pairs":len(good),"attempted_pairs":len(attempted)}
    keys=("x_rate","y_rate","zoom_rate","rotation_deg_rate")
    values=np.array([[p[k] for k in keys] for p in good],dtype=np.float32)
    med=np.median(values,axis=0)
    thresholds=np.array([.025,.025,.025,3.])
    labels=("horizontal image translation","vertical image translation","image scale change","image rotation")
    active=np.abs(med)>=thresholds
    direction=np.mean(np.sign(values)==np.sign(med),axis=0)
    active &= direction>=.7
    moving=np.mean(np.any(np.abs(values)>=thresholds,axis=1))
    if active.any():
        label=" + ".join(labels[i] for i in range(4) if active[i])
    elif moving>.5:label="variable global motion"
    else:label="approximately static global image"
    return {"label":label,"valid_pairs":len(good),"attempted_pairs":len(attempted),
            "median_rates":{k:round(float(v),5) for k,v in zip(keys,med)},
            "median_track_support":round(float(np.median([p["support"] for p in good])),3)}

def shot_samples(shots,count,budget,activity=None):
    """One midpoint per shot when possible, then allocate by duration and coverage."""
    if count<1 or budget<1:raise ValueError("Invalid frame budget")
    budget=min(count,budget)
    ranges=[(int(s["start_frame"]),int(s["end_frame_exclusive"])) for s in shots]
    if not ranges or ranges[0][0]!=0 or ranges[-1][1]!=count or any(a>=b for a,b in ranges) or any(ranges[i][1]!=ranges[i+1][0] for i in range(len(ranges)-1)):
        raise ValueError("Shot ranges must partition frames")
    ranked=sorted(range(len(ranges)),key=lambda i:(-(ranges[i][1]-ranges[i][0]),i))
    chosen={i:[(ranges[i][0]+ranges[i][1]-1)//2] for i in ranked[:budget]}
    # Add samples where the largest uncovered interval remains. Only index metadata.
    while sum(map(len,chosen.values()))<budget:
        best=None
        for i,frames in chosen.items():
            a,b=ranges[i]
            s=sorted(frames)
            gaps=[(a,s[0]-1),(s[-1]+1,b-1)]+[(l+1,r-1) for l,r in zip(s,s[1:])]
            for l,r in gaps:
                if l>r:continue
                center=(l+r)//2
                if activity:
                    candidates=[j for j in activity if l<=j<=r]
                    if candidates:
                        center=max(candidates,key=lambda j:(activity[j],-abs(j-center),-j))
                rank=(r-l+1,-i,-center)
                if best is None or rank>best[0]:best=(rank,i,center)
        if best is None:break
        chosen[best[1]].append(best[2])
    return sorted(j for frames in chosen.values() for j in frames)
