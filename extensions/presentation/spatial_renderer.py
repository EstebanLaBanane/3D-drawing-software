import cv2
import numpy as np
from hand_robustness.strokes import chaikin
from extensions.contracts import DEFAULT_BRUSH_SIZE

def drawing_layer(shape,positions,colors,calibration=None,depth=None,strokes=None,sizes=None):
    h,w=shape[:2]; layer=np.zeros((h,w,4),np.uint8)
    sizes=np.full(len(positions),DEFAULT_BRUSH_SIZE,float) if sizes is None else np.asarray(sizes,float)
    if positions.shape[1]==2:
        if strokes is not None:
            for indices in strokes:
                p=positions[indices]
                if not len(p) or not np.isfinite(p).all(): continue
                color=tuple(map(int,colors[indices[0]]))+(255,)
                # Display-only corner cutting: geometry/history remain untouched.
                path=chaikin(p)
                path=np.rint(np.clip(path,-1000000,1000000)).astype(np.int32)
                if len(path)==1:
                    cv2.circle(layer,tuple(path[0]),max(1,int(round(sizes[indices[0]]))),color,-1)
                else:
                    cv2.polylines(layer,[path],False,color,max(1,int(round(2*sizes[indices[0]]))),cv2.LINE_AA)
            return layer
        for p,c,s in zip(positions,colors,sizes):
            if np.isfinite(p).all() and -8<=p[0]<w+8 and -8<=p[1]<h+8:
                cv2.circle(layer,tuple(np.rint(p).astype(int)),max(1,int(round(s))),tuple(map(int,c))+(255,),3 if s<=DEFAULT_BRUSH_SIZE else -1)
        return layer
    if calibration is None: return layer
    k=calibration
    valid=np.isfinite(positions).all(axis=1)&(positions[:,2]>0)
    p=positions[valid]; c=colors[valid]; s=sizes[valid]
    if not len(p): return layer
    z=p[:,2]; uv=p[:,:2]/z[:,None]*[k.fx,k.fy]+[k.cx,k.cy]
    radii=np.clip(1800/z*s/DEFAULT_BRUSH_SIZE,1,60)  # Size scales the depth-dependent disk
    visible=(uv[:,0]+radii>=0)&(uv[:,0]-radii<w)&(uv[:,1]+radii>=0)&(uv[:,1]-radii<h)
    uv=uv[visible]; z=z[visible]; radii=radii[visible]; c=c[visible]
    # Batch disks by bounding radius; no Python loop per stored point.
    pixel_batches=[]; point_batches=[]
    groups=np.ceil(radii).astype(int)
    for r in np.unique(groups):
        indices=np.flatnonzero(groups==r)
        yy,xx=np.mgrid[-r:r+2,-r:r+2]
        offsets=np.column_stack((xx.ravel(),yy.ravel()))
        xy=np.floor(uv[indices]).astype(int)[:,None,:]+offsets[None,:,:]
        delta=xy-uv[indices,None,:]
        mask=(np.sum(delta*delta,axis=2)<=radii[indices,None]**2)
        mask&=(xy[:,:,0]>=0)&(xy[:,:,0]<w)&(xy[:,:,1]>=0)&(xy[:,:,1]<h)
        row,col=np.nonzero(mask)
        pixel_batches.append(xy[row,col,1]*w+xy[row,col,0]); point_batches.append(indices[row])
    zbuffer=np.full(h*w,np.inf)
    if pixel_batches:
        pixels=np.concatenate(pixel_batches); indices=np.concatenate(point_batches)
        np.minimum.at(zbuffer,pixels,z[indices])
        nearest=z[indices]==zbuffer[pixels]
        winners=np.full(h*w,len(z),dtype=int)
        np.minimum.at(winners,pixels[nearest],indices[nearest])
        chosen=winners<len(z)
        flat=layer.reshape(-1,4); flat[chosen,:3]=c[winners[chosen]]; flat[chosen,3]=255
    zbuffer=zbuffer.reshape(h,w)
    if depth is not None:
        hidden=np.isfinite(depth)&(depth>0)&(depth+10<zbuffer)
        layer[hidden]=0
    return layer

def composite(bgr,rgba):
    alpha=rgba[:,:,3:4].astype(float)/255
    return np.rint(bgr*(1-alpha)+rgba[:,:,:3][:,:,::-1]*alpha).astype(np.uint8)

def depth_gauge(frame,positions,depth,finger=None):
    if depth is None: return
    valid=depth[np.isfinite(depth)&(depth>0)]
    if not len(valid): return
    far=float(valid.max()); h,w=frame.shape[:2]; top=90; bottom=h-25
    if bottom<=top: return
    cv2.line(frame,(w-20,top),(w-20,bottom),(180,180,180),3)
    for z in positions[:,2]:
        if np.isfinite(z) and z>0:
            y=int(top+np.clip(z/far,0,1)*(bottom-top))
            cv2.line(frame,(w-25,y),(w-15,y),(255,255,255),1)
    if finger is not None and np.isfinite(finger).all():
        z=finger[2]; y=int(top+np.clip(z/far,0,1)*(bottom-top))
        cv2.line(frame,(w-20,top),(w-20,y),(0,255,0),5)
        cv2.putText(frame,f'{z:.0f} mm',(max(0,w-150),y),0,.5,(0,255,0),1)
