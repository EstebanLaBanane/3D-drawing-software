import cv2
import numpy as np
from hand_robustness.strokes import chaikin
from extensions.contracts import DEFAULT_BRUSH_SIZE,disk_radii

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
    radii=disk_radii(z,s)  # Brush size scales the depth-dependent disk
    visible=(uv[:,0]+radii>=0)&(uv[:,0]-radii<w)&(uv[:,1]+radii>=0)&(uv[:,1]-radii<h)
    uv=uv[visible]; z=z[visible]; radii=radii[visible]; c=c[visible]
    # Paint far to near, so the nearest disk wins; equal depths keep the first point.
    # OpenCV fills large brushes far faster than per-pixel index arrays.
    zbuffer=np.full((h,w),np.inf,np.float32); owner=np.full((h,w),-1,np.int32)
    centers=np.rint(uv*16).astype(int); r16=np.rint(radii*16).astype(int)  # 1/16 px precision
    for i in np.lexsort((-np.arange(len(z)),-z)):
        center=(int(centers[i,0]),int(centers[i,1])); r=int(r16[i])
        cv2.circle(zbuffer,center,r,float(z[i]),-1,cv2.LINE_8,4)
        cv2.circle(owner,center,r,int(i),-1,cv2.LINE_8,4)
    chosen=owner>=0
    layer[chosen,:3]=c[owner[chosen]]; layer[chosen,3]=255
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
