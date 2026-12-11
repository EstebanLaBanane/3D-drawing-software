import numpy as np

def unit(v):
    n=np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-7: raise ValueError('Degenerate palm geometry')
    return v/n

def wheel_pose(left,right):
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError('Invalid landmarks/depth')
    indices=[0,5,9,13,17]
    l=left[indices].mean(axis=0); r=right[indices].mean(axis=0)
    ex=unit(r-l); center=(l+r)/2
    if len(ex)==2:
        q=np.column_stack((ex,[-ex[1],ex[0]]))
    else:
        # Opposite anatomical order makes left/right dorsal normals consistent.
        nl=unit(np.cross(left[5]-left[0],left[17]-left[0]))
        nr=-unit(np.cross(right[5]-right[0],right[17]-right[0]))
        n=unit(nl+nr); ey=unit(np.cross(n,ex))
        q=np.column_stack((ex,ey,np.cross(ex,ey)))
    return center,q
