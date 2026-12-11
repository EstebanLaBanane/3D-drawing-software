import numpy as np
from scipy.spatial.transform import Rotation, Slerp

class PoseFilter:
    """EMA tau=.04 s; One Euro translation .01/(px or mm), angle .2/rad."""
    def __init__(self, mode, center, basis, timestamp):
        self.mode=mode; self.c=center.copy(); self.q=basis.copy(); self.t=timestamp
        self.raw_c=center.copy(); self.raw_q=basis.copy(); self.velocity=np.zeros(2)

    def update(self,c,q,t):
        dt=t-self.t
        if not np.isfinite(dt) or dt<=0: raise ValueError('Non-monotonic timestamp')
        if len(c)==2:
            angle=lambda a: np.arctan2(a[1,0],a[0,0])
            wrap=lambda a: (a+np.pi)%(2*np.pi)-np.pi
            speed=abs(wrap(angle(q)-angle(self.raw_q)))/dt
        else:
            speed=Rotation.from_matrix(q@self.raw_q.T).magnitude()/dt
        a=1-np.exp(-dt/.04)
        ac=aq=a
        if self.mode=='ONE_EURO':
            ad=1/(1+1/(2*np.pi*dt))
            v=np.array([np.linalg.norm(c-self.raw_c)/dt,speed])
            self.velocity+=ad*(v-self.velocity)
            cutoff=1+np.array([.01,.2])*self.velocity
            ac,aq=1/(1+1/(2*np.pi*cutoff*dt))
        self.c+=ac*(c-self.c)
        if len(c)==2:
            theta=angle(self.q)+aq*wrap(angle(q)-angle(self.q))
            self.q=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        else:
            self.q=Slerp([0,1],Rotation.from_matrix([self.q,q]))([aq]).as_matrix()[0]
        self.raw_c=c.copy(); self.raw_q=q.copy(); self.t=t
        return self.c.copy(),self.q.copy()
