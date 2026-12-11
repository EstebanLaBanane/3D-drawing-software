import numpy as np

def is_open_palm(points):
    """Four extended fingers, no spread requirement; relative Z is shape only."""
    p=np.asarray(points,float)
    if p.shape!=(21,3) or not np.isfinite(p).all(): return False
    for a,b,c,d in [(5,6,7,8),(9,10,11,12),(13,14,15,16),(17,18,19,20)]:
        for x,y,z in [(a,b,c),(b,c,d)]:
            u=p[x]-p[y]; v=p[z]-p[y]; n=np.linalg.norm(u)*np.linalg.norm(v)
            if n<1e-10 or u@v/n > -.75: return False
        if np.linalg.norm(p[d]-p[0]) <= 1.15*np.linalg.norm(p[a]-p[0]): return False
    return True

class GestureState:
    def __init__(self,threshold=10): self.threshold=threshold; self.states={}
    def update(self,side,value):
        old,count,confirmed=self.states.get(side,(None,0,None))
        count=count+1 if old==value else 1
        if count>=self.threshold: confirmed=value
        self.states[side]=(value,count,confirmed)
        return confirmed
    def missing(self,present):
        for side in set(self.states)-set(present): self.states.pop(side)
