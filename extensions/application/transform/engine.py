import numpy as np
from .filters import PoseFilter

class TransformSession:
    def __init__(self,store,pose,t,filter_mode):
        store.finish()
        self.ids,self.original,self.colors=store.arrays()
        self.c0,self.q0=pose
        self.preview=self.original.copy()
        self.matrix=np.eye(store.dimensions+1)
        self.filter=PoseFilter(filter_mode,*pose,t)

    def update(self,pose,t):
        c,q=self.filter.update(*pose,t)
        r=q@self.q0.T; b=c-r@self.c0
        self.matrix[:-1,:-1]=r; self.matrix[:-1,-1]=b
        self.preview=self.original@r.T+b

    def commit(self,store):
        store.transform(self.ids,self.preview,self.matrix)
