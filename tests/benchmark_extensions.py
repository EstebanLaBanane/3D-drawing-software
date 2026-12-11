"""Synthetic processing-only benchmark; excludes capture/recognition/display."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,time,platform
import numpy as np
from extensions.data.drawing_store import DrawingStore
from extensions.application.transform.engine import TransformSession
from extensions.presentation.spatial_renderer import drawing_layer
from extensions.contracts import Calibration

results=[]
rng=np.random.default_rng(42)
for dim in [2,3]:
 for mode in ['EMA','ONE_EURO']:
    s=DrawingStore(dim)
    points=rng.uniform([0,0],[840,480],(10000,2)) if dim==2 else rng.uniform([-400,-200,500],[400,200,2000],(10000,3))
    s.records={i:(p,(255,255,255)) for i,p in enumerate(points)}
    t=TransformSession(s,(np.zeros(dim),np.eye(dim)),0,mode)
    samples=[]
    for i in range(35):
        start=time.perf_counter()
        t.update((np.ones(dim)*i,np.eye(dim)),(i+1)/60)
        drawing_layer((480,840,3),t.preview,t.colors,Calibration(600,600,420,240))
        elapsed=time.perf_counter()-start
        if i>=5: samples.append(elapsed)
    results.append(dict(dimensions=dim,filter=mode,points=10000,mean_fps=1/np.mean(samples),p95_ms=np.percentile(samples,95)*1000))
print(json.dumps(dict(platform=platform.platform(),scope='synthetic transform + render only; 30 measured frames',results=results),indent=2))
