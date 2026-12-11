import numpy as np

class DrawingStore:
    """Stable IDs and unlimited completed-action history, independent per mode."""
    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.records = {}
        self.next_id = 0
        self.history = []
        self.pending = None
        self.stroke_samples = set()

    def arrays(self):
        ids = tuple(self.records)
        return (ids, np.array([self.records[i][0] for i in ids], dtype=float).reshape(-1,self.dimensions),
                np.array([self.records[i][1] for i in ids], dtype=np.uint8).reshape(-1,3))

    def finish(self):
        if self.pending:
            self.history.append(self.pending)
        self.pending = None
        self.stroke_samples.clear()

    def add(self, position, color):
        if self.pending is None or self.pending[0] != 'add':
            self.finish(); self.pending = ('add', [])
        # Preserve the original pixel-set sampling within a continuous stroke.
        key = tuple(position)
        if key in self.stroke_samples: return
        self.stroke_samples.add(key)
        i = self.next_id; self.next_id += 1
        self.records[i] = (np.array(position, dtype=float), tuple(color))
        self.pending[1].append(i)

    def delete(self, ids):
        if self.pending is None or self.pending[0] != 'delete':
            self.finish(); self.pending = ('delete', {})
        for i in ids:
            if i in self.records:
                self.pending[1][i] = self.records.pop(i)

    def transform(self, ids, positions, matrix):
        self.finish()
        for i,p in zip(ids, positions):
            self.records[i] = (p.copy(),self.records[i][1])
        if not np.allclose(matrix,np.eye(self.dimensions+1),atol=1e-10):
            self.history.append(('transform',(ids,matrix.copy())))

    def undo(self):
        self.finish()
        if not self.history: return
        kind, payload = self.history.pop()
        if kind == 'add':
            for i in payload: self.records.pop(i,None)
        elif kind == 'delete':
            self.records.update(payload)
            self.records = dict(sorted(self.records.items()))
        else:
            ids,t = payload; r=t[:-1,:-1]; b=t[:-1,-1]
            for i in ids:
                p,c=self.records[i]; self.records[i]=((p-b)@r,c)
