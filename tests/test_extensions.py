import unittest
import numpy as np
from extensions.data.drawing_store import DrawingStore
from extensions.application.coordinator import Coordinator
from extensions.application.transform.pose import wheel_pose
from extensions.application.transform.engine import TransformSession
from extensions.contracts import AppCommand,CommandKind,Calibration
from extensions.integration.rgbd_adapter import reconstruct
from extensions.presentation.spatial_renderer import drawing_layer,composite

class Acceptance(unittest.TestCase):
    def test_AH_01_04_05_06(self):
        s=DrawingStore(2); s.undo()
        s.add([1,2],(1,2,3)); s.add([3,4],(4,5,6)); s.finish()
        s.delete([0]); s.finish(); s.undo()
        np.testing.assert_array_equal(s.arrays()[1],[[1,2],[3,4]])
        self.assertEqual(s.records[0][1],(1,2,3)); s.undo(); self.assertFalse(s.records)
    def test_TR_01_04_05_06_AH_02_03(self):
        s=DrawingStore(2); s.add([5,2],(1,2,3)); s.finish()
        c=np.array([1.,2.]); q=np.eye(2)
        t=TransformSession(s,(c,q),0,'EMA')
        np.testing.assert_array_equal(t.preview,[[5,2]])
        r=np.array([[0.,-1.],[1.,0.]])
        t.update((c+[2,3],r),10)
        np.testing.assert_allclose(t.preview,[[3,9]],atol=1e-8)
        t.commit(s); self.assertEqual(len(s.history),2)
        s.undo(); np.testing.assert_allclose(s.arrays()[1],[[5,2]],atol=1e-8)
    def test_FIL_01_02(self):
        a=Coordinator(); a.session=TransformSession(a.store,(np.zeros(2),np.eye(2)),0,'EMA')
        a.submit(AppCommand(CommandKind.SET_FILTER_MODE,'ONE_EURO')); a.commands()
        self.assertEqual(a.filter_mode,'EMA'); self.assertEqual(a.pending,'ONE_EURO')
        a.finish(); self.assertEqual(a.filter_mode,'ONE_EURO'); self.assertFalse(a.store.history)
    def test_FIL_03_TR_10(self):
        for mode in ['EMA','ONE_EURO']:
            s=DrawingStore(3); s.add([1,2,3],(0,0,0)); s.finish()
            t=TransformSession(s,(np.zeros(3),np.eye(3)),0,mode)
            from scipy.spatial.transform import Rotation
            for i in range(1,30):
                t.update((np.ones(3)*i,Rotation.from_rotvec([.01*i,.02*i,0]).as_matrix()),i/60)
                q=t.matrix[:3,:3]
                np.testing.assert_allclose(q.T@q,np.eye(3),atol=1e-8)
                self.assertAlmostEqual(np.linalg.det(q),1)
    def test_OM_03_RG_03(self):
        k=Calibration(100,100,1,1); d=np.ones((3,3),np.float32)*1000
        p=reconstruct([[2,1],[-1,0]],d,k)
        np.testing.assert_array_equal(p[0],[10,0,1000]); self.assertTrue(np.isnan(p[1]).all())
        with self.assertRaises(ValueError): wheel_pose(np.zeros((21,2)),np.zeros((21,2)))
    def test_SV_04_05_06_10_RG_05(self):
        k=Calibration(100,100,10,10)
        points=np.array([[0,0,1000],[0,0,500],[0,0,-1.]])
        colors=np.array([[255,0,0],[0,255,0],[0,0,255]],np.uint8)
        depth=np.ones((21,21),np.float32)*2000; depth[:,:10]=100
        layer=drawing_layer((21,21,3),points,colors,k,depth)
        self.assertEqual(layer[10,9,3],0)
        np.testing.assert_array_equal(layer[10,10],[0,255,0,255])
        result=composite(np.zeros((21,21,3),np.uint8),layer)[:,::-1]
        np.testing.assert_array_equal(result[10,10],[0,255,0])
    def test_OM_05_RG_06(self):
        a=Coordinator(True); a.store.add([1,2],(1,2,3))
        a.submit(AppCommand(CommandKind.SET_MODE,'3D')); a.commands()
        a.store.add([1,2,100],(1,2,3))
        a.submit(AppCommand(CommandKind.SET_MODE,'2D')); a.commands()
        self.assertEqual(len(a.store.records),1)
        a.submit(AppCommand(CommandKind.UNDO)); a.commands()
        self.assertFalse(a.store.records); self.assertEqual(len(a.stores['3D'].records),1)
    def test_TR_07_PAL_02(self):
        a=Coordinator(); a.store.add([1,2],(1,2,3)); a.store.finish()
        a.session=TransformSession(a.store,(np.zeros(2),np.eye(2)),0,'EMA')
        a.session.update((np.ones(2),np.eye(2)),1)
        a.step({},2); self.assertIsNone(a.session); self.assertEqual(len(a.store.history),2)
        a.step({},3); self.assertEqual(len(a.store.history),2)

if __name__=='__main__': unittest.main()
