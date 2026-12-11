import unittest
import numpy as np
from detector import tracked_observations
from hand_robustness.tracker import HandTracker,HandState
from hand_robustness.gestures import Gesture,Debouncer
from hand_robustness.synth import make_hand
from extensions.application.coordinator import Coordinator
from extensions.application.transform.engine import TransformSession
from extensions.presentation.spatial_renderer import drawing_layer


def tracker():
    tr=object.__new__(HandTracker)
    tr.hold_frames=6; tr.match_radius=.25
    tr._fkw=dict(min_cutoff=.7,beta=.02); tr._confirm=4
    tr._tracks={}; tr._next_id=0
    return tr


def state(held=False,gesture=Gesture.POINT):
    p=make_hand({'index'})*150+[300,300,0]
    return HandState(0,'Right',p,p,gesture,gesture,held,1 if held else 0)


class RobustIntegration(unittest.TestCase):
    def test_tracker_order_voting_and_dropout(self):
        tr=tracker(); ids=None
        for i in range(25):
            left=make_hand({'index'})*100+[100,300,0]
            right=left+[400,0,0]
            dets=[(left,'Left',.9),(right,'Left' if i%5==0 else 'Right',.9)]
            hands=tr.update(dets if i%2 else dets[::-1],840,i/30)
            if i>15:
                current={h.label:h.id for h in hands}
                if ids is not None: self.assertEqual(ids,current)
                ids=current
        self.assertEqual(set(ids),{'Left','Right'})
        held=tr.update([],840,1)
        self.assertTrue(all(h.held for h in held))
        self.assertEqual(tracked_observations(held,'2D'),{})
        for i in range(6): held=tr.update([],840,1+(i+1)/30)
        self.assertEqual(held,[])

    def test_four_frame_debounce_no_second_delay(self):
        tr=tracker(); app=Coordinator()
        for i in range(4):
            p=make_hand({'index'})*150+[300,300,0]
            hands=tr.update([(p,'Right',.9)],840,i/30)
            app.step(tracked_observations(hands,'2D'),i/30,preconfirmed=True)
            self.assertEqual(len(app.store.records),int(i==3))

    def test_dropout_preserves_stroke_but_commits_transform(self):
        app=Coordinator(); p=state().landmarks[:,:2]
        obs={'Right':('Pointing',False,p)}
        app.step(obs,0,preconfirmed=True)
        app.step({},1,preconfirmed=True,held_right=True)
        self.assertIsNotNone(app.store.pending)
        self.assertEqual(len(app.store.records),1)
        p=p+[10,0]; app.step({'Right':('Pointing',False,p)},2,preconfirmed=True)
        app.step({},3,preconfirmed=True)
        self.assertEqual(len(app.store.history),1)
        app.store.undo(); self.assertFalse(app.store.records)
        app.session=TransformSession(app.store,(np.zeros(2),np.eye(2)),4,'EMA')
        app.step({},5,preconfirmed=True,held_right=True)
        self.assertIsNone(app.session)

    def test_stroke_render_and_erase_gap(self):
        app=Coordinator(); s=app.store
        for p in [[10,10],[11,10],[30,10],[50,10]]: s.add(p,(255,255,255))
        s.finish(); self.assertEqual(len(s.records),3)
        s.add([70,10],(255,255,255)); s.finish()
        ids,p,c=s.arrays(); paths=s.stroke_paths(ids)
        layer=drawing_layer((90,90,3),p,c,strokes=paths)
        self.assertGreater(layer[10,20,3],0)
        self.assertEqual(layer[10,60,3],0)
        s.delete([1]); s.finish()
        ids,p,c=s.arrays()
        layer=drawing_layer((90,90,3),p,c,strokes=s.stroke_paths(ids))
        self.assertEqual(layer[10,30,3],0)
        s.undo(); self.assertEqual(len(s.records),4)

    def test_unknown_does_not_draw_forever(self):
        deb=Debouncer(initial=Gesture.POINT)
        self.assertEqual(deb.update(Gesture.UNKNOWN),Gesture.POINT)
        for _ in range(8): deb.update(Gesture.UNKNOWN)
        self.assertEqual(deb.current,Gesture.UNKNOWN)

    def test_invalid_detection(self):
        self.assertEqual(tracker().update([(np.full((21,3),np.nan),'Right',1)],840,0),[])
        with self.assertRaises(ValueError): tracker().update([],840,float('nan'))

if __name__=='__main__': unittest.main()
