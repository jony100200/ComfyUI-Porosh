import importlib.util,json,sys,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("production_nodes",ROOT/"PromptAndDirector/production_nodes.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Tests(unittest.TestCase):
    def plan(self):
        return {"fps":24,"final_frames":240,"shots":[{"id":"01","edit_frames":120,"render_frames":124,"prompt":"The creator sighs."},{"id":"02","edit_frames":120,"render_frames":124,"prompt":"She smiles."}]}
    def test_shots(self):
        p,f,e,r=m.shot_card(json.dumps(self.plan()),2)
        self.assertEqual((p,f,e),("She smiles.",124,120))
        self.assertEqual(json.loads(r)["final_frames"],240)
    def test_pack(self):
        class Pack:
            name="Creator";fingerprint="abc";sources=(("face","ref"),)
            def get(self,r):return "ref"
        _,_,_,r=m.shot_card(json.dumps(self.plan()),1,Pack(),Pack())
        self.assertEqual(len(json.loads(r)["reference_packs"]),2)
    def test_invalid_grid(self):
        p=self.plan();p["shots"][0]["render_frames"]=120
        with self.assertRaises(ValueError):m.shot_card(json.dumps(p),1)
    def test_capture(self):
        p=self.plan();p["shots"][0]["prompt"]=None
        with self.assertRaises(ValueError):m.shot_card(json.dumps(p),1)
    def test_duration(self):
        p=self.plan();p["final_frames"]=100
        with self.assertRaises(ValueError):m.shot_card(json.dumps(p),1)
    def test_planar(self):
        im=torch.full((3,48,64,3),.25); ov=torch.ones((3,16,24,3));ov[1]=.75
        keys=[{"frame":0,"quad":[[.2,.2],[.7,.2],[.7,.8],[.2,.8]]},{"frame":2,"quad":[[.3,.2],[.8,.2],[.8,.8],[.3,.8]]}]
        protect=torch.zeros((3,48,64));protect[:,20:25,25:30]=1
        out,mask,r=m.planar_replace(im,ov,keys,1,0,protect)
        self.assertTrue(torch.equal(out[mask==0],im[mask==0]))
        self.assertTrue(torch.equal(out[:,20:25,25:30],im[:,20:25,25:30]))
        self.assertAlmostEqual(float(out[0,15,25,0]),1.)
        self.assertAlmostEqual(float(out[1,15,30,0]),.75)
        self.assertTrue(json.loads(r)["outside_mask_exact"])
    def test_invalid_quad(self):
        im=torch.zeros((1,32,32,3));ov=torch.ones((1,16,16,3))
        with self.assertRaises(ValueError):m.planar_replace(im,ov,[{"frame":0,"quad":[[0,0],[1,1],[1,0],[0,1]]}])
if __name__=="__main__":unittest.main()
