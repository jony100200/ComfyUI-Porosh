"""Legacy finishing preset adaptation and new shared filters."""
import importlib,json,sys,types,unittest
from pathlib import Path
import numpy as np
import torch
p=types.ModuleType("porosh_final_filters_test");p.__path__=[str(Path(__file__).resolve().parents[1])];sys.modules[p.__name__]=p
e=importlib.import_module(p.__name__+".PhotoStudio.photo_edit")
f=importlib.import_module(p.__name__+".PhotoStudio.photo_filters")
presets=importlib.import_module(p.__name__+".PhotoStudio.photo_presets")
node=importlib.import_module(p.__name__+".PhotoStudio.photo_recipe_node")
portrait=importlib.import_module(p.__name__+".PortraitFinish.portrait_nodes")
class FinalFilters(unittest.TestCase):
    def setUp(self):
        self.rgb=np.random.default_rng(13).random((32,48,3),dtype=np.float32)
        self.a=np.random.default_rng(17).random((32,48),dtype=np.float32)
        self.mask=np.ones((32,48),np.float32);self.mask[:,:10]=0
    def run_ops(self,*ops):
        return e.apply_recipe(self.rgb,self.a,json.dumps({"version":1,"ops":list(ops)}),self.mask)
    def test_all_presets(self):
        for name in presets.PRESETS:
            with self.subTest(name=name):
                a,b,_=self.run_ops({"op":"preset","name":name})
                np.testing.assert_array_equal(a[:,:10],self.rgb[:,:10]);np.testing.assert_array_equal(b,self.a)
                self.assertTrue(np.isfinite(a).all())
    def test_expand_budget(self):
        with self.assertRaises(ValueError):self.run_ops(*([{"op":"preset","name":"portrait_polish_v1"}]*6))
        with self.assertRaises(ValueError):self.run_ops({"op":"preset","name":"not_a_preset"})
    def test_channel_mixer(self):
        np.testing.assert_array_equal(f.apply(self.rgb,"channel_mixer",matrix=[[0,0,1],[0,1,0],[1,0,0]]),self.rgb[...,::-1])
    def test_flat_smoothing(self):
        x=np.full((16,17,3),.375,np.float32)
        for name in ("kuwahara","anisotropic_smooth","auto_levels","edge_boost"):
            np.testing.assert_allclose(f.apply(x,name,radius=3),x,atol=1e-7)
    def test_preset_strength(self):
        full,_,_=e.apply_recipe(self.rgb,self.a,json.dumps({"version":1,"ops":[{"op":"preset","name":"portrait_polish_v1"}]}))
        out,_,_=self.run_ops({"op":"preset","name":"portrait_polish_v1","strength":.4})
        np.testing.assert_array_equal(out,e.mix(self.rgb,full,self.mask*.4))
    def test_batch_recipe(self):
        image=torch.from_numpy(np.stack((self.rgb,1-self.rgb)))
        mask=torch.from_numpy(self.mask)[None]
        r=json.dumps({"version":1,"ops":[{"op":"preset","name":"texture_cleanup_v1","strength":.4}]})
        out,alpha,rgba,s,report=node.PoroshPhotoRecipe().run(image,r,selection=mask)
        self.assertEqual(tuple(out.shape),tuple(image.shape))
        for i in range(2):
            expected=node.PoroshPhotoRecipe().run(image[i:i+1],r,selection=mask)
            self.assertTrue(torch.equal(out[i],expected[0][0]))
            self.assertTrue(torch.equal(alpha[i],expected[1][0]))
            self.assertTrue(torch.equal(s[i],mask[0]))
        self.assertTrue(torch.equal(out[:,:,:10],image[:,:,:10]))
        with self.assertRaises(ValueError):node.PoroshPhotoRecipe().run(image,'{"version":1,"ops":[{"op":"crop"}]}')
    def test_portrait_limit(self):
        donor=torch.from_numpy(self.rgb)[None]
        import cv2
        base=torch.from_numpy(cv2.GaussianBlur(self.rgb,(0,0),1.2))[None]
        mask=torch.from_numpy(self.mask)[None]
        kwargs=dict(image=base,selection=mask,mode="restore_detail",profile="photoreal",strength=1.,radius=3.,seed=0,donor=donor,detail_channels="rgb")
        a=portrait.PoroshPortraitFinish().run(**kwargs,detail_limit=.06)[0]
        b=portrait.PoroshPortraitFinish().run(**kwargs,detail_limit=.15)[0]
        self.assertLess(float((b-donor).abs().mean()),float((a-donor).abs().mean()))
        self.assertTrue(torch.equal(b[:,:,:10],base[:,:,:10]))
    def test_invert_cancels(self):
        x,_,_=self.run_ops({"op":"filter","preset":"invert","amount":1},{"op":"filter","preset":"invert","amount":1})
        np.testing.assert_allclose(x,self.rgb,atol=1e-7)
if __name__=="__main__":unittest.main()
