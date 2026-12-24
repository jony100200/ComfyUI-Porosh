"""Shared recovered filter and exact allocation-reduced blend contracts."""
import importlib,json,sys,types,unittest
from pathlib import Path
import numpy as np
import cv2
p=types.ModuleType("photo_consolidation_test");p.__path__=[str(Path(__file__).resolve().parents[1])];sys.modules[p.__name__]=p
edit=importlib.import_module(p.__name__+".PhotoStudio.photo_edit")
filters=importlib.import_module(p.__name__+".PhotoStudio.photo_filters")
layers=importlib.import_module(p.__name__+".PhotoStudio.photo_layers")
class Consolidation(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(51)
        self.rgb=r.random((48,64,3),dtype=np.float32);self.a=r.random((48,64),dtype=np.float32)
        self.m=r.random((48,64),dtype=np.float32);self.m[:,:16]=0
    def test_filter_shared(self):
        for name in filters.FILTERS:
            with self.subTest(name=name):
                op={"op":"filter","preset":name,"amount":.7,"radius":2,"shift":.1}
                out,a,_=edit.apply_recipe(self.rgb,self.a,json.dumps({"version":1,"ops":[op]}),self.m)
                rgba=np.dstack((self.rgb,self.a))
                x=layers.finish_layer(rgba,{"adjustments":[op],"adjustment_mask_array":self.m})
                np.testing.assert_array_equal(x,np.dstack((out,a)))
                np.testing.assert_array_equal(out[:,:16],self.rgb[:,:16]);np.testing.assert_array_equal(a,self.a)
                self.assertTrue(np.isfinite(out).all())
    def test_blend_exact(self):
        src=self.rgb;res=1-src
        old=src+(res-src)*self.m[...,None]
        np.copyto(old,src,where=self.m[...,None]==0)
        np.testing.assert_array_equal(edit.mix(src,res,self.m),np.clip(old,0,1))
    def test_legacy_filters_known_values(self):
        np.testing.assert_array_equal(filters.apply(self.rgb,"invert"),1-self.rgb)
        actual=filters.apply(self.rgb,"high_pass_soft",2)
        np.testing.assert_allclose(actual,np.clip(.5+self.rgb-cv2.GaussianBlur(self.rgb,(0,0),2),0,1),atol=0)
        self.assertTrue(np.all(np.isin(filters.apply(self.rgb,"posterize",levels=3),[0,.5,1])))
    def test_invalid_filter(self):
        for op in ({"preset":"nope"},{"preset":"posterize","levels":1},{"preset":"bilateral","sigma_color":0}):
            with self.assertRaises(ValueError):edit.apply_recipe(self.rgb,self.a,json.dumps({"version":1,"ops":[{"op":"filter","amount":1,**op}]}),self.m)
if __name__=="__main__":unittest.main()
