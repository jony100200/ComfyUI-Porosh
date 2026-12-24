"""Non-destructive colour editing and layer mask contracts."""
import importlib,json,sys,types,unittest
from pathlib import Path
import numpy as np
p=types.ModuleType("photo_editable_layers_test");p.__path__=[str(Path(__file__).resolve().parents[1])];sys.modules[p.__name__]=p
edit=importlib.import_module(p.__name__+".PhotoStudio.photo_edit")
layer=importlib.import_module(p.__name__+".PhotoStudio.photo_layers")

def recipe(*ops):return json.dumps({"version":1,"ops":list(ops)})
class ColourTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.random.default_rng(99).uniform(.2,.8,(36,48,3)).astype(np.float32)
        self.a=np.random.default_rng(98).random((36,48),dtype=np.float32)
        self.m=np.zeros((36,48),np.float32);self.m[:,24:]=1
    def apply(self,*ops):
        return edit.apply_recipe(self.rgb,self.a,recipe(*ops),self.m)
    def test_neutral_exact(self):
        out,a,_=self.apply({"op":"curves"},{"op":"color_balance"},{"op":"fill","strength":0})
        np.testing.assert_array_equal(out,self.rgb);np.testing.assert_array_equal(a,self.a)
    def test_channel_curve(self):
        out,a,_=self.apply({"op":"curves","channel":"red","points":[[0,0],[1,.5]]})
        np.testing.assert_array_equal(out[self.m==0],self.rgb[self.m==0])
        np.testing.assert_array_equal(out[...,1:],self.rgb[...,1:])
        np.testing.assert_allclose(out[self.m==1,0],self.rgb[self.m==1,0]*.5,atol=1e-7)
        np.testing.assert_array_equal(a,self.a)
    def test_balance_luma(self):
        weights=np.array([.2126,.7152,.0722],np.float32)
        out,a,_=self.apply({"op":"color_balance","midtones":[.1,-.025,0]})
        self.assertGreater(np.max(np.abs(out-self.rgb)),.01)
        np.testing.assert_allclose(out@weights,self.rgb@weights,atol=2e-7)
        np.testing.assert_array_equal(out[self.m==0],self.rgb[self.m==0])
        np.testing.assert_array_equal(a,self.a)
    def test_fill(self):
        out,a,_=self.apply({"op":"fill","color":"#ff0000"})
        np.testing.assert_array_equal(out[self.m==0],self.rgb[self.m==0])
        np.testing.assert_array_equal(out[self.m==1],np.broadcast_to([1,0,0],out[self.m==1].shape))
        np.testing.assert_array_equal(a,self.a)
    def test_invalid(self):
        for op in ({"op":"curves","points":[[0,0],[.5,.4],[.5,.6],[1,1]]},
                   {"op":"curves","channel":"alpha"},{"op":"color_balance","midtones":[1,0,0]},
                   {"op":"fill","color":"wrong"}):
            with self.assertRaises(ValueError):self.apply(op)
    def test_layer_reversible(self):
        source=np.dstack((self.rgb,self.a));original=source.copy()
        s={"adjustments":[{"op":"adjust","brightness":.5}],"adjustment_mask_array":self.m,"layer_mask_array":1-self.m}
        out=layer.finish_layer(source,s)
        np.testing.assert_array_equal(source,original)
        np.testing.assert_array_equal(out[...,3],self.a*(1-self.m))
        np.testing.assert_array_equal(out[self.m==0,:3],self.rgb[self.m==0])
        np.testing.assert_allclose(out[self.m==1,:3],self.rgb[self.m==1]*.5,atol=1e-7)
        np.testing.assert_array_equal(layer.finish_layer(source,{}),original)
    def test_layer_stack_order(self):
        source=np.dstack((self.rgb,self.a))
        a={"op":"adjust","brightness":.5};b={"op":"curves","points":[[0,0],[.5,.8],[1,1]]}
        x=layer.finish_layer(source,{"adjustments":[a,b]});y=layer.finish_layer(source,{"adjustments":[b,a]})
        self.assertGreater(np.mean(np.abs(x-y)),.01)
    def test_layer_invalid(self):
        source=np.dstack((self.rgb,self.a))
        for s in ({"layer_mask_array":np.ones((2,2),np.float32)},{"adjustments":[{"op":"crop"}]},{"adjustments":[{"op":"adjust"}]*9}):
            with self.assertRaises(ValueError):layer.finish_layer(source,s)
if __name__=="__main__":unittest.main()
