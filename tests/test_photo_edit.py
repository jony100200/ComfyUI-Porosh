"""Photo Studio CPU recipe contracts."""
import importlib, json, sys, types, unittest
from pathlib import Path
import numpy as np

package = types.ModuleType("photo_studio_test")
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[package.__name__] = package
apply = importlib.import_module(package.__name__+".PhotoStudio.photo_edit").apply_recipe

def recipe(*ops):return json.dumps({"version":1,"ops":list(ops)})
class PhotoEditTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.random.default_rng(42).random((32,48,3),dtype=np.float32)
        self.a=np.ones((32,48),np.float32)
        self.a[:4]=.25
    def run_ops(self,*ops,selection=None):
        return apply(self.rgb,self.a,recipe(*ops),selection)
    def test_identity_and_input_unchanged(self):
        r,a=self.rgb.copy(),self.a.copy()
        x,y,_=self.run_ops({"op":"adjust"},{"op":"alpha_polish"})
        np.testing.assert_array_equal(x,r);np.testing.assert_array_equal(y,a)
        np.testing.assert_array_equal(self.rgb,r);np.testing.assert_array_equal(self.a,a)
    def test_selection_and_filter(self):
        x,a,s=self.run_ops({"op":"select_rect","x":4,"y":3,"width":10,"height":12},{"op":"filter","preset":"grayscale","amount":1})
        np.testing.assert_array_equal(x[s==0],self.rgb[s==0])
        np.testing.assert_array_equal(a,self.a)
        np.testing.assert_allclose(x[s==1,0],x[s==1,1],atol=1e-6)
    def test_transform_geometry(self):
        x,a,s=self.run_ops({"op":"crop","x":1,"y":2,"width":12,"height":7},{"op":"rotate90"},{"op":"flip_horizontal"})
        self.assertEqual(x.shape,(12,7,3));self.assertEqual(a.shape,s.shape)
        np.testing.assert_array_equal(x,np.flip(np.rot90(self.rgb[2:9,1:13],-1),1))
    def test_cutout_preserves_rgb(self):
        x,a,s=self.run_ops({"op":"select_rect","width":5,"height":6},{"op":"cutout"})
        np.testing.assert_array_equal(x,self.rgb);np.testing.assert_array_equal(a,self.a*s)
    def test_chroma_and_unmatte(self):
        self.rgb[:]=[0,1,0];self.rgb[10:20,10:20]=[.8,.2,.1]
        self.a[:]=1
        x,a,_=self.run_ops({"op":"chroma","key":"green","despill":1})
        self.assertEqual(float(a[0,0]),0);self.assertEqual(float(a[12,12]),1)
        np.testing.assert_array_equal(x[12,12],self.rgb[12,12])
        self.rgb[:]=.8;self.a[:]=.5
        x,a,_=self.run_ops({"op":"alpha_polish","matte":"white","strength":1})
        np.testing.assert_allclose(x,.6,atol=1e-6);np.testing.assert_array_equal(a,self.a)
    def test_repair_small_mask(self):
        x,a,s=self.run_ops({"op":"select_rect","x":8,"y":8,"width":3,"height":3},{"op":"repair"})
        np.testing.assert_array_equal(x[s==0],self.rgb[s==0]);np.testing.assert_array_equal(a,self.a)
    def test_resize_no_black_fringe(self):
        self.rgb[:]=0;self.rgb[:,24:]=1;self.a[:,:24]=0;self.a[:,24:]=1
        x,a,_=self.run_ops({"op":"resize","width":95,"height":63})
        self.assertEqual(x.shape,(63,95,3));np.testing.assert_allclose(x[a>0],1,atol=1e-6)
    def test_wand_and_selection_modes(self):
        self.rgb[:]=0;self.rgb[4:12,4:12]=1;self.rgb[20:24,20:24]=1
        _,_,m=self.run_ops({"op":"select_wand","x":6,"y":6,"tolerance":.01})
        self.assertEqual(int(m.sum()),64)
        _,_,m=self.run_ops({"op":"select_wand","x":6,"y":6,"tolerance":.01},{"op":"select_wand","x":21,"y":21,"tolerance":.01,"mode":"add"},{"op":"select_rect","x":4,"y":4,"width":2,"height":2,"mode":"subtract"})
        self.assertEqual(int(m.sum()),76)
    def test_padding_and_despill(self):
        self.rgb[:]=0;self.rgb[:,20:24]=[.6,.4,.2];self.a[:]=0;self.a[:,20:24]=1
        x,a,_=self.run_ops({"op":"alpha_polish","padding":2})
        np.testing.assert_allclose(x[:,18:20],np.broadcast_to([.6,.4,.2],x[:,18:20].shape),atol=1e-6)
        np.testing.assert_array_equal(a,self.a)
        self.rgb[:]=[.1,.8,.2];self.a[:]=1;self.a[:,10:20]=.5
        x,a,_=self.run_ops({"op":"alpha_polish","despill":1})
        np.testing.assert_array_equal(x[self.a==1],self.rgb[self.a==1])
        np.testing.assert_allclose(x[self.a==.5,1],.2,atol=1e-6)
    def test_reject(self):
        for op in ({"op":"resize","width":4096,"height":4096},{"op":"adjust","gamma":float("nan")},{"op":"repair"},{"op":"unknown"}):
            with self.assertRaises(ValueError):self.run_ops(op)
        with self.assertRaises(ValueError):self.run_ops(selection=np.zeros((3,3),np.float32))
if __name__=="__main__":unittest.main()
