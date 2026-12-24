"""CPU contracts: LUT grading, non-destructive effects and ORA import validation."""
import base64,importlib,io,json,sys,types,unittest,zipfile
from pathlib import Path
import numpy as np
p=types.ModuleType("photo_p2_test");p.__path__=[str(Path(__file__).resolve().parents[1])];sys.modules[p.__name__]=p
edit=importlib.import_module(p.__name__+".PhotoStudio.photo_edit")
lut=importlib.import_module(p.__name__+".PhotoStudio.photo_lut")
fx=importlib.import_module(p.__name__+".PhotoStudio.photo_effects")
ora=importlib.import_module(p.__name__+".PhotoStudio.photo_openraster")
png=importlib.import_module(p.__name__+".PhotoStudio.photo_io")
def cube(transform):
    return "LUT_3D_SIZE 2\n"+"\n".join(" ".join(map(str,transform(r,g,b))) for b in (0,1) for g in (0,1) for r in (0,1))
class P2Tests(unittest.TestCase):
    def test_lut_identity(self):
        x=np.random.default_rng(12).random((13,17,3),dtype=np.float32)
        np.testing.assert_allclose(lut.grade(x,cube(lambda r,g,b:(r,g,b))),x,atol=1e-7)
    def test_lut_mask_alpha(self):
        x=np.random.default_rng(3).random((13,17,3),dtype=np.float32)
        a=np.random.default_rng(5).random((13,17),dtype=np.float32)
        m=np.zeros_like(a);m[:,:7]=1
        recipe=json.dumps({"version":1,"ops":[{"op":"lut","cube":cube(lambda r,g,b:(b,g,r))}]})
        out,alpha,_=edit.apply_recipe(x,a,recipe,m)
        np.testing.assert_array_equal(out[:,7:],x[:,7:]);np.testing.assert_array_equal(alpha,a)
        np.testing.assert_allclose(out[:,:7],x[:,:7,::-1],atol=1e-7)
    def test_lut_invalid(self):
        for s in ("LUT_3D_SIZE 65","LUT_3D_SIZE 2\n1 0 0","LUT_3D_SIZE 2\nDOMAIN_MAX 0 0 0",cube(lambda r,g,b:(float("nan"),g,b))):
            with self.assertRaises(ValueError):lut.parse_cube(s)
    def test_fx_neutral_and_outline(self):
        a=np.zeros((12,12,4),np.float32);a[3:9,3:9]=[1,0,0,1]
        original=a.copy()
        self.assertIs(fx.effects(a,{})[0],a)
        out,pad=fx.effects(a,{"outline_width":2,"outline_color":"#00ff00"})
        self.assertEqual(pad,2);np.testing.assert_array_equal(out[5:11,5:11],a[3:9,3:9])
        np.testing.assert_array_equal(out[5,4],[0,1,0,1]);np.testing.assert_array_equal(a,original)
    def test_shadow(self):
        a=np.zeros((12,12,4),np.float32);a[3:5,3:5]=[1,0,0,1]
        out,pad=fx.effects(a,{"shadow_x":4,"shadow_y":0,"shadow_blur":0,"shadow_opacity":.5})
        np.testing.assert_array_equal(out[pad+3,pad+7],[0,0,0,.5]);np.testing.assert_array_equal(out[pad+3,pad+3],[1,0,0,1])
    def test_ora_import(self):
        b=io.BytesIO()
        with zipfile.ZipFile(b,"w") as z:
            z.writestr("mimetype",ora.MIME)
            z.writestr("stack.xml",'<image w="8" h="8"><stack><layer src="data/l.png" x="2" y="3" opacity=".5" name="Top" composite-op="svg:multiply"/></stack></image>')
            z.writestr("data/l.png",png.encode_bytes(np.ones((2,3,4),np.float32),"RGBA",8))
        d=ora.import_ora(base64.b64encode(b.getvalue()).decode())
        self.assertEqual((d["width"],d["height"]),(8,8))
        self.assertEqual((d["layers"][0]["x"],d["layers"][0]["y"],d["layers"][0]["blend"],d["layers"][0]["opacity"]),(2,3,"multiply",.5))
    def test_ora_invalid(self):
        for xml in ('<!DOCTYPE image><image w="8" h="8"><stack/></image>','<image w="8" h="8"><stack><layer src="../x"/></stack></image>','<image w="8" h="8"><stack><stack/></stack></image>'):
            b=io.BytesIO()
            with zipfile.ZipFile(b,"w") as z:z.writestr("mimetype",ora.MIME);z.writestr("stack.xml",xml)
            with self.assertRaises(ValueError):ora.import_ora(base64.b64encode(b.getvalue()).decode())
if __name__=="__main__":unittest.main()
