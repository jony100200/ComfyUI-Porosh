"""Portrait and batch acceptance tests using synthetic, deterministic fixtures."""
import importlib,json,sys,types,unittest,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
package=types.ModuleType("portrait_test_pkg")
package.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[package.__name__]=package
pc=importlib.import_module(package.__name__+".PortraitFinish.portrait_core")
batch=importlib.import_module(package.__name__+".PhotoStudio.photo_batch")
edit=importlib.import_module(package.__name__+".PhotoStudio.photo_edit")

def recipe(*ops):return json.dumps({"version":1,"ops":list(ops)})
class PortraitTests(unittest.TestCase):
    def setUp(self):
        y,x=np.mgrid[:64,:64]
        self.rgb=np.stack([.5+x*.001,.35+x*.001,.25+x*.001],axis=-1).astype(np.float32)
        self.mask=np.zeros((64,64),np.float32);self.mask[8:32,8:32]=1
        self.ref=np.zeros_like(self.mask);self.ref[36:60,36:60]=1
        self.donor=self.rgb+(.025*np.sin(x*2)*np.cos(y*2)).astype(np.float32)[...,None]
    def test_detail_recovery(self):
        for profile in (*pc.PROFILES,"auto"):
            out,report=pc.detail(self.rgb,self.mask,self.donor,profile,1)
            np.testing.assert_array_equal(out[self.mask==0],self.rgb[self.mask==0])
            self.assertGreater(report["detail_after"],report["detail_before"])
            self.assertLessEqual(float(np.max(np.abs(out-self.rgb))),.060001)
    def test_no_donor_no_synthesis(self):
        out,r=pc.detail(self.rgb,self.mask,None)
        np.testing.assert_array_equal(out,self.rgb);self.assertEqual(r["mode"],"unchanged")
    def test_mismatch_rejected(self):
        with self.assertRaises(ValueError):pc.detail(self.rgb,self.mask,np.ones_like(self.rgb))
    def test_tone_matches(self):
        rgb=self.rgb.copy();rgb[self.ref==1]+=[.12,.07,.035]
        out,r=pc.tone(rgb,self.mask,self.ref,1,.65,2)
        self.assertEqual(r["status"],"applied")
        self.assertLess(np.linalg.norm(out[self.mask==1].mean(0)-rgb[self.ref==1].mean(0)),np.linalg.norm(rgb[self.mask==1].mean(0)-rgb[self.ref==1].mean(0)))
        np.testing.assert_array_equal(out[self.mask==0],rgb[self.mask==0])
    def test_insufficient_reference(self):
        out,r=pc.tone(self.rgb,self.mask,self.mask)
        np.testing.assert_array_equal(out,self.rgb);self.assertEqual(r["status"],"unchanged")
    def test_retouch_and_repeatability(self):
        for mode in ("soften_tone","dodge","burn","local_contrast","microtexture"):
            out,r=pc.retouch(self.rgb,self.mask,mode,.5,2,123)
            np.testing.assert_array_equal(out[self.mask==0],self.rgb[self.mask==0])
            np.testing.assert_array_equal(out,pc.retouch(self.rgb,self.mask,mode,.5,2,123)[0])
            np.testing.assert_array_equal(pc.retouch(self.rgb,self.mask,mode,0)[0],self.rgb)
    def test_recipe_alpha_and_reference_alignment(self):
        a=np.full(self.mask.shape,.65,np.float32)
        r,alpha,_=edit.apply_recipe(self.rgb,a,recipe({"op":"portrait_detail"}),self.mask,self.donor)
        np.testing.assert_array_equal(alpha,a);np.testing.assert_array_equal(r[self.mask==0],self.rgb[self.mask==0])
        with self.assertRaises(ValueError):edit.apply_recipe(self.rgb,a,recipe({"op":"flip_horizontal"},{"op":"portrait_detail"}),self.mask,self.donor)
    def test_clone(self):
        r,a,_=edit.apply_recipe(self.rgb,np.ones_like(self.mask),recipe({"op":"clone","dx":2}),self.mask)
        np.testing.assert_array_equal(r[self.mask==0],self.rgb[self.mask==0])
        np.testing.assert_array_equal(r[8:32,8:32],self.rgb[8:32,10:34])

class BatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.src=self.root/"input";self.src.mkdir();self.out=self.root/"output"
        self.masks=self.root/"masks";self.masks.mkdir()
        for n,h,w in (("a.png",24,32),("b.png",16,20)):
            a=np.full((h,w,4),160,np.uint8);a[...,3]=np.arange(w,dtype=np.uint8)[None,:]*4
            Image.fromarray(a).save(self.src/n)
            mask=np.zeros((h,w),np.uint8);mask[:,w//2:]=255
            Image.fromarray(mask).save(self.masks/(n+".mask.png"))
    def tearDown(self):self.tmp.cleanup()
    def test_mixed_geometry_masks_and_no_overwrite(self):
        rec=recipe({"op":"adjust","brightness":.5})
        a,report=batch.deliver_batch(self.src,self.out,rec,"per-file masks",self.masks)
        b,_=batch.deliver_batch(self.src,self.out,rec,"per-file masks",self.masks)
        self.assertNotEqual(a,b);self.assertEqual(report["status"],"passed")
        for row in report["results"]:
            original=np.array(Image.open(self.src/row["input"]))
            result=np.array(Image.open(a/row["output"]))
            np.testing.assert_array_equal(result[...,3],original[...,3])
            np.testing.assert_array_equal(result[:,:original.shape[1]//2],original[:,:original.shape[1]//2])
    def test_missing_mask_is_reported(self):
        (self.masks/"b.png.mask.png").unlink()
        _,r=batch.deliver_batch(self.src,self.out,recipe({"op":"cutout"}),"per-file masks",self.masks)
        self.assertEqual(r["status"],"partial");self.assertEqual([x["status"] for x in r["results"]],["pass","fail"])
    def test_formats(self):
        for fmt in ("JPEG","WEBP"):
            p,r=batch.deliver_batch(self.src,self.out,recipe(),fmt=fmt)
            self.assertEqual(r["status"],"passed")
            with Image.open(p/r["results"][0]["output"]) as im:
                self.assertEqual(im.format,fmt)
                if fmt=="WEBP":np.testing.assert_array_equal(np.array(im)[...,3],np.array(Image.open(self.src/"a.png"))[...,3])
    def test_cancel_and_policy(self):
        def interrupt():raise RuntimeError("cancel")
        with self.assertRaises(RuntimeError):batch.deliver_batch(self.src,self.out,recipe(),interrupt=interrupt)
        self.assertEqual(json.loads(next(self.out.glob("*/receipt.json")).read_text())["status"],"interrupted")
        for op in ("repair","tone_match","select_rect"):
            with self.assertRaises(ValueError):batch.deliver_batch(self.src,self.out,recipe({"op":op}))
    def test_path_escape(self):
        with self.assertRaises(ValueError):batch.within(self.src,"../outside")
if __name__=="__main__":unittest.main()
