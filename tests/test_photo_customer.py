"""Customer-facing photo transfer, precision and size contracts."""
import importlib,json,sys,types,unittest,tempfile
from pathlib import Path
import numpy as np
import torch
package=types.ModuleType("photo_customer_test")
package.__path__=[str(Path(__file__).resolve().parents[1])]
sys.modules[package.__name__]=package
io=importlib.import_module(package.__name__+".PhotoStudio.photo_io")
edit=importlib.import_module(package.__name__+".PhotoStudio.photo_edit")
transfer=importlib.import_module(package.__name__+".PhotoStudio.photo_transfer")
portrait=importlib.import_module(package.__name__+".PortraitFinish.portrait_core")

def recipe(*ops):return json.dumps({"version":1,"ops":list(ops)})
class CustomerTests(unittest.TestCase):
    def test_16bit_roundtrip(self):
        rng=np.random.default_rng(42)
        pixels=rng.integers(0,65536,(35,49,4),dtype=np.uint16)
        a=pixels.astype(np.float32)/65535
        p=io.encode_bytes(a)
        self.assertEqual(p[24],16)
        np.testing.assert_array_equal(io.decode_bytes(p),a)
    def test_neutral_repeated_16bit(self):
        a=np.random.default_rng(42).integers(0,65536,(25,32,4),dtype=np.uint16).astype(np.float32)/65535
        start=a.copy()
        for _ in range(5):
            r,alpha,_=edit.apply_recipe(a[...,:3],a[...,3],recipe({"op":"adjust"}))
            a=io.decode_bytes(io.encode_bytes(np.dstack((r,alpha))))
        np.testing.assert_array_equal(a,start)
    def test_8bit_compatibility(self):
        a=np.random.default_rng(5).integers(0,256,(10,12,4),dtype=np.uint8).astype(np.float32)/255
        np.testing.assert_array_equal(io.decode_bytes(io.encode_bytes(a,bits=8)),a)
    def test_transfer(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=np.random.default_rng(4).integers(0,65536,(16,18,4),dtype=np.uint16).astype(np.float32)/65535
            mask=a[...,1]
            token=transfer.write_transfer(tmp,a,mask)
            r,m=transfer.read_transfer(tmp,token)
            np.testing.assert_array_equal(r,a);np.testing.assert_array_equal(m,mask)
            with self.assertRaises(ValueError):transfer.read_transfer(tmp,"../escape")
    def test_big_photo_crop_and_adjust(self):
        # 4.5 Mi pixels: exceeds old limit, not a heavyweight AI job.
        rgb=np.full((2048,2304,3),.5,np.float32);a=np.ones(rgb.shape[:2],np.float32)
        r,alpha,_=edit.apply_recipe(rgb,a,recipe({"op":"adjust","brightness":.5}))
        np.testing.assert_allclose(r,.25,rtol=0,atol=0)
        np.testing.assert_array_equal(alpha,a)
        with self.assertRaisesRegex(ValueError,"crop"):edit.apply_recipe(rgb,a,recipe({"op":"portrait_retouch","strength":.5}))
        r,_,_=edit.apply_recipe(rgb,a,recipe({"op":"crop","width":64,"height":64},{"op":"filter","preset":"grayscale","amount":1}))
        self.assertEqual(r.shape,(64,64,3))
    def test_rgb_donor_recovers_chroma(self):
        y,x=np.mgrid[:48,:48];base=np.full((48,48,3),.5,np.float32)
        donor=base.copy();p=(np.sin(x*2)*.025).astype(np.float32)
        donor[...,0]+=p;donor[...,1]-=p*.299/.587
        mask=np.ones((48,48),np.float32);mask[:5]=0
        a,_=portrait.detail(base,mask,donor,"photoreal",1.,channels="rgb")
        b,_=portrait.detail(base,mask,donor,"photoreal",1.,channels="luminance")
        self.assertLess(np.mean(np.abs(a-donor)),np.mean(np.abs(b-donor)))
        np.testing.assert_array_equal(a[:5],base[:5])
    def test_bad_png_header(self):
        a=np.ones((4,4,4),np.float32)
        data=bytearray(io.encode_bytes(a));data[16:20]=(2**31).to_bytes(4,"big")
        with self.assertRaises(ValueError):io.decode_bytes(bytes(data))

if __name__=="__main__":unittest.main()
