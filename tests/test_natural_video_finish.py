import importlib.util,json,sys,types,tempfile,pathlib,subprocess,unittest
import cv2,torch
ROOT=pathlib.Path(__file__).resolve().parents[1]
pkg=types.ModuleType("porosh_finish_test");pkg.__path__=[str(ROOT)];sys.modules[pkg.__name__]=pkg
from porosh_finish_test.natural_video_finish import finish,digest,audio_hash,probe,PoroshNaturalVideoFinish
class FinishTests(unittest.TestCase):
    def test_schema(self):
        x=PoroshNaturalVideoFinish.INPUT_TYPES()["required"]
        self.assertEqual(set(x),{"input_video","profile","grade_strength","face_strength"})
    def test_bounded_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            src=pathlib.Path(d)/"source.mp4";dst=pathlib.Path(d)/"finish.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=128x128:rate=24:duration=1","-f","lavfi","-i","sine=frequency=440:sample_rate=48000:duration=1","-c:v","libx264","-pix_fmt","yuv420p","-c:a","aac","-shortest",str(src)],check=True)
            before=digest(src)
            r=finish(src,dst,"neutral",.85,0)
            self.assertEqual(r["frames"],24)
            self.assertEqual(probe(src),probe(dst))
            self.assertEqual(audio_hash(src),audio_hash(dst))
            self.assertEqual(digest(src),before)
            self.assertEqual(r["tracking_active_frames"],0)
            self.assertGreater(r["mean_rgb_change"],0)
            with self.assertRaises(ValueError):finish(src,dst)
            with self.assertRaises(ValueError):finish(src,src)
            with self.assertRaises(ValueError):finish(src,pathlib.Path(d)/"invalid.mp4","unknown")
            with self.assertRaises(ValueError):finish(src,pathlib.Path(d)/"invalid.mp4",grade_strength=2.)
    def test_missing_haar_falls_back_with_receipt(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            src=pathlib.Path(d)/"source.mp4";dst=pathlib.Path(d)/"finish.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","testsrc2=size=128x128:rate=24:duration=1","-c:v","libx264","-pix_fmt","yuv420p",str(src)],check=True)
            with patch.object(cv2,"CascadeClassifier",None,create=True):
                r=finish(src,dst,"warm interior",.85,.8)
            self.assertEqual(r["tracking_active_frames"],0)
            self.assertIn("grade only",r["tracking_warning"])
            self.assertEqual(probe(src),probe(dst))
    def test_interrupt(self):
        with tempfile.TemporaryDirectory() as d:
            src=pathlib.Path(d)/"source.mp4";dst=pathlib.Path(d)/"finish.mp4"
            subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i","color=size=128x128:rate=24:duration=1","-c:v","libx264",str(src)],check=True)
            def stop():raise RuntimeError("interrupt")
            with self.assertRaises(RuntimeError):finish(src,dst,face_strength=0,interrupt=stop)
            self.assertFalse(dst.exists())
            self.assertEqual(len(list(pathlib.Path(d).glob("*.tmp.mp4"))),0)
if __name__=="__main__":
    cv2.setNumThreads(1);torch.set_num_threads(1);unittest.main()
