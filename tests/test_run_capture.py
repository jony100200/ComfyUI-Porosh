import sys,time,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import core.run_capture as rc
class RunCaptureTests(unittest.TestCase):
 def setUp(self):
  rc._runs.clear();rc._logs_between=lambda a,b:[]
  rc._class_of=lambda p,n:{"1":"UNETLoader","2":"KSampler","3":"SaveImage"}[n]
 def test_phase_names(self):
  self.assertEqual([rc.phase_of(c) for c in ("UNETLoader","CLIPTextEncode","KSampler","VAEDecode","SaveImage","Foo")],["load","text_encode","sample","decode","save","other"])
 def test_events_make_per_node_and_phase_times(self):
  rc.on_event("execution_start",{"prompt_id":"p"})
  for n in ("1","2","3"):
   rc.on_event("executing",{"prompt_id":"p","node":n});time.sleep(0.01)
  rc.on_event("executing",{"prompt_id":"p","node":None})
  run=rc._runs["p"]
  self.assertEqual(run["status"],"success")
  self.assertEqual(list(run["phases"]),["load","sample","save"])
  self.assertTrue(all(v["seconds"]>0 for v in run["nodes"].values()))
  self.assertIn("peak_rss_mb",rc._public(run,False))
 def test_error_marks_run(self):
  rc.on_event("execution_start",{"prompt_id":"q"});rc.on_event("execution_error",{"prompt_id":"q"})
  self.assertEqual(rc._runs["q"]["status"],"error")
if __name__=="__main__":unittest.main()
