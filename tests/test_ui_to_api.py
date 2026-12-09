import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from ui_to_api import convert
INFO={
 "KSampler":{"input":{"required":{"model":["MODEL"],"seed":["INT",{"control_after_generate":True}],"steps":["INT",{}],"cfg":["FLOAT",{}],"sampler_name":[["euler"]],"scheduler":[["simple"]],"denoise":["FLOAT",{}]}},"output":["LATENT"]},
 "Loader":{"input":{"required":{"name":[["a.safetensors"]]}},"output":["MODEL"]},
 "Each":{"input":{"required":{},"optional":{"text":["STRING",{"forceInput":True}]},"hidden":{"PromptEachState":["STRING",{}]}},"output":["STRING"]},
 "Note":{"input":{"required":{"text":["STRING",{}]}},"output":[]},
}
UI={"links":[[1,1,0,2,0,"MODEL"]],"nodes":[
 {"id":1,"type":"Loader","widgets_values":["a.safetensors"],"inputs":[]},
 {"id":2,"type":"KSampler","widgets_values":[7,"fixed",4,1.0,"euler","simple",1.0],"inputs":[{"name":"model","link":1}]},
 {"id":3,"type":"Each","widgets_values":[""],"inputs":[{"name":"text","link":None}],"properties":{"promptEachState":{"rows":[{"text":"a","enabled":True},{"text":"b","enabled":False}]}}},
 {"id":4,"type":"Note","widgets_values":["hi"],"inputs":[]},
 {"id":5,"type":"Loader","mode":4,"widgets_values":["a.safetensors"],"inputs":[]}]}
class UiToApiTests(unittest.TestCase):
 def setUp(self):self.api=convert(UI,INFO)
 def test_links_and_widgets_skip_control_value(self):
  k=self.api["2"]["inputs"]
  self.assertEqual(k["model"],["1",0]);self.assertEqual((k["seed"],k["steps"],k["cfg"],k["sampler_name"]),(7,4,1.0,"euler"))
 def test_ui_only_and_bypassed_nodes_dropped(self):
  self.assertNotIn("4",self.api);self.assertNotIn("5",self.api)
 def test_hidden_state_gets_enabled_prompts(self):
  st=json.loads(self.api["3"]["inputs"]["PromptEachState"]);self.assertEqual(st["prompts"],["a"])
if __name__=="__main__":unittest.main()
