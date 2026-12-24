import hashlib, importlib, json, sys, tempfile, threading, types, unittest
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=Path(__file__).resolve().parents[1]
pkg=types.ModuleType("porosh_writer_test");pkg.__path__=[str(ROOT)];sys.modules[pkg.__name__]=pkg
fw=importlib.import_module(pkg.__name__+".PromptAndDirector.film_writer")
PLAN={"title":"The Replacement","logline":"A director meets his efficient replacement.","characters":["Alex","Maya"],"scenes":[
 {"id":1,"seconds":5,"location":"Office","action":"Alex arrives.","camera":"Medium shot","dialogue":[{"speaker":"Alex","line":"Am I late?"}],"sound":"Door","music":"Light piano","video_prompt":"A director enters a modern office."},
 {"id":2,"seconds":5,"location":"Office","action":"Maya shows a finished chart.","camera":"Close-up","dialogue":[{"speaker":"Maya","line":"Already done."}],"sound":"Paper","music":"Light piano","video_prompt":"A woman shows a finished chart."}]}
class Handler(BaseHTTPRequestHandler):
    calls=[]
    response=PLAN
    def log_message(self,*args):pass
    def send_json(self,obj):
        data=json.dumps(obj).encode();self.send_response(200);self.send_header("Content-Type","application/json");self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        assert self.path=="/v1/models";self.send_json({"data":[{"id":"writer-fixture"}]})
    def do_POST(self):
        assert self.path=="/v1/chat/completions"
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.calls.append(body)
        self.send_json({"choices":[{"finish_reason":"stop","message":{"content":json.dumps(self.response)}}]})
class WriterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
        cls.endpoint=f"http://127.0.0.1:{cls.server.server_port}/v1"
    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def test_endpoint_model_discovery(self):
        c,m=fw.PoroshLocalLLM().connect(self.endpoint,"",5)
        self.assertEqual(m,"writer-fixture");self.assertTrue(c.url.endswith("/chat/completions"))
    def test_write_select_save(self):
        c,_=fw.PoroshLocalLLM().connect(self.endpoint,"writer-fixture",5)
        script,plan,status=fw.PoroshWriteText().write(c,"Short film","A realistic comedy",10,.4,2048,0)
        self.assertIn("SCENE 02 | 005-010s",script);self.assertIn("review required",status)
        self.assertEqual(json.loads(plan),PLAN)
        self.assertEqual(fw.PoroshScenePrompt().select(plan,2),("A woman shows a finished chart.","Maya: Already done.",5))
        with tempfile.TemporaryDirectory() as d:
            a,h=fw.save_text(d,"screenplay",script,"txt");b,_=fw.save_text(d,"screenplay",script,"txt")
            self.assertNotEqual(a,b);self.assertEqual(Path(a).read_bytes(),script.encode())
            self.assertEqual(h,hashlib.sha256(script.encode()).hexdigest())
            self.assertEqual(json.loads(Path(fw.save_text(d,"plan",plan,"json")[0]).read_text()),PLAN)
        self.assertEqual(Handler.calls[-1]["model"],"writer-fixture")
    def test_free_text_and_revision(self):
        c,_=fw.PoroshLocalLLM().connect(self.endpoint,"writer-fixture",5)
        t,plan,_=fw.PoroshWriteText().write(c,"Free text","Draft",10,.4,256,1,"Original","Make it shorter")
        self.assertTrue(t);self.assertEqual(plan,"");self.assertIn("Original",Handler.calls[-1]["messages"][1]["content"])
    def test_invalid_duration(self):
        with self.assertRaises(ValueError):fw.validate_plan(json.dumps(PLAN),11)
    def test_nonconsecutive_scene(self):
        p=json.loads(json.dumps(PLAN));p["scenes"][1]["id"]=9
        with self.assertRaises(ValueError):fw.validate_plan(json.dumps(p),10)
    def test_unknown_speaker(self):
        p=json.loads(json.dumps(PLAN));p["scenes"][1]["dialogue"][0]["speaker"]="Other"
        with self.assertRaises(ValueError):fw.validate_plan(json.dumps(p),10)
    def test_long_scene(self):
        p=json.loads(json.dumps(PLAN));p["scenes"][0]["seconds"]=16
        with self.assertRaises(ValueError):fw.validate_plan(json.dumps(p),21)
    def test_bad_paths(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("../escape","C:/escape","CON","LPT1","bad.txt","a/b"):
                with self.subTest(name=name),self.assertRaises(ValueError):fw.save_text(d,name,"test","txt")
    def test_invalid_json_save(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):fw.save_text(d,"plan","not JSON","json")
    def test_public_endpoint_rejected(self):
        with self.assertRaises(ValueError):fw.PoroshLocalLLM().connect("https://example.com/v1","model",5)
    def test_catalog_and_canvas(self):
        catalog=json.loads((ROOT/"node_catalog.json").read_text(encoding="utf-8-sig"))
        ids=[n["id"] for g in catalog for n in g["nodes"]]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertTrue(set(fw.NODE_CLASS_MAPPINGS)<=set(ids))
        canvas=json.loads((ROOT/"workflows/12_Write_and_Save_Short_Film.json").read_text())
        nodes={n["id"]:n for n in canvas["nodes"]}
        for link,src,si,dst,di,typ in canvas["links"]:
            self.assertEqual(nodes[src]["outputs"][si]["type"],typ)
            self.assertIn(link,nodes[src]["outputs"][si]["links"])
            self.assertEqual(nodes[dst]["inputs"][di]["type"],typ)
            self.assertEqual(nodes[dst]["inputs"][di]["link"],link)
        for n in nodes.values():
            self.assertEqual(tuple(x["type"] for x in n["outputs"]),fw.NODE_CLASS_MAPPINGS[n["type"]].RETURN_TYPES)
    def test_full_canvas_api_execution(self):
        import importlib.util
        from unittest.mock import patch
        spec=importlib.util.spec_from_file_location("writer_ui_to_api",ROOT/"tools/ui_to_api.py")
        conv=importlib.util.module_from_spec(spec);spec.loader.exec_module(conv)
        info={k:{"input":v.INPUT_TYPES(),"output":v.RETURN_TYPES,"output_node":getattr(v,"OUTPUT_NODE",False)} for k,v in fw.NODE_CLASS_MAPPINGS.items()}
        canvas=json.loads((ROOT/"workflows/12_Write_and_Save_Short_Film.json").read_text())
        graph=conv.convert(canvas,info)
        self.assertEqual(len(graph),6)
        graph["1"]["inputs"]["endpoint"]=self.endpoint
        graph["2"]["inputs"]["duration_seconds"]=10
        self.assertEqual(graph["2"]["inputs"]["max_tokens"],4096)
        self.assertEqual(graph["2"]["inputs"]["direction"],"")
        outputs={}
        with tempfile.TemporaryDirectory() as d:
            with patch.dict(sys.modules,{"folder_paths":types.SimpleNamespace(get_output_directory=lambda:d)}):
                for key,node in graph.items():
                    cls=fw.NODE_CLASS_MAPPINGS[node["class_type"]]
                    kwargs={name:outputs[v[0]][v[1]] if isinstance(v,list) and len(v)==2 else v for name,v in node["inputs"].items()}
                    result=getattr(cls(),cls.FUNCTION)(**kwargs)
                    outputs[key]=result["result"] if isinstance(result,dict) else result
            files=list((Path(d)/"porosh_text").iterdir())
            self.assertEqual(len(files),3)
            self.assertEqual(json.loads((Path(d)/"porosh_text/short_film_plan.json").read_text()),PLAN)
            self.assertEqual((Path(d)/"porosh_text/scene_prompt.txt").read_text(),PLAN["scenes"][0]["video_prompt"])
        self.assertTrue(outputs["3"][0].startswith("The Replacement"))
if __name__=="__main__":unittest.main(verbosity=2)
