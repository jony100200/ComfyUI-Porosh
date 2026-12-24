"""Deterministic local package resolution and cache-invalidation tests."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ReferenceLibrary.reference_package import prepare_package, image_tensor, PoroshReferencePackage, PoroshReferenceImage, PoroshReferenceVoice

class RefPackTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.folder=self.root/"character"
        self.folder.mkdir()
        from PIL import Image
        for file in ("face_authority.png","body_approved.png","room.png","storyboard.png"):
            Image.new("RGB",(64,48),(120,40,30)).save(self.folder/file)
        (self.folder/"biography.md").write_text("Use the approved character.",encoding="utf-8")
    def tearDown(self):
        self.temp.cleanup()
    def prepare(self,**kwargs):
        return prepare_package(str(self.folder),(self.root,),**kwargs)
    def test_folder_authorities_context_and_no_copies(self):
        before=sorted(p.relative_to(self.root) for p in self.root.rglob("*"))
        pack=self.prepare(shot="Stand beside the window.")
        self.assertEqual(pack.get("face").name,"face_authority.png")
        self.assertEqual(pack.get("body").name,"body_approved.png")
        self.assertEqual(pack.get("room").name,"room.png")
        self.assertEqual(pack.get("storyboard").name,"storyboard.png")
        self.assertIn("approved character",pack.context)
        self.assertIn("Stand beside the window",pack.context)
        self.assertEqual(pack.missing,("voice",))
        self.assertEqual(before,sorted(p.relative_to(self.root) for p in self.root.rglob("*")))
    def test_exact_manifest_authority(self):
        def record(name,role):
            p=self.folder/name
            return {"path":str(p.relative_to(self.root)).replace("\\","/"),"role":role,"kind":"image","sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size}
        d=self.root/"packs"/"test";d.mkdir(parents=True)
        obj={"version":1,"name":"test","files":[record("face_authority.png","identity"),record("body_approved.png","body")],"identity":"character/face_authority.png","body":"character/body_approved.png"}
        (d/"pack.json").write_text(json.dumps(obj))
        pack=prepare_package(str(d),(self.root,))
        self.assertEqual(pack.get("face").name,"face_authority.png")
        (self.folder/"face_authority.png").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"checksum"):
            prepare_package(str(d),(self.root,))
    def test_changed_file_invalidates(self):
        from PIL import Image
        a=self.prepare()
        Image.new("RGB",(64,48),(3,4,5)).save(self.folder/"face_authority.png")
        b=self.prepare()
        self.assertNotEqual(a.fingerprint,b.fingerprint)
        with self.assertRaisesRegex(ValueError,"changed"):
            a.get("face")
    def test_changed_document_invalidates(self):
        a=self.prepare()
        (self.folder/"biography.md").write_text("New approved context.",encoding="utf-8")
        self.assertNotEqual(a.fingerprint,self.prepare().fingerprint)
    def test_ambiguous_room_not_guessed(self):
        from PIL import Image
        Image.new("RGB",(64,48)).save(self.folder/"room2.png")
        p=self.prepare()
        self.assertIn("room",p.missing)
        self.assertEqual(self.prepare(overrides={"room":"room2.png"}).get("room").name,"room2.png")
    def test_reject_external_and_parent(self):
        with tempfile.TemporaryDirectory() as outside:
            p=Path(outside)/"outside.md";p.write_text("private")
            with self.assertRaises(ValueError):
                self.prepare(documents=str(p))
        with self.assertRaises(ValueError):
            self.prepare(overrides={"face":"../unknown.png"})
    def test_independent_aspect_ratio_and_budget(self):
        p=self.prepare().get("face")
        t=image_tensor(p,1024)
        self.assertEqual(t.ndim,4)
        self.assertEqual(t.shape[-1],3)
        self.assertLessEqual(t.shape[1]*t.shape[2],1024)
        self.assertAlmostEqual(t[0,0,0,0].item(),120/255,places=5)
    def test_bounded_context(self):
        (self.folder/"biography.md").write_bytes(b"x"*65537)
        with self.assertRaisesRegex(ValueError,"64 KiB"):
            self.prepare()
    def test_prompt_role_order(self):
        from ReferenceLibrary.reference_package import reference_prompt
        package=self.prepare()
        for stage,roles in (("storyboard image",["face","body","room"]),("video from storyboard",["storyboard","face","body","room"])):
            prompt,order=reference_prompt(package,stage,"MiniMax H3 / P-H3","Stand by the window.")
            items=json.loads(order)
            self.assertEqual([x["role"] for x in items],roles)
            self.assertEqual([x["label"] for x in items],[f"<Picture {i+1}>" for i in range(len(roles))])
            self.assertIn("approved character",prompt)
            self.assertIn("Stand by the window.",prompt)
        prompt,order=reference_prompt(package,"storyboard image","FLUX 3","Test",False)
        self.assertIn("<ref_image_0>",prompt)
        self.assertNotIn("approved character",prompt)
    def test_package_prompt_to_understanding(self):
        import importlib, types
        from unittest.mock import patch
        import torch
        from ReferenceLibrary.reference_package import reference_prompt
        pkg=types.ModuleType("porosh_understanding_test")
        pkg.__path__=[str(Path(__file__).resolve().parents[1])]
        sys.modules[pkg.__name__]=pkg
        understanding=importlib.import_module(pkg.__name__+".PromptAndDirector.understanding")
        pack=self.prepare()
        prompt,order=reference_prompt(pack,"video from storyboard","MiniMax H3 / P-H3","Stand by the window.")
        images=torch.cat([image_tensor(pack.get(x["role"]),4096) for x in json.loads(order)])
        labels=["<Picture 1>: storyboard","<Picture 2>: face","<Picture 3>: body","<Picture 4>: room"]
        self.assertEqual(understanding.reference_roles(order,4),labels)
        self.assertEqual(understanding.reference_roles("face\nbody",2),["face","body"])
        for invalid in (order.replace('"input_index": 2','"input_index": 1'),"[]",order.replace('"role": "face"','"role": 1')):
            with self.assertRaises(ValueError):understanding.reference_roles(invalid,4)
        draft,report,status=understanding.analyze("Deterministic","Video prompt",prompt,"","",24,4,128,5,images,"Reference images",order)
        self.assertEqual([x["role"] for x in json.loads(report)["evidence"]["references"]],labels)
        self.assertIn("Stand by the window.",draft)
        payloads=[]
        def fake_endpoint(url,payload,timeout):
            payloads.append(payload)
            return {"choices":[{"message":{"content":draft}}]}
        with patch.object(understanding,"request_json",side_effect=fake_endpoint):
            output,report,status=understanding.analyze("Hybrid","Video prompt",prompt,"http://127.0.0.1:8399/v1","fixture",24,4,128,5,images,"Reference images",order)
        self.assertEqual(output,draft)
        self.assertEqual(json.loads(report)["reference_roles"],labels)
        content=payloads[0]["messages"][1]["content"]
        self.assertEqual([x["text"] for x in content[1::2]],[f"Reference image {i+1}, user-assigned role: {label}" for i,label in enumerate(labels)])
        self.assertEqual(len(content[2::2]),4)

    def test_direct_package_with_mixed_aspects(self):
        import importlib, types
        from unittest.mock import patch
        from PIL import Image
        from ReferenceLibrary.reference_package import reference_prompt
        pkg=types.ModuleType("porosh_direct_package_test")
        pkg.__path__=[str(Path(__file__).resolve().parents[1])]
        sys.modules[pkg.__name__]=pkg
        u=importlib.import_module(pkg.__name__+".PromptAndDirector.understanding")
        Image.new("RGB",(32,80),(10,20,30)).save(self.folder/"body_approved.png")
        Image.new("RGB",(96,40),(50,60,70)).save(self.folder/"room.png")
        pack=self.prepare()
        prompt,order=reference_prompt(pack,"video from storyboard","MiniMax H3 / P-H3","Stand by the window.")
        node=u.KSPromptUnderstanding()
        args=("Deterministic","Video prompt",prompt,"","",24,4,128,5)
        draft,report,status=node.run(*args,role_labels=order,package=pack)
        refs=json.loads(report)["evidence"]["references"]
        self.assertEqual([(x["statistics"]["width"],x["statistics"]["height"]) for x in refs],[(64,48),(64,48),(32,80),(96,40)])
        self.assertEqual(status,"deterministic")
        self.assertIn("Stand by the window.",draft)
        calls=[]
        def fake_endpoint(url,payload,timeout):
            calls.append(payload)
            return {"choices":[{"message":{"content":draft}}]}
        with patch.object(u,"request_json",side_effect=fake_endpoint):
            _,report,status=node.run("Hybrid","Video prompt",prompt,"http://127.0.0.1:8399/v1","fixture",24,4,128,5,role_labels=order,package=pack)
        self.assertEqual(json.loads(report)["sampled_frames"],[0,1,2,3])
        self.assertEqual(len(calls[0]["messages"][1]["content"]),9)
        with self.assertRaises(ValueError):
            node.run(*args,images=image_tensor(pack.get("face"),4096),role_labels=order,package=pack)
        with self.assertRaises(ValueError):
            node.run("Hybrid","Video prompt",prompt,"","",24,2,128,5,role_labels=order,package=pack)
        with self.assertRaises(ValueError):
            node.run(*args,role_labels="face",package=pack)

    def test_explicit_dialogue_guard(self):
        import importlib, types
        from unittest.mock import patch
        pkg=types.ModuleType("porosh_dialogue_test")
        pkg.__path__=[str(Path(__file__).resolve().parents[1])]
        sys.modules[pkg.__name__]=pkg
        u=importlib.import_module(pkg.__name__+".PromptAndDirector.understanding")
        original="Two adults talk. <d>There is no secret.</d> <d>ঠিক আছে।</d>"
        valid="integrated_multimodal_description: [Shot 1] "+original+"\n\noverall_soundscape: N/A\n\nnon_diegetic_music: N/A"
        variants=((valid,True),
                  (valid.replace("There is no secret.","No secret."),False),
                  (valid.replace("<d>ঠিক আছে।</d>","ঠিক আছে।"),False),
                  (valid.replace("<d>There is no secret.</d> <d>ঠিক আছে।</d>","<d>ঠিক আছে।</d> <d>There is no secret.</d>"),False),
                  (valid.replace("<d>ঠিক আছে।</d>","<d>ঠিক আছে।</d> <d>Extra.</d>"),False))
        for response,expected in variants:
            with self.subTest(expected=expected,response=response):
                with patch.object(u,"request_json",return_value={"choices":[{"message":{"content":response}}]}):
                    text,report,status=u.analyze("Hybrid","Video prompt",original,"http://127.0.0.1:8399/v1","fixture",24,1,128,5)
                self.assertEqual(text,response)
                self.assertEqual(json.loads(report)["dialogue_tags_match"],expected)
                self.assertEqual("dialogue changed" not in status,expected)

    def test_video_roles_and_explicit_voice(self):
        clip=self.folder/"English.mp4"
        clip.write_bytes(b"fixture only")
        other=self.folder/"Bengali.mp4"
        other.write_bytes(b"fixture two")
        p=self.prepare()
        self.assertIn("voice",p.missing)
        self.assertNotIn("motion",dict(p.sources))
        self.assertEqual(len(dict(p.candidates)["motion"]),2)
        p=self.prepare(overrides={"voice":"English.mp4","motion":"Bengali.mp4"})
        self.assertEqual(p.get("voice"),clip)
        self.assertEqual(p.get("motion"),other)
        self.assertNotEqual(p.fingerprint,self.prepare().fingerprint)
    def test_decode_reference_wav_and_video_audio(self):
        import av
        import numpy as np
        import wave
        from ReferenceLibrary.reference_package import load_reference_voice
        wav=self.folder/"sample.wav"
        samples=(np.sin(np.arange(8000)*.1)*10000).astype("<i2")
        with wave.open(str(wav),"wb") as w:
            w.setnchannels(1);w.setsampwidth(2);w.setframerate(8000);w.writeframes(samples.tobytes())
        audio=load_reference_voice(wav)
        self.assertEqual(audio["waveform"].shape,(1,1,8000))
        self.assertEqual(audio["sample_rate"],8000)
        self.assertAlmostEqual(audio["waveform"][0,0,100].item(),samples[100]/32768,places=5)
        clip=self.folder/"speech.mp4"
        with av.open(str(clip),"w") as c:
            stream=c.add_stream("aac",rate=8000)
            stream.layout="mono"
            frame=av.AudioFrame.from_ndarray(samples.reshape(1,-1),format="s16",layout="mono")
            frame.sample_rate=8000
            for packet in stream.encode(frame):c.mux(packet)
            for packet in stream.encode():c.mux(packet)
        result=load_reference_voice(clip)
        self.assertEqual(result["sample_rate"],8000)
        self.assertGreaterEqual(result["waveform"].shape[-1],8000)
        self.assertGreater(result["waveform"].abs().max().item(),0.1)
    def test_motion_schema(self):
        from ReferenceLibrary.reference_package import PoroshReferenceMotion
        self.assertEqual(PoroshReferenceMotion.RETURN_TYPES,("VIDEO",))
    def test_schema(self):
        self.assertEqual(PoroshReferencePackage.RETURN_TYPES[0],"POROSH_REFPACK")
        self.assertEqual(PoroshReferenceImage.RETURN_TYPES,("IMAGE",))
        self.assertEqual(PoroshReferenceVoice.RETURN_TYPES,("AUDIO",))

if __name__=="__main__":
    unittest.main()
