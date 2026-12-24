"""Independent file-format and storyboard regressions; no GPU or external nodes."""
import json
import sys
from pathlib import Path
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from safetensors.torch import save_file
import types as _types
_pkg = _types.ModuleType('porosh_test_root')
_pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules.setdefault('porosh_test_root', _pkg)
from porosh_test_root.ReferenceLibrary.reference_import import ReferenceContainer
from porosh_test_root.ReferenceLibrary.reference_manifest import Reference, ReferenceSet, file_digest
from porosh_test_root.PromptAndDirector.storyboard_plan import Panel, Storyboard

A,B,C,D,E = (s*64 for s in "abcde")


class InteropTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)/"ref.safetensors"
        self.image = torch.arange(24*4*6,dtype=torch.float16).reshape(1,24,1,4,6)
        self.audio = torch.ones(1,32,2,10,dtype=torch.bfloat16)

    def write(self, tensors, meta, key="refmod_meta"):
        save_file(tensors,str(self.path),metadata={key:json.dumps(meta)})

    def test_bundle_select_and_budget(self):
        self.write({"ref_0":self.image,"ref_1":self.audio},
                   {"_format_version":5,"kind":"bundle","members":[
                       {"kind":"image","name":"actor","_format_version":4},
                       {"kind":"audio","name":"voice","sample_rate":32000,"_format_version":4}]})
        c=ReferenceContainer(self.path)
        self.assertEqual(c.format,"refmod-v5")
        self.assertEqual([m.tokens for m in c.members],[6,20])
        self.assertEqual(c.members[0].byte_count,self.image.numel()*2)
        # Audio-only load fits its own budget but not the combined entries.
        selected=c.load([1],max_bytes=self.audio.numel()*2,max_tokens=20)
        self.assertEqual(selected[0][1]["audio_latent"].dtype,torch.bfloat16)
        self.assertTrue(torch.equal(selected[0][1]["audio_latent"],self.audio))
        self.assertEqual([m.index for m,_ in c.load([1,0])],[1,0])
        with self.assertRaises(ValueError):
            c.load([0,1],max_tokens=25)
        with self.assertRaises(ValueError):
            c.load([0,0])
        with self.assertRaises(ValueError):
            c.load([0],expected_sha256="0"*64)

    def test_standalone_and_stale(self):
        self.write({"latent":self.image},{"_format_version":4,"kind":"image",
                                          "latent_t":1,"latent_h":4,"latent_w":6})
        c=ReferenceContainer(self.path)
        self.assertTrue(torch.equal(c.load([0],expected_sha256=file_digest(self.path))[0][1]["latent"],self.image))
        self.write({"latent":self.image},{"_format_version":4,"kind":"image",
                                          "latent_t":1,"latent_h":4,"latent_w":6,"name":"changed"})
        with self.assertRaises(ValueError):
            c.load([0])

    def test_refpack_rgb_and_group_order(self):
        vision=torch.ones(1,64,96,3,dtype=torch.float32)
        group={"role":"character","name":"resident","target":"h3_image","entries":[
            {"kind":"image","latent_key":"groups.0.entries.0.latent","vision_key":"groups.0.entries.0.vision"}]}
        meta={"format":"bexplains.references","version":1,"references":{"groups":[group]}}
        self.write({"groups.0.entries.0.latent":self.image,
                    "groups.0.entries.0.vision":vision},meta,"bexplains_references")
        c=ReferenceContainer(self.path)
        self.assertEqual(c.members[0].role,"character")
        self.assertTrue(torch.equal(c.load([0])[0][1]["vision"],vision))
        self.write({"groups.0.entries.0.latent":self.image,
                    "groups.0.entries.0.vision":vision*2},meta,"bexplains_references")
        with self.assertRaises(ValueError):
            ReferenceContainer(self.path).load([0])

    def test_nougan_image_import_and_decoded_budget(self):
        rgb=torch.arange(64*96*3,dtype=torch.int32).remainder(256).to(torch.uint8).reshape(1,64,96,3)
        lat=self.image.squeeze(2).float()
        self.write({"lat_0":lat,"img_0":rgb},{"format":"nougan_minimaxh3image_refmod","version":1,"count":1,"name":"fixture"},"nougan_minimaxh3image")
        c=ReferenceContainer(self.path)
        self.assertEqual(c.format,"nougan-h3-image-v1")
        self.assertEqual(c.members[0].byte_count,lat.numel()*4+rgb.numel()*4)
        x=c.load([0])[0][1]
        self.assertTrue(torch.equal(x["latent"],lat))
        self.assertTrue(torch.equal(x["vision"],rgb.float()/255.0))
        with self.assertRaises(ValueError):
            c.load([0],max_bytes=lat.numel()*4+rgb.numel())
        self.write({"lat_0":lat,"img_0":rgb[:,:32]},{"format":"nougan_minimaxh3image_refmod","version":1,"count":1,"name":"fixture"},"nougan_minimaxh3image")
        with self.assertRaisesRegex(ValueError,"geometry"):
            ReferenceContainer(self.path)

    def test_bad_geometry(self):
        self.write({"latent":self.image},{"_format_version":4,"kind":"image","latent_h":99})
        with self.assertRaises(ValueError):
            ReferenceContainer(self.path)

    def test_nonfinite_selected_only(self):
        self.write({"ref_0":self.image,"ref_1":self.audio*float("nan")},
                   {"_format_version":5,"kind":"bundle","members":[
                        {"kind":"image"},{"kind":"audio"}]})
        c=ReferenceContainer(self.path)
        self.assertTrue(torch.equal(c.load([0])[0][1]["latent"],self.image))
        with self.assertRaises(ValueError):
            c.load([1])


class StoryboardTests(unittest.TestCase):
    def setUp(self):
        self.sheet=Reference("visit","storyboard","boards/visit.png",A)
        self.refs=ReferenceSet((Reference("resident","face","face.png",B),
                                Reference("resident","body","body.png",C),
                                Reference("resident","outfit","outfit.png",D),
                                Reference("workroom","room","room.png",E)))
        actions=("Open the door and greet the visitor.",
                 "Walk to the seating area.","Sit and discuss today's work.",
                 "Continue the conversation.","Walk to the workstation.",
                 "Examine the computer display.")
        self.panels=tuple(Panel(f"P{i+1}",((i%3)*320,(i//3)*240,320,240),
                              i*48,a) for i,a in enumerate(actions))

    def test_one_sheet_and_six_shots(self):
        b=Storyboard(self.sheet,(960,480),self.panels,self.refs,311)
        self.assertEqual(len(b.inputs()),5)
        self.assertEqual(b.inputs()[0],("ref_image_0",self.sheet))
        prompt=b.compile("A resident shows a visitor the workroom.")
        self.assertIn("face from <Picture 2>, body from <Picture 3>, outfit from <Picture 4>",prompt)
        self.assertIn("[Shot 6] At 00:10.000",prompt)
        self.assertIn("panel P6 of <Picture 1>",prompt)
        self.assertEqual(len({b.panel_key(i) for i in range(6)}),6)

    def test_bad_frames_and_overlap(self):
        with self.assertRaises(ValueError):
            Storyboard(self.sheet,(960,480),self.panels,self.refs,300)
        with self.assertRaises(ValueError):
            Storyboard(self.sheet,(960,480),(self.panels[0],
                       Panel("P2",(0,0,320,240),48,"Walk.")),self.refs,124)

    def test_sheet_change_invalidates_crops_not_references(self):
        a=Storyboard(self.sheet,(960,480),self.panels,self.refs,311)
        b=Storyboard(Reference("visit","storyboard","boards/visit.png",B),
                     (960,480),self.panels,ReferenceSet(self.refs.entries[1:]),311)
        self.assertNotEqual(a.panel_key(0),b.panel_key(0))
        self.assertEqual(a.inputs()[2][1],b.inputs()[1][1])




class PromptPreparationTests(unittest.TestCase):
    def test_literal_image_and_video(self):
        from porosh_test_root.PromptAndDirector.preparation import prompt_text
        self.assertEqual(prompt_text("literal","  café  ","style","","",""),"  café  ")
        self.assertEqual(prompt_text("image","  বাংলা  "," style "," camera ","",""),"style\ncamera\nবাংলা")
        self.assertEqual(prompt_text("H3 base video","[Shot ١] café","",""," wind ",""),
            "integrated_multimodal_description: [Shot ١] café\n\noverall_soundscape: wind\n\nnon_diegetic_music: N/A")

    def test_structured_header_boundaries(self):
        from porosh_test_root.PromptAndDirector.preparation import prompt_text
        for whitespace in ("\n","\n\t","\n\u2003","\n\x1c","\n\r\n"):
            with self.subTest(whitespace=whitespace), self.assertRaisesRegex(ValueError,"Already structured"):
                prompt_text("H3 base video","lead"+whitespace+"overall_soundscape: wind","","","","")
        for separator in ("\r","\u2028","\u2029","\x85"):
            self.assertIn("lead"+separator+"overall_soundscape: wind",
                prompt_text("H3 base video","lead"+separator+"overall_soundscape: wind","","","",""))
        with self.assertRaisesRegex(ValueError,"too long"):
            prompt_text("image","x"*65537,"","","","")

if __name__=="__main__":
    unittest.main()
