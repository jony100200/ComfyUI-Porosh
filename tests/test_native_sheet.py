import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import PortraitFinish.native_sheet as ns
@unittest.skipIf(ns.porosh_native is None,"porosh_native wheel not installed")
class CharacterSheetTests(unittest.TestCase):
 def build(self,images,names="A\nB\nC"):
  return ns.PoroshCharacterSheet().build(images,[names],["Title"],[0],[128],[4],["grey"])[0]
 def test_batch_and_list_inputs_give_the_same_sheet(self):
  views=torch.rand(3,96,64,3)
  a=self.build([views]);b=self.build([views[i:i+1] for i in range(3)])
  self.assertEqual(a.shape[0],1);self.assertEqual(a.shape[-1],3);self.assertTrue(torch.equal(a,b))
 def test_title_adds_height(self):
  views=[torch.rand(1,64,64,3)]
  with_t=ns.PoroshCharacterSheet().build(views,["A"],["Title"],[0],[128],[4],["grey"])[0]
  no_t=ns.PoroshCharacterSheet().build(views,["A"],[""],[0],[128],[4],["grey"])[0]
  self.assertGreater(with_t.shape[1],no_t.shape[1])
class CharacterSheetFontTests(unittest.TestCase):
 def test_bundled_font_exists(self):self.assertTrue(Path(ns.FONT).is_file())
if __name__=="__main__":unittest.main()
