"""Offline smoke test. No running ComfyUI required."""
import importlib.util, sys, types, json, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
sys.modules["folder_paths"] = types.ModuleType("folder_paths")
sys.modules["torch"] = types.SimpleNamespace(cat=lambda x,dim:np.concatenate(x,axis=dim))
spec = importlib.util.spec_from_file_location("ng8_test",root/"__init__.py")
pkg = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pkg
spec.loader.exec_module(pkg)
assert set(pkg.NODE_CLASS_MAPPINGS)=={"NG8Finish","NG8Gif"}
for file in (root/"workflows").glob("*.json"):
    graph = json.loads(file.read_text(encoding="utf8"))
    ns = {x["id"]:x for x in graph["nodes"]}
    for link,src,o,dst,i,kind in graph["links"]:
        a,b = ns[src]["outputs"][o],ns[dst]["inputs"][i]
        assert link in a["links"] and b["link"]==link and a["type"]==b["type"]==kind
    print("OK",file.name)
class Result(np.ndarray):
    def to(self,frames):return self
class MockRife:
    FUNCTION="vfi"
    def vfi(self,frames,multiplier,**kwargs):
        return (np.interp(np.arange((len(frames)-1)*multiplier+1)/multiplier,np.arange(len(frames)),frames).view(Result),)
sys.modules["nodes"]=types.SimpleNamespace(NODE_CLASS_MAPPINGS={"AutoRifeTensorrt":MockRife})
node=pkg.nodes.NG8Finish()
for mode,count,seconds in zip(pkg.nodes.MODES,[85,161,161,81],[85/30,2.7,5.4,2.7]):
    f,r,s=node.run(np.arange(81),30,mode,4,2,0,False,object())
    assert len(f)==count and abs(len(f)/r-seconds)<1e-6
    if mode=="Loop repair":
        assert list(f[-5:])==[80,64,48,32,16]
class Array(np.ndarray):
    def clamp(self,a,b):return self.clip(a,b)
    def byte(self):return self.astype('uint8')
    def cpu(self):return self
    def numpy(self):return self
frames=np.random.default_rng(3).random((24,160,160,3),dtype=np.float32).view(Array)
with tempfile.TemporaryDirectory() as d:
    p=pkg.nodes.gif_file(frames,24,0.2,160,24,d)
    with Image.open(p) as gif:
        assert p.stat().st_size < 200000 and gif.n_frames==24 and gif.info['loop']==0
print("Smoke tests passed")

class Sample(Array):
    def detach(self): return self
    def float(self): return self
    def abs(self): return np.abs(self)
smooth = np.linspace(0,1,21,dtype=np.float32)[:,None,None,None]*np.ones((1,8,8,3),dtype=np.float32)
assert pkg.nodes.ng8_auto_threshold(smooth.view(Sample))==0
held=np.repeat(smooth,4,axis=0).view(Sample)
assert len(node.run(held,30,"Export only",4,2,0,False,duplicate_mode="Auto")[0])==21
with tempfile.TemporaryDirectory() as d:
    pkg.nodes.folder_paths.get_output_directory=lambda:d
    result=pkg.nodes.NG8Gif().save(frames,24,True,1,160,24,embed_metadata=True,creator="Test")
    with Image.open(result["result"][0]) as gif:
        assert gif.info["comment"]==b"Creator: Test"
print("Detection and metadata checks passed")
