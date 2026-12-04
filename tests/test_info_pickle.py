import pickle
import json
import numpy as np
from PIL import Image
from indus_pseudo_labeler.info_pickle import label_infos

class Fake:
    labels = None
    provenance = {"test": True}
    def predict(self, image):
        return None, np.ones((image.height, image.width), dtype=np.float32)

def test_info_workflow_preserves_metadata_and_writes_new_pickle(tmp_path):
    root=tmp_path/"data"
    root.mkdir()
    Image.new("RGB", (4, 3)).save(root/"frame.png")
    original={"metadata":{"version":"v1"},"infos":[{"token":"abc","cams":{"CAM_FRONT":{"data_path":"frame.png","timestamp":123}}}]}
    src=tmp_path/"input.pkl"
    src.write_bytes(pickle.dumps(original))
    out=tmp_path/"out"
    assert label_infos(src,root,out,Fake(),camera="CAM_FRONT")==1
    assert pickle.loads(src.read_bytes())==original
    result=pickle.loads((out/"infos.pkl").read_bytes())
    cam=result["infos"][0]["cams"]["CAM_FRONT"]
    assert cam["timestamp"]==123 and result["metadata"]==original["metadata"]
    assert (out/cam["depth_path"]).is_file()
    assert "semantic_path" not in cam
    assert len((out/"manifest.jsonl").read_text().splitlines())==1
