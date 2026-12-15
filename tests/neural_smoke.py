"""Real pretrained-model smoke check, with public bundled image only."""
import json
import numpy as np
import torch
from skimage import data
from ota.visao3d import MonocularDepth, analyze
from ota.semantica3d import SemanticModel, describe

def main():
    torch.set_num_threads(2)
    rgb=data.astronaut()
    depth=MonocularDepth(download=True,device="cpu")
    z=depth.predict(rgb)
    assert z.shape==rgb.shape[:2] and np.isfinite(z).all() and np.ptp(z)>1e-6
    layers=analyze(rgb,near_score=z)
    assert layers["mode"]=="relative_mono"
    assert all(r["distance_m"] is None for r in layers["regions"])
    del depth
    sem=SemanticModel(download=True,device="cpu")
    ids,scores,names=sem.predict(rgb)
    assert ids.shape==scores.shape==rgb.shape[:2] and np.isfinite(scores).all()
    assert np.min(scores)>=0 and np.max(scores)<=1 and np.isin(ids,list(names)).all()
    result=describe(rgb,ids,scores,names)
    assert 0<=result["unknown_fraction"]<1 and result["regions"]
    report=dict(fixture="skimage.data.astronaut",device="cpu",depth_model="Depth Anything V2 Small",
                depth_kind="relative_only",depth_range=[float(z.min()),float(z.max())],
                semantic_model="SegFormer B0 ADE",semantic_regions=len(result["regions"]),
                unknown_fraction=result["unknown_fraction"],classes=sorted({r["label"] for r in result["regions"]}),
                metric_accuracy="not_evaluated")
    print(json.dumps(report,indent=2,allow_nan=False))
    with open("neural-smoke.json","w",encoding="utf-8") as f:json.dump(report,f,indent=2,allow_nan=False)

if __name__=="__main__":main()
