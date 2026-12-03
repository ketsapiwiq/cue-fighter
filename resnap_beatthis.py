#!/usr/bin/env python3
from pathlib import Path
import json, sys
import numpy as np

cuesdir=Path("/home/hadrien/cue-detr-run/cues")
sidedir=Path("/home/hadrien/cue-detr-run/beatthis")
outdir=Path("/home/hadrien/cue-detr-run/cues-bt")
outdir.mkdir(parents=True,exist_ok=True)
files=sorted(cuesdir.rglob("*.cues.json"))
written=skipped=0
for j in files:
    rel=Path(str(j)[:-len(".cues.json")]).relative_to(cuesdir)
    side=sidedir/(str(rel)+".beats.json")
    out=outdir/(str(rel)+".cues.json")
    if not side.exists():
        skipped+=1; continue
    try:
        doc=json.loads(j.read_text()); db=json.loads(side.read_text()); downbeats=np.asarray(db["downbeats"],float)
        cues=doc.get("cues",[])
        snapped=[]
        for c in cues:
            t=c["ms"]/1000.0
            if len(downbeats):
                t=float(downbeats[int(np.argmin(np.abs(downbeats-t)))])
            snapped.append(max(0,int(round(t*1000))))
        # dedupe and re-index
        uniq=[]
        for t in sorted(set(snapped)):
            if not uniq or t>uniq[-1]: uniq.append(t)
        newcues=[]
        for i,t in enumerate(uniq[:8]):
            # reuse nearest original label/color
            old=min(cues,key=lambda c:abs(c["ms"]-t))
            newcues.append({"index":i,"ms":t,"label":old.get("label","cue"),"color":old.get("color","FF8000")})
        doc["cues"]=newcues
        meta=doc.setdefault("meta",{}); meta["snap"]="bar"; meta["grid"]="beatthis"; meta["resnapped"]=True
        out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(doc,indent=2))
        written+=1
    except Exception as e:
        print(f"skip {j}: {e}",file=sys.stderr)
print(f"resnapped {written}, skipped (no sidecar) {skipped}")
