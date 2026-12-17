"""Image-space relations between observed UI candidates, with optional OpenCV overlay."""
from itertools import combinations
import cv2
import numpy as np

def build(report, *, margin_px=3,max_nodes=256):
    if report.get("schema") not in ("ota.ui-regions.v1","ota.ui-tracks.v1"):
        raise ValueError("Expected UI observation")
    if type(margin_px) is not int or margin_px<0 or type(max_nodes) is not int or not 1<=max_nodes<=512:
        raise ValueError("Invalid graph limits")
    tracks=report.get("schema")=="ota.ui-tracks.v1"
    rows=report["tracks" if tracks else "regions"]
    if len(rows)>max_nodes:raise ValueError("Node budget exceeded")
    nodes=[];edges=[];ids=set()
    for i,r in enumerate(rows,1):
        b=r["box_xyxy"];identity=r["track_id"] if tracks else i
        if len(b)!=4 or any(type(v) is not int for v in b) or not (0<=b[0]<b[2] and 0<=b[1]<b[3]) or type(identity) is not int or identity<1 or identity in ids:
            raise ValueError("Invalid box or node ID")
        ids.add(identity);nodes.append({"id":identity,"box_xyxy":list(b),"semantic_role":r.get("semantic_role")})
    def add(a,b,kind,**kw):
        edges.append({"source":a["id"],"target":b["id"],"relation":kind,**kw})
    for a,b in combinations(nodes,2):
        x,y,u,v=a["box_xyxy"];X,Y,U,V=b["box_xyxy"]
        if u+margin_px<=X:add(a,b,"left_of")
        elif U+margin_px<=x:add(b,a,"left_of")
        if v+margin_px<=Y:add(a,b,"above")
        elif V+margin_px<=y:add(b,a,"above")
        inter=max(0,min(u,U)-max(x,X))*max(0,min(v,V)-max(y,Y))
        if inter:
            add(a,b,"boxes_overlap",symmetric=True,intersection_px=inter)
        if x<=X and y<=Y and U<=u and V<=v and (x,y,u,v)!=(X,Y,U,V):add(a,b,"box_contains")
        elif X<=x and Y<=y and u<=U and v<=V and (x,y,u,v)!=(X,Y,U,V):add(b,a,"box_contains")
        if abs((x+u)-(X+U))<=2*margin_px:add(a,b,"center_x_aligned",symmetric=True)
        if abs((y+v)-(Y+V))<=2*margin_px:add(a,b,"center_y_aligned",symmetric=True)
    return {"schema":"ota.ui-relations.v1","nodes":nodes,"edges":edges,
            "coordinate_space":"image_px","semantic_hierarchy_verified":False}

def render(rgb,graph):
    a=np.asarray(rgb)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or a.shape[0]*a.shape[1]>7680*4320:
        raise ValueError("RGB uint8 image required")
    if graph.get("schema")!="ota.ui-relations.v1":raise ValueError("Expected UI graph")
    out=a.copy();h,w=a.shape[:2]
    for n in graph["nodes"]:
        x,y,u,v=n["box_xyxy"]
        if not (0<=x<u<=w and 0<=y<v<=h):raise ValueError("Box outside viewport")
        cv2.rectangle(out,(x,y),(u-1,v-1),(0,255,200),1)
        cv2.putText(out,str(n["id"]),(x,min(h-1,y+12)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,0),1)
    return out
