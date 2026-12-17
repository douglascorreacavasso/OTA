"""NetworkX evidence graph: frame-local visual observations, not semantic knowledge."""
import hashlib
import json
import math
import networkx as nx

def build(observations, *, max_frames=120,max_nodes=10000,max_edges=50000):
    if any(type(v) is not int or v<1 for v in (max_frames,max_nodes,max_edges)) or max_frames>1000 or max_nodes>50000 or max_edges>200000:
        raise ValueError("Invalid graph budgets")
    g=nx.MultiDiGraph(schema="ota.perceptual-graph.v1",semantic_identity_verified=False)
    last=None
    allowed={"left_of","above","boxes_overlap","box_contains","center_x_aligned","center_y_aligned"}
    for i,item in enumerate(observations):
        if i>=max_frames:raise ValueError("Frame budget exceeded")
        t=item["timestamp_s"];r=item["report"]
        if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or (last is not None and t<=last):
            raise ValueError("Increasing finite timestamps required")
        if r.get("schema")!="ota.ui-relations.v1":raise ValueError("Expected visual relation graph")
        if g.number_of_nodes()+len(r["nodes"])+1>max_nodes or g.number_of_edges()+len(r["nodes"])+len(r["edges"])>max_edges:
            raise ValueError("Graph budget exceeded")
        digest=hashlib.sha256(json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()).hexdigest()
        frame=f"frame:{i}"
        g.add_node(frame,kind="observation",timestamp_s=float(t),report_sha256=digest)
        ids={}
        for row in r["nodes"]:
            identity=row["id"];box=row["box_xyxy"]
            if type(identity) is not int or identity<1 or identity in ids or len(box)!=4 or any(type(v) is not int for v in box) or not (0<=box[0]<box[2] and 0<=box[1]<box[3]):
                raise ValueError("Invalid region")
            node=f"{frame}:region:{identity}";ids[identity]=node
            g.add_node(node,kind="region",box_xyxy=list(box),local_id=identity)
            g.add_edge(frame,node,relation="observes")
        for edge in r["edges"]:
            a,b,relation=edge["source"],edge["target"],edge["relation"]
            if a not in ids or b not in ids or a==b or relation not in allowed:raise ValueError("Invalid evidence relation")
            g.add_edge(ids[a],ids[b],relation=relation,symmetric=bool(edge.get("symmetric",False)))
        last=t
    return g

def export(graph):
    if not isinstance(graph,nx.MultiDiGraph) or graph.graph.get("schema")!="ota.perceptual-graph.v1":
        raise ValueError("Expected perceptual evidence graph")
    return {"schema":"ota.perceptual-graph.v1","nodes":[{"id":i,**a} for i,a in graph.nodes(data=True)],
            "edges":[{"source":a,"target":b,"key":k,**d} for a,b,k,d in graph.edges(keys=True,data=True)],
            "connected_components":nx.number_weakly_connected_components(graph),
            "semantic_identity_verified":False,"requires_review":True}

def related(graph,node,*,max_hops=2):
    if node not in graph or type(max_hops) is not int or not 1<=max_hops<=4:raise ValueError("Invalid query")
    distances=nx.single_source_shortest_path_length(graph.to_undirected(as_view=True),node,cutoff=max_hops)
    return [{"id":n,"hops":d} for n,d in sorted(distances.items(),key=lambda x:(x[1],x[0])) if n!=node]
