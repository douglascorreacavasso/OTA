"""Real stereo graph and controlled relation/failure checks."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ota.cena3d import Camera, analyze_frame
from ota.visao3d import stereo_depth
from ota.grafo3d import build_graph, render_graph


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    l,r,_=data.stereo_motorcycle(); cam=Camera(994.978,994.978,311.193,254.877)
    _,z=stereo_depth(l,r,cam.fx,.193001,31.086)
    scene=analyze_frame(l,source='photo',depth=z,camera=cam); graph=build_graph(scene)
    assert len(graph['nodes'])==len(scene['regions']) and len(graph['nodes'])>=2
    nodes={n['id']:n for n in graph['nodes']}
    for e in graph['edges']:
        a,b=nodes[e['source']],nodes[e['target']]; assert a!=b
        if e['relation']=='nearer_to_camera': assert a['depth_interval_m'][1]+.03<b['depth_interval_m'][0]
        if e['relation'].startswith('centers_'): assert np.isclose(e['center_distance_m'],np.linalg.norm(np.subtract(a['center_xyz_m'],b['center_xyz_m'])))
    for name,im in [('antes',l),('depois',render_graph(l,graph))]:
        assert cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    (out/'grafo.json').write_text(json.dumps(graph,indent=2),encoding='utf-8')
    counts={k:sum(e['relation']==k for e in graph['edges']) for k in sorted({e['relation'] for e in graph['edges']})}
    print(json.dumps(dict(nodes=len(nodes),edges=len(graph['edges']),relations=counts)))
    def region(box,z1,z2,center,coverage=1):
        return dict(bbox_px=box,depth_p10_m=z1,depth_p90_m=z2,center_xyz_m=center,depth_coverage=coverage)
    fixture=dict(source='photo',mode='metric_calibrated',regions=[region([10,10,20,20],1,1.1,[0,0,1]),region([20,20,20,20],2,2.2,[0,0,2]),region([50,50,20,20],1.05,1.2,[.1,0,1.1]),region([80,80,20,20],4,5,[0,0,4],.2)])
    g=build_graph(fixture); es={(e['source'],e['target'],e['relation']) for e in g['edges']}
    assert {(1,2,'possible_occlusion'),(1,2,'nearer_to_camera'),(1,3,'left_in_image'),(1,3,'above_in_image'),(1,3,'centers_near'),(1,2,'centers_far')}<=es
    assert not any(e['relation']=='nearer_to_camera' and {e['source'],e['target']}=={1,3} for e in g['edges'])
    assert all(e['relation'] in ('left_in_image','above_in_image','projected_boxes_overlap') for e in g['edges'] if 4 in (e['source'],e['target']))
    fixture['mode']='relative_mono'; g=build_graph(fixture)
    assert all(n['depth_interval_m'] is None and n['center_xyz_m'] is None for n in g['nodes'])
    assert all(e['relation'] in ('left_in_image','above_in_image','projected_boxes_overlap') for e in g['edges'])
    try: build_graph(fixture,max_nodes=2)
    except OverflowError: pass
    else: raise AssertionError('Graph capacity ignored')
    fixture['source']='screen'
    try: build_graph(fixture)
    except ValueError: pass
    else: raise AssertionError('Screen source accepted')
    print('Controlled spatial relations, ambiguous depth, sparse depth, relative mode, capacity and source: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_grafo3d'); a=p.parse_args(); run(a.out)
