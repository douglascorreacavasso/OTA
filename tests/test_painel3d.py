"""Run the actual stereo pipeline and verify the standalone report."""
import argparse
import json
from pathlib import Path
from skimage import data
from ota.cena3d import Camera
from ota.pipeline3d import process_frame, export_frame
from ota.painel3d import create_report


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    l,r,_=data.stereo_motorcycle(); cam=Camera(994.978,994.978,311.193,254.877)
    metric=process_frame(l,source='photo',camera=cam,right=r,baseline_m=.193001,doffs=31.086,planes=True)
    export_frame(l,metric,out/'metric')
    report=create_report(out/'metric',out/'diagnostico.html'); text=report.read_text(encoding='utf-8')
    assert text.count('data:image/png;base64,')==7 and 'Profundidade utilizável' in text and 'metric_calibrated' in text
    rel=process_frame(l,source='photo'); export_frame(l,rel,out/'unknown')
    path=out/'unknown'/'pipeline.json'; obj=json.loads(path.read_text()); obj['stages']['test']='<script>alert(1)</script>'; path.write_text(json.dumps(obj))
    text=create_report(out/'unknown',out/'sem_profundidade.html').read_text(encoding='utf-8')
    assert '<script>' not in text and '&lt;script&gt;' in text and 'Não disponível' in text and 'Profundidade utilizável' not in text
    try: create_report(out/'metric',report)
    except FileExistsError: pass
    else: raise AssertionError('Existing report overwritten')
    print('PASS: real stereo report, 7 embedded images, unknown mode, escaping, no overwrite')
    print('Report bytes:',report.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_painel3d'); a=p.parse_args(); run(a.out)
