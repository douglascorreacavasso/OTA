"""OTA V13: offline diagnostic report from an exported V12 frame."""
import argparse
import base64
import html
import json
from pathlib import Path


PANELS = [('antes','Imagem original'),('depois','Figura candidata'),('camadas','Camadas de profundidade'),('qualidade','Qualidade métrica'),('planos','Planos candidatos'),('grafo','Relações espaciais'),('semantica','Semântica opcional'),('incerto','Regiões incertas')]


def create_report(folder, output):
    folder, output = Path(folder), Path(output)
    summary = json.loads((folder/'pipeline.json').read_text(encoding='utf-8'))
    scene = json.loads((folder/'resultado.json').read_text(encoding='utf-8'))
    esc = lambda value: html.escape(str(value), quote=True)
    mode = summary['mode']
    metric = mode == 'metric_calibrated'
    cards = [('Modo',mode),('Vértices métricos',summary['vertices'] if metric else 'Não disponível'),('Regiões',len(scene['regions'])),('Relações',len(summary['graph']['edges']))]
    q = summary.get('quality')
    if q is not None and metric:
        cards += [('Profundidade utilizável',f"{q['usable_fraction']:.1%}")]
    cards_html = ''.join(f'<div class="card"><small>{esc(k)}</small><strong>{esc(v)}</strong></div>' for k,v in cards)
    stages = ''.join(f'<li>{esc(k)}: <b>{esc(v)}</b></li>' for k,v in summary['stages'].items())
    panels=[]
    for stem,title in PANELS:
        path=folder/(stem+'.png')
        if not path.is_file(): continue
        if path.stat().st_size>20_000_000: raise ValueError('Image exceeds report limit')
        raw=path.read_bytes()
        if not raw.startswith(b'\x89PNG\r\n\x1a\n'): raise ValueError('Expected PNG: '+stem)
        data=base64.b64encode(raw).decode('ascii')
        panels.append(f'<figure><figcaption>{esc(title)}</figcaption><img alt="{esc(title)}" src="data:image/png;base64,{data}"></figure>')
    rows=[]
    for i,r in enumerate(scene['regions'],1):
        distance=r.get('distance_m') if metric else None
        distance=f'{distance:.3f} m' if distance is not None else '—'
        rows.append(f'<tr><td>{i}</td><td>{esc(r["bbox_px"])}</td><td>{esc(r["area_px"])}</td><td>{esc(distance)}</td></tr>')
    relations=''.join(f'<li>{esc(e["source"])} → {esc(e["target"])}: {esc(e["relation"])}</li>' for e in summary['graph']['edges'])
    page=f'''<!doctype html><html lang="pt-BR"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'"><title>OTA | Diagnóstico 3D</title><style>
    *{{box-sizing:border-box}}body{{margin:0;background:#091321;color:#e5f2ff;font:16px system-ui}}main{{max-width:1200px;margin:auto;padding:24px}}h1,h2{{color:#65e5eb}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,280px),1fr));gap:14px}}.card,figure,details{{background:#13243a;border:1px solid #294863;border-radius:10px;padding:14px;margin:0}}small,strong{{display:block}}strong{{font-size:1.45rem;margin-top:6px}}img{{width:100%;height:auto;display:block}}figcaption{{margin-bottom:8px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #294863}}.scroll{{overflow:auto}}p{{line-height:1.55}}summary{{cursor:pointer}}
    </style><main><h1>OTA · Diagnóstico 3D</h1><p>Relatório local de um quadro. Regiões e relações são candidatas; ausência de evidência não confirma ausência de objeto. Distâncias métricas exigem calibração.</p><div class="grid">{cards_html}</div><h2>Etapas do processamento</h2><ul>{stages}</ul><h2>Antes e depois</h2><div class="grid">{''.join(panels)}</div><h2>Regiões observadas</h2><div class="scroll"><table><thead><tr><th>ID local</th><th>Caixa [x,y,w,h]</th><th>Área px</th><th>Distância</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div><h2>Relações</h2><details><summary>Exibir relações ({len(summary['graph']['edges'])})</summary><ul>{relations}</ul></details><p>Sem conexão externa. O relatório incorpora imagens do ambiente: compartilhe somente com autorização.</p></main></html>'''
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x',encoding='utf-8') as f: f.write(page)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('folder'); p.add_argument('--out',default='diagnostico.html'); a=p.parse_args()
    print(create_report(a.folder,a.out))


if __name__=='__main__': main()
