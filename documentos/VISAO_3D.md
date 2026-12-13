# OTA — percepção 3D experimental (13/12/2026)

Módulo independente `ota/visao3d.py`. O código do aplicativo principal (app.py, ota/camera.py e coordenador) descrito em DESENHO.md e ESTADO.md não está disponível como código aberto na árvore main consultada. Arquivos RAR foram preservados e não inspecionados. Não se afirma integração nem regressão do executável.

## Execução na raiz
Python 3.10+ recomendado. Em ambiente virtual:
```
python -m pip install -r requirements-visao3d.txt
python -m ota.visao3d foto.jpg --download-model --out resultado_3d
python -m ota.visao3d foto.jpg --roi-only --roi 20 20 200 200 --out resultado_roi
python -m ota.visao3d esquerda.jpg --right direita.jpg --focal-px 995 --baseline-m 0.193 --doffs 31.086
python -m tests.test_visao3d --out resultados_visao3d
python -m tests.test_visao3d --mono --download-model --out resultados_visao3d
```

Os parâmetros de estéreo acima são exemplos da cena de referência e NÃO devem ser usados para câmeras não calibradas. O par precisa estar retificado. Use focal, baseline e deslocamento reais. O modelo Depth Anything V2 Small usa pesos locais por padrão, download explícito e CUDA se disponível. Nenhuma câmera ou microfone é ligado. Se faltarem pesos, a execução informa o erro; modo ROI continua disponível sem inventar profundidade.

## Resultados
- Antes: imagem original (não é execução do motor antigo, indisponível).
- Depois: sobreposição da figura candidata, regiões e máscara; camadas perto/meio/longe relativas aos percentis 33/67, cinza = desconhecido.
- JSON: caixa e área em pixels, fração da imagem, camada dominante; distância em metros e largura aproximada somente se houver profundidade métrica calibrada suficiente. Largura projetada não é medida exata de objeto. Camadas não equivalem a identificação semântica; ROI opcional usa GrabCut com retângulo manual.
- Monocular: distância ordinal, não metros; inferência pendente de homologação. Não é reconstrução 3D completa.

## Teste executado em ambiente local
Middlebury Motorcycle, par fotográfico real com disparidade de referência: cobertura 72,7% dos pixels com referência válida; MAE de disparidade 0,926 px; MAE de profundidade 0,045 m, ambas calculadas apenas nos pixels válidos em comum. Os demais foram rejeitados, não interpolados.
Astronaut (NASA) e Coffee (scikit-image): máscaras GrabCut com ROI manual, frações 33,6% e 34,9%; sem verdade-terreno de máscara e sem profundidade métrica. Testes de mapa constante e inválido passaram. Modelo monocular NÃO executado por falta de pesos e dependência transformers no ambiente. Os comandos regeneram os PNGs antes/depois e JSONs.

Fontes: https://scikit-image.org/docs/stable/api/skimage.data.html ; https://vision.middlebury.edu/stereo/data/scenes2014/ ; https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf

Integração futura: importar MonocularDepth uma vez e chamar analyze no fluxo autorizado de imagem física, não em prints de interface; preservar contratos do coordenador original. Regressão e integração dependem de disponibilizar o aplicativo original.
