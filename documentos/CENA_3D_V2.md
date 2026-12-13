# OTA — Cena 3D v2

Extensão incremental do módulo `ota/visao3d.py`, preservado integralmente. Novo adaptador `ota/cena3d.py` recebe frames RGB autorizados de câmera ou fotografia, sem ligar sensores. Reutiliza modelo de profundidade quando injetado; não altera a leitura de interfaces.

## Uso
Instale `requirements-visao3d.txt`. Execute da raiz:
```
python -m tests.test_cena3d --out resultados_cena3d
python -m tests.test_visao3d --out resultados_regressao
python -m ota.cena3d esquerda.png --right direita.png --intrinsics 994.978 994.978 311.193 254.877 --baseline-m 0.193001 --doffs 31.086
python -m ota.cena3d foto.png --depth-npy profundidade.npy --intrinsics FX FY CX CY
python -m ota.cena3d foto.png --download-model
```
Os parâmetros numéricos acima pertencem exclusivamente à cena Motorcycle reduzida do Middlebury. Substitua pelos dados da câmera real. O mapa NPY deve ter Z óptico em metros alinhado aos pixels da imagem retificada. Calibração é responsabilidade do chamador. Sem intrínsecos não há coordenadas XYZ. Sem escala métrica não há metros nem PLY.

## Saída
- PNGs antes/depois, camadas, figura, fundo candidato e incerto. Classes mutuamente exclusivas: 0 = incerto (inclusive plano intermediário não classificado); 1 = fundo candidato distante; 2 = figura candidata. Não é segmentação semântica.
- JSON com dimensões em pixels, ângulo aparente se calibrado, distância e percentis 10/90 de profundidade (dispersão da região, não intervalo de confiança), centro XYZ, altura e largura projetadas aproximadas e extensão XY robusta quando há dados métricos suficientes.
- Nuvem de pontos colorida `cena.ply`, X à direita, Y abaixo, Z à frente, em metros, amostragem padrão a cada dois pixels. Sem preenchimento artificial de superfícies ocultas. Pode abrir em CloudCompare ou MeshLab. Não é uma malha fechada. Remoção de PLY anterior quando o novo processamento não gera geometria métrica.

## Testes executados nesta rodada
Middlebury Motorcycle: 66.508 vértices válidos amostrados; erro máximo de reprojeção numérica 0,000015 px (verificação de consistência matemática, não precisão de câmera); erro médio de profundidade 0,045 m nos pixels com referência e previsão válidas. Frações da cena: incerta 52,95%, fundo candidato 23,66%, figura candidata 23,39%. Não foi medida a precisão semântica dessas máscaras. Projeção analítica, tratamento de profundidade inválida, ROI em fotografia real, isolamento métrico/relativo, limpeza de PLY antigo e recusa de origem screen passaram.

Regressão anterior: cobertura estéreo 72,7% dos pixels de referência válidos; MAE de disparidade 0,926 px; ROI astronaut 33,6%, coffee 34,9%. Modelo monocular não executado por indisponibilidade de dependências/pesos. Integração ao aplicativo desktop original permanece pendente, pois a árvore do GitHub não contém os módulos originais de câmera/coordenador descompactados. Não houve teste em webcam física nem em executável.
