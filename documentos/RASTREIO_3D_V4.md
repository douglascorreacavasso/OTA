# OTA — Rastreamento espacial V4 (13/12/2026)

Novo módulo ota/rastreio3d.py: associa regiões candidatas entre quadros com atribuição global húngara, previsão de velocidade constante e filtros por deslocamento, escala e profundidade. IDs são hipóteses de associação, não identidade semântica. Usa uma instância por sequência de câmera, sem ativar sensores.

## Execução

    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_rastreio3d --out resultados_rastreio3d

Integração modular:

    from ota.cena3d import analyze_frame
    from ota.rastreio3d import SpatialTracker
    tracker = SpatialTracker(fixed_camera=True)
    # Para cada quadro autorizado, com calibração constante e câmera fixa:
    scene = analyze_frame(rgb, source='camera', depth=z, camera=cam)
    tracks = tracker.update(scene, timestamp_seconds)

O modo fixo deve ser habilitado somente quando a câmera é estacionária, calibrada e os intrínsecos são constantes. Para câmera móvel ou escala desconhecida, use o padrão fixed_camera=False; a velocidade retornada será apenas em pixels/s, não movimento físico compensado. Cada track retorna ID, caixa, centro, número de observações e, quando apropriado, posição/velocidade XYZ e magnitude em m/s. Durante oclusão, nenhum objeto previsto é apresentado como observado; associações podem ser retomadas dentro de max_gap (1 s por padrão). Timestamps estritamente crescentes. Regiões fundidas ou divididas e objetos visualmente semelhantes podem trocar ID; não há reidentificação semântica nem SLAM.

## Execução local verificada

Fotografia real Middlebury Motorcycle com deslocamento DIGITAL de 4 pixels a cada 0,2 s (5 quadros, movimento simulado; não vídeo real). 16 associações consecutivas, erro mediano horizontal 0,000 px/s para referência de 20 px/s. Testes analíticos: cruzamento de duas detecções, oclusão, expiração, transição métrica/relativa e rejeição de timestamp duplicado passaram. Não é uma medida de acurácia em vídeo real.

Regressões V1, V2 e V3 executadas sem falhas: cobertura estéreo 72,7%, MAE de disparidade 0,926 px, MAE de profundidade 0,045 m em pixels válidos em comum; 66.508 vértices; três planos reais. Monocular não executado, integração com aplicativo desktop e teste de vídeo real ainda pendentes.

Decisão: usar scipy explicitamente nas dependências (já requerido pelo scikit-image). Mantidos os módulos anteriores sem alteração.
