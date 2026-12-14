# OTA — Grafo espacial V9 (14/12/2026)

Novo módulo ota/grafo3d.py transforma as regiões candidatas de cena3d.py em nós e relações locais ao quadro. Relações: esquerda/direita e acima/abaixo (arestas direcionadas em coordenadas de imagem), sobreposição de caixas (simétrica), mais perto da câmera (intervalos robustos de Z p10/p90 separados por margem de 3 cm), possível oclusão (somente hipótese quando caixas se sobrepõem e Z está separado), centros próximos/distantes (distância euclidiana em XYZ, limiar padrão 0,5 m). As relações em metros exigem modo métrico calibrado e pelo menos 50% de cobertura de profundidade da região. Percentis não são intervalos de confiança. IDs locais não representam identidade persistente. Ausência de relação significa desconhecido, não falso. Não afirma contato, inclusão física, oclusão real ou orientação relativa à gravidade. Limite padrão 128 nós; custo quadrático. Não abre sensores.

## Executar
    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_grafo3d --out resultados_grafo3d

Uso:
    from ota.cena3d import analyze_frame
    from ota.grafo3d import build_graph, render_graph
    cena = analyze_frame(rgb, source='photo', depth=z, camera=cam)
    grafo = build_graph(cena)
    imagem = render_graph(rgb, grafo)

A saída do teste contém antes.png (foto original), depois.png (caixas e IDs) e grafo.json (relações). A entrada deve ser imagem física autorizada; mapas métricos devem estar alinhados e calibrados. Nenhuma dependência adicional.

## Testes executados
Middlebury Motorcycle, fotografia estéreo real: 4 regiões candidatas, 17 relações (3 acima, 3 esquerda, 3 sobreposições, 2 mais perto da câmera, 1 centros próximos e 5 centros distantes). Nenhuma hipótese de oclusão nessa cena. Consistência matemática das relações verificada, sem rótulos reais de relações ou validação semântica independente. Casos controlados de oclusão possível, profundidade ambígua, cobertura insuficiente, modo relativo, capacidade e origem não física aprovados. Oito regressões anteriores executadas sem falhas nos modos disponíveis. Modelos neurais não executados.

Decisão: grafo local por quadro antes de integrar IDs de rastreamento e mapas persistentes; não unir regiões ambíguas automaticamente. Integração desktop, vídeo real e inferência monocular/semântica continuam pendentes. Motores anteriores preservados.
