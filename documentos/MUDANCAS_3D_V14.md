# OTA — Mudanças físicas V14 (14/12/2026)

Compara mapas métricos Z alinhados da mesma câmera fixa calibrada. Identifica superfícies mais próximas, mais distantes, estáveis dentro da tolerância e desconhecidas. Tolerância padrão: máximo de 8 cm ou 4% da menor distância medida; componentes menores que 32 pixels permanecem desconhecidos. Máscara de validade booleana opcional. Não identifica objetos removidos, adicionados ou movidos de forma inequívoca. Não corrige movimento da câmera automaticamente; o chamador declara que o alinhamento foi verificado. Não há acesso a sensores, modelos ou serviços externos.

## Reproduzir
    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_mudancas3d --out resultados_mudancas3d

Uso: compare_depth(z_ref, z_atual, fixed_camera=True, valid_mask=mascara) em ota.mudancas3d; render(rgb, resultado) produz sobreposição. Laranja: superfície mais próxima; ciano: mais distante; cinza: desconhecido. A imagem original é preservada nas regiões estáveis.

## Testes
Fotografia estéreo real Middlebury Motorcycle com alterações DIGITAIS no mapa de profundidade estimado, não duas capturas reais em momentos diferentes. Foram injetados 4.339 pixels com deslocamento de -25 cm e 4.800 com +35 cm. Detectados 4.307 (99,26%) e 4.800 (100%) respectivamente, sem positivos fora das áreas injetadas no cenário controlado. 245.959 pixels estáveis e 115.434 desconhecidos; cobertura comparável 68,85%. Testes de identidade, ruído pequeno, dados ausentes, regiões pequenas, máscara e bloqueio de câmera não fixa aprovados. Treze suítes anteriores executadas nos modos disponíveis; inferência neural não executada. Sem dependências novas. Integração desktop, cenas reais com mudanças físicas e reconhecimento de locais continuam pendentes.
