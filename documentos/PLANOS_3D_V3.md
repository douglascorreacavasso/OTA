# OTA — Planos 3D v3

Extensão incremental de cena3d.py, preservando os motores v1/v2. Detecta superfícies aproximadamente planas na profundidade métrica por RANSAC determinístico, ajuste SVD e avaliação em amostra separada. Sem gravidade calibrada a orientação permanece desconhecida; com gravidade, classifica apenas candidatos horizontais, verticais ou inclinados. Não confunde automaticamente plano horizontal com piso ou teto, nem vertical com parede. Planos podem reunir superfícies desconexas; não é reconhecimento semântico. Não altera as máscaras figura/fundo anteriores.

## Executar

Instalar requirements-visao3d.txt e executar da raiz:

    python -m tests.test_planos3d --out resultados_planos3d
    python -m tests.test_visao3d --out resultados_regressao
    python -m tests.test_cena3d --out resultados_regressao_v2
    python -m ota.planos3d foto.png --depth-npy profundidade.npy --intrinsics FX FY CX CY
    python -m ota.planos3d esquerda.png --right direita.png --intrinsics 994.978 994.978 311.193 254.877 --baseline-m 0.193001 --doffs 31.086

Os números do último exemplo são apenas para a cena de referência Motorcycle. Use imagens retificadas, intrínsecos reais, mapa Z em metros alinhado e, quando conhecida, gravidade no sistema da câmera (X direita, Y baixo, Z frente). O parâmetro --gravity recebe três componentes. Tolerância padrão 0,035 m, ajustável com --threshold. Nenhum sensor é ativado.

Saída adicional: planos.png, planos_mascara.png, planos.json (normais unitárias, distância perpendicular à origem, suporte e resíduos). A máscara não preenche regiões desconhecidas.

## Resultados locais (13/12/2026)

Middlebury Motorcycle: três planos candidatos, 150.447 pixels no total (56,63% da profundidade válida; 40,61% da imagem). Resíduos medianos contra profundidade de referência nos pixels selecionados com referência válida: 1,71 cm, 0,24 cm e 1,90 cm. Não medem precisão de segmentação semântica. Suporte em amostras reservadas de pontos restantes: 26%, 28,6%, 17,9%. Orientação desconhecida, pois não foi informada gravidade.

Cena analítica com plano vertical e horizontal: IoU 1,000 em ambos, apenas nesse cenário controlado. Dados inválidos e cena vazia passaram. Regressões v1/v2 executadas sem falhas; inferência monocular não executada. Estéreo mantém MAE de 0,045 m nos pixels válidos em comum.

Integração ao aplicativo original e execução com webcam permanecem pendentes. Sem alterações em arquivos RAR ou motores anteriores.
