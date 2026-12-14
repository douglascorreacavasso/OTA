# OTA — Fusão de observações 3D V5 (13/12/2026)

Motor incremental ota/fusao3d.py: combina observações de uma cena estática em coordenadas métricas comuns por transformação rígida conhecida e grade de voxels (2,5 cm por padrão). Cada quadro contribui com no máximo uma média por voxel. A contagem de quadros distintos permite filtrar regiões observadas em mais de uma vista; não é probabilidade de acerto. Rejeita poses inválidas, IDs repetidos e excesso de capacidade do mapa sem alterar o estado nesse último caso. Máscara estática opcional, fornecida pelo chamador, exclui regiões móveis. Não detecta movimento por si só. Limites padrão: 250 mil voxels e 10 mil IDs; matrizes temporárias dependem da resolução.

## Executar
Instale requirements-visao3d.txt e execute:
    python -m tests.test_fusao3d --out resultados_fusao3d

Uso modular:
    from ota.fusao3d import SceneFusion
    mapa = SceneFusion()
    mapa.add(rgb, depth_m, camera, world_from_camera, "quadro_1")
    mapa.export_ply("mapa.ply", min_frames=2)

RGB, profundidade Z em metros, calibração e pose 4x4 câmera-para-mundo devem estar alinhadas e fornecidas pelo chamador. Eixos de mundo definidos pela pose. Não fornece escala a imagens monoculares, não estima poses e não é SLAM. Cenas dinâmicas exigem máscara estática adequada. Não cria superfícies invisíveis nem malha fechada.

## Testes locais
Middlebury Motorcycle, duas fotografias reais retificadas e calibração conhecida, separação das câmeras 0,193001 m; disparidade estimada nos dois sentidos usando o mesmo par (não são medições independentes). 66.508 e 65.862 amostras válidas. Primeira vista: 10.094 voxels. Duas vistas: 11.380 voxels, incluindo 8.782 com suporte de ambas. Ganho de 1.286 voxels (12,74%); não significa ganho medido de precisão. Saídas antes.ply, depois.ply, confirmados.ply e métricas JSON. Casos analíticos: transformação conhecida, ID duplicado, reflexão inválida, limite atômico e máscara estática aprovados.

Regressões V1–V4 executadas sem falhas nos testes disponíveis. Monocular não executado. Vídeo contínuo, estimação de pose e integração ao executável original ainda não homologados. Nenhuma alteração nos motores anteriores; sem novas dependências.
