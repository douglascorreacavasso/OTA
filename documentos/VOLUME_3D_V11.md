# OTA — Evidência volumétrica V11 (14/12/2026)

Novo módulo ota/volume3d.py: grade métrica limitada a 1 milhão de voxels. Projeta centros de voxels nas imagens calibradas; classifica evidência de espaço livre antes da superfície, superfície candidata perto da profundidade medida, desconhecido atrás da superfície ou sem observação e conflito entre vistas. Rejeita bordas com profundidade descontínua, dados ausentes e IDs duplicados. Não preenche o interior dos objetos, não produz uma malha sólida e não garante espaço navegável. A cena deve ser estática e as poses devem pertencer ao mesmo sistema de coordenadas. Dados de profundidade Z em metros, retificados e alinhados à calibração. A tolerância padrão é um voxel. O NPZ exportado contém origem, tamanho, contagens e classes, não um checkpoint retomável. Nenhum sensor ativado.

## Reproduzir

    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_volume3d --out resultados_volume3d

Uso: Volume(origin, shape, voxel_m), add(depth, camera, world_from_camera, frame_id), labels(), export(path).

## Resultados locais

Middlebury Motorcycle: duas fotografias reais retificadas com profundidade obtida do mesmo par estéreo, poses calibradas, grade de 288.000 voxels de 5 cm. Antes: desconhecidos 265.539, livre candidato 20.618, superfície candidata 1.843, conflito 0. Depois: desconhecidos 262.614, livre candidato 23.459, superfície candidata 1.915, conflito 12. 2.925 voxels adicionais com evidência; cobertura maior não demonstra precisão. Sem verdade-terreno volumétrica. Teste analítico de plano, região oculta, conflito, duplicidade e dados inválidos aprovado. PNGs mostram um corte XZ no índice Y=24 (cinza desconhecido, azul livre candidato, verde superfície candidata, vermelho conflito).

Dez regressões V1–V10 executadas sem falhas nos modos disponíveis, limitando threads BLAS a 1 no ambiente de teste. Inferência neural opcional não executada. Integração desktop permanece pendente. Sem dependências novas.
