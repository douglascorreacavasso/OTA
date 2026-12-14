# OTA — Memória espacial V8 (14/12/2026)

Novo módulo ota/memoria3d.py estende SceneFusion sem alterar motores anteriores. Preserva voxels, cores, contagens, IDs de quadros e configuração em checkpoint NPZ local. A gravação usa arquivo temporário, sincronização e substituição atômica (um escritor por mapa). A leitura valida versão, identificador do mapa, limites e consistência dos dados, sem pickle. Use apenas arquivos locais confiáveis. Não é criptografia, proteção contra adulteração deliberada ou garantia de recuperação após falha de hardware.

## Executar
    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_memoria3d --out resultados_memoria3d

Uso:
    from ota.memoria3d import SpatialMemory
    mapa = SpatialMemory("ambiente_1")
    mapa.add(rgb, depth_m, camera, world_from_camera, "quadro_1")
    mapa.save("ambiente_1.npz")
    mapa = SpatialMemory.load("ambiente_1.npz", expected_map_id="ambiente_1")
    xyz, cores, observacoes, distancias = mapa.nearby([0,0,2], .15, min_frames=2)

A pose de cada quadro deve estar no mesmo sistema de coordenadas métrico do mapa. IDs de quadro são únicos e persistem após recarga. O identificador do ambiente é informado pelo chamador, não reconhecido automaticamente. Use máscara estática da V5 quando houver movimento. Consulta por raio retorna apenas voxels observados, ordenados por distância euclidiana, não identifica objetos, espaço livre ou superfícies ocultas. Limites padrão 250 mil voxels e 10 mil quadros. Não armazena imagens brutas no checkpoint, mas a geometria e cores podem revelar informações privadas do ambiente; não enviar automaticamente a terceiros.

## Resultados efetivamente executados
Par fotográfico real Middlebury Motorcycle, calibração conhecida: 10.094 voxels antes da recarga; 11.380 após adicionar segunda vista; 8.782 com suporte de ambas. O resultado com recarga foi exatamente igual ao processamento sem interrupção (arrays de pontos, cores e contagens). Consulta de 15 cm retornou 62 voxels com suporte de duas vistas. Checkpoint: 342.461 bytes. Rejeição de ID repetido, mapa diferente e contagem adulterada, além de mapa vazio e consulta espacial, passaram. Trata-se de duas imagens calibradas, não de reconhecimento independente de ambiente nem prova de precisão geral.

Regressões V1–V7 executadas sem falhas nos modos disponíveis; modelos neurais opcionais não executados. Integração desktop, reconhecimento de ambiente, grafo semântico e validação contínua em vídeo permanecem pendentes. Sem dependências novas.
