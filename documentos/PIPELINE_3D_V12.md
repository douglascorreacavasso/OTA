# OTA — Pipeline integrado V12 (14/12/2026)

Novo ponto de entrada modular ota/pipeline3d.py. Encadeia profundidade estéreo ou fonte fornecida, filtro de qualidade métrica, análise de cena, grafo, planos opcionais, semântica opcional e rastreamento opcional. A posição da câmera, memória persistente (incluindo fusão) e volume possuem chamadas explícitas separadas para evitar atualização implícita ou falsa atomicidade entre mapas. Mantém os onze módulos anteriores. Não ativa sensores, não baixa pesos, não integra automaticamente o executável antigo.

## Reproduzir
    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_pipeline3d --out resultados_pipeline3d

Use uma pasta nova para exportação. Exemplo modular:
    from ota.pipeline3d import process_frame, export_frame, resolve_pose, update_map
    from ota.rastreio3d import SpatialTracker
    tracker = SpatialTracker()
    result = process_frame(rgb, source='camera', camera=cam, depth=z_m,
                           planes=True, tracker=tracker, timestamp=segundos)
    export_frame(rgb, result, 'quadro_001')

Entrada RGB uint8 autorizada. Profundidade métrica Z alinhada e calibrada; para estéreo forneça right e baseline_m e, se aplicável, doffs. Para monocular forneça depth_model previamente carregado ou near_score, nunca metros fabricados. O modelo semântico é injetado explicitamente. Grafo usa até 128 maiores regiões e relata omissões. Etapas desativadas e ausência de pré-requisitos são sinalizadas. Exceções são propagadas. O modo relativo não gera nuvem métrica nem volume. Mapeamento exige pose validada pelo chamador, máscara booleana explícita de pixels estáticos e apenas um destino por chamada. A máscara não é detectada automaticamente. Use resolve_pose para estimativa relativa com profundidade de referência; rejeição retorna None, nunca identidade fictícia. Exportação em pasta nova impede reutilização de resultados antigos; falhas de I/O podem deixar pasta parcial, que deve ser descartada. Nenhuma dependência nova.

## Testes executados
Middlebury Motorcycle, par fotográfico real com calibração conhecida: fluxo integrado gerou 66.012 vértices métricos, 3 planos, 17 relações, 9.983 voxels de memória, 2.483 evidências de espaço livre candidato e 460 de superfície em volume. Pose relativa aceita com erro de translação inferior ao limite de 4 cm no mesmo par (profundidade não independente). Modo relativo com mapa de escores artificial, rejeição de fonte screen, conflito de fontes, bloqueio de mapeamento sem métrica e bloqueio de exportação em pasta existente aprovados. Não representa validação de vídeo contínuo. Onze regressões V1–V11 executadas localmente sem falhas nos modos disponíveis (threads BLAS limitadas a 1). Modelos neurais não executados; semântica no fluxo V12 desativada. Aplicativo desktop original permanece indisponível em fonte descompactada; integração final e homologação com câmera real pendentes.

Decisão: priorizar integração modular verificável em vez de criar outro motor isolado. O fluxo não é SLAM automático nem substitui o programa original.
