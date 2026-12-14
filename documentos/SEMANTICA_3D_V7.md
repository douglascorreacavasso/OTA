# OTA — Semântica espacial V7 (14/12/2026)

Adiciona ota/semantica3d.py, adaptador opcional SegFormer B0 (ADE20K) com processamento CPU/CUDA e pesos locais por padrão. As classes semânticas são mantidas separadas da geometria. Componentes conexos recebem caixa, área, escore médio, distância Z mediana e dimensões projetadas aproximadas apenas quando houver cobertura métrica de pelo menos 50% e intrínsecos para dimensões. Sem mapa métrico não há metros. Limiar padrão 0,65 (não é confiança calibrada), área mínima 32 pixels; baixa pontuação, classe desconhecida ou região pequena ficam sem rótulo. Não é segmentação de instâncias: objetos da mesma classe que se tocam podem fundir-se. Não identifica pessoas individualmente nem ativa câmera. Sem dependências novas.

## Testar

    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_semantica3d
    python -m tests.test_semantica3d --model --download-model

O último comando baixa explicitamente os pesos e produz saídas de inferência em três fotografias; sem download, use --model com pesos já disponíveis. Falta de pesos/dependência não deve ser apresentada como reconhecimento realizado.

## Uso
    from ota.semantica3d import SemanticModel, describe
    model = SemanticModel()
    ids, scores, names = model.predict(rgb)
    result = describe(rgb, ids, scores, names, depth=z, camera=cam)

O RGB deve ser autorizado, uint8 e alinhado ao mapa de Z métrico. Reutilize a instância do modelo. A licença dos pesos deve ser verificada antes de redistribuí-los; nenhum peso foi incorporado.

## Testes locais efetivamente executados
Fotografia estéreo real Motorcycle com rótulos de regiões artificiais injetados (não são classes reconhecidas nem verdade-terreno semântica). Geometria associada aos rótulos, baixa pontuação, classe inexistente, componentes pequenos, profundidade ausente e abstensão total: aprovados. Fração desconhecida 6,00% nesse cenário artificial; não mede precisão semântica. Os PNGs fixture_motorcycle_antes/depois identificam explicitamente as regiões fixture A/B.

Seis suítes de regressão V1–V6 executadas sem falhas; resultados anteriores reproduzidos (MAE estéreo 0,045 m em pixels válidos em comum, 66.508 vértices, 3 planos, 16 associações com movimento digital, 11.380 voxels com pose conhecida, pose estimada com 580 correspondências). Inferência neural semântica e monocular NÃO executada: transformers e pesos indisponíveis no ambiente. Integração desktop ainda pendente. Sem alterações em motores anteriores.
