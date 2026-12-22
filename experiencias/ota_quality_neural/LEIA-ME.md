# OTA: aviso neural de profundidade potencialmente não confiável

Esta rede leve complementa as regras de qualidade do OTA. Não é estimativa
de profundidade, segmentação, detecção de vidro ou substituto de VOTRA/CROTA.
Recebe pistas locais de RGB e do mapa métrico já produzido. Sinaliza apenas
pixels aceitos por `ota.qualidade3d.assess`, sem removê-los nem alterar
profundidade, portões, pose, grafo ou mapa.

Ative explicitamente:

    process_frame(rgb, source="camera", depth=z_em_metros, neural_quality=True)

O retorno `quality.neural_advisory` traz máscara, quantidade e limiar.
`export_frame` grava a sobreposição violeta `qualidade_neural_experimental.png`
e os metadados no JSON. Sem opção, sem profundidade métrica ou sem pesos
válidos, as regras antigas continuam sem o classificador. Nenhum download em
execução; NumPy e OpenCV já são dependências da bancada. A pontuação não é
uma probabilidade calibrada. Opt-in por API, sem instalação Windows ou teste
em câmera nesta rodada.

## Evidência

MLP 8–12–1 com ReLU. 48 cenas sintéticas para treino, 16 para selecionar
limiares, 24 para reserva, por IDs claramente separados. Referência sintética
em metros usada só como rótulo, nunca como atributo; erro se
`abs(Z observada - Z referência)>max(0.03m,0.04*Z referência)`. O gerador
simula superfícies, oclusões de profundidade, regiões suaves, ruído e
ausências. Fotos no ambiente do usuário, sensores físicos, refletores e outros domínios
não foram homologados.

Das 107.066 posições aceitas pelo portão nativo na reserva, 11.542 tinham
erro de referência. O aviso sinalizou 4.483 delas (38,84% de recall) com
4.036 falsos alertas (52,62% de precisão). F1 0,447 contra 0,017 do resíduo
mediano e 0,007 da amplitude local. Todos os limiares foram escolhidos
na validação sob o mesmo piso de precisão de 50%; os baselines com limiar
resultante assinalam bem menos pixels. Esta métrica não prova melhora
em reconstrução, e a taxa de falsos alertas impede bloquear a medida.
`resultado.json` inclui matriz de confusão e o resultado por cena, sem
tratar pixels vizinhos como amostras independentes.

Para repetir na raiz (Python com NumPy e OpenCV):

    PYTHONPATH=. OPENBLAS_NUM_THREADS=1 python experiencias/ota_quality_neural/train.py --out /tmp/ota-neural-repro
    python -m unittest tests.test_qualidade_neural -v

Os pesos publicados em `ota/qualidade_neural_v1.json` têm SHA-256
`5ea24a52106179a242070458e004ce8eda89e70bb2250123d4ba79c6fcc64bda`.

## Checagem externa, pesos congelados

Em uma cena estéreo real calibrada, Middlebury Motorcycle (a mesma fonte
pública que acompanha os testes OTA via scikit-image), foram comparadas
248.094 posições aceitas pelo portão nativo e conhecidas na referência.
Entre 10.636 erros remanescentes, 484 foram sinalizados (4,55% recall)
com 1.158 falsos alertas (29,48% precisão). F1 0,079 contra 0,051 do
resíduo; o resíduo teve precisão maior (45,81%). O limiar não foi ajustado
com estes dados. Esta comparação de uma cena mostra queda clara fora do
simulador; não sustenta generalização nem uso em decisões automáticas.
Reproduza com `PYTHONPATH=. python experiencias/ota_quality_neural/avaliar_motorcycle.py`.
Não foram salvas as imagens do dataset no repositório.
