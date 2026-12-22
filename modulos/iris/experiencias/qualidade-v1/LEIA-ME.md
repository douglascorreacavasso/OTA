# ÍRIS · revisão experimental de máscaras GrabCut

O piloto só sinaliza um recorte para revisão humana. Mantém intacta a máscara do GrabCut, mede a estabilidade com uma caixa alternativa, características de borda e separação cromática, e devolve o grafo geométrico de contenção nativo. Não identifica pessoas ou objetos por identidade, não usa câmeras, não baixa modelos e não certifica fidelidade ou ausência de defeitos.

Revisão-base: módulo oficial na branch do ÍRIS em OTA (PR #4); nenhuma publicação é atribuída a um repositório próprio de ÍRIS cuja fonte não foi acessada. Para experimentar, indique o JSON por caminho absoluto em `IRIS_QUALIDADE_MODELO` ao iniciar o Studio local e chame `POST /api/run` com `{"op":"qualidade_experimental","image":"<PNG base64>","box":[x0,y0,x1,y1]}`. `positive`/`negative` são sementes manuais opcionais. Desligado por padrão; nenhum arquivo de imagem é persistido pelo aviso.

## Prova

45 exemplos de treino (caneca, livro, vaso), 15 de calibração (prato), 45 de teste (garrafa, estojo, caixa). Objetos próprios sintéticos e máscaras-verdade exatas, com caixa boa/deslocada, um ponto de anotação explícito simulado e perturbações de cor. São famílias separadas; não são fotos reais. O alerta visa o caso de IoU da máscara nativa abaixo de 0,75.

| Aviso | Defeitos detectados | Falsos avisos | F1 |
|---|---:|---:|---:|
| Sem aviso (nativo) | 0/10 | 0/35 | 0 |
| Estabilidade de caixa isolada, limiar calibrado | 10/10 | 35/35 | 0,364 |
| Melhor regra de uma característica, calibrada | 9/10 | 0/35 | 0,947 |
| Modelo aprendido | 9/10 | 0/35 | 0,947 |

O modelo **empatou** com o melhor sinal isolado (suporte de borda). Não demonstrou vantagem sobre a regra forte, não aumenta IoU por si e não deve substituir nada na versão estável. Acesso HTTP real do Studio foi exercitado; sua máscara respondeu igual à operação regular no caso direto. Próximo gate: objetos de bancada reais anotados e divididos por objeto/sessão, medir recall, falsos avisos e tempo com rótulos independentes. Experiências e pesos produzidos por NumPy ficam separados das memórias de aparência antigas.

```sh
PYTHONPATH=. python scripts/prova_qualidade_aprendida.py /tmp/iris-prova-qualidade
PYTHONPATH=. python -m pytest -q
```
