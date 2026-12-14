# OTA — Painel de diagnóstico V13

Relatório HTML independente, offline, em português, gerado a partir das saídas do pipeline V12. Não substitui a interface desktop. O arquivo incorpora as imagens PNG e não precisa de servidor, CDN ou conexão. Contém indicadores, estados de etapas, antes/depois, camadas, qualidade, planos, grafo, regiões incertas e semântica quando disponível. Distâncias métricas são ocultadas fora do modo métrico. O relatório não sobrescreve um arquivo existente e escapa textos externos. A política CSP bloqueia scripts e recursos externos. Use apenas resultados locais confiáveis; o relatório contém imagens privadas do ambiente se elas forem usadas como entrada.

## Executar

    python -m tests.test_painel3d --out resultados_painel3d
    python -m ota.painel3d resultados_painel3d/metric --out diagnostico.html

Abra diagnostico.html no navegador local. Para outro quadro, forneça a pasta exportada por export_frame da V12. A pasta deve conter pipeline.json, resultado.json e as imagens disponíveis. Não é captura ao vivo.

## Testes locais

Fotografia estéreo real Motorcycle: pipeline executado e relatório com 7 imagens incorporadas, 4.598.265 bytes. Também testados modo sem profundidade, escape de texto contendo HTML e bloqueio de sobrescrita. Todas as 13 suítes V1–V13 executadas sem falha nos modos disponíveis, com threads BLAS limitadas a 1. Modelos neurais opcionais não executados. A validação foi programática, sem teste interativo do navegador. A integração com o executável original permanece pendente. Nenhum motor anterior alterado.
