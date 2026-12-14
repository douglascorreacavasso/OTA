# OTA

## Contexto e histórico (22/11/2026)

*Escrito pelo Claude em 22/11/2026 (pedido do doug: cada trabalho na pasta do seu projeto, com contexto e histórico nela). Infraestrutura minha, não aprendizado do Nerael.*

- **Item da lista de domingo:** 3
- **Estado em 21/11 (levantamento):** parcial, parado desde 15/11. Versão 001.7 (15NOV_ota_ocr).
- **Programa:** `E:\PROJETOS\OTA`
- **Trabalhos do executor ligados a este projeto:** `imagine_corpus_imagineart` (na fila), `imagine_laco_criticos` (concluído), `observar_processo_nerael_17nov` (concluído), `ocrota_coleta_v2_cego` (concluído), `ocrota_coleta_v2_dev` (concluído), `ocrota_grafo_videos_relatorio` (concluído), `ocrota_ler_fotos_cis` (concluído), `ocrota_medir_leitor_proprio` (concluído), `ocrota_minerar_regras` (na fila), `ocrota_procurar_verdades_doug` (concluído), `ocrota_treino_proprio` (concluído), `ocrota_videos_proprio` (concluído), `ocrota_videos_varredura` (concluído), `videos_facebook_reanalise_ocrota` (desligado), `videos_facebook_reanalise_ocrota_r2` (concluído)
- **Relatórios:** `C:\Users\Douglas\Downloads\RELATORIOS_SAIDA_CLAUDE_douglas.cavasso` (pastas com a data e o nome do projeto).

### Histórico (mais novo em cima)
- 14/12 (ChatGPT, rodada 7): semantica3d.py prepara reconhecimento semântico SegFormer opcional, associa rótulos a geometria e rejeita resultados incertos. Teste de geometria com rótulos artificiais em fotografia real e seis regressões V1–V6 aprovados. Inferência neural não executada; integração desktop pendente. Ver documentos/SEMANTICA_3D_V7.md.
- 14/12 (ChatGPT, rodada 6): pose3d.py estima posição relativa de câmeras a partir de RGB-D calibrado, com rejeição e validação reservada. Par real estéreo: 580 correspondências; 0,561 px de reprojeção mediana; regressões V1–V5 aprovadas. Ver documentos/POSE_3D_V6.md para limitações da validação não independente. Monocular, semântica e integração desktop pendentes.
- 13/12 (ChatGPT, rodada 5): fusao3d.py combina vistas métricas com poses conhecidas; teste real estéreo 10.094 → 11.380 voxels, 8.782 compartilhados; casos analíticos e regressões V1–V4 aprovados. Documentação: documentos/FUSAO_3D_V5.md. Estimação automática de pose, monocular e integração desktop pendentes.
- 13/12 (ChatGPT, rodada 4): rastreio3d.py acrescenta IDs de regiões, associação espacial e velocidade; 16 associações em fotografia real com movimento digital controlado, testes analíticos e regressões V1–V3 aprovados. Vídeo real, monocular e integração desktop pendentes. Documentação: documentos/RASTREIO_3D_V4.md.
- 13/12 (ChatGPT, rodada 3): planos3d.py detecta planos métricos robustos, valida amostra reservada e exporta máscaras; três planos reais (150.447 pixels), testes analíticos e regressões v1/v2 passaram. Documentação: documentos/PLANOS_3D_V3.md. Sem inferência monocular ou integração desktop homologada.
- 13/12 (ChatGPT, rodada 2): cena3d.py acrescenta projeção XYZ calibrada, nuvem PLY, máscaras de fundo candidato/incerto, ângulo e dimensões aproximadas; 66.508 pontos reais em Motorcycle, regressão anterior executada sem falhas. Documentação: documentos/CENA_3D_V2.md. Monocular e integração desktop pendentes.
- 13/12 (ChatGPT): módulo experimental ota/visao3d.py, profundidade estéreo e monocular opcional, separação de regiões, testes reais e documentação em documentos/VISAO_3D.md. Estéreo e ROI testados localmente; modelo monocular e integração ao aplicativo original ainda pendentes. Nenhum arquivo original removido.
- 30/11 tarde (Claude): foco por camadas (ota/foco.py; ligado nas verdades e na revisão; leitor só com vídeo sobe) e orientação do doug: o foco do OTA é a tela; microfone/webcam só se já ligados, webcam vira programa próprio depois. 59 testes.
- 30/11 (Claude): 8K mais leve (captura reduzida antes do BGR; gravador com menos quadros/s acima de 4K: CPU -51%, lacunas 44% -> 0%); bug do motion_px_tela no modo dev corrigido; reanálise acha botão pequeno em vídeo de 4K/8K; tipo 101 segue anotado. 55 testes. Backup: E:\BACKUPS_CLAUDE\OTA_30nov_8k.
- 26/11 manhã (Claude): itens do documento de domingo: revisão mostra o que o leitor leu; "algo mudou" em print regravado em JPEG 100% -> 11,7% de alarme falso (bateria igual); tipo 101 e estrutura oculta em print real medidos e anotados (precisam de modelo do JPEG). 53 testes.
- 26/11 madrugada (Claude): escala por monitor (R8.3) e rodadas 9 e 10 do debate de ataque (18 correções, 2 só medidas: memória em 8K); 49 testes; bateria 116 tipos sem queda; câmera 100%. Falta: 8K, microfone/webcam com aval. Backups: E:\BACKUPS_CLAUDE\OTA_26nov_escala, _rodada9, _rodada10.
- 25/11 noite (Claude): rodadas 7 e 8 do debate de ataque (18 correções, 2 ideias testadas e recusadas); prova das verdades medida contra vídeos de controle; 38 testes. Falta: R8.3 (escala por monitor) e rodadas 9-10. Backups: E:\BACKUPS_CLAUDE\OTA_25nov_rodada7 e _rodada8.
- 25/11 tarde (Claude): rodadas 5 e 6 do debate de ataque (19 correções; as provas viraram testes; migração r6_9 no grafo); bateria dos 112 tipos em 4 sementes: média 107. Backup: E:\BACKUPS_CLAUDE\OTA_25nov_rodada6.
- 25/11 (Claude, thread OTA e OCR): OTA voltou a ser desenvolvido (doug: não estava pronto). Feito: coordenador de eventos multimodais (ota/coordenador.py), ouvido sem modelo (ota/voz.py: fala, quem fala, sons não verbais; comandos ensinados só funcionam com microfone, ainda não ligado), câmera sem modelo (ota/camera.py; câmera real só com autorização), baterias tests/bateria_voz.py e tests/bateria_camera.py; erro do passo 3 da estratégia era no perseguidor do site (corrigido). Relatório: C:\Users\Douglas\Downloads\RELATORIOS_SAIDA_CLAUDE_douglas.cavasso\15NOV_ota_ocr\RELATORIO_OTA_25NOV.md. Backup: E:\BACKUPS_CLAUDE\OTA_25nov_coordenador.
- 22/11: caminhos das fichas do executor atualizados para `E:\PROJETOS\...` depois da reorganização do E: de 21/11.
- 21/11: levantamento da lista de domingo (`21NOV_levantamento_lista_domingo\HISTORICO_DESTA_CONVERSA.md`).

Quem mexer neste projeto: acrescente uma linha no histórico acima (data + o que fez + onde ficou).
