# OTA

**Idealização e desenvolvimento: Douglas Corrêa Cavasso.**

Projeto de percepção visual, reconhecimento de texto/imagens e relações espaciais.

## Acesso e distribuição
Vitrine na raiz; ferramentas locais exigem verificação de instalação e permissões. Não capturar dados sem autorização.

- [Página inicial](index.html)

## English
Visual perception project; local distribution and permission checks remain pending.

## Manutenção e qualidade
- [Protocolo universal de desenvolvimento e instalação](https://github.com/douglascorreacavasso/DOCUMENTA-O-BASE/blob/main/PROTOCOLO.md)
- [PTSA v1.0](https://github.com/douglascorreacavasso/DOCUMENTA-O-BASE/blob/main/PTSA_PROTOCOLO_V1.0.md)
- Auditor estático de estrutura: `scripts/auditar_protocolos.py` (ferramenta de desenvolvimento, não instalador).

Estado: documentação inicial de adequação, 15/12/2026. Nenhuma homologação completa presumida. Versão, licença e plataformas finais devem ser verificadas antes de distribuir.

## Candidato PTSA — revisão digital offline
Módulo ota/screen_review.py: compara capturas alinhadas, localiza componentes de mudança e revê transições em vídeo local. CLI: python -m ota.screen_review antes.png depois.png --out mudancas.json; python -m ota.screen_review video.avi --out video.json --limit 300. Limiar e área configuráveis; não identifica ação, controle ou causa, não captura tela ao vivo, tempo nominal não é PTS. Teste: python -m unittest tests.test_screen_review -v (100 pares com alteração controlada e ruído, vídeo MJPG, entradas inválidas). Homologação em interfaces reais e integração ao aplicativo original continuam pendentes.

OCR offline adicional: `python -m ota.screen_ocr captura.png --out texto.json --language por+eng` (Tesseract e idiomas instalados). Texto, caixas e confiança do motor; não equivale ao leitor neural original, nem identifica automaticamente comandos. Teste real de OCR com texto renderizado em três escalas; sem captura automática.

## Observação local delimitada — candidato PTSA rodada 3
`python -m pip install Pillow numpy opencv-python` e `python -m ota.screen_capture --bbox 20 30 800 600 --frames 10 --interval 0.5 --out observacao.json --consent`. Captura somente a região escolhida e autorizada; 2–300 quadros, intervalo de 0,2–10 s, progresso visível, Ctrl+C para interromper, sem gravação de pixels ou captura em segundo plano. JSON com alterações relativas à região e relógio monotônico. A bancada injeta um capturador em 50 casos e valida limites/erros; backend Pillow em desktop físico, DPI, múltiplos monitores e desempenho 4K/8K permanecem pendentes. Não é a integração ao aplicativo histórico.

Bancada neural separada: `python -m tests.neural_smoke` baixa explicitamente pesos públicos, executa Depth Anything V2 e SegFormer em CPU usando imagem pública empacotada scikit-image, verifica contrato relativo e regiões semânticas e gera neural-smoke.json. O motor monocular rejeita checkpoints não relativos. Não mede acurácia nem valida o leitor próprio; depende de rede, pesos e bibliotecas. Workflow neural-smoke.yml é independente da regressão leve.

## Rodada 5 — eventos textuais de tela
`python -m ota.screen_events antes.png depois.png --out eventos.json --language por+eng --consent` cruza OCR e mudança de pixels em capturas alinhadas; relata substituição candidata, texto recém-detectado ou não mais detectado. Diferença de OCR sem alteração de pixels não vira evento. Exporta texto localmente com consentimento; não comprova clique, comando, intenção ou causa. Testes: 100 sementes, abstenção e OCR real em texto renderizado.

## Rodada 6 — memória de eventos digitais
`python -m ota.screen_timeline quadro1.png quadro2.png quadro3.png --out linha.json --consent` processa 2–100 imagens locais em ordem explícita, faz OCR uma vez por quadro, armazena hashes SHA-256, dimensões e transições candidatas. Não grava pixels, relógio fictício ou intenção do operador. Texto exportado pode ser sensível; use somente material autorizado. Não é memória neural nem reconhecimento universal de ações.

## Rodada 7 — candidatos de elementos de interface
`python -m ota.ui_candidates captura.png --out elementos.json --language por+eng --consent` reconhece contornos retangulares visíveis, deduplica bordas próximas, associa palavras OCR e cria hierarquia de inclusão geométrica. Não identifica botões ou ações comprovadas; papel e interatividade permanecem desconhecidos. 50 variações sintéticas, hierarquia e OCR real renderizado. Interfaces sem bordas, ícones e controles não retangulares continuam pendentes.

Correção de regressão da rodada 7: OCR de quadro inteiro não reconheceu texto cercado por borda no primeiro CI. Acrescentada segunda leitura no interior de até 20 candidatos sem rótulo (sem reprocessar painéis com filhos), com indicação de origem do rótulo e deduplicação de bordas próximas. A regressão inicial não é considerada aprovada.

## Rodada 8 — aprendizagem supervisionada local de candidatos UI
`python -m ota.ui_learning train exemplos.json --validation-group sessao-teste --out modelo.json --consent` treina MLP NumPy 513→32→4 (button, field, panel, other) em recortes locais explicitamente verificados por humano; manifesto lista image, role, group, verified=true. Exige todas as classes em grupos de treino/validação disjuntos e rejeita bytes repetidos. `python -m ota.ui_learning predict recorte.png --model modelo.json` retorna candidato ou desconhecido. Não promove modelo automaticamente, não aprende de suas próprias previsões, não prova função/interatividade. Bateria usa padrões artificiais separáveis, não benchmark de interfaces reais.

## Rodada 9 — integração opcional do classificador UI
`python -m ota.ui_candidates captura.png --out elementos.json --role-model modelo.json --role-threshold 0.8 --consent` aplica o modelo local escolhido aos candidatos, preservando hierarquia e OCR. Nunca assume função real ou executa ações. Sem modelo mantém fluxo anterior. Rejeita modelos incompatíveis, grupos de validação inexistentes e duplicatas de pixels mesmo em formatos diferentes; isso não elimina imagens quase duplicadas. Testes de integração, abstenção e duplicatas. Modelo ainda não homologado em aplicativos reais.

## Rodada 10 — seis prioridades comuns
Núcleo vision_common idêntico nos três programas: MLP de materiais supervisionado, intercâmbio local consentido de atributos rotulados (sem imagens originais), cobertura azimutal por poses métricas e processamento exato por blocos de diferenças de pixels 4K/8K (CPU ou CUDA explícito, sem fallback). `python -m ota.cena3d imagem.png --roi-only --roi X Y W H --material-model modelo.json` integra classificação candidata às regiões; pipeline3d também aceita material_model. Veja `python -m vision_common.experience --help`, `python -m vision_common.coverage --help`, `python -m vision_common.hires --backend cpu --out benchmark.json`. Cobertura de vistas não comprova superfície completa; CUDA depende de hardware. Desktop candidato por fonte: `python vision_install.py --dest "OTA local" --profile full`; perfil cpu para ferramentas sem modelos pesados. Consulte USO-VISION-DESKTOP.md; instalação por venv e internet, não instalador nativo assinado. Não altera versões anteriores.

Reconstrução orbital registrada: `python -m vision_common.orbit vistas.json --out orbita --voxel-m 0.05 --step 2`. Manifesto: units=m, depth_kind=optical_z_m, static_scene_declared=true, target_xyz_m=[X,Y,Z], views com id, rgb, depth (NPY Z métrico), intrinsics, world_from_camera e mask tri-state opcional. Exporta PLY observado/multivista, NPZ e cobertura azimutal. Teste de 36 vistas analíticas de esfera; não comprova superfícies invisíveis nem pose física. O menu desktop inclui a ferramenta.

## Pacotes nativos CPU candidatos comprovados
[Windows (ZIP com instalador EXE)](https://github.com/douglascorreacavasso/OTA/actions/runs/49628402353/artifacts/16922480419) · [Linux (ZIP com instalador .run)](https://github.com/douglascorreacavasso/OTA/actions/runs/49628402353/artifacts/16919859926) · [Perfis fonte](https://github.com/douglascorreacavasso/OTA/actions/runs/49628402040) · [Evidências de instalação](https://github.com/douglascorreacavasso/OTA/actions/runs/49628402353). Aprovação de instalação, GUI, roteamento de ajuda, 4K/8K em CPU e desinstalação no executável real. Sem assinatura; macOS final em fila; perfil full e CUDA ainda não homologados. Candidato CPU separado da versão existente; modelos pesados exigem perfil full. Links temporários de artefatos do GitHub Actions.

## Mineração de vídeos e fotos — Aula ilustrada
Botão **Processar vídeos e fotos** no desktop: adicione pastas e arquivos misturados, selecione destino, idioma, modelo Whisper e autorização de download. Processa sequencialmente, gera subpasta por arquivo com dados.json, transcricao.txt, aula.docx, aula.md, fotos originais, quadros em PNG, imagens anotadas e recortes candidatos. Manifesto de lote e SHA-256. Vídeo amostrado por PTS a cada 0,25 s por padrão; alterações estabilizadas e locais geram evidências. Setas mostram região de pixels alterados, não clique comprovado. Transcrição local faster-whisper com tempos de palavras, inserção cronológica das figuras; OCR local Tesseract (instalar idiomas por+eng), estado explícito quando indisponível. Sem limite fixo de quantidade de arquivos, sujeito a disco/RAM/tempo, até 8K por quadro. CLI: `python -m vision_common.media_mining pasta video.mp4 foto.png --out mineracao --language pt --download-model --consent`. Modelos baixados apenas por autorização; mídia não enviada. Relatório de candidatos visuais, não reconhecimento universal de infogramas ou ações.

### Rodada 12 — painel visual da mineração
Interface escura com acento por projeto, miniatura de foto/vídeo na seleção, contagem de itens, CPU/CUDA explícito, progresso real por quantidade de arquivos finalizados, etapa atual, última evidência e trecho de OCR/fala, botão Abrir resultados. A porcentagem não mede tempo restante. O progress.json é atualizado atomicamente; a captura estabilizada usa PTS da primeira amostra estável e registra separadamente o instante de confirmação. Indicadores ASR de probabilidade e revisão humana, não acurácia. As prévias são amostras, não reprodução em tempo real.


### Rodada 13 — identidade própria e documento A4
OTA Observation Studio (azul/ciano, navegação à esquerda); OCROTA Optical Lab (verde e âmbar, bancada horizontal); VOTRA Spatial Command (roxo e dourado, controle à direita). Símbolos geométricos próprios, cabeçalho e painel com funções existentes. Documento Word padronizado A4: título, metadados, cronologia, figuras e recortes com legenda, avisos de qualidade e paginação. Marca do projeto aplicada no desktop e DOCX. Instalador candidato Windows 0.3.0 com ícone próprio; pipelines nativos recompilam quando identidade ou relatório mudam. Não substitui o perfil full nem versões estáveis.

## Rodada 14 — análise estrutural e fotométrica
`python -m vision_common.structure imagem.png --out estrutura` separa bordas cromáticas, intensidade ambígua, baixa luminosidade e geometria suportada por profundidade. Referência alinhada sob outra iluminação: `--reference referencia.png --static-scene` (declaração do usuário); `--mask mascara.png` contorno visível; `--depth-npy z.npy --intrinsics FX FY CX CY` Z métrico calibrado, nunca profundidade monocular relativa. Retas LSD, curvas circulares/elípticas candidatas, polígonos de máscara, pontos de detalhe em blocos nativos e coordenadas originais, mapas PNG, JSON e imagem de auditoria. Sobreposição de blocos pode duplicar candidatos; enhancement não inventa geometria. Memória: `python -m vision_common.structure_memory remember imagem.png --out memoria.json --consent`, `python -m vision_common.structure_memory compare zoom.png --memory memoria.json --out comparacao.json`; SIFT, correspondência mútua, ajuste afim e validação reservada. Não autentica identidade ou reconstrói partes ocultas. OTA cena3d/pipeline3d aceita structure=True ou --structure na CLI cena3d. Novas ferramentas no desktop e instalador. Não modifica automaticamente a malha; fornece evidências para impedir que sombras virem geometria.
