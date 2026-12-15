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
