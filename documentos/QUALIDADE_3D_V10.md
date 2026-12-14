# OTA — Qualidade de profundidade V10 (14/12/2026)

Novo módulo ota/qualidade3d.py: flags de profundidade inválida, pouca textura, brilho quase saturado, descontinuidade de Z e discordância com um segundo mapa alinhado (opcional). Brilho e baixa textura são alertas, não identificação de vidro ou espelho, nem motivo suficiente para eliminar profundidade. A saída conservadora deixa pontos rejeitados como NaN, sem preenchimento artificial. Bordas reais também podem ser descartadas. Não produz probabilidades calibradas.

## Reproduzir
    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_qualidade3d --out resultados_qualidade3d

Uso: `assess(rgb, depth_m, alternate=other_depth_m)`. O segundo mapa deve ser obtido independentemente e alinhado aos pixels e à escala métrica do primeiro. Opcional. A saída depth pode ser passada aos módulos geométricos existentes. A comparação gráfica marca em vermelho os rejeitados, amarelo os avisos de aparência e verde os utilizáveis. Não é detector de materiais. Nenhuma dependência adicional.

## Resultado local
Fotografia real Middlebury Motorcycle: 71,7096% da imagem com Z válido antes e 71,2013% após filtro; 1.883 pixels marcados como descontinuidade. 249.620 pixels com referência válida antes; 248.094 retidos. MAE 0,044598 m antes e 0,043043 m no subconjunto retido depois. A redução mede seleção de pixels, não correção da profundidade individual; não comprova melhoria generalizada. Testes controlados de flags, segundo mapa discordante e ausência de dados aprovados. Não foi usada verdade-terreno de vidro ou espelhos. Regressões V1 e V2 concluídas; execução da V3 interrompida por limite de tempo do ambiente, V4–V9 não concluídas nesta rodada. Motores anteriores preservados. Integração desktop e modelos neurais pendentes.
