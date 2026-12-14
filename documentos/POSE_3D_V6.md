# OTA — Estimação de pose V6 (14/12/2026)

Priorizada a estimação automática de pose em vez do reconhecimento semântico inicialmente proposto, para reduzir a dependência de poses manuais da V5. Novo módulo independente ota/pose3d.py. ORB, correspondência bidirecional, rejeição de descontinuidades de profundidade, PnP-RANSAC, refinamento LM e validação de correspondências reservadas. Nenhum sensor ativado; nenhuma dependência nova.

## Reproduzir

    python -m pip install -r requirements-visao3d.txt
    python -m tests.test_pose3d --out resultados_pose3d

Uso:
    from ota.pose3d import estimate_pose
    result = estimate_pose(rgb_ref, depth_ref_m, rgb_atual, camera_ref, camera_atual)
    if result['accepted']:
        pose_atual = pose_ref @ result['reference_from_current']
        mapa.add(rgb_atual, depth_atual_m, camera_atual, pose_atual, "quadro_atual")

Requer cena estática, imagens retificadas, intrínsecos conhecidos e Z métrico alinhado à referência. A pose retornada transforma coordenadas da câmera atual para a referência. A escala vem do mapa de profundidade de referência, não do RGB. Uma rejeição retorna pose None e não deve alimentar o mapa. O teste não demonstra compensação de movimento em vídeo contínuo, ausência de deriva, SLAM, reconhecimento semântico ou robustez a cenas dinâmicas.

## Evidência local
Middlebury Motorcycle, par real retificado; a profundidade de referência para a estimação foi calculada usando o mesmo par estéreo e a baseline conhecida de 0,193001 m. Portanto a validação não é independente e não demonstra precisão em novas sequências. 580 correspondências métricas; 431 inliers de treino; 116 correspondências reservadas, suporte 96,55% dentro de 3 px, mediana de reprojeção 0,561 px. Erro de translação frente à calibração 0,742 mm; erro angular 0,0112 grau. Fusão com pose estimada: 11.447 voxels, 8.744 com suporte das duas vistas. Não significa ganho de precisão. Imagem vazia, ausência de profundidade, fotografia real sem relação e pose identidade: testes aprovados.

Regressões locais V1–V5 aprovadas (modo monocular não executado, pesos e transformers ausentes). Python com NumPy 2.3.5, OpenCV 4.13.0, scikit-image 0.26.0. Integração ao executável original ainda não homologada. Preservados todos os motores anteriores.
