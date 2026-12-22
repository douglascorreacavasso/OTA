import json
import os
import threading
from http.server import ThreadingHTTPServer
import unittest
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch

import cv2
from iris import studio
from scripts.prova_qualidade_aprendida import caso


class QualidadeAprendida(unittest.TestCase):
    def test_api_http_real_modelo_fixo_que_nao_altera_mascara(self):
        caminho=Path(__file__).resolve().parents[1]/"experiencias/qualidade-v1/modelo.json"
        a,b,_,pos=caso("estojo",0)
        # A captura por HTTP usa o handler nativo, não dublê.
        dados={"op":"qualidade_experimental","image":studio.png(a),"box":b,"positive":pos}
        with ThreadingHTTPServer(("127.0.0.1",0),studio.Handler) as srv:
            t=threading.Thread(target=srv.serve_forever,daemon=True);t.start()
            try:
                def req(d):
                    r=Request(f"http://127.0.0.1:{srv.server_port}/api/run",data=json.dumps(d).encode(),
                              headers={'Content-Type':'application/json'})
                    with urlopen(r,timeout=8) as h:return json.load(h)
                with patch.dict(os.environ,{"IRIS_QUALIDADE_MODELO":""}):
                    with self.assertRaises(HTTPError) as e:req(dados)
                    self.assertEqual(e.exception.code,400)
                with patch.dict(os.environ,{"IRIS_QUALIDADE_MODELO":str(caminho)}):
                    a=req(dados|{"op":"box"});q=req(dados)
                self.assertEqual(a["masks"],q["masks"])
                self.assertTrue(q["quality"]["grafo_contencao"])
                self.assertIn(q["quality"]["estado"],("revisar","sem_alerta_experimental"))
            finally:
                srv.shutdown();t.join()

if __name__=="__main__": unittest.main()
