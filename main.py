# This is a sample Python script.

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
from http.server import BaseHTTPRequestHandler, HTTPServer
import json

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from model.CorrGraphGRU import CorrGraphGRU,CorrGraphGRUWrapper
import torch
import torch.nn as nn
MODEL_REGISTRY = {
    "corr_gru_speed": CorrGraphGRUWrapper("corr_gru.pt"),
    "corr_gru_num": CorrGraphGRUWrapper("corr_gru_carnum.pt")
}

class UEHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(
                int(self.headers["Content-Length"])
            ))

            model_name = data["model"]
            payload = data["payload"]

            result = MODEL_REGISTRY[model_name].infer(payload)

            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())


def run():
    server = HTTPServer(("127.0.0.1", 8000), UEHandler)
    print("Python HTTP Server running at http://127.0.0.1:8000")
    server.serve_forever()

if __name__ == "__main__":
    run()
# See PyCharm help at https://www.jetbrains.com/help/pycharm/
