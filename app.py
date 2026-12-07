import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, abort, jsonify, render_template, request

app = Flask(__name__)
pasta = Path(__file__).resolve().parent / "artefatos"
info = json.loads((pasta / "modelo.json").read_text(encoding="utf-8"))
modelo = joblib.load(pasta / "modelo.joblib")
jogos = pd.read_csv(pasta / "teste.csv.gz", parse_dates=["data"])
anos = sorted(jogos.data.dt.year.unique(), reverse=True)
rotulos = {"vitoria_mandante": "Vitória do mandante", "empate": "Empate",
           "vitoria_visitante": "Vitória do visitante"}

def prever(indice):
    if indice not in jogos.index:
        abort(404)
    linha = jogos.loc[[indice], info["colunas"]]
    classe = str(modelo.predict(linha)[0])
    return {"classe": classe, "probabilidades": dict(zip(modelo.classes_.tolist(),
                                                        modelo.predict_proba(linha)[0].tolist()))}

@app.get("/healthz")
def saude():
    return jsonify(status="ok")

@app.get("/api/partidas/<int:indice>/previsao")
def previsao(indice):
    return jsonify(modelo=info["nome"], partida=indice, **prever(indice))

@app.get("/")
def inicio():
    ano = request.args.get("ano", default=int(anos[0]), type=int)
    if ano not in anos:
        abort(404)
    lista = jogos[jogos.data.dt.year == ano].sort_values("data", ascending=False)
    indice = request.args.get("jogo", type=int)
    confronto = palpite = None
    if indice is not None:
        if indice not in lista.index:
            abort(404)
        confronto = jogos.loc[indice]
        palpite = prever(indice)
    return render_template("inicio.html", anos=anos, ano=ano, lista=lista,
                           indice=indice, confronto=confronto, palpite=palpite,
                           rotulos=rotulos, modelo=info["nome"])
