"""Reproduz a seleção temporal do Grupo 1 durante a construção da imagem."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

saida = Path("artefatos")
saida.mkdir(exist_ok=True)
dados = pd.read_csv("jogos.csv.gz", parse_dates=["data"])
anos = dados.data.dt.year
treino = anos < 2020
classes = ["vitoria_mandante", "empate", "vitoria_visitante"]
y = dados.resultado
X = dados.drop(columns=["data","mandante","visitante","resultado"])
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, accuracy_score, f1_score,
                             ConfusionMatrixDisplay, confusion_matrix)
from sklearn.metrics import make_scorer

categoricas = ["torneio","campo_neutro","pais_sede"]
numericas = X.columns.difference(categoricas).tolist()
preparo = ColumnTransformer([
    ("numeros", Pipeline([("imputar",SimpleImputer(strategy="median",add_indicator=True)),
                          ("escala",StandardScaler())]), numericas),
    ("categorias", Pipeline([("imputar",SimpleImputer(strategy="most_frequent")),
                             ("codificar",OneHotEncoder(handle_unknown="ignore",
                                 min_frequency=30, sparse_output=False))]), categoricas)])
modelos = {
    "Referência": (DummyClassifier(strategy="most_frequent"), {}),
    "Árvore de decisão": (DecisionTreeClassifier(max_depth=8, min_samples_leaf=25,random_state=42),
                          {"modelo__class_weight":[None,"balanced"]}),
    "KNN": (KNeighborsClassifier(), {"modelo__n_neighbors":[21,51]}),
    "Naive Bayes": (GaussianNB(), {"modelo__var_smoothing":[0.01,0.1]}),
    "Regressão logística": (LogisticRegression(max_iter=1200), {"modelo__class_weight":[None,"balanced"]}),
    "Random Forest": (RandomForestClassifier(n_estimators=100,min_samples_leaf=8,n_jobs=1,random_state=42),
                      {"modelo__class_weight":[None,"balanced"]})}

anos_dev = anos.loc[treino].to_numpy()
dobras = [(np.flatnonzero(anos_dev<inicio), np.flatnonzero((anos_dev>=inicio)&(anos_dev<inicio+3)))
          for inicio in (2011,2014,2017)]
avaliacoes = []
ajustados = {}
for nome, (modelo, grade) in modelos.items():
    pipe = Pipeline([("preparo",clone(preparo)),("modelo",modelo)])
    busca = GridSearchCV(pipe, grade, cv=dobras, scoring=make_scorer(f1_score, average="macro",
                         labels=classes, pos_label=None, zero_division=0), n_jobs=1, error_score="raise")
    busca.fit(X.loc[treino], y.loc[treino])
    ajustados[nome] = busca.best_estimator_
    linha = {"modelo":nome, "F1_macro_medio":busca.best_score_, "parametros":str(busca.best_params_)}
    for i, periodo in enumerate(["2011–2013","2014–2016","2017–2019"]):
        linha[periodo] = busca.cv_results_[f"split{i}_test_score"][busca.best_index_]
    avaliacoes.append(linha)
    print(nome, round(busca.best_score_, 3))
comparacao = pd.DataFrame(avaliacoes).sort_values("F1_macro_medio",ascending=False)
comparacao.to_csv(saida/"validacao_temporal.csv", index=False)
print(comparacao.to_string(index=False))
vencedor = comparacao.loc[comparacao.modelo!="Referência","modelo"].iloc[0]

joblib.dump(ajustados[vencedor], saida/"modelo.joblib", compress=3)
(saida/"modelo.json").write_text(json.dumps({"nome":vencedor,"colunas":X.columns.tolist()}, ensure_ascii=False), encoding="utf-8")
dados.loc[~treino].to_csv(saida/"teste.csv.gz", index=False, compression="gzip")
