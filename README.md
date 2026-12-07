# Classificação de partidas entre seleções
Projeto do Grupo 1 para demonstrar o classificador do notebook em um navegador. A aplicação permite escolher um jogo do período de teste, calcular as probabilidades das três classes e revelar o resultado real.

## Rodar no Windows com Docker Desktop
Abra o PowerShell na pasta deste README e execute:

```powershell
docker compose up --build
```

Quando o Gunicorn iniciar, abra http://localhost:8000. A primeira construção baixa as dependências e treina os cinco classificadores. O Docker reutiliza o treinamento em construções seguintes enquanto os arquivos dessa etapa permanecerem iguais. Para parar, pressione Ctrl+C.

## Publicar no Render
1. Extraia o ZIP. Coloque os arquivos extraídos em um repositório GitHub, com `Dockerfile`, `render.yaml`, `jogos.csv.gz` e a pasta `templates` na raiz.
2. No painel do Render, escolha **New → Blueprint**, conecte o repositório e selecione o branch com esses arquivos.
3. Revise o serviço Docker no plano Free e confirme a criação. Acompanhe o log de build até o serviço aparecer como **Live**.
4. Abra a URL do serviço exibida pelo Render. O endpoint `/healthz` deve retornar `{"status":"ok"}`.

## Dados e modelo
O pacote inclui as entradas de 22.110 jogos, preparadas com as mesmas fontes e regras do notebook. O arquivo compactado contém os pontos FIFA padronizados por divulgação e as demais variáveis de entrada. Nomes das equipes, data e resultado servem para identificação, divisão temporal e avaliação. O código remove essas quatro colunas antes da previsão.

A imagem treina os cinco candidatos e a referência nas mesmas três divisões temporais do Colab. A seleção usa F1 macro e o modelo escolhido é reajustado nas 17.963 partidas até 2019. Os 4.147 jogos de 2020 a 2024 alimentam a demonstração. A versão do scikit-learn está fixada para que a construção e a aplicação usem a mesma versão. Caso o Colab tenha utilizado outra versão das dependências, o vencedor e as probabilidades podem variar.

A etapa de treino produz `artefatos/validacao_temporal.csv`, `modelo.joblib`, `modelo.json` e `teste.csv.gz`. Esses arquivos são incorporados à imagem. O processo web apenas carrega os artefatos ao iniciar. Para consultar uma previsão em JSON, use o ID mostrado no parâmetro `jogo` após selecionar uma partida e abra `/api/partidas/ID/previsao`.

Documentação do Render: https://render.com/docs/blueprint-spec
