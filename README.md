# Leitura atual da estação meteorológica do CNP (Boituva)

Este branch guarda só `dados/agora.json`: a última leitura da estação automática do
Centro Nacional de Paraquedismo (vento, rajada, direção, temperatura, umidade, chuva e
a base de nuvem estimada), que a página de previsão mostra no bloco "Estação do CNP".
É atualizado pelo GitHub Actions (`coleta/coletar_estacao.py` no branch `main`).

Dados: Klimadata (https://klimadata.com/pws/boituva). A estação foi instalada pela
Prefeitura de Boituva com o Centro Paula Souza.

A série histórica da estação não é publicada aqui. Quem quiser os dados deve
solicitá-los ao Klimadata (https://klimadata.com).
