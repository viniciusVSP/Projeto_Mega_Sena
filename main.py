
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# ETAPA 1 - CARREGAMENTO DO DATASET
# ============================================================

# 1. Carregar o dataset da Mega-Sena
df = pd.read_csv("sorteios.csv")

# 2. Mostrar as primeiras 5 linhas
print("Primeiras 5 linhas do dataset:")
print(df.head())

# 3. Mostrar quantidade de linhas e colunas
print("\nQuantidade de linhas:", df.shape[0])
print("Quantidade de colunas:", df.shape[1])

# 4. Mostrar os nomes das colunas
print("\nColunas do dataset:")
print(df.columns.tolist())


# ============================================================
# ETAPA 2 - TRATAMENTO E LIMPEZA DOS DADOS
# ============================================================

# 5. Verificar linhas duplicadas
print("\nQuantidade de linhas duplicadas:")
print(df.drop(columns=["Id"]).duplicated().sum())

# 6. Verificar tipos de dados
print("\nTipos de dados das colunas:")
print(df.dtypes)

# 7. Identificar colunas com valores ausentes
print("\nColunas com valores ausentes:")

valores_ausentes = df.isnull().sum()

print(valores_ausentes[valores_ausentes > 0])

# 8. Remover coluna completamente vazia
# A coluna Unnamed: 22 não possui informações em nenhum registro,
# portanto não contribui para a análise dos dados.

df = df.drop(columns=["Unnamed: 22"])

# 9. Converter a coluna de datas
df["Data Sorteio"] = pd.to_datetime(
    df["Data Sorteio"],
    format="%d/%m/%Y",
    errors="coerce"
)

# 10. Conferir o resultado
print("\nQuantidade de colunas após limpeza:", df.shape[1])

print("\nTipo da coluna Data Sorteio:")
print(df["Data Sorteio"].dtype)

print("\nDatas inválidas após conversão:")
print(df["Data Sorteio"].isna().sum())

# 11. Converter valores monetários para números decimais

colunas_monetarias = [
    "Arrecadacao_Total",
    "Rateio_Sena",
    "Rateio_Quina",
    "Rateio_Quadra",
    "Valor_Acumulado",
    "Estimativa_Prêmio",
    "Acumulado_Mega_da_Virada"
]

for coluna in colunas_monetarias:
    df[coluna] = (
        df[coluna]
        .astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
    )

    df[coluna] = pd.to_numeric(df[coluna], errors="coerce")

# 12. Validar a conversão dos dados monetários

print("\nTipos das colunas monetárias:")
print(df[colunas_monetarias].dtypes)

print("\nValores ausentes após conversão:")
print(df[colunas_monetarias].isna().sum())

print("\nVerificação final da coluna Acumulado:")
print(df["Acumulado"].value_counts(dropna=False))

print("\nTipo da coluna:")
print(df["Acumulado"].dtype)

# 13. Verificar concursos repetidos

print("\nQuantidade total de registros:")
print(len(df))

print("\nQuantidade de concursos distintos:")
print(df["Concurso"].nunique())

print("\nQuantidade de registros com concursos repetidos:")
print(df["Concurso"].duplicated().sum())

print("\nExemplos de concursos repetidos:")

concursos_repetidos = df[
    df["Concurso"].duplicated(keep=False)
]

print(
    concursos_repetidos[
        ["Concurso", "Data Sorteio", "Cidade", "UF"]
    ].head(10)
)

# 14. Verificar consistência dos concursos repetidos

colunas_dezenas = [
    "1ª Dezena",
    "2ª Dezena",
    "3ª Dezena",
    "4ª Dezena",
    "5ª Dezena",
    "6ª Dezena"
]

# Selecionar colunas para verificar a consistência

colunas_consistencia = [
    coluna for coluna in df.columns
    if coluna not in ["Id", "Cidade", "UF", "Concurso"]
]

consistencia = df.groupby("Concurso")[
    colunas_consistencia
].nunique(dropna=False)

inconsistentes = consistencia.gt(1).any(axis=1)

print("\nQuantidade de concursos inconsistentes:")
print(inconsistentes.sum())

# 15. Criar base com concursos únicos

if inconsistentes.sum() == 0:
    df_concursos = df.drop_duplicates(
        subset=["Concurso"]
    ).copy()

    print("\nQuantidade de concursos após tratamento:")
    print(len(df_concursos))
else:
    raise ValueError(
        "Existem concursos inconsistentes que precisam de revisão."
    )

# 16. Verificar dezenas fora do intervalo de 1 a 60

dezenas_invalidas = (
    (df_concursos[colunas_dezenas] < 1) |
    (df_concursos[colunas_dezenas] > 60)
).sum().sum()

print("\nQuantidade de dezenas inválidas:")
print(dezenas_invalidas)

# 17. Verificar dezenas repetidas ou ausentes no mesmo sorteio

sorteios_invalidos = (
    df_concursos[colunas_dezenas].nunique(axis=1) != 6
).sum()

print("\nSorteios com dezenas repetidas ou ausentes:")
print(sorteios_invalidos)

# Interromper a execução caso existam sorteios inválidos

if dezenas_invalidas > 0 or sorteios_invalidos > 0:
    raise ValueError(
        "Foram identificados sorteios com dezenas inválidas, "
        "repetidas ou ausentes."
    )

# 18. Verificar dimensões da base tratada

print("\nDimensões da base tratada:")
print(df_concursos.shape)

# 19. Remover colunas desnecessárias para a análise
#
# Id: identificador individual dos registros, sem relevância
# para a análise estatística dos sorteios.
#
# Cidade e UF: informações geográficas relacionadas aos
# ganhadores, com elevada quantidade de valores ausentes.
# Essas informações não fazem parte do objetivo da análise,
# que considera um único registro por concurso.

df_concursos = df_concursos.drop(
    columns=["Id", "Cidade", "UF"]
)

# 20. Verificar valores ausentes na base final

valores_ausentes_final = df_concursos.isna().sum().sum()

print("\nValores ausentes (NaN) na base final:")
print(valores_ausentes_final)

# Interromper a execução caso existam valores ausentes

if valores_ausentes_final > 0:
    raise ValueError(
        "A base final ainda possui valores ausentes."
    )

# Verificar possíveis dados monetários não registrados.
# Os valores zerados foram preservados porque não existe
# confirmação de que todos representam dados ausentes.
# Essas colunas não são utilizadas nos gráficos.

print("\nPossíveis limitações dos dados monetários:")

colunas_verificacao = [
    "Arrecadacao_Total",
    "Estimativa_Prêmio"
]

for coluna in colunas_verificacao:
    quantidade_zeros = (df_concursos[coluna] == 0).sum()
    print(f"{coluna}: {quantidade_zeros} valores zerados")

# 21. Exibir dimensões finais

print("\nDimensões finais do dataset:")
print(df_concursos.shape)

# 22. Salvar o dataset tratado

df_concursos.to_csv(
    "sorteios_tratados.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDataset tratado salvo com sucesso!")


# ============================================================
# ETAPA 3 - ANÁLISE GRÁFICA DOS DADOS
# ============================================================

# 23. Calcular a frequência das dezenas

frequencia = (
    df_concursos[colunas_dezenas]
    .stack()
    .value_counts()
)

# 24. Selecionar os 10 números mais sorteados

mais_sorteados = (
    frequencia.sort_index()
    .sort_values(ascending=False, kind="stable")
    .head(10)
)

print("\nOs 10 números mais sorteados:")
print(mais_sorteados)

# 25. Criar gráfico dos 10 números mais sorteados

plt.figure(figsize=(10, 6))

mais_sorteados.plot(
    kind="bar",
    color="green",
    edgecolor="black"
)

plt.title("Os 10 números mais sorteados da Mega-Sena")
plt.xlabel("Dezenas")
plt.ylabel("Quantidade de vezes sorteadas")
plt.xticks(rotation=0)
plt.tight_layout()

# Salvar o gráfico
plt.savefig("numeros_mais_sorteados.png", dpi=300)

# Exibir o gráfico
plt.show()

# 26. Selecionar os 10 números menos sorteados

menos_sorteados = (
    frequencia.sort_index()
    .sort_values(ascending=True, kind="stable")
    .head(10)
)

print("\nOs 10 números menos sorteados:")
print(menos_sorteados)

# 27. Criar gráfico dos 10 números menos sorteados

plt.figure(figsize=(10, 6))

menos_sorteados.plot(
    kind="bar",
    color="red",
    edgecolor="black"
)

plt.title("Os 10 números menos sorteados da Mega-Sena")
plt.xlabel("Dezenas")
plt.ylabel("Quantidade de vezes sorteadas")
plt.xticks(rotation=0)
plt.tight_layout()

# Salvar o gráfico
plt.savefig("numeros_menos_sorteados.png", dpi=300)

# Exibir o gráfico
plt.show()

# 28. Organizar a frequência das 60 dezenas

frequencia_total = frequencia.reindex(
    range(1, 61), fill_value=0
)

# 29. Criar gráfico de frequência das 60 dezenas

plt.figure(figsize=(16, 6))

frequencia_total.plot(
    kind="bar",
    color="royalblue",
    edgecolor="black"
)

plt.title("Frequência das 60 dezenas da Mega-Sena")
plt.xlabel("Dezenas")
plt.ylabel("Quantidade de vezes sorteadas")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Salvar o gráfico
plt.savefig("frequencia_60_dezenas.png", dpi=300)

# Exibir o gráfico
plt.show()

# 30. Calcular a quantidade de números pares por concurso

quantidade_pares = (
    df_concursos[colunas_dezenas] % 2 == 0
).sum(axis=1)

# 31. Calcular a distribuição de pares e ímpares

distribuicao_pares = quantidade_pares.value_counts().reindex(
    range(7), fill_value=0
)

distribuicao_pares.index = [
    f"{p}P / {6-p}I" for p in range(7)
]

# 32. Criar gráfico de pares e ímpares

plt.figure(figsize=(10, 6))

distribuicao_pares.plot(
    kind="bar",
    color="orange",
    edgecolor="black"
)

plt.title("Distribuição de números pares e ímpares")
plt.xlabel("Combinação de pares (P) e ímpares (I)")
plt.ylabel("Quantidade de concursos")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Salvar o gráfico
plt.savefig("pares_impares.png", dpi=300)

# Exibir o gráfico
plt.show()

# 33. Calcular a quantidade de sorteios por ano

sorteios_por_ano = (
    df_concursos["Data Sorteio"]
    .dt.year
    .value_counts()
    .sort_index()
)

# 34. Criar gráfico de sorteios por ano

plt.figure(figsize=(14, 6))

sorteios_por_ano.plot(
    kind="bar",
    color="purple",
    edgecolor="black"
)

plt.title(
    "Quantidade de sorteios da Mega-Sena por ano\n"
    "(1996 e 2018 possuem registros parciais)"
)

plt.xlabel("Ano")
plt.ylabel("Quantidade de sorteios")
plt.xticks(rotation=45)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

# Salvar o gráfico
plt.savefig("sorteios_por_ano.png", dpi=300)

# Exibir o gráfico
plt.show()


# ============================================================
# ETAPA 4 - SEPARAÇÃO DOS DADOS EM TREINO E TESTE
# ============================================================

# 35. Organizar os concursos por data

df_concursos = df_concursos.sort_values("Data Sorteio")

# 36. Separar cronologicamente em 70% de treino e 30% de teste

treino, teste = train_test_split(
    df_concursos,
    test_size=0.30,
    shuffle=False
)

# 37. Exibir a quantidade e o percentual de registros

print("\nDivisão dos dados:")
print("Total de registros:", len(df_concursos))
print("Registros de treino:", len(treino))
print("Registros de teste:", len(teste))

print(
    f"Percentual de treino: "
    f"{len(treino) / len(df_concursos):.2%}"
)

print(
    f"Percentual de teste: "
    f"{len(teste) / len(df_concursos):.2%}"
)

# 38. Salvar os arquivos de treino e teste

treino.to_csv(
    "dados_treino.csv",
    index=False,
    encoding="utf-8-sig"
)

teste.to_csv(
    "dados_teste.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nArquivos de treino e teste salvos com sucesso!")
