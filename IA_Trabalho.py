# IA_Trabalho.py
# Aplicação de IA para manutenção preditiva com base em consumo de energia

import os
import shutil
import io

import pandas as pd
import kagglehub

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt

# Extensões de arquivos de dados que vamos tentar ler automaticamente
SUPPORTED_EXTS = {
    ".csv", ".tsv",
    ".json", ".jsonl",
    ".xls", ".xlsx", ".xlsm", ".xlsb",
    ".odf", ".ods", ".odt",
    ".parquet", ".feather",
    ".sqlite", ".sqlite3", ".db", ".db3", ".s3db", ".dl3",
}


def detectar_e_ler_arquivo(caminho_arquivo: str) -> pd.DataFrame | None:
    """
    Detecta a extensão do arquivo e usa a função correta do pandas
    para carregá-lo como DataFrame.
    """
    ext = os.path.splitext(caminho_arquivo)[1].lower()

    try:
        # CSV / TSV
        if ext in (".csv", ".tsv"):
            sep = "\t" if ext == ".tsv" else ","
            return pd.read_csv(caminho_arquivo, sep=sep)

        # Planilhas Excel / ODF
        if ext in (".xls", ".xlsx", ".xlsm", ".xlsb", ".odf", ".ods", ".odt"):
            return pd.read_excel(caminho_arquivo)

        # JSON / JSONL
        if ext in (".json", ".jsonl"):
            return pd.read_json(caminho_arquivo, lines=(ext == ".jsonl"))

        # Parquet
        if ext == ".parquet":
            return pd.read_parquet(caminho_arquivo)

        # Feather
        if ext == ".feather":
            return pd.read_feather(caminho_arquivo)

        # Bancos SQLite
        if ext in (".sqlite", ".sqlite3", ".db", ".db3", ".s3db", ".dl3"):
            import sqlite3

            conn = sqlite3.connect(caminho_arquivo)
            try:
                tabelas = pd.read_sql_query(
                    "SELECT name FROM sqlite_master WHERE type='table';", conn
                )
                if tabelas.empty:
                    print(f"Nenhuma tabela encontrada em {caminho_arquivo}.")
                    return None

                primeira_tabela = tabelas["name"].iloc[0]
                print(f"Lendo a tabela '{primeira_tabela}' do banco {caminho_arquivo}...")
                df = pd.read_sql_query(f"SELECT * FROM {primeira_tabela}", conn)
                return df
            finally:
                conn.close()

    except Exception as e:
        print(f"Erro ao ler '{caminho_arquivo}': {e}")
        return None

    print(f"Extensão não tratada pelo leitor automático: {ext}")
    return None


def baixar_e_processar_dataset(dataset_handle: str):
    """
    - Pergunta (ou assume) o path de destino.
    - Baixa o dataset do Kaggle com kagglehub.
    - Copia os arquivos para o path informado.
    - Lê arquivos de dados em formatos suportados como DataFrames.
    - Retorna (df_principal, dict_de_todos_os_dataframes).
    """
    print(f"Dataset Kaggle: {dataset_handle}")

    caminho_exemplo = (
        r"C:\Users\PC\OneDrive\Área de Trabalho\Faculdade\Relatórios e Apresentações"
        r"\Projeto de fim de curso\IA matéria"
    )

    print("\nExemplo de caminho válido (pode copiar e colar):")
    print(caminho_exemplo)

    destino = input(
        "\nDigite a pasta ONDE deseja salvar os arquivos baixados\n"
        "(se deixar em branco, usarei o caminho do exemplo acima):\n> "
    )

    destino = destino.strip().strip('"').strip("'")

    if not destino:
        destino = caminho_exemplo
        print(f"\nNenhum caminho informado. Usando o caminho padrão:\n{destino}")

    os.makedirs(destino, exist_ok=True)
    print(f"\nPasta de destino: {destino}")

    # Baixar dataset (cache interno do kagglehub)
    print("\nBaixando dataset com kagglehub...")
    dataset_dir = kagglehub.dataset_download(dataset_handle)
    print(f"Pasta original (cache) do KaggleHub: {dataset_dir}")

    # Copiar arquivos do cache para o destino
    print("\nCopiando arquivos para a pasta de destino...")
    for root, dirs, files in os.walk(dataset_dir):
        rel_root = os.path.relpath(root, dataset_dir)

        for filename in files:
            src = os.path.join(root, filename)

            if rel_root == ".":
                dst = os.path.join(destino, filename)
            else:
                subdir_destino = os.path.join(destino, rel_root)
                os.makedirs(subdir_destino, exist_ok=True)
                dst = os.path.join(subdir_destino, filename)

            shutil.copy2(src, dst)

    print("Cópia concluída!")

    # Ler arquivos de dados na pasta de destino
    print("\nProcurando arquivos de dados na pasta de destino...")
    dataframes: dict[str, pd.DataFrame] = {}

    for root, dirs, files in os.walk(destino):
        for filename in files:
            ext = os.path.splitext(filename)[1].lower()
            if ext in SUPPORTED_EXTS:
                caminho_completo = os.path.join(root, filename)
                caminho_relativo = os.path.relpath(caminho_completo, destino)

                print(f"\nEncontrado arquivo suportado: {caminho_relativo}")
                df = detectar_e_ler_arquivo(caminho_completo)

                if df is not None:
                    dataframes[caminho_relativo] = df
                    print(
                        f" -> DataFrame criado: {caminho_relativo} "
                        f"({df.shape[0]} linhas x {df.shape[1]} colunas)"
                    )

    if not dataframes:
        print("\nNenhum arquivo de dados em formato suportado foi encontrado.")
        return None

    print("\n=== Resumo dos DataFrames carregados ===")
    for nome, df in dataframes.items():
        print(f"- {nome}: {df.shape[0]} linhas x {df.shape[1]} colunas")

    # Escolhe o primeiro dataset como principal (o de 20.117 linhas)
    nome_principal = next(iter(dataframes.keys()))
    df_principal = dataframes[nome_principal]

    print(f"\nUsando '{nome_principal}' como dataset principal.\n")
    print(df_principal.head())

    return df_principal, dataframes


def preparar_dados_para_modelagem(df: pd.DataFrame, quantil_alvo: float = 0.90):
    """
    Cria a variável-alvo de manutenção preditiva (TARGET_MANUTENCAO),
    separa features numéricas e categóricas, e faz o split treino/teste.
    """
    df_model = df.copy()

    # Remove colunas totalmente nulas (como FUEL_TYPE_BLEND, FUEL_TYPE_OTHER)
    df_model = df_model.dropna(axis=1, how="all")

    # Garante que a coluna de energia exista
    if "GWht_TOTAL" not in df_model.columns:
        raise ValueError("Coluna 'GWht_TOTAL' não encontrada no DataFrame.")

    # Cria variável-alvo: 1 para consumo acima do quantil especificado (ex: 0.90)
    energy = df_model["GWht_TOTAL"]
    threshold = energy.quantile(quantil_alvo)
    df_model["TARGET_MANUTENCAO"] = (energy >= threshold).astype(int)

    print(f"\nLimiar (percentil {quantil_alvo*100:.0f}) de GWht_TOTAL: {threshold:.4f}")
    print("Distribuição da variável TARGET_MANUTENCAO:")
    print(df_model["TARGET_MANUTENCAO"].value_counts())

    # Colunas que não devem ser usadas como features (IDs e a própria métrica-alvo)
    colunas_id = ["index", "FACILITY_ID", "FACILITY_NAME", "UNIT_NAME"]
    colunas_alvo_relacionadas = ["GWht_TOTAL", "TARGET_MANUTENCAO"]

    drop_cols = [c for c in colunas_id + colunas_alvo_relacionadas if c in df_model.columns]

    # Separa X e y
    y = df_model["TARGET_MANUTENCAO"]
    X = df_model.drop(columns=drop_cols)

    # Identifica tipos de variáveis
    features_numericas = X.select_dtypes(include=["number"]).columns.tolist()
    features_categoricas = X.select_dtypes(exclude=["number"]).columns.tolist()

    print("\nFeatures numéricas:", features_numericas)
    print("Features categóricas:", features_categoricas)

    # Pré-processamento: imputação + One-Hot para categóricas
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), features_numericas),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                features_categoricas,
            ),
        ]
    )

    # Split treino/teste
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,  # mantém proporção de 0/1 nos dois conjuntos
    )

    return X_train, X_test, y_train, y_test, preprocessor


def treinar_e_avaliar_modelo(
    X_train, X_test, y_train, y_test, preprocessor
) -> Pipeline:
    """
    Cria um pipeline com pré-processamento + modelo (árvore de decisão),
    treina e imprime métricas de desempenho.
    """
    clf = DecisionTreeClassifier(max_depth=5, random_state=42)
    model = Pipeline(steps=[("preprocess", preprocessor), ("model", clf)])

    # Treinamento
    model.fit(X_train, y_train)

    # Avaliação em dados não vistos (teste)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n=== Avaliação do Modelo (conjunto de teste) ===")
    print(f"Acurácia: {acc:.4f}")
    print("\nMatriz de confusão:\n", confusion_matrix(y_test, y_pred))
    print("\nRelatório de classificação:\n", classification_report(y_test, y_pred))

    return model


if __name__ == "__main__":
    # 1. Baixar e carregar dataset
    DATASET_HANDLE = "thedevastator/unlocking-industrial-energy-end-use-in-the-u-s"

    resultado = baixar_e_processar_dataset(DATASET_HANDLE)
    if resultado is None:
        raise SystemExit("Não foi possível carregar nenhum DataFrame.")

    df_principal, todos_dfs = resultado

    # 2. Mostrar df_principal.info() como string
    buffer = io.StringIO()
    df_principal.info(buf=buffer)
    info_str = buffer.getvalue()

    print("\n=== INFO DO DATAFRAME PRINCIPAL ===")
    print(info_str)

    # 3. Preparar dados (criar TARGET_MANUTENCAO, split treino/teste, etc.)
    X_train, X_test, y_train, y_test, preprocessor = preparar_dados_para_modelagem(
        df_principal,
        quantil_alvo=0.90,  # você pode testar 0.85, 0.80 etc
    )

    # 4. Treinar e avaliar o modelo de IA
    modelo_final = treinar_e_avaliar_modelo(
        X_train, X_test, y_train, y_test, preprocessor
    )

    print("\nModelo treinado e avaliado com sucesso.")

    # 5. GRÁFICOS

    # Recriando o TARGET_MANUTENCAO só para fins de gráfico
    df_com_target = df_principal.copy()
    threshold = df_com_target["GWht_TOTAL"].quantile(0.90)
    df_com_target["TARGET_MANUTENCAO"] = (df_com_target["GWht_TOTAL"] >= threshold).astype(int)

    # 5.1 Distribuição de GWht_TOTAL
    plt.figure()
    df_com_target["GWht_TOTAL"].hist(bins=50)
    plt.xlabel("GWht_TOTAL")
    plt.ylabel("Frequência")
    plt.title("Distribuição do consumo total de energia (GWht_TOTAL)")
    plt.tight_layout()
    plt.show()

    # 5.2 Distribuição da variável-alvo
    plt.figure()
    df_com_target["TARGET_MANUTENCAO"].value_counts().plot(kind="bar")
    plt.xticks([0, 1], ["Não crítico (0)", "Crítico (1)"], rotation=0)
    plt.ylabel("Número de instalações")
    plt.title("Distribuição da variável-alvo TARGET_MANUTENCAO")
    plt.tight_layout()
    plt.show()

    # 5.3 Boxplot GWht_TOTAL por classe
    plt.figure()
    df_com_target.boxplot(column="GWht_TOTAL", by="TARGET_MANUTENCAO")
    plt.suptitle("")
    plt.xlabel("TARGET_MANUTENCAO")
    plt.ylabel("GWht_TOTAL")
    plt.title("Comparação do consumo total de energia por classe alvo")
    plt.tight_layout()
    plt.show()
