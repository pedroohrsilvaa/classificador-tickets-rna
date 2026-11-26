import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

from src.modelo import TicketMLP

def salvar_matriz_confusao(y_true, y_pred, classes, titulo, caminho_arquivo):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.title(titulo)
    plt.ylabel("Valor Real")
    plt.xlabel("Predição da Rede Neural")
    plt.tight_layout()
    plt.savefig(caminho_arquivo)
    plt.close()

def main():
    os.makedirs("modelo", exist_ok=True)
    os.makedirs("relatorio", exist_ok=True)

    # 1. Carregar dados
    df = pd.read_csv("dados/tickets.csv")

    # 2. Codificar rótulos de texto para números (0, 1, 2...)
    le_cat = LabelEncoder()
    le_urg = LabelEncoder()
    y_cat = le_cat.fit_transform(df["categoria"])
    y_urg = le_urg.fit_transform(df["urgencia"])

    # 3. Dividir em Treino (80%) e Teste (20%)
    X_texto_treino, X_texto_teste, y_cat_treino, y_cat_teste, y_urg_treino, y_urg_teste = train_test_split(
        df["texto"], y_cat, y_urg, test_size=0.2, random_state=42
    )

    # 4. Vetorização TF-IDF (unigramas e bigramas capturam expressões como "nao liga")
    vetorizador = TfidfVectorizer(max_features=500, ngram_range=(1, 2))
    X_treino = vetorizador.fit_transform(X_texto_treino).toarray()
    X_teste = vetorizador.transform(X_texto_teste).toarray()

    # Converter para Tensores do PyTorch
    X_treino_t = torch.tensor(X_treino, dtype=torch.float32)
    X_teste_t = torch.tensor(X_teste, dtype=torch.float32)
    y_cat_treino_t = torch.tensor(y_cat_treino, dtype=torch.long)
    y_urg_treino_t = torch.tensor(y_urg_treino, dtype=torch.long)

    # 5. Instanciar Rede Neural MLP, Função de Perda e Otimizador
    modelo = TicketMLP(
        input_dim=X_treino.shape[1],
        num_categorias=len(le_cat.classes_),
        num_urgencias=len(le_urg.classes_)
    )
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.Adam(modelo.parameters(), lr=0.01)

    # 6. Loop de Treinamento
    epocas = 80
    for epoca in range(epocas):
        modelo.train()
        otimizador.zero_grad()

        out_cat, out_urg = modelo(X_treino_t)
        perda_cat = criterio(out_cat, y_cat_treino_t)
        perda_urg = criterio(out_urg, y_urg_treino_t)
        perda_total = perda_cat + perda_urg

        perda_total.backward()
        otimizador.step()

        if (epoca + 1) % 20 == 0:
            print(f"Época [{epoca+1}/{epocas}] - Perda Total: {perda_total.item():.4f}")

    # 7. Avaliação e Relatório de Desempenho
    modelo.eval()
    with torch.no_grad():
        pred_cat_logits, pred_urg_logits = modelo(X_teste_t)
        pred_cat = torch.argmax(pred_cat_logits, dim=1).numpy()
        pred_urg = torch.argmax(pred_urg_logits, dim=1).numpy()

    print("\n=== RELATÓRIO DE DESEMPENHO: CATEGORIA ===")
    print(classification_report(y_cat_teste, pred_cat, target_names=le_cat.classes_, zero_division=0))

    print("=== RELATÓRIO DE DESEMPENHO: URGÊNCIA ===")
    print(classification_report(y_urg_teste, pred_urg, target_names=le_urg.classes_, zero_division=0))

    salvar_matriz_confusao(
        y_cat_teste, pred_cat, le_cat.classes_,
        "Matriz de Confusão - Categoria", "relatorio/matriz_categoria.png"
    )
    salvar_matriz_confusao(
        y_urg_teste, pred_urg, le_urg.classes_,
        "Matriz de Confusão - Urgência", "relatorio/matriz_urgencia.png"
    )

    # 8. Salvar modelo e pré-processadores para uso na interface web
    torch.save({
        "state_dict": modelo.state_dict(),
        "input_dim": X_treino.shape[1],
        "num_categorias": len(le_cat.classes_),
        "num_urgencias": len(le_urg.classes_)
    }, "modelo/mlp_tickets.pth")

    joblib.dump({
        "vetorizador": vetorizador,
        "le_cat": le_cat,
        "le_urg": le_urg
    }, "modelo/preprocessadores.pkl")

    print("Treinamento concluído! Arquivos salvos nas pastas 'modelo/' e 'relatorio/'.")

if __name__ == "__main__":
    main()