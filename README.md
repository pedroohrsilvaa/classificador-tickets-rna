# Classificador e Priorizador Automático de Tickets de Suporte Técnico (RNA / MLP)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-NLP%20%26%20Métricas-f7931e)
![Streamlit](https://img.shields.io/badge/Streamlit-Interface%20Web-ff4b4b)

Protótipo acadêmico desenvolvido para a disciplina de **Inteligência Artificial / Redes Neurais Artificiais** do curso de **Ciência da Computação**. O sistema automatiza a triagem inicial de chamados de suporte técnico a partir de descrições em linguagem natural, classificando simultaneamente a **categoria do problema** e o **nível de urgência**.

## Artigo Científico (Padrão SBC)

A fundamentação teórica, metodologia, arquitetura detalhada e análise crítica dos resultados deste projeto estão documentadas no artigo científico formatado segundo as normas da Sociedade Brasileira de Computação (SBC):

* 📄 **[Acessar Artigo Científico Completo (PDF)](artigo/artigo_sbc_classificador_tickets.pdf)**

## Apresentação (Prezi)
* **Link dos slides:** [Acessar apresentação no Prezi](https://prezi.com/page/34xuZiw8DEeY7KkqHgGBsV/classificador-autom%C3%A1tico-de-tickets-de-suporte-com-redes-neurais?referral_token=h85QvElnB3FN)

---

## 1. Contextualização e Justificativa

Centrais de atendimento e equipes de suporte em Tecnologia da Informação (TI) recebem diariamente solicitações textuais não estruturadas. A triagem manual — leitura, categorização e definição de prioridade — demanda esforço operacional contínuo e pode atrasar o atendimento de incidentes críticos.

Este projeto aplica técnicas de **Processamento de Linguagem Natural (PLN)** combinadas a uma **Rede Neural Artificial do tipo Perceptron Multicamadas (MLP)** para inferir, de forma automatizada, o setor responsável e a criticidade de cada chamado, reduzindo o tempo inicial de resposta (*First Response Time*).

---

## 2. Objetivos

* **Objetivo Geral:** Implementar, treinar e validar um modelo de Rede Neural Artificial funcional para classificação multiclasse multi-saída (*Multi-Task Learning*) de tickets de suporte técnico em português.
* **Objetivos Específicos:**
  * Estruturar uma base de dados rotulada contemplando 4 categorias técnicas (`Hardware`, `Redes`, `Software`, `Acessos`) e 3 níveis de prioridade (`Baixa`, `Media`, `Alta`).
  * Converter textos não estruturados em vetores numéricos por meio da técnica **TF-IDF**.
  * Treinar uma arquitetura **MLP** em PyTorch e avaliar seu desempenho com métricas quantitativas ($Acurácia$, $Precisão$, $Revocação$ e $F1\text{-}Score$) e Matrizes de Confusão.
  * Disponibilizar uma interface web interativa para testes de inferência em tempo real.

---

## 3. Metodologia e Arquitetura do Sistema

O fluxo de processamento segue quatro etapas sequenciais:

```text
[Texto do Chamado] ➔ [Vetorização TF-IDF] ➔ [Rede Neural MLP] ➔ [Categoria & Urgência]
```

### 3.1. Extração de Atributos (NLP)
* **Vetorização:** Utiliza `TfidfVectorizer` (`scikit-learn`) configurado com unigramas e bigramas (`ngram_range=(1, 2)`) e limite de 500 atributos (`max_features=500`), permitindo capturar tanto palavras isoladas quanto expressões compostas relevantes (ex.: *"não liga"*, *"tela azul"*, *"sem acesso"*).
* **Codificação de Rótulos:** As classes textuais são convertidas em índices numéricos inteiros via `LabelEncoder`.
* **Particionamento:** Os dados são divididos em **80% para treinamento** e **20% para teste** (`random_state=42`).

### 3.2. Topologia da Rede Neural (`TicketMLP`)
A rede possui uma base compartilhada para extração de representações intermediárias e duas camadas de saída independentes:

| Camada | Tipo | Dimensão (Entrada ➔ Saída) | Função / Regularização |
| :--- | :--- | :--- | :--- |
| **Entrada** | Vetor TF-IDF | `N_features` | Representação esparsa convertida em tensor `float32` |
| **Oculta 1** | Totalmente Conectada (`Linear`) | `N_features ➔ 64` | Ativação **ReLU** + **Dropout (0.3)** |
| **Oculta 2** | Totalmente Conectada (`Linear`) | `64 ➔ 32` | Ativação **ReLU** |
| **Saída 1 (Categoria)** | Totalmente Conectada (`Linear`) | `32 ➔ 4` | Logits para `CrossEntropyLoss` / `Softmax` na inferência |
| **Saída 2 (Urgência)** | Totalmente Conectada (`Linear`) | `32 ➔ 3` | Logits para `CrossEntropyLoss` / `Softmax` na inferência |

### 3.3. Hiperparâmetros de Treinamento
* **Função de Perda:** Soma das perdas de entropia cruzada ($\mathcal{L}_{total} = \mathcal{L}_{categoria} + \mathcal{L}_{urgencia}$) via `nn.CrossEntropyLoss()`.
* **Otimizador:** `Adam` com taxa de aprendizado (`lr`) igual a `0.01`.
* **Épocas:** `80` iterações sobre o conjunto de treino.

---

## 4. Estrutura do Repositório

```text
classificador-tickets-rna/
├── dados/
│   └── tickets.csv              # Base de dados rotulada (texto, categoria, urgência)
├── modelo/
│   ├── mlp_tickets.pth          # Pesos e metadados da rede neural treinada
│   └── preprocessadores.pkl     # Vetorizador TF-IDF e LabelEncoders serializados
├── relatorio/
│   ├── matriz_categoria.png     # Matriz de confusão da classificação de categoria
│   └── matriz_urgencia.png      # Matriz de confusão da classificação de urgência
├── src/
│   ├── __init__.py              # Inicializador do pacote Python
│   ├── modelo.py                # Definição da arquitetura TicketMLP em PyTorch
│   └── treinar.py               # Script de treino, validação e geração de gráficos
├── app.py                       # Aplicação web interativa desenvolvida em Streamlit
├── requirements.txt             # Lista de dependências do projeto
├── .gitignore                   # Arquivos e diretórios ignorados pelo controle de versão
└── README.md                    # Documentação acadêmica e técnica do projeto
```

---

## 5. Tecnologias Utilizadas

* **Linguagem:** Python 3.10+
* **Deep Learning:** PyTorch (`torch.nn`)
* **Processamento de Texto e Métricas:** Scikit-Learn (`TfidfVectorizer`, `LabelEncoder`, `classification_report`, `confusion_matrix`)
* **Manipulação de Dados:** Pandas, NumPy, Joblib
* **Visualização de Dados:** Matplotlib, Seaborn
* **Interface Web:** Streamlit

---

## 6. Como Executar o Projeto

### 6.1. Clonar o repositório e configurar o ambiente
```bash
git clone [https://github.com/pedroohrsilvaa/classificador-tickets-rna.git](https://github.com/pedroohrsilvaa/classificador-tickets-rna.git)
cd classificador-tickets-rna

# Criar ambiente virtual
python -m venv venv

# Ativar no Windows:
venv\Scripts\activate

# Ativar no Linux/macOS:
source venv/bin/activate

# Instalar dependências
pip install -r requirements.txt
```

### 6.2. Treinar a Rede Neural e Gerar o Relatório
Execute o módulo de treinamento a partir da raiz do projeto:
```bash
python -m src.treinar
```
Ao término da execução, as métricas serão exibidas no terminal e os artefatos serão salvos automaticamente nas pastas `modelo/` e `relatorio/`.

### 6.3. Iniciar a Interface Web Interativa
```bash
streamlit run app.py
```
O navegador abrirá localmente (geralmente em `http://localhost:8501`), permitindo inserir textos livres de chamados e visualizar a categoria, a urgência e a distribuição de probabilidades calculadas pela rede.

---

## 7. Avaliação de Desempenho

As matrizes de confusão geradas durante a etapa de avaliação no conjunto de teste ilustram o comportamento do classificador para cada rótulo:

| Classificação de Categoria | Classificação de Urgência |
| :---: | :---: |
| ![Matriz de Confusão - Categoria](relatorio/matriz_categoria.png) | ![Matriz de Confusão - Urgência](relatorio/matriz_urgencia.png) |

---

## 8. Limitações e Trabalhos Futuros

* **Escopo da Base Inicial:** A versão atual (MVP) utiliza um conjunto de dados enxuto para validação do pipeline de ponta a ponta. A expansão do arquivo `dados/tickets.csv` para centenas de exemplos reais tende a melhorar a capacidade de generalização em vocabulários inéditos.
* **Evoluções Planejadas:**
  1. Substituição da representação TF-IDF e camada MLP por *fine-tuning* de modelos pré-treinados baseados em Transformers (como **BERTimbau**).
  2. Integração com base de conhecimento via busca semântica (**RAG**) para sugerir procedimentos de resolução ao técnico.
  3. Aplicação de técnicas de explicabilidade (**LIME** ou **SHAP**) para destacar os termos que mais contribuíram para cada predição.
