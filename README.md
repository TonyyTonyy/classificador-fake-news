# 🗳️ Classificador de Fake News Eleitorais

> Projeto acadêmico de Machine Learning para detecção de desinformação no contexto eleitoral brasileiro, utilizando aprendizado supervisionado.

---

## 📌 Sumário

- [Objetivo](#objetivo)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Como o Dataset foi Preparado](#como-o-dataset-foi-preparado)
- [Pré-processamento](#pré-processamento)
- [Algoritmos Avaliados](#algoritmos-avaliados)
- [Algoritmo Selecionado](#algoritmo-selecionado)
- [Treinamento](#treinamento)
- [Métricas Analisadas](#métricas-analisadas)
- [Conclusão](#conclusão)
- [Como Executar](#como-executar)
- [Tecnologias Utilizadas](#tecnologias-utilizadas)

---

## 🎯 Objetivo

Desenvolver um classificador automático de fake news focado no contexto eleitoral brasileiro, capaz de distinguir entre notícias **verdadeiras** (`True`) e **falsas** (`Fake`) com base no conteúdo textual, utilizando técnicas de Processamento de Linguagem Natural (PLN) e algoritmos de aprendizado supervisionado.

---

## 📁 Estrutura do Projeto

```
fake_news_classifier/
│
├── data/
│   └── dataset_fakenews.csv        # Dataset com textos e labels
│
├── models/
│   ├── melhor_modelo.pkl           # Modelo treinado (serializado)
│   └── vetorizador.pkl             # TF-IDF vetorizador (serializado)
│
├── results/
│   ├── comparacao_modelos.png      # Gráfico comparativo de métricas
│   ├── matriz_naive_bayes.png      # Matriz de confusão - Naive Bayes
│   ├── matriz_logistic_regression.png
│   ├── matriz_knn.png
│   └── resultados_modelos.csv      # Tabela de métricas por modelo
│
├── src/
│   ├── preparar_dataset.py         # Construção e exportação do dataset
│   ├── preprocessamento.py         # Limpeza e vetorização de texto
│   ├── treinar_modelo.py           # Treinamento e avaliação dos modelos
│   └── classificar.py              # Classificação de novas frases
│
├── main.py                         # Pipeline completo (executa tudo)
├── requirements.txt                # Dependências do projeto
└── README.md                       # Este arquivo
```

---

## 📦 Como o Dataset foi Preparado

### Fonte de Dados

O dataset foi construído com base em padrões de verificação de fatos do repositório **[FactCheckExplorer](https://toolbox.google.com/factcheck/explorer)** do Google, que agrega checagens realizadas por agências verificadoras como Agência Lupa, Aos Fatos, Estadão Verifica e AFP Checamos.

### Palavras-chave Utilizadas

A coleta considera o domínio eleitoral brasileiro, com foco nas seguintes palavras-chave:

| Keyword | Contexto |
|---------|----------|
| `eleição` | Processo eleitoral geral |
| `Bolsonaro` | Candidato à reeleição em 2022 |
| `Lula` | Candidato vencedor em 2022 |
| `PT` | Partido dos Trabalhadores |
| `campanha` | Campanha eleitoral |
| `urna` | Sistema de votação eletrônica |
| `voto` | Ato de votar |
| `fraude` | Alegações de irregularidades |

### Composição do Dataset

| Label | Quantidade | Descrição |
|-------|-----------|-----------|
| `True` | 40 | Notícias verificadas como verdadeiras |
| `Fake` | 40 | Fake news identificadas por fact-checkers |
| **Total** | **80** | Distribuição balanceada (50%/50%) |

### Estrutura do CSV

```csv
texto,label
"O TSE confirmou que as urnas eletrônicas passaram por auditoria...",True
"Urnas eletrônicas foram hackeadas durante as eleições de 2022...",Fake
```

> **Nota Acadêmica:** O FactCheckExplorer não possui API pública aberta. Em ambiente real, a coleta pode ser feita via exportação manual da plataforma, ou substituída por datasets públicos como [FakeBr Corpus](https://github.com/roneysco/Fake.Br-Corpus) ou [FakeNewsCorpus-BR](https://github.com/thiagosouza28/fakenewscorpusbr).

---

## 🔧 Pré-processamento

O texto bruto passa por um pipeline de limpeza antes de ser vetorizado:

```
Texto original
     ↓
Conversão para minúsculas
     ↓
Remoção de URLs e caracteres especiais
     ↓
Remoção de stopwords em português
     ↓
Texto limpo
     ↓
Vetorização TF-IDF (unigramas + bigramas)
     ↓
Matriz numérica (entrada do modelo)
```

### TF-IDF (Term Frequency–Inverse Document Frequency)

Converte os textos em vetores numéricos, dando maior peso a termos que são frequentes em um documento mas raros no corpus geral — o que os torna mais discriminativos.

**Configuração utilizada:**
- `max_features = 5000` → considera os 5000 termos mais relevantes
- `ngram_range = (1, 2)` → unigramas e bigramas (ex: "fraude" e "fraude eleitoral")
- `sublinear_tf = True` → aplica log na frequência para suavizar termos muito frequentes

---

## 🤖 Algoritmos Avaliados

Foram treinados e comparados três algoritmos clássicos de classificação de texto:

### 1. Naive Bayes Multinomial
- Baseado no Teorema de Bayes com assumção de independência entre features
- Muito eficiente e rápido para dados textuais
- Funciona bem mesmo com datasets pequenos

### 2. Logistic Regression
- Modelo linear que usa a função sigmoide para estimar probabilidades
- Regularização L2 para evitar overfitting
- Excelente desempenho geral em classificação de texto

### 3. KNN (K-Nearest Neighbors)
- Classifica um novo ponto com base nos `k` vizinhos mais próximos
- Não-paramétrico: não assume distribuição dos dados
- Mais intuitivo, mas mais lento e sensível à escala das features

---

## 🏆 Algoritmo Selecionado

O algoritmo selecionado foi **Logistic Regression**, por apresentar o melhor equilíbrio entre:
- Alta acurácia
- Melhor F1-score na classe Fake
- Capacidade de retornar probabilidades (confiança da predição)
- Robustez com dados textuais vetorizados por TF-IDF

> A seleção é feita automaticamente pelo script com base no **F1-score** — métrica que equilibra Precision e Recall, sendo mais adequada para problemas de classificação binária onde ambas as classes importam.

---

## 🏋️ Treinamento

O treinamento segue o seguinte fluxo:

```
Dataset CSV
    ↓
Pré-processamento (limpeza + TF-IDF)
    ↓
Divisão: 80% treino / 20% teste (estratificada)
    ↓
Treinamento dos 3 modelos
    ↓
Avaliação no conjunto de teste
    ↓
Seleção pelo F1-score
    ↓
Salvamento do melhor modelo (.pkl)
```

**Divisão estratificada** garante que ambas as classes (True e Fake) estejam representadas proporcionalmente nos conjuntos de treino e teste.

---

## 📊 Métricas Analisadas

### Accuracy (Acurácia)
Proporção de classificações corretas sobre o total:
```
Accuracy = (VP + VN) / Total
```

### Precision (Precisão)
Dos textos classificados como Fake, quantos realmente são Fake:
```
Precision = VP / (VP + FP)
```
> Alta precision = poucos alarmes falsos

### Recall (Revocação)
Dos textos que são Fake, quantos foram corretamente identificados:
```
Recall = VP / (VP + FN)
```
> Alto recall = poucas fake news passam despercebidas

### F1-score
Média harmônica entre Precision e Recall — equilibra os dois:
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

### Matriz de Confusão

|  | Previsto Fake | Previsto True |
|--|:---:|:---:|
| **Real Fake** | VP ✅ | FN ❌ |
| **Real True** | FP ❌ | VN ✅ |

- **VP** (Verdadeiro Positivo): Fake corretamente identificada
- **VN** (Verdadeiro Negativo): True corretamente identificada
- **FP** (Falso Positivo): True classificada como Fake
- **FN** (Falso Negativo): Fake classificada como True

---

## 💡 Conclusão

O projeto demonstra que algoritmos clássicos de Machine Learning, combinados com vetorização TF-IDF, são capazes de classificar fake news com boa performance mesmo em datasets relativamente pequenos.

**Principais achados:**

- A **Logistic Regression** apresentou o melhor desempenho geral, sendo robusta e interpretável
- O **Naive Bayes** é uma alternativa eficiente, especialmente em datasets maiores de texto
- O **KNN** teve desempenho inferior para texto vetorizado, como esperado para dados de alta dimensionalidade
- A vetorização com **bigramas** melhorou a captura de expressões compostas como "fraude eleitoral" e "urna eletrônica"

**Limitações e trabalhos futuros:**
- Ampliar o dataset com coleta automatizada via APIs de fact-checking
- Experimentar modelos de linguagem como BERT em português (BERTimbau)
- Adicionar features como presença de fontes citadas, uso de linguagem sensacionalista e data de publicação

---

## ▶️ Como Executar

### 1. Clonar o repositório
```bash
git clone https://github.com/seu-usuario/fake_news_classifier.git
cd fake_news_classifier
```

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```

### 3. Executar o pipeline completo
```bash
python main.py
```

### 4. Classificar uma frase nova (interativo)
```bash
python src/classificar.py
```

### 5. Classificar via linha de comando
```bash
python src/classificar.py --frase "Urnas foram hackeadas durante a apuração"
```

### Executar scripts individualmente
```bash
# Só preparar o dataset
python src/preparar_dataset.py

# Só treinar os modelos (requer dataset já gerado)
python src/treinar_modelo.py
```

---

## 🛠️ Tecnologias Utilizadas

| Biblioteca | Versão | Uso |
|-----------|--------|-----|
| Python | 3.8+ | Linguagem principal |
| pandas | ≥1.5 | Manipulação do dataset |
| numpy | ≥1.23 | Operações numéricas |
| scikit-learn | ≥1.2 | Modelos ML e métricas |
| matplotlib | ≥3.6 | Visualizações |
| seaborn | ≥0.12 | Heatmap da matriz de confusão |

---

## 👨‍🎓 Informações Acadêmicas

- **Disciplina:** Inteligência Artificial / Machine Learning
- **Tema:** Classificação de Fake News com Aprendizado Supervisionado
- **Dataset:** Baseado em checagens do FactCheckExplorer (contexto eleitoral BR 2022)
- **Linguagem:** Python 3