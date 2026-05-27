# 🗳️ Classificador de Fake News Eleitorais

> Projeto acadêmico de Machine Learning para detecção de desinformação no contexto eleitoral brasileiro, utilizando aprendizado supervisionado.

---

# Equipe
- [Tony Cleriston]
- [Gabriel Torres]
- [Vinicius Cerqueira]
- [João Arthur Nascimento]

## 📌 Sumário

- [Objetivo](#objetivo)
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

## 📦 Como o Dataset foi Preparado

### Fonte de Dados

Os dados utilizados neste projeto foram obtidos do dataset Fake.Br no Hugging Face, disponibilizado pela Universidade Federal de Goiás (UFG).

### Composição do Dataset

| Label | Quantidade | Descrição |
|-------|-----------|-----------|
| `True` | 40 | Notícias verificadas como verdadeiras |
| `Fake` | 40 | Notícias consideradas falsas |
| **Total** | **80** | Distribuição balanceada (50%/50%) |

### Estrutura do CSV

```csv
texto,label
"O TSE confirmou que as urnas eletrônicas passaram por auditoria...",True
"Urnas eletrônicas foram hackeadas durante as eleições de 2022...",Fake
```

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
- `max_features = 3000` → considera os 5000 termos mais relevantes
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
Proporção de classificações corretas sobre o total

### Precision (Precisão)
Dos textos classificados como Fake, quantos realmente são Fake
> Alta precision = poucos alarmes falsos

### Recall (Revocação)
Dos textos que são Fake, quantos foram corretamente identificados:
> Alto recall = poucas fake news passam despercebidas

### F1-score
Média harmônica entre Precision e Recall — equilibra os dois:
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```

### Matriz de Confusão

- **VP** (Verdadeiro Positivo): Fake corretamente identificada
- **VN** (Verdadeiro Negativo): True corretamente identificada
- **FP** (Falso Positivo): True classificada como Fake
- **FN** (Falso Negativo): Fake classificada como True

---

**Principais achados:**

- A **Logistic Regression** apresentou o melhor desempenho geral, sendo robusta e interpretável
- O **Naive Bayes** é uma alternativa eficiente, especialmente em datasets maiores de texto
- O **KNN** teve desempenho inferior para texto vetorizado, como esperado para dados de alta dimensionalidade

---

## Como Executar (Preferencialmente uma venv na versão 3.11 - py -3.11 -m venv venv )

### 1. Instalar dependências
```bash
pip install -r requirements.txt
```

### 2. Executar o pipeline completo
```bash
python main.py
```

---

## 👨‍🎓 Informações Acadêmicas

- **Disciplina:** Machine Learning
- **Tema:** Classificação de Fake News com Aprendizado Supervisionado
- **Linguagem:** Python 3