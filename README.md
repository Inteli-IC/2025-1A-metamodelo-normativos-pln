# 🎯 Pipeline de Classificação de Normativos ABNT

Sistema completo para extração, processamento e classificação automática de seções de normativos técnicos ABNT usando Deep Learning (BERT).

## 📋 Índice

- [Visão Geral](#visão-geral)
- [Funcionalidades](#funcionalidades)
- [Instalação](#instalação)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Uso Rápido](#uso-rápido)
- [Guia Detalhado](#guia-detalhado)
- [Classes de Classificação](#classes-de-classificação)
- [Configuração](#configuração)
- [FAQ](#faq)

---

## 🎯 Visão Geral

Esta pipeline automatiza o processo de classificação de seções de normativos técnicos ABNT em 2 categorias principais:

- **Requisito(s)**: Especificações técnicas obrigatórias
- **Não requisito**: Que podem se encaixar nas seguintes categorias
  - **Objetivo**: Propósito e escopo da norma
  - **Princípio**: Fundamentos e diretrizes gerais
  - **Significado**: Definições e terminologia
  - **Outros**: Outras seções do normativo

### Arquitetura

```
PDFs → OCR (EasyOCR) → Pré-processamento → BERT Classifier → Classificação
```

---

## ✨ Funcionalidades

### 1. 📄 Extração de Texto (OCR)
- Extração de texto de PDFs usando **EasyOCR**
- Suporte a PDFs nativos e escaneados
- Fallback inteligente entre PyMuPDF e OCR
- Processamento em lote com GPU

### 2. 🔧 Pré-processamento
- Limpeza de texto (URLs, numerações, notas)
- Normalização de espaços
- Validação de comprimento mínimo
- Codificação de labels

### 3. 🚀 Treinamento
- Modelo **BERT** em português (neuralmind/bert-base-portuguese-cased)
- Balanceamento de classes automático
- Early stopping
- Métricas completas (Accuracy, Precision, Recall, F1)

### 4. 🔮 Inferência
- Classificação rápida em lote
- Suporte a GPU/CPU
- API simples e intuitiva

---

## 📦 Instalação

### Requisitos
- Python 3.8+
- CUDA (opcional, para GPU)

### Passo a Passo

```bash
# 1. Clone ou baixe o projeto
cd 2025-1A-metamodelo-normativos-pln

# 2. Instale dependências
pip install -r requirements.txt

# 3. (Opcional) Para usar GPU com EasyOCR
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### requirements.txt
```
transformers>=4.30.0
torch>=2.0.0
pandas>=1.5.0
numpy>=1.24.0
scikit-learn>=1.2.0
pymupdf>=1.22.0
easyocr>=1.7.0
pillow>=9.5.0
openpyxl>=3.1.0
pyyaml>=6.0
matplotlib>=3.7.0
seaborn>=0.12.0
```

---

## 📁 Estrutura do Projeto

```
2025-1A-metamodelo-normativos-pln/
│
├── src/                          # Código fonte
│   ├── ocr_processor.py         # Módulo de OCR
│   ├── preprocessing.py         # Pré-processamento de texto
│   ├── model.py                 # Modelo BERT
│   └── pipeline.py              # Pipeline principal
│
├── configs/                      # Configurações
│   └── config.yaml              # Arquivo de configuração
│
├── notebooks/                    # Notebooks Jupyter
│   ├── 01_pipeline_completa.ipynb
│   └── 02_inferencia_rapida.ipynb
│
├── data/                         # Dados
│   ├── raw_pdfs/                # PDFs de entrada
│   ├── texts/                   # Textos extraídos
│   └── outputs/                 # Resultados
│
├── models/                       # Modelos treinados
│   └── bert_classifier_final/   # Modelo final
│
├── README.md                     # Este arquivo
└── requirements.txt              # Dependências
```

---

## ⚡ Uso Rápido

### Opção 1: Notebooks Jupyter (Recomendado)

```bash
jupyter notebook notebooks/01_pipeline_completa.ipynb
```

### Opção 2: Linha de Comando

#### Treinar Modelo
```bash
python src/pipeline.py --mode train \
    --dataset data/2025_09_18_abnt_norms_dataset.csv
```

#### Classificar Texto
```bash
python src/pipeline.py --mode inference \
    --text "Os materiais devem atender aos requisitos mínimos de resistência."
```

### Opção 3: Python Script

```python
from src.pipeline import ABNTPipeline

# Inicializar
pipeline = ABNTPipeline()

# Classificar
texto = "Esta norma estabelece requisitos mínimos de segurança."
resultado = pipeline.step4_inference([texto])

print(f"Classificação: {resultado[0]}")
# Saída: Classificação: Requisito(s)
```

---

## 📖 Guia Detalhado

### 1️⃣ Extração de Texto (OCR)

#### Via Notebook
```python
from src.pipeline import ABNTPipeline

pipeline = ABNTPipeline()
results = pipeline.step1_extract_text_from_pdfs(
    input_dir="data/raw_pdfs",
    output_dir="data/texts",
    use_gpu=True
)
```

#### Via CLI
```bash
python src/ocr_processor.py \
    --input data/raw_pdfs \
    --output data/texts \
    --gpu
```

#### Características:
- Processa PDFs em lote
- Salva textos em arquivos .txt
- Suporte a GPU para OCR mais rápido
- Logs detalhados de progresso

---

### 2️⃣ Preparação dos Dados

```python
# Carregar e preparar dataset
df = pipeline.step2_prepare_training_data(
    dataset_path="data/2025_09_18_abnt_norms_dataset.xlsx",
    text_column='section_content',
    label_column='classification'
)

print(df.head())
```

#### O que acontece:
1. Limpeza de texto (URLs, numerações, notas)
2. Validação de comprimento mínimo
3. Codificação de labels (texto → número)
4. Balanceamento de classes

---

### 3️⃣ Treinamento do Modelo

```python
metrics = pipeline.step3_train_classifier(
    df,
    num_epochs=5,
    batch_size=16,
    learning_rate=2e-5,
    use_class_weights=True,
    early_stopping=True
)

print(f"F1-Score: {metrics['eval_f1']:.4f}")
```

#### Configurações Recomendadas:

| Parâmetro | Valor Padrão | Descrição |
|-----------|--------------|-----------|
| `num_epochs` | 5 | Número de épocas de treinamento |
| `batch_size` | 16 | Tamanho do batch (aumentar se tiver GPU grande) |
| `learning_rate` | 2e-5 | Taxa de aprendizado |
| `use_class_weights` | True | Balanceia classes desbalanceadas |
| `early_stopping` | True | Para se não houver melhora |
| `early_stopping_patience` | 3 | Épocas sem melhora antes de parar |

#### Tempo Estimado:
- GPU: ~5-10 minutos (para ~70k amostras)
- CPU: ~30-60 minutos

---

### 4️⃣ Inferência

#### Classificar Textos Individuais
```python
textos = [
    "Os materiais devem atender aos requisitos mínimos de resistência.",
    "Esta norma tem como objetivo estabelecer diretrizes de qualidade.",
    "Define-se como conformidade o atendimento aos requisitos."
]

classificacoes = pipeline.step4_inference(textos)

for texto, classe in zip(textos, classificacoes):
    print(f"{texto}\n→ {classe}\n")
```

#### Classificar Arquivo CSV
```python
import pandas as pd

# Carregar dados
df = pd.read_csv("meus_dados.csv")

# Classificar
df['classificacao'] = pipeline.step4_inference(df['texto'].tolist())

# Salvar
df.to_csv("dados_classificados.csv", index=False)
```

---

## 🏷️ Classes de Classificação

### Requisito(s)
**Descrição**: Especificações técnicas obrigatórias, normas de conformidade

**Exemplos**:
- "Os materiais devem apresentar resistência mínima de 500 MPa"
- "É obrigatório realizar testes conforme ABNT NBR 9001"
- "A espessura deve ser no mínimo 5mm"

### Objetivo
**Descrição**: Propósito, escopo e aplicabilidade da norma

**Exemplos**:
- "Esta norma tem como objetivo estabelecer diretrizes..."
- "O escopo deste documento abrange..."
- "Esta norma aplica-se a sistemas de gestão de qualidade"

### Princípio
**Descrição**: Fundamentos, bases teóricas e diretrizes gerais

**Exemplos**:
- "Baseia-se nos princípios de melhoria contínua"
- "Os fundamentos desta norma são..."
- "Esta norma é fundamentada na abordagem de processos"

### Significado
**Descrição**: Definições, terminologia e vocabulário técnico

**Exemplos**:
- "Define-se como conformidade o atendimento aos requisitos"
- "Para os efeitos deste documento, aplicam-se os termos..."
- "Gestão da qualidade: atividades coordenadas para dirigir..."

### Outros
**Descrição**: Seções que não se encaixam nas categorias acima

**Exemplos**:
- Prefácios
- Agradecimentos
- Informações complementares

---

## ⚙️ Configuração

### Arquivo config.yaml

```yaml
# Diretórios
directories:
  data_dir: "data"
  raw_pdfs: "data/raw_pdfs"
  texts: "data/texts"
  models: "models"

# OCR
ocr:
  dpi: 300
  languages: ['pt']
  gpu: true

# Modelo BERT
model:
  name: "neuralmind/bert-base-portuguese-cased"
  max_length: 128
  num_labels: 5

# Treinamento
training:
  batch_size: 16
  learning_rate: 2.0e-5
  epochs: 5
  use_class_weights: true
  early_stopping: true
```

### Ajustando para seu caso:

#### Poucos dados (< 10k amostras)
```yaml
training:
  batch_size: 8
  epochs: 10
  early_stopping_patience: 5
```

#### GPU limitada
```yaml
training:
  batch_size: 8
  gradient_accumulation_steps: 4
ocr:
  gpu: false
```

#### Priorizar velocidade
```yaml
model:
  max_length: 64
training:
  epochs: 3
  eval_steps: 200
```

---

## 🔧 API Reference

### ABNTPipeline

#### Métodos Principais

```python
pipeline = ABNTPipeline(config_path="configs/config.yaml")
```

##### step1_extract_text_from_pdfs()
```python
results = pipeline.step1_extract_text_from_pdfs(
    input_dir="data/raw_pdfs",
    output_dir="data/texts",
    use_gpu=True
)
# Retorna: Dict[str, str] - {nome_pdf: caminho_txt}
```

##### step2_prepare_training_data()
```python
df = pipeline.step2_prepare_training_data(
    dataset_path="data.xlsx",
    text_column='section_content',
    label_column='classification'
)
# Retorna: pd.DataFrame com colunas preparadas
```

##### step3_train_classifier()
```python
metrics = pipeline.step3_train_classifier(
    df,
    num_epochs=5,
    batch_size=16,
    learning_rate=2e-5
)
# Retorna: Dict com métricas de avaliação
```

##### step4_inference()
```python
predictions = pipeline.step4_inference(
    texts=["texto1", "texto2"],
    model_dir="models/bert_classifier_final",
    return_labels=True
)
# Retorna: List[str] - labels classificados
```

---

## 💡 Dicas e Boas Práticas

### Performance

1. **Use GPU**: Acelera treinamento 10-20x
   ```python
   # Verificar se GPU está disponível
   import torch
   print(torch.cuda.is_available())
   ```

2. **Batch Size**: Aumente se tiver memória GPU
   ```yaml
   training:
     batch_size: 32  # Se tiver GPU grande (16GB+)
   ```

3. **Cache de OCR**: Textos já extraídos não precisam ser reprocessados

### Qualidade do Modelo

1. **Dados Balanceados**: Use `use_class_weights=True`
2. **Early Stopping**: Evita overfitting
3. **Validação Cruzada**: Para datasets pequenos

### Debugging

```python
# Ativar logs detalhados
import logging
logging.basicConfig(level=logging.DEBUG)

# Ver primeira predição em detalhe
texto = "Exemplo de texto"
pred, probs = pipeline.classifier.predict([texto], return_probabilities=True)
print(f"Predição: {pred[0]}")
print(f"Probabilidades: {probs[0]}")
```

---

## ❓ FAQ

### Posso treinar com meus próprios dados?
Sim! Basta ter um CSV/Excel com colunas:
- Uma coluna com o texto
- Uma coluna com a classificação (use as 5 classes ou crie suas próprias)

### O modelo funciona para outros domínios?
Sim, mas você precisará retreinar com dados do seu domínio. O pré-processamento pode precisar de ajustes.

### Como melhorar a acurácia?
1. Adicione mais dados de treinamento
2. Balance as classes
3. Ajuste hiperparâmetros
4. Use data augmentation

### Quanto tempo demora o treinamento?
- GPU: 5-10 minutos para ~70k amostras
- CPU: 30-60 minutos

### Posso usar modelos maiores?
Sim! Mude o `model_name` no config:
```yaml
model:
  name: "neuralmind/bert-large-portuguese-cased"
```

### Como exportar o modelo para produção?
O modelo já é salvo em formato HuggingFace, compatível com:
- FastAPI
- Flask
- TensorFlow Serving
- ONNX

---

## 📊 Resultados Esperados

Com o dataset ABNT fornecido (~73k amostras), espera-se:

| Métrica | Valor Esperado |
|---------|----------------|
| Accuracy | 85-90% |
| F1-Score | 83-88% |
| Precisão | 84-89% |
| Recall | 82-87% |

### Por Classe:
- **Outros**: ~88% (classe majoritária)
- **Requisito(s)**: ~85%
- **Objetivo**: ~80%
- **Princípio**: ~75%
- **Significado**: ~78%

---

## 🤝 Contribuindo

Sugestões e melhorias são bem-vindas!

---

## 📝 Licença

Este projeto foi desenvolvido para fins acadêmicos (Iniciação Científica - IC).

---

## 📧 Suporte

Para dúvidas ou problemas, consulte:
1. Esta documentação
2. Notebooks de exemplo
3. Comentários no código fonte

---

## 🎓 Citação

Se usar este projeto em sua pesquisa, considere citar:

```
Pipeline de Classificação de Normativos ABNT usando BERT
Iniciação Científica - PLN e IA para Modelagem e Análise de Normativos
2025
```

---

**Desenvolvido com ❤️ para facilitar o trabalho com normativos técnicos!**