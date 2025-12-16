# 📚 ÍNDICE DO PROJETO - Pipeline ABNT

## 🎯 Começe Aqui!

Bem-vindo à Pipeline de Classificação de Normativos ABNT! Este é seu guia para navegar pelo projeto.

---

## 🚀 Para Começar RÁPIDO (5 minutos)

1. **Leia**: `QUICKSTART.md` ⭐ **COMECE AQUI**
2. **Execute**: `test_pipeline.py` para verificar instalação
3. **Explore**: `notebooks/01_pipeline_completa.ipynb`

---

## 📖 Documentação

### Guias Essenciais

| Arquivo | Descrição | Quando Ler |
|---------|-----------|------------|
| **`QUICKSTART.md`** ⭐ | Início rápido em 5 minutos | **PRIMEIRO** |
| **`README.md`** | Documentação completa e detalhada | Depois do quickstart |
| **`ANALISE_MODELOS.md`** | Arquitetura, ordem de execução, decisões de design | Para entender o sistema |

### Arquivos de Configuração

| Arquivo | Descrição |
|---------|-----------|
| `configs/config.yaml` | Configuração central da pipeline |
| `requirements.txt` | Dependências Python |

---

## 💻 Código Fonte

### Módulos Principais (`src/`)

| Arquivo | Descrição | Uso |
|---------|-----------|-----|
| **`pipeline.py`** ⭐ | Pipeline principal | Import principal |
| `ocr_processor.py` | Extração de texto (OCR) | Processar PDFs |
| `preprocessing.py` | Limpeza de texto | Pré-processar dados |
| `model.py` | Modelo BERT | Treinamento/inferência |

### Como Usar Cada Módulo

```python
# Pipeline completa (recomendado)
from pipeline import ABNTPipeline
pipeline = ABNTPipeline()

# Ou módulos individuais
from ocr_processor import PDFOCRProcessor
from preprocessing import TextPreprocessor
from model import BERTClassifier
```

---

## 📓 Notebooks Jupyter

### Ordem Recomendada

1. **`01_pipeline_completa.ipynb`** ⭐
   - Pipeline end-to-end
   - OCR → Treinamento → Inferência
   - Ideal para primeira execução

2. **`02_inferencia_rapida.ipynb`**
   - Uso do modelo já treinado
   - Classificação rápida
   - Ideal para uso diário

---

## 🔧 Scripts Utilitários

| Script | Descrição | Uso |
|--------|-----------|-----|
| `test_pipeline.py` | Testa instalação | `python test_pipeline.py` |
| `exemplo_uso.py` | 4 exemplos práticos | `python exemplo_uso.py` |

---

## 📁 Estrutura de Diretórios

```
abnt_pipeline/
│
├── 📚 DOCUMENTAÇÃO
│   ├── INDEX.md                 ← Você está aqui!
│   ├── QUICKSTART.md            ← Comece aqui!
│   ├── README.md                ← Documentação completa
│   └── ANALISE_MODELOS.md       ← Arquitetura detalhada
│
├── 💻 CÓDIGO
│   ├── src/                     ← Módulos Python
│   │   ├── pipeline.py          ← Pipeline principal
│   │   ├── ocr_processor.py     ← OCR
│   │   ├── preprocessing.py     ← Pré-processamento
│   │   └── model.py             ← Modelo BERT
│   │
│   ├── configs/                 ← Configurações
│   │   └── config.yaml
│   │
│   └── notebooks/               ← Jupyter notebooks
│       ├── 01_pipeline_completa.ipynb
│       └── 02_inferencia_rapida.ipynb
│
├── 📊 DADOS
│   ├── data/
│   │   ├── raw_pdfs/           ← PDFs de entrada
│   │   ├── texts/              ← Textos extraídos
│   │   └── outputs/            ← Resultados
│   │
│   └── 2025_09_18_abnt_norms_dataset.xlsx  ← Dataset
│
├── 🤖 MODELOS
│   └── models/                  ← Modelos treinados
│       └── bert_classifier_final/
│
├── 🔧 UTILITÁRIOS
│   ├── test_pipeline.py         ← Testa instalação
│   ├── exemplo_uso.py           ← Exemplos práticos
│   └── requirements.txt         ← Dependências
│
└── 📝 ARQUIVOS ORIGINAIS (referência)
    ├── Fluxo_OCR_EasyOCR.ipynb
    ├── Fluxo_OCR_EasyOCR_Teste_2.ipynb
    ├── classificacao_ic_requisitos_V1_sem_hiper.ipynb
    └── pipeline.ipynb
```

---

## 🎯 Casos de Uso Comuns

### Caso 1: Primeira Vez Usando o Sistema
```
1. Ler QUICKSTART.md
2. Instalar dependências: pip install -r requirements.txt
3. Testar: python test_pipeline.py
4. Treinar: abrir notebooks/01_pipeline_completa.ipynb
5. Usar: abrir notebooks/02_inferencia_rapida.ipynb
```

### Caso 2: Já Tenho Modelo Treinado
```
1. Abrir notebooks/02_inferencia_rapida.ipynb
2. Classificar seus textos
3. Exportar resultados
```

### Caso 3: Quero Entender Como Funciona
```
1. Ler README.md (visão geral)
2. Ler ANALISE_MODELOS.md (detalhes técnicos)
3. Explorar código em src/
4. Executar exemplo_uso.py
```

### Caso 4: Tenho PDFs para Processar
```
1. Colocar PDFs em data/raw_pdfs/
2. Abrir notebooks/01_pipeline_completa.ipynb
3. Executar células de OCR
4. Continuar com treinamento/inferência
```

### Caso 5: Quero Retreinar com Novos Dados
```
1. Adicionar dados ao dataset Excel/CSV
2. Abrir notebooks/01_pipeline_completa.ipynb
3. Pular etapa de OCR (SKIP_OCR = True)
4. Executar preparação e treinamento
5. Comparar métricas com modelo anterior
```

---

## 🆘 Problemas? Consulte:

### Erros de Instalação
- Verificar: `requirements.txt`
- Testar: `python test_pipeline.py`
- Documentação: Seção "Instalação" no README.md

### Erros de Uso
- Exemplos: `exemplo_uso.py`
- Notebooks: Células com comentários detalhados
- FAQ: Seção no README.md

### Dúvidas Técnicas
- Arquitetura: `ANALISE_MODELOS.md`
- Código: Comentários em `src/*.py`
- Decisões de design: `ANALISE_MODELOS.md`

---

## 📊 Referência Rápida de Comandos

```bash
# Instalação
pip install -r requirements.txt

# Teste
python test_pipeline.py

# Exemplos
python exemplo_uso.py

# Notebooks
jupyter notebook notebooks/01_pipeline_completa.ipynb
jupyter notebook notebooks/02_inferencia_rapida.ipynb

# CLI (após treinar modelo)
python src/pipeline.py --mode inference --text "Seu texto aqui"
```

---

## 🎓 Conceitos Importantes

### 5 Classes de Classificação
1. **Requisito(s)**: Especificações técnicas obrigatórias
2. **Objetivo**: Propósito e escopo da norma
3. **Princípio**: Fundamentos e diretrizes
4. **Significado**: Definições e terminologia
5. **Outros**: Outras seções

Detalhes: Ver "Classes de Classificação" no README.md

### Pipeline em 4 Passos
1. **OCR**: PDF → Texto
2. **Preparação**: Limpeza + Codificação
3. **Treinamento**: BERT → Modelo
4. **Inferência**: Texto → Classificação

Detalhes: Ver ANALISE_MODELOS.md

---

## 💡 Dicas Importantes

1. **GPU Acelera**: Treinamento 10-20x mais rápido
2. **Modelo Único**: Não precisa treinar toda vez
3. **Notebooks**: Melhor para começar
4. **Scripts**: Melhor para produção
5. **Config**: Ajuste `config.yaml` para seu caso

---

## 🔗 Links Rápidos

| O que você precisa | Onde encontrar |
|-------------------|----------------|
| Começar rápido | `QUICKSTART.md` |
| Documentação completa | `README.md` |
| Entender arquitetura | `ANALISE_MODELOS.md` |
| Ver exemplos | `exemplo_uso.py` |
| Treinar modelo | `notebooks/01_pipeline_completa.ipynb` |
| Usar modelo | `notebooks/02_inferencia_rapida.ipynb` |
| Configurar | `configs/config.yaml` |
| Código fonte | `src/pipeline.py` |

---

## ✅ Checklist de Sucesso

- [ ] Li o QUICKSTART.md
- [ ] Instalei as dependências
- [ ] Executei test_pipeline.py com sucesso
- [ ] Entendi as 5 classes de classificação
- [ ] Treinei (ou carreguei) um modelo
- [ ] Classifiquei meu primeiro texto
- [ ] Explorei os notebooks
- [ ] Entendi a estrutura do projeto

---

## 🎉 Próximos Passos

Após completar o checklist:

1. **Experimente** com seus próprios dados
2. **Ajuste** configurações para seu caso
3. **Explore** possibilidades de integração
4. **Contribua** com melhorias

---

## 📞 Suporte

- **Documentação**: Leia os arquivos .md
- **Exemplos**: Execute exemplo_uso.py
- **Notebooks**: Explore os notebooks
- **Código**: Comentários detalhados em src/

---

**🚀 Pronto para começar? Abra o QUICKSTART.md e vamos lá!**