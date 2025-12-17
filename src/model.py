"""
Módulo de treinamento de modelos BERT para classificação BINÁRIA de requisitos
(Versão otimizada com Label Smoothing e técnicas anti-overfitting)

Classificação: REQUISITO (1) vs NÃO-REQUISITO (0)

Atualizado de acordo com o notebook classificacao_ic_requisitos_1_.ipynb
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple, List
from pathlib import Path
import logging
import re

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# =============================================================================
# HIPERPARÂMETROS ESSENCIAIS
# =============================================================================
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
TRAIN_TEST_SPLIT = 0.2
RANDOM_SEED = 42
DROPOUT_RATE = 0.2

# Configurações do modelo - BINÁRIO (2 classes: requisito vs não-requisito)
NUM_LABELS = 2
MAX_LENGTH = 256
MODEL_NAME = 'neuralmind/bert-base-portuguese-cased'
MIN_TEXT_LENGTH = 20


# =============================================================================
# FUNÇÕES DE LIMPEZA DE TEXTO
# =============================================================================
_URL = re.compile(r'https?://\S+|www\.\S+', flags=re.IGNORECASE)
_SECAO = re.compile(r'(?m)^(\d+(?:\.\d+)*)(?:\s*[-–—:]|\s+)')
_NOTA = re.compile(r'(?i)\bnota\s*\d*\s*de\s*entrada\s*:\s*')
_NUM_ITEM = re.compile(r'(?m)^(?:[\-•\*]|\([a-zA-Z0-9]+\)|[a-zA-Z]\)|\d+\))\s+')
_MULTI_SPACE = re.compile(r'\s{2,}')
STOP_TOKENS = {"—", "–", "-", "•"}


def clean_text(text: str) -> str:
    """Limpa e normaliza texto de normativos."""
    if not isinstance(text, str):
        return ""
    t = text
    t = _URL.sub(" ", t)
    t = _SECAO.sub(" ", t)
    t = _NOTA.sub(" ", t)
    t = _NUM_ITEM.sub(" ", t)
    for tok in STOP_TOKENS:
        t = t.replace(f" {tok} ", " ")
    t = t.replace("\u00A0", " ").replace("\t", " ")
    t = _MULTI_SPACE.sub(" ", t)
    t = re.sub(r"\s*\n\s*", " \n ", t).strip()
    return t


def build_input_row(row: pd.Series) -> str:
    """Constrói texto de entrada a partir de uma linha do DataFrame."""
    term = clean_text(row.get('termo', ''))
    defin = clean_text(row.get('definicao', ''))
    req = clean_text(row.get('requisitos', ''))
    tipo = clean_text(row.get('tipo', ''))
    parts: List[str] = []
    if term:
        parts.append(f"termo: {term}")
    if defin:
        parts.append(f"definicao: {defin}")
    if req:
        parts.append(f"trecho: {req}")
    if tipo:
        parts.append(f"tipo: {tipo}")
    return " \n ".join(parts).strip()


def is_requirement(row: pd.Series) -> int:
    """
    Determina se uma linha é um requisito (classificação binária).
    
    Returns:
        1 se é requisito, 0 caso contrário
    """
    tipo_val = str(row.get('tipo', '')).strip().lower()
    has_req_text = isinstance(row.get('requisitos', None), str) and len(row['requisitos'].strip()) > 0
    markers = {'requisitos', 'deve', 'devem', 'é obrigatório', 'obrigatório', 
               'shall', 'must', 'tem que', 'é requerido', 'requer', 'requerem'}
    keyword_hit = any(k in tipo_val for k in markers)
    return int(tipo_val == 'requisitos' or has_req_text or keyword_hit)


# =============================================================================
# DATASET PARA BERT
# =============================================================================
class BERTDataset(torch.utils.data.Dataset):
    """Dataset para BERT."""
    
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item
    
    def __len__(self):
        return len(self.labels)


# =============================================================================
# WEIGHTED TRAINER COM LABEL SMOOTHING
# =============================================================================
class WeightedTrainer(Trainer):
    """
    Trainer com suporte a pesos de classe.
    """
    
    def __init__(self, *args, class_weights=None, label_smoothing_factor=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.label_smoothing_factor = label_smoothing_factor
        logger.info(f"✅ WeightedTrainer ativo")
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**{k: v for k, v in inputs.items() if k != 'labels'})
        logits = outputs.get("logits")
        
        # Move pesos para o device correto
        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device)
        else:
            weights = None
        
        # CrossEntropyLoss
        loss_fct = torch.nn.CrossEntropyLoss(weight=weights)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        
        return (loss, outputs) if return_outputs else loss


# =============================================================================
# COMPUTE METRICS - DETECTA AUTOMATICAMENTE BINÁRIO OU MULTICLASSE
# =============================================================================
def compute_metrics(pred):
    """
    Calcula métricas de avaliação.
    Detecta automaticamente se é binário ou multiclasse.
    """
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    
    acc = accuracy_score(labels, preds)
    
    # Detecta número de classes únicas nos dados
    unique_labels = np.unique(np.concatenate([labels, preds]))
    num_classes = len(unique_labels)
    
    # Se binário (apenas 2 classes: 0 e 1)
    if num_classes <= 2 and set(unique_labels).issubset({0, 1}):
        p, r, f1, _ = precision_recall_fscore_support(
            labels, preds, average='binary', pos_label=1, zero_division=0
        )
        return {
            'accuracy': acc,
            'precision': p,
            'recall': r,
            'f1': f1
        }
    else:
        # Multiclasse - usa macro
        p, r, f1, _ = precision_recall_fscore_support(
            labels, preds, average='macro', zero_division=0
        )
        return {
            'accuracy': acc,
            'precision': p,
            'recall': r,
            'f1': f1
        }


# =============================================================================
# MONITORAMENTO DE OVERFITTING
# =============================================================================
def monitor_overfitting(trainer):
    """Monitora sinais de overfitting durante o treinamento."""
    if hasattr(trainer.state, 'log_history') and trainer.state.log_history:
        logs = trainer.state.log_history
        train_losses = [log.get('loss', 0) for log in logs if 'loss' in log]
        eval_losses = [log.get('eval_loss', 0) for log in logs if 'eval_loss' in log]

        if len(train_losses) > 1 and len(eval_losses) > 1:
            train_trend = train_losses[-1] - train_losses[-2]
            eval_trend = eval_losses[-1] - eval_losses[-2]

            if train_trend < 0 and eval_trend > 0:
                logger.warning("⚠️  SINAL DE OVERFITTING DETECTADO!")


# =============================================================================
# CLASSIFICADOR BERT
# =============================================================================
class BERTClassifier:
    """
    Classificador BERT para categorização de normativos.
    
    Suporta tanto classificação binária (requisito vs não-requisito)
    quanto multiclasse.
    """
    
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        num_labels: int = NUM_LABELS,
        max_length: int = MAX_LENGTH,
        device: Optional[str] = None
    ):
        """
        Inicializa o classificador.
        
        Args:
            model_name: Nome do modelo BERT pré-treinado
            num_labels: Número de classes (2 para binário, >2 para multiclasse)
            max_length: Comprimento máximo de tokens
            device: Dispositivo ('cuda', 'cpu', ou None para auto-detect)
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.max_length = max_length
        
        # Detecta dispositivo
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        logger.info(f"="*60)
        logger.info(f"CLASSIFICADOR BERT")
        logger.info(f"="*60)
        logger.info(f"Dispositivo: {self.device}")
        logger.info(f"Modelo: {model_name}")
        logger.info(f"Max length: {max_length}")
        logger.info(f"Num labels: {num_labels}")
        if num_labels == 2:
            logger.info(f"Modo: BINÁRIO (0=não-requisito, 1=requisito)")
        else:
            logger.info(f"Modo: MULTICLASSE ({num_labels} classes)")
        
        # Inicializa tokenizer
        self.tokenizer = BertTokenizerFast.from_pretrained(model_name)
        
        # Model será inicializado no treino
        self.model = None
        self.trainer = None
    
    def prepare_data(
        self,
        df: pd.DataFrame,
        text_column: str = 'input_text',
        label_column: str = 'label_encoded',
        test_size: float = TRAIN_TEST_SPLIT,
        random_state: int = RANDOM_SEED
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepara dados para treinamento.
        """
        logger.info("Preparando dados para treinamento...")
        
        # Verifica colunas necessárias
        if text_column not in df.columns or label_column not in df.columns:
            raise ValueError(f"Colunas necessárias não encontradas: {text_column}, {label_column}")
        
        # Remove amostras com texto vazio ou muito curto
        df_clean = df[df[text_column].str.len() >= MIN_TEXT_LENGTH].copy()
        logger.info(f"Amostras válidas (>= {MIN_TEXT_LENGTH} chars): {len(df_clean)}")
        
        # Distribuição de classes
        logger.info("\nDistribuição de classes:")
        label_counts = df_clean[label_column].value_counts().sort_index()
        for label, count in label_counts.items():
            pct = 100*count/len(df_clean)
            if self.num_labels == 2:
                label_name = "REQUISITO" if label == 1 else "NÃO-REQUISITO"
                logger.info(f"  {label} ({label_name}): {count} ({pct:.1f}%)")
            else:
                logger.info(f"  Classe {label}: {count} ({pct:.1f}%)")
        
        # Split train/val
        train_df, val_df = train_test_split(
            df_clean[[text_column, label_column]],
            test_size=test_size,
            stratify=df_clean[label_column],
            random_state=random_state
        )
        
        logger.info(f"\nTreino: {len(train_df)} amostras")
        logger.info(f"Validação: {len(val_df)} amostras")
        
        return train_df, val_df
    
    def tokenize_data(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        text_column: str = 'input_text',
        label_column: str = 'label_encoded'
    ):
        """Tokeniza dados de treino e validação."""
        logger.info("Tokenizando dados...")
        
        train_encodings = self.tokenizer(
            train_df[text_column].tolist(),
            truncation=True,
            padding=True,
            max_length=self.max_length
        )
        
        val_encodings = self.tokenizer(
            val_df[text_column].tolist(),
            truncation=True,
            padding=True,
            max_length=self.max_length
        )
        
        self.train_dataset = BERTDataset(train_encodings, train_df[label_column].tolist())
        self.val_dataset = BERTDataset(val_encodings, val_df[label_column].tolist())
        
        logger.info(f"Dataset de treino: {len(self.train_dataset)} amostras")
        logger.info(f"Dataset de validação: {len(self.val_dataset)} amostras")
    
    def compute_class_weights(
        self,
        train_df: pd.DataFrame,
        label_column: str = 'label_encoded'
    ) -> torch.Tensor:
        """Calcula pesos de classe para balanceamento."""
        y_train = train_df[label_column].values
        
        # Usa as classes presentes nos dados
        classes = np.arange(self.num_labels)
        
        # Verifica quais classes existem nos dados
        unique_in_data = np.unique(y_train)
        
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=unique_in_data,
            y=y_train
        )
        
        # Cria array de pesos para todas as classes
        full_weights = np.ones(self.num_labels)
        for cls, weight in zip(unique_in_data, class_weights):
            full_weights[cls] = weight

        logger.info("Pesos de classe calculados:")
        for cls in range(self.num_labels):
            logger.info(f"  Classe {cls}: {full_weights[cls]:.3f}")

        return torch.tensor(full_weights, dtype=torch.float)

    def train(
        self,
        output_dir: str,
        batch_size: int = BATCH_SIZE,
        learning_rate: float = LEARNING_RATE,
        num_epochs: int = 5,
        warmup_steps: int = 100,
        warmup_ratio: float = 0.1,
        weight_decay: float = 0.01,
        use_class_weights: bool = True,
        early_stopping: bool = True,
        early_stopping_patience: int = 2,
        eval_steps: int = 200,
        save_steps: int = 200,
        save_total_limit: int = 3,
        max_grad_norm: float = 1.0,
        label_smoothing_factor: float = 0.0,
        gradient_accumulation_steps: int = 2,
        fp16: bool = True,
        lr_scheduler_type: str = 'cosine',
        gradient_checkpointing: bool = True,
        **kwargs  # Aceita argumentos extras sem erro
    ):
        """Treina o modelo."""
        logger.info("\n" + "="*70)
        logger.info("INICIANDO TREINAMENTO")
        logger.info("="*70)
        logger.info(f"Batch Size: {batch_size}")
        logger.info(f"Learning Rate: {learning_rate}")
        logger.info(f"Epochs: {num_epochs}")
        logger.info(f"Num Labels: {self.num_labels}")
        logger.info("="*70)
        
        # Inicializa modelo
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        
        # Configura dropout
        if hasattr(self.model, 'classifier') and hasattr(self.model.classifier, 'dropout'):
            self.model.classifier.dropout.p = DROPOUT_RATE
        for layer in self.model.bert.encoder.layer:
            layer.attention.self.dropout.p = DROPOUT_RATE
            layer.attention.output.dropout.p = DROPOUT_RATE
            layer.output.dropout.p = DROPOUT_RATE
        
        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        
        self.model.to(self.device)
        
        # Configuração de treinamento
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            warmup_ratio=warmup_ratio,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            gradient_accumulation_steps=gradient_accumulation_steps,
            fp16=fp16 and self.device == 'cuda',
            lr_scheduler_type=lr_scheduler_type,
            eval_strategy='steps',
            eval_steps=eval_steps,
            save_strategy='steps',
            save_steps=save_steps,
            save_total_limit=save_total_limit,
            load_best_model_at_end=True,
            metric_for_best_model='f1',
            greater_is_better=True,
            logging_dir=os.path.join(output_dir, 'logs'),
            logging_steps=50,
            dataloader_num_workers=2,
            remove_unused_columns=False,
            dataloader_pin_memory=False,
            report_to=[]
        )
        
        # Callbacks
        callbacks = []
        if early_stopping:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=early_stopping_patience,
                    early_stopping_threshold=0.001
                )
            )
        
        # Calcula pesos de classe
        train_labels = np.array([item['labels'].item() for item in self.train_dataset])
        unique_labels = np.unique(train_labels)
        
        if use_class_weights and len(unique_labels) > 1:
            class_weights = self.compute_class_weights(
                pd.DataFrame({'label_encoded': train_labels})
            )
        
            self.trainer = WeightedTrainer(
                model=self.model,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.val_dataset,
                compute_metrics=compute_metrics,
                callbacks=callbacks,
                class_weights=class_weights,
                label_smoothing_factor=label_smoothing_factor
            )
        else:
            self.trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.val_dataset,
                compute_metrics=compute_metrics,
                callbacks=callbacks
            )
        
        # Treina
        logger.info("\nIniciando treinamento...\n")
        self.trainer.train()
        
        # Monitorar overfitting
        monitor_overfitting(self.trainer)
        
        logger.info("\n" + "="*70)
        logger.info("TREINAMENTO CONCLUÍDO")
        logger.info("="*70)
    
    def evaluate(self) -> Dict:
        """Avalia o modelo no conjunto de validação."""
        if self.trainer is None:
            raise ValueError("Modelo não foi treinado ainda")
        
        logger.info("\nAvaliando modelo...")
        metrics = self.trainer.evaluate()
        
        logger.info("\nMétricas de validação:")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
        
        return metrics
    
    def save_model(self, save_dir: str):
        """Salva modelo e tokenizer."""
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"\nSalvando modelo em: {save_dir}")
        self.trainer.save_model(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        
        logger.info("Modelo salvo com sucesso")
    
    def load_model(self, model_dir: str):
        """Carrega modelo salvo."""
        logger.info(f"Carregando modelo de: {model_dir}")
        
        self.tokenizer = BertTokenizerFast.from_pretrained(model_dir)
        self.model = BertForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("Modelo carregado com sucesso")
    
    @torch.no_grad()
    def predict(
        self,
        texts: list,
        batch_size: int = 32,
        return_probabilities: bool = False
    ):
        """Faz predições em novos textos."""
        if self.model is None:
            raise ValueError("Modelo não foi carregado")
        
        self.model.eval()
        
        all_predictions = []
        all_probabilities = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            encodings = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            encodings = {k: v.to(self.device) for k, v in encodings.items()}
            
            outputs = self.model(**encodings)
            logits = outputs.logits
            
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            
            all_predictions.extend(preds)
            all_probabilities.extend(probs)
        
        if return_probabilities:
            return np.array(all_predictions), np.array(all_probabilities)
        
        return np.array(all_predictions)