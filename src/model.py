"""
Módulo de treinamento de modelos BERT para classificação de normativos
"""

import os
import json
import torch
import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from pathlib import Path
import logging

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


class BERTClassifier:
    """
    Classificador BERT para categorização de seções de normativos
    """
    
    def __init__(
        self,
        model_name: str = "neuralmind/bert-base-portuguese-cased",
        num_labels: int = 5,
        max_length: int = 128,
        device: Optional[str] = None
    ):
        """
        Inicializa o classificador
        
        Args:
            model_name: Nome do modelo BERT pré-treinado
            num_labels: Número de classes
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
        
        logger.info(f"Dispositivo: {self.device}")
        logger.info(f"Modelo: {model_name}")
        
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
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepara dados para treinamento
        
        Args:
            df: DataFrame com dados
            text_column: Nome da coluna com texto
            label_column: Nome da coluna com labels
            test_size: Proporção do conjunto de validação
            random_state: Seed para reprodutibilidade
            
        Returns:
            Tupla (train_df, val_df)
        """
        logger.info("Preparando dados para treinamento...")
        
        # Verifica colunas necessárias
        if text_column not in df.columns or label_column not in df.columns:
            raise ValueError(f"Colunas necessárias não encontradas: {text_column}, {label_column}")
        
        # Remove amostras com texto vazio
        df_clean = df[df[text_column].str.len() > 0].copy()
        logger.info(f"Amostras válidas: {len(df_clean)}")
        
        # Distribuição de classes
        logger.info("\nDistribuição de classes:")
        label_counts = df_clean[label_column].value_counts()
        for label, count in label_counts.items():
            logger.info(f"  Classe {label}: {count} ({100*count/len(df_clean):.1f}%)")
        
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
        """
        Tokeniza dados de treino e validação
        
        Args:
            train_df: DataFrame de treino
            val_df: DataFrame de validação
            text_column: Nome da coluna com texto
            label_column: Nome da coluna com labels
        """
        logger.info("Tokenizando dados...")
        
        # Tokeniza textos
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
        
        # Cria datasets
        self.train_dataset = BERTDataset(train_encodings, train_df[label_column].tolist())
        self.val_dataset = BERTDataset(val_encodings, val_df[label_column].tolist())
        
        logger.info(f"✓ Dataset de treino: {len(self.train_dataset)} amostras")
        logger.info(f"✓ Dataset de validação: {len(self.val_dataset)} amostras")
    
    def compute_class_weights(
        self,
        train_df: pd.DataFrame,
        label_column: str = 'label_encoded'
    ) -> torch.Tensor:
        """
        Calcula pesos de classe para balanceamento
        
        Args:
            train_df: DataFrame de treino
            label_column: Nome da coluna com labels
            
        Returns:
            Tensor com pesos de classe
        """
        y_train = train_df[label_column].values
        classes = np.unique(y_train)
        
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=classes,
            y=y_train
        )
        
        logger.info("Pesos de classe calculados:")
        for cls, weight in zip(classes, class_weights):
            logger.info(f"  Classe {cls}: {weight:.3f}")
        
        return torch.tensor(class_weights, dtype=torch.float)
    
    def train(
        self,
        output_dir: str,
        batch_size: int = 16,
        learning_rate: float = 2e-5,
        num_epochs: int = 5,
        warmup_steps: int = 100,
        weight_decay: float = 0.01,
        use_class_weights: bool = True,
        early_stopping: bool = True,
        early_stopping_patience: int = 3,
        eval_steps: int = 100,
        save_steps: int = 100,
        save_total_limit: int = 3,
        max_grad_norm: float = 1.0
    ):
        """
        Treina o modelo
        
        Args:
            output_dir: Diretório para salvar o modelo
            batch_size: Tamanho do batch
            learning_rate: Taxa de aprendizado
            num_epochs: Número de épocas
            warmup_steps: Passos de warmup
            weight_decay: Regularização L2
            use_class_weights: Se True, usa pesos de classe
            early_stopping: Se True, usa early stopping
            early_stopping_patience: Paciência do early stopping
            eval_steps: Passos entre avaliações
            save_steps: Passos entre salvamentos
            save_total_limit: Número máximo de checkpoints
            max_grad_norm: Limite para gradient clipping
        """
        logger.info("\n" + "="*60)
        logger.info("INICIANDO TREINAMENTO")
        logger.info("="*60)
        
        # Inicializa modelo
        self.model = BertForSequenceClassification.from_pretrained(
            self.model_name,
            num_labels=self.num_labels
        )
        self.model.to(self.device)
        
        # Configuração de treinamento
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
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
        
        # Trainer (com ou sem pesos de classe)
        if use_class_weights:
            # Calcula pesos
            train_df_labels = pd.DataFrame({
                'label_encoded': [item['labels'].item() for item in self.train_dataset]
            })
            class_weights = self.compute_class_weights(train_df_labels)
            
            # Usa trainer customizado com pesos
            self.trainer = WeightedTrainer(
                model=self.model,
                args=training_args,
                train_dataset=self.train_dataset,
                eval_dataset=self.val_dataset,
                compute_metrics=compute_metrics,
                callbacks=callbacks,
                class_weights=class_weights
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
        
        logger.info("\n" + "="*60)
        logger.info("TREINAMENTO CONCLUÍDO")
        logger.info("="*60)
    
    def evaluate(self) -> Dict:
        """
        Avalia o modelo no conjunto de validação
        
        Returns:
            Dicionário com métricas
        """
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
        """
        Salva modelo e tokenizer
        
        Args:
            save_dir: Diretório para salvar
        """
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"\nSalvando modelo em: {save_dir}")
        self.trainer.save_model(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        
        logger.info("✓ Modelo salvo com sucesso")
    
    def load_model(self, model_dir: str):
        """
        Carrega modelo salvo
        
        Args:
            model_dir: Diretório com o modelo
        """
        logger.info(f"Carregando modelo de: {model_dir}")
        
        self.tokenizer = BertTokenizerFast.from_pretrained(model_dir)
        self.model = BertForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("✓ Modelo carregado com sucesso")
    
    @torch.no_grad()
    def predict(
        self,
        texts: list,
        batch_size: int = 32,
        return_probabilities: bool = False
    ):
        """
        Faz predições em novos textos
        
        Args:
            texts: Lista de textos
            batch_size: Tamanho do batch
            return_probabilities: Se True, retorna probabilidades
            
        Returns:
            Array com predições (labels ou probabilidades)
        """
        if self.model is None:
            raise ValueError("Modelo não foi carregado")
        
        self.model.eval()
        
        all_predictions = []
        all_probabilities = []
        
        # Processa em batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokeniza
            encodings = self.tokenizer(
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.max_length,
                return_tensors='pt'
            )
            
            # Move para device
            encodings = {k: v.to(self.device) for k, v in encodings.items()}
            
            # Predição
            outputs = self.model(**encodings)
            logits = outputs.logits
            
            # Probabilidades
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)
            
            all_predictions.extend(preds)
            all_probabilities.extend(probs)
        
        if return_probabilities:
            return np.array(all_predictions), np.array(all_probabilities)
        
        return np.array(all_predictions)


class BERTDataset(torch.utils.data.Dataset):
    """Dataset para BERT"""
    
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item
    
    def __len__(self):
        return len(self.labels)


class WeightedTrainer(Trainer):
    """Trainer com suporte a pesos de classe"""
    
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss( self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        if self.class_weights is not None:
            loss_fct = torch.nn.CrossEntropyLoss(
                weight=self.class_weights.to(logits.device)
            )
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
        
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss


def compute_metrics(pred):
    """Calcula métricas de avaliação"""
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average='weighted', zero_division=0
    )
    
    return {
        'accuracy': acc,
        'precision': p,
        'recall': r,
        'f1': f1
    }