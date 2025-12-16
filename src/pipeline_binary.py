"""
Pipeline ABNT - 5 Modelos Binários Independentes

Implementação fiel aos notebooks originais do usuário.
Cada classe tem seu próprio modelo binário BERT especializado.

Modelos:
1. bert_requisitos: Detecta se é "Requisito(s)" (Sim/Não)
2. bert_objetivos: Detecta se é "Objetivo" (Sim/Não)
3. bert_principios: Detecta se é "Princípio" (Sim/Não)
4. bert_significados: Detecta se é "Significado" (Sim/Não)
5. bert_outros: Detecta se é "Outros" (Sim/Não)
"""

import os
import re
import yaml
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    BertTokenizerFast,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ABNTPipeline:
    """
    Pipeline com 5 Modelos Binários Independentes
    
    Arquitetura fiel aos notebooks originais:
    - Cada classe tem seu próprio modelo BERT
    - Treinamento independente
    - Inferência por votação/confiança
    """
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        logger.info("="*60)
        logger.info("PIPELINE ABNT - 5 MODELOS BINÁRIOS INDEPENDENTES")
        logger.info("="*60)
        
        # Diretórios
        self.data_dir = self.config['directories']['data_dir']
        self.models_dir = self.config['directories']['models']
        
        # Criar diretórios
        for dir_path in self.config['directories'].values():
            Path(dir_path).mkdir(parents=True, exist_ok=True)
        
        # Classes e seus modelos
        self.classes = {
            'Requisito(s)': {
                'label_col': 'label_req',
                'model_name': 'bert_requisitos',
                'model': None,
                'tokenizer': None
            },
            'Objetivo': {
                'label_col': 'label_obj',
                'model_name': 'bert_objetivos',
                'model': None,
                'tokenizer': None
            },
            'Princípio': {
                'label_col': 'label_pri',
                'model_name': 'bert_principios',
                'model': None,
                'tokenizer': None
            },
            'Significado': {
                'label_col': 'label_sig',
                'model_name': 'bert_significados',
                'model': None,
                'tokenizer': None
            },
            'Outros': {
                'label_col': 'label_out',
                'model_name': 'bert_outros',
                'model': None,
                'tokenizer': None
            }
        }
        
        # Configurações
        self.model_config = self.config['model']
        self.training_config = self.config['training']
        
        # Device
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        logger.info(f"Device: {self.device}")
    
    def prepare_dataset(self, dataset_path: str) -> pd.DataFrame:
        """
        Prepara dataset criando labels binários para cada classe
        
        Seguindo lógica dos notebooks originais:
        - Carrega dataset
        - Limpa texto
        - Cria label_req, label_obj, label_pri, label_sig, label_out
        """
        logger.info("\n" + "="*60)
        logger.info("PREPARAÇÃO DO DATASET")
        logger.info("="*60)
        
        # Carregar
        if dataset_path.endswith('.xlsx'):
            df = pd.read_excel(dataset_path)
        else:
            df = pd.read_csv(dataset_path)
        
        logger.info(f"Dataset carregado: {len(df)} amostras")
        
        # Lowercase nas colunas
        df.columns = [c.strip().lower() for c in df.columns]
        
        # Pré-processamento de texto (seguindo notebooks originais)
        logger.info("Aplicando pré-processamento...")
        df['input_text'] = df['section_content'].fillna('').apply(self._clean_text)
        
        # Filtrar textos muito curtos
        min_length = self.config['preprocessing']['min_text_length']
        df = df[df['input_text'].str.len() >= min_length].copy()
        logger.info(f"Após filtro de comprimento: {len(df)} amostras")
        
        # Criar labels binários para cada classe
        logger.info("\nCriando labels binários...")
        for class_name, class_info in self.classes.items():
            label_col = class_info['label_col']
            df[label_col] = (df['classification'] == class_name).astype(int)
            
            positivos = df[label_col].sum()
            logger.info(f"  {class_name:15} → {label_col}: {positivos:6} positivos ({100*positivos/len(df):.1f}%)")
        
        logger.info(f"\n✓ Dataset preparado: {len(df)} amostras totais")
        return df
    
    def prepare_dataset_from_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepara dataset binário a partir de um DataFrame já carregado.
        Versão equivalente ao prepare_dataset(path), mas sem I/O.
        """
        logger.info("\n" + "="*60)
        logger.info("PREPARAÇÃO DO DATASET (FROM DF)")
        logger.info("="*60)
    
        df = df.copy()
    
        # Padronizar colunas
        df.columns = [c.strip().lower() for c in df.columns]
    
        # Texto de entrada
        logger.info("Aplicando pré-processamento...")
        df['input_text'] = df['section_content'].fillna('').apply(self._clean_text)
    
        # Filtrar textos muito curtos
        min_length = self.config['preprocessing']['min_text_length']
        df = df[df['input_text'].str.len() >= min_length].copy()
        logger.info(f"Amostras após filtro: {len(df)}")
    
        # Criar labels binários
        logger.info("\nCriando labels binários...")
        for class_name, class_info in self.classes.items():
            label_col = class_info['label_col']
            df[label_col] = (df['classification'] == class_name).astype(int)
    
            positivos = df[label_col].sum()
            logger.info(
                f"  {class_name:15} → {label_col}: "
                f"{positivos} positivos ({100*positivos/len(df):.1f}%)"
            )
    
        logger.info("✓ Dataset binário preparado com sucesso")
        return df

    
    def _clean_text(self, text: str) -> str:
        """
        Limpeza de texto seguindo notebooks originais
        """
        if not isinstance(text, str) or not text:
            return ""
        
        # Remover URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text, flags=re.IGNORECASE)
        
        # Remover numeração de seções
        text = re.sub(r'(?m)^(\d+(?:\.\d+)*)(?:\s*[-–—:]|\s+)', '', text)
        
        # Remover notas
        text = re.sub(r'(?i)\bnota\s*\d*\s*de\s*entrada\s*:\s*', '', text)
        
        # Remover itens numerados/bullet points
        text = re.sub(r'(?m)^(?:[-•*]|\([a-zA-Z0-9]+\)|[a-zA-Z]\)|\d+\))\s+', '', text)
        
        # Normalizar espaços
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def train_binary_model(
        self,
        df: pd.DataFrame,
        class_name: str,
        force_retrain: bool = False
    ) -> Dict:
        """
        Treina um modelo binário para uma classe específica
        
        Seguindo exatamente a estrutura dos notebooks originais:
        - Split 80/20
        - Class weights
        - Early stopping
        - Salva em models/{model_name}/final/
        """
        class_info = self.classes[class_name]
        label_col = class_info['label_col']
        model_name = class_info['model_name']
        
        logger.info("\n" + "="*60)
        logger.info(f"TREINANDO MODELO: {model_name.upper()}")
        logger.info(f"Classe alvo: {class_name}")
        logger.info("="*60)
        
        # Verificar se já existe
        save_dir = os.path.join(self.models_dir, model_name, 'final')
        if os.path.exists(save_dir) and not force_retrain:
            logger.info(f"✓ Modelo já existe em {save_dir}")
            logger.info("  Use force_retrain=True para retreinar")
            return {}
        
        # Preparar dados
        X = df['input_text'].tolist()
        y = df[label_col].tolist()
        
        # Estatísticas
        positivos = sum(y)
        negativos = len(y) - positivos
        logger.info(f"\nDistribuição:")
        logger.info(f"  Positivos (É {class_name}): {positivos} ({100*positivos/len(y):.1f}%)")
        logger.info(f"  Negativos (NÃO é {class_name}): {negativos} ({100*negativos/len(y):.1f}%)")
        
        # Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y,
            test_size=self.training_config['test_size'],
            stratify=y,
            random_state=self.training_config['random_state']
        )
        
        logger.info(f"\nTreino: {len(X_train)} | Validação: {len(X_val)}")
        
        # Tokenizer
        tokenizer = BertTokenizerFast.from_pretrained(self.model_config['name'])
        
        # Tokenização
        train_encodings = tokenizer(
            X_train,
            truncation=True,
            padding=True,
            max_length=self.model_config['max_length']
        )
        
        val_encodings = tokenizer(
            X_val,
            truncation=True,
            padding=True,
            max_length=self.model_config['max_length']
        )
        
        # Datasets
        train_dataset = self._create_dataset(train_encodings, y_train)
        val_dataset = self._create_dataset(val_encodings, y_val)
        
        # Modelo (BINÁRIO: num_labels=2)
        model = BertForSequenceClassification.from_pretrained(
            self.model_config['name'],
            num_labels=2  # Binário: Sim/Não
        )
        model.to(self.device)
        
        # Class weights (seguindo notebooks originais)
        if self.training_config['use_class_weights']:
            class_weights = compute_class_weight(
                class_weight='balanced',
                classes=np.array([0, 1]),
                y=np.array(y_train)
            )
            class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
            logger.info(f"Class weights: {class_weights}")
        else:
            class_weights_tensor = None
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=save_dir,
            num_train_epochs=self.training_config['epochs'],
            per_device_train_batch_size=self.training_config['batch_size'],
            per_device_eval_batch_size=self.training_config['batch_size'],
            learning_rate=self.training_config['learning_rate'],
            warmup_steps=self.training_config['warmup_steps'],
            weight_decay=self.training_config['weight_decay'],
            max_grad_norm=self.training_config['max_grad_norm'],
            eval_strategy='steps',
            eval_steps=self.training_config['eval_steps'],
            save_strategy='steps',
            save_steps=self.training_config['save_steps'],
            save_total_limit=self.training_config['save_total_limit'],
            load_best_model_at_end=True,
            metric_for_best_model='f1',
            greater_is_better=True,
            logging_steps=50,
            report_to=[]
        )
        
        # Callbacks
        callbacks = []
        if self.training_config['early_stopping']:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=self.training_config['early_stopping_patience']
                )
            )
        
        # Trainer (com ou sem class weights)
        if class_weights_tensor is not None:
            trainer = WeightedTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                compute_metrics=compute_metrics,
                callbacks=callbacks,
                class_weights=class_weights_tensor
            )
        else:
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=val_dataset,
                compute_metrics=compute_metrics,
                callbacks=callbacks
            )
        
        # Treinar
        logger.info("\nIniciando treinamento...")
        trainer.train()
        
        # Avaliar
        metrics = trainer.evaluate()
        logger.info(f"\nMétricas finais:")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
        
        # Salvar
        os.makedirs(save_dir, exist_ok=True)
        trainer.save_model(save_dir)
        tokenizer.save_pretrained(save_dir)
        
        logger.info(f"\n✓ Modelo salvo em: {save_dir}")
        
        # Armazenar referências
        self.classes[class_name]['model'] = model
        self.classes[class_name]['tokenizer'] = tokenizer
        
        return metrics
    
    def train_all_models(self, df: pd.DataFrame, force_retrain: bool = False) -> Dict:
        """
        Treina todos os 5 modelos binários
        """
        logger.info("\n" + "="*60)
        logger.info("TREINANDO TODOS OS 5 MODELOS BINÁRIOS")
        logger.info("="*60)
        
        all_metrics = {}
        
        for i, class_name in enumerate(self.classes.keys(), 1):
            logger.info(f"\n[{i}/5] Modelo para '{class_name}'")
            metrics = self.train_binary_model(df, class_name, force_retrain)
            all_metrics[class_name] = metrics
        
        logger.info("\n" + "="*60)
        logger.info("✓ TODOS OS MODELOS TREINADOS!")
        logger.info("="*60)
        
        # Resumo
        logger.info("\n📊 Resumo das Métricas:")
        for class_name, metrics in all_metrics.items():
            if metrics:
                f1 = metrics.get('eval_f1', 0)
                acc = metrics.get('eval_accuracy', 0)
                logger.info(f"  {class_name:15}: F1={f1:.3f}, Acc={acc:.3f}")
        
        return all_metrics
    
    def load_all_models(self):
        """Carrega todos os modelos salvos"""
        logger.info("\nCarregando modelos...")
        
        for class_name, class_info in self.classes.items():
            model_dir = os.path.join(self.models_dir, class_info['model_name'], 'final')
            
            if os.path.exists(model_dir):
                tokenizer = BertTokenizerFast.from_pretrained(model_dir)
                model = BertForSequenceClassification.from_pretrained(model_dir)
                model.to(self.device)
                model.eval()
                
                self.classes[class_name]['model'] = model
                self.classes[class_name]['tokenizer'] = tokenizer
                
                logger.info(f"  ✓ {class_name}: carregado")
            else:
                logger.warning(f"  ✗ {class_name}: não encontrado em {model_dir}")
    
    @torch.no_grad()
    def predict(
        self,
        texts: List[str],
        strategy: str = 'max_confidence',
        threshold: float = 0.5
    ) -> Tuple[List[str], np.ndarray]:
        """
        Predição usando os 5 modelos binários
        
        Estratégias:
        - 'max_confidence': Escolhe classe com maior probabilidade
        - 'threshold': Aplica threshold em cada modelo
        """
        # Carregar modelos se necessário
        if not any(info['model'] for info in self.classes.values()):
            self.load_all_models()
        
        # Limpar textos
        clean_texts = [self._clean_text(text) for text in texts]
        
        # Matriz de probabilidades
        prob_matrix = np.zeros((len(texts), len(self.classes)))
        
        # Executar cada modelo
        for i, (class_name, class_info) in enumerate(self.classes.items()):
            model = class_info['model']
            tokenizer = class_info['tokenizer']
            
            if model is None:
                continue
            
            # Tokenizar
            encodings = tokenizer(
                clean_texts,
                truncation=True,
                padding=True,
                max_length=self.model_config['max_length'],
                return_tensors='pt'
            )
            encodings = {k: v.to(self.device) for k, v in encodings.items()}
            
            # Predição
            outputs = model(**encodings)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # Prob de SER a classe
            
            prob_matrix[:, i] = probs
        
        # Decisão
        class_names = list(self.classes.keys())
        
        if strategy == 'max_confidence':
            predicted_indices = np.argmax(prob_matrix, axis=1)
            predictions = [class_names[idx] for idx in predicted_indices]
        elif strategy == 'threshold':
            predictions = []
            for probs in prob_matrix:
                above = np.where(probs >= threshold)[0]
                if len(above) == 0:
                    predictions.append(class_names[np.argmax(probs)])
                else:
                    best = above[np.argmax(probs[above])]
                    predictions.append(class_names[best])
        else:
            raise ValueError(f"Estratégia desconhecida: {strategy}")
        
        return predictions, prob_matrix
    
    def _create_dataset(self, encodings, labels):
        """Cria dataset PyTorch"""
        class SimpleDataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                self.encodings = encodings
                self.labels = labels
            
            def __getitem__(self, idx):
                item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
                item['labels'] = torch.tensor(self.labels[idx])
                return item
            
            def __len__(self):
                return len(self.labels)
        
        return SimpleDataset(encodings, labels)


class WeightedTrainer(Trainer):
    """Trainer com class weights (seguindo notebooks originais)"""
    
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
    """Calcula métricas (seguindo notebooks originais)"""
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=1)
    
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary', zero_division=0
    )
    
    return {
        'accuracy': acc,
        'precision': p,
        'recall': r,
        'f1': f1
    }