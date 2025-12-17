"""
Pipeline completa para classificação BINÁRIA de requisitos em normativos ABNT

Classificação: REQUISITO (1) vs NÃO-REQUISITO (0)

Pipeline integra:
1. OCR (extração de texto de PDFs)
2. Pré-processamento
3. Treinamento de modelo BERT (binário)
4. Inferência em novos documentos
"""

import os
import yaml
import pandas as pd
from pathlib import Path
from typing import Optional, Dict
import logging

from src.ocr_processor import PDFOCRProcessor
from src.text_preprocessing import (
    TextPreprocessor, 
    LabelEncoder,
    create_preprocessor_from_config,
    create_label_encoder_from_config
)
from src.model import BERTClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ABNTPipeline:
    """
    Pipeline completa para classificação BINÁRIA de requisitos em normativos ABNT
    
    Classes:
        0 = NÃO-REQUISITO
        1 = REQUISITO
    """
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Inicializa a pipeline
        
        Args:
            config_path: Caminho para arquivo de configuração YAML
        """
        # Carrega configuração
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        logger.info("="*60)
        logger.info("PIPELINE DE CLASSIFICAÇÃO BINÁRIA DE REQUISITOS")
        logger.info("="*60)
        logger.info("Classes: 0=NÃO-REQUISITO, 1=REQUISITO")
        
        # Inicializa componentes
        self.ocr_processor = None
        self.preprocessor = create_preprocessor_from_config(self.config)
        self.label_encoder = create_label_encoder_from_config(self.config)
        self.classifier = None
        
        # Cria diretórios
        self._create_directories()
    
    def _create_directories(self):
        """Cria estrutura de diretórios"""
        dirs = self.config.get('directories', {})
        for key, path in dirs.items():
            Path(path).mkdir(parents=True, exist_ok=True)
    
    def step1_extract_text_from_pdfs(
        self,
        input_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        use_gpu: bool = True
    ) -> Dict[str, str]:
        """
        PASSO 1: Extrai texto de PDFs usando OCR
        
        Args:
            input_dir: Diretório com PDFs (default: config)
            output_dir: Diretório de saída (default: config)
            use_gpu: Se True, usa GPU para OCR
            
        Returns:
            Dicionário {nome_pdf: caminho_txt}
        """
        logger.info("\n" + "="*60)
        logger.info("PASSO 1: EXTRAÇÃO DE TEXTO (OCR)")
        logger.info("="*60)
        
        # Usa diretórios padrão se não especificado
        if input_dir is None:
            input_dir = self.config['directories']['raw_pdfs']
        if output_dir is None:
            output_dir = self.config['directories']['texts']
        
        # Inicializa OCR
        ocr_config = self.config.get('ocr', {})
        self.ocr_processor = PDFOCRProcessor(
            languages=ocr_config.get('languages', ['pt']),
            gpu=use_gpu,
            dpi=ocr_config.get('dpi', 300),
            confidence_threshold=ocr_config.get('confidence_threshold', 0.5)
        )
        
        # Processa PDFs
        results = self.ocr_processor.process_directory(input_dir, output_dir)
        
        logger.info(f"\nPasso 1 concluído: {len(results)} arquivos processados")
        return results
    
    def step2_prepare_training_data(
        self,
        dataset_path: str,
        text_column: str = 'section_content',
        label_column: str = 'classification'
    ) -> pd.DataFrame:
        """
        PASSO 2: Prepara dados para treinamento BINÁRIO
        
        Args:
            dataset_path: Caminho para arquivo CSV/Excel com dados
            text_column: Nome da coluna com texto
            label_column: Nome da coluna com labels
            
        Returns:
            DataFrame preparado com labels binários (0 ou 1)
        """
        logger.info("\n" + "="*60)
        logger.info("PASSO 2: PREPARAÇÃO DOS DADOS (BINÁRIO)")
        logger.info("="*60)
        
        # Carrega dataset
        logger.info(f"Carregando dataset: {dataset_path}")
        if dataset_path.endswith('.csv'):
            df = pd.read_csv(dataset_path)
        elif dataset_path.endswith('.xlsx'):
            df = pd.read_excel(dataset_path)
        else:
            raise ValueError("Formato de arquivo não suportado. Use .csv ou .xlsx")
        
        logger.info(f"Dataset carregado: {len(df)} linhas")
        
        # Pré-processa texto
        df = self.preprocessor.prepare_for_training(
            df,
            text_column=text_column,
            label_column=label_column
        )
        
        # Codifica labels para BINÁRIO
        df = self.label_encoder.add_encoded_column(df, label_column=label_column)
        
        # Verifica se é binário
        unique_labels = df['label_encoded'].unique()
        if not set(unique_labels).issubset({0, 1}):
            logger.warning(f"⚠️  Labels não são binários: {unique_labels}")
            logger.warning("Convertendo para binário: 1=requisito, 0=outros")
            # Converte para binário se necessário
            df['label_encoded'] = (df['label_encoded'] == 1).astype(int)
        
        # Mostra distribuição de classes
        logger.info("\nDistribuição de classes (BINÁRIO):")
        for label, count in df['label_encoded'].value_counts().sort_index().items():
            label_name = "REQUISITO" if label == 1 else "NÃO-REQUISITO"
            logger.info(f"  {label} ({label_name}): {count}")
        
        logger.info(f"\nPasso 2 concluído: {len(df)} amostras prontas")
        return df
    
    def step3_train_classifier(
        self,
        df: pd.DataFrame,
        output_dir: Optional[str] = None,
        model_name: Optional[str] = None,
        **training_kwargs
    ):
        """
        PASSO 3: Treina classificador BERT BINÁRIO
        
        Args:
            df: DataFrame com dados preparados
            output_dir: Diretório para salvar modelo (default: config)
            model_name: Nome do modelo BERT (default: config)
            **training_kwargs: Argumentos adicionais para treinamento
        """
        logger.info("\n" + "="*60)
        logger.info("PASSO 3: TREINAMENTO DO MODELO (BINÁRIO)")
        logger.info("="*60)
        
        # Diretório de saída
        if output_dir is None:
            output_dir = os.path.join(
                self.config['directories']['models'],
                'bert_classifier'
            )
        
        # Configuração do modelo
        model_config = self.config.get('model', {})
        if model_name is None:
            model_name = model_config.get('name', 'neuralmind/bert-base-portuguese-cased')
        
        # IMPORTANTE: Força num_labels=2 para classificação BINÁRIA
        num_labels = 2
        logger.info(f"Modo: BINÁRIO (num_labels={num_labels})")
        
        # Inicializa classificador
        self.classifier = BERTClassifier(
            model_name=model_name,
            num_labels=num_labels,  # SEMPRE 2 para binário
            max_length=model_config.get('max_length', 256)
        )
        
        # Prepara dados
        train_df, val_df = self.classifier.prepare_data(df)
        self.classifier.tokenize_data(train_df, val_df)
        
        # Configuração de treinamento
        training_config = self.config.get('training', {})
        training_params = {
            'output_dir': output_dir,
            'batch_size': training_config.get('batch_size', 16),
            'learning_rate': training_config.get('learning_rate', 2e-5),
            'num_epochs': training_config.get('epochs', 5),
            'warmup_steps': training_config.get('warmup_steps', 100),
            'weight_decay': training_config.get('weight_decay', 0.01),
            'use_class_weights': training_config.get('use_class_weights', True),
            'early_stopping': training_config.get('early_stopping', True),
            'early_stopping_patience': training_config.get('early_stopping_patience', 2),
            'eval_steps': training_config.get('eval_steps', 200),
            'save_steps': training_config.get('save_steps', 200),
            'save_total_limit': training_config.get('save_total_limit', 3),
            'max_grad_norm': training_config.get('max_grad_norm', 1.0),
            'gradient_accumulation_steps': training_config.get('gradient_accumulation_steps', 2),
            'fp16': training_config.get('fp16', True),
            'lr_scheduler_type': training_config.get('lr_scheduler_type', 'cosine'),
            'gradient_checkpointing': training_config.get('gradient_checkpointing', True),
        }
        
        # Override com kwargs
        training_params.update(training_kwargs)
        
        # Treina
        self.classifier.train(**training_params)
        
        # Avalia
        metrics = self.classifier.evaluate()
        
        # Salva modelo final
        final_model_dir = os.path.join(
            self.config['directories']['models'],
            'bert_classifier_final'
        )
        self.classifier.save_model(final_model_dir)
        
        logger.info(f"\nPasso 3 concluído: Modelo salvo em {final_model_dir}")
        return metrics
    
    def step4_inference(
        self,
        texts: list,
        model_dir: Optional[str] = None,
        return_labels: bool = True
    ):
        """
        PASSO 4: Inferência em novos textos
        
        Args:
            texts: Lista de textos para classificar
            model_dir: Diretório com modelo treinado (default: último treinado)
            return_labels: Se True, retorna labels como texto
            
        Returns:
            Array com predições (0=não-requisito, 1=requisito)
        """
        logger.info("\n" + "="*60)
        logger.info("PASSO 4: INFERÊNCIA (BINÁRIO)")
        logger.info("="*60)
        
        # Carrega modelo se necessário
        if self.classifier is None or self.classifier.model is None:
            if model_dir is None:
                model_dir = os.path.join(
                    self.config['directories']['models'],
                    'bert_classifier_final'
                )
            
            # IMPORTANTE: Força num_labels=2 para binário
            self.classifier = BERTClassifier(
                num_labels=2,
                max_length=self.config.get('model', {}).get('max_length', 256)
            )
            self.classifier.load_model(model_dir)
        
        # Pré-processa textos
        logger.info(f"Processando {len(texts)} textos...")
        clean_texts = [self.preprocessor.clean_text(text) for text in texts]
        
        # Predição
        inference_config = self.config.get('inference', {})
        predictions = self.classifier.predict(
            clean_texts,
            batch_size=inference_config.get('batch_size', 32)
        )
        
        # Converte para labels de texto se solicitado
        if return_labels:
            label_map = {0: 'não-requisito', 1: 'requisito'}
            predictions = [label_map[p] for p in predictions]
        
        logger.info(f"Passo 4 concluído: {len(predictions)} predições realizadas")
        return predictions
    
    def run_full_pipeline(
        self,
        pdf_dir: str,
        dataset_path: str,
        skip_ocr: bool = False
    ):
        """
        Executa pipeline completa: OCR -> Preparação -> Treinamento
        
        Args:
            pdf_dir: Diretório com PDFs (usado se skip_ocr=False)
            dataset_path: Caminho para dataset de treinamento
            skip_ocr: Se True, pula etapa de OCR
        """
        logger.info("\n" + "="*60)
        logger.info("EXECUTANDO PIPELINE COMPLETA (BINÁRIO)")
        logger.info("="*60)
        
        # Passo 1: OCR (opcional)
        if not skip_ocr:
            self.step1_extract_text_from_pdfs(input_dir=pdf_dir)
        else:
            logger.info("\n[PULANDO] Passo 1: OCR")
        
        # Passo 2: Preparação
        df = self.step2_prepare_training_data(dataset_path)
        
        # Passo 3: Treinamento
        metrics = self.step3_train_classifier(df)
        
        logger.info("\n" + "="*60)
        logger.info("PIPELINE COMPLETA EXECUTADA COM SUCESSO!")
        logger.info("="*60)
        logger.info(f"\nMétricas finais (BINÁRIO):")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
        
        return metrics


def main():
    """Exemplo de uso da pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Pipeline de classificação BINÁRIA de requisitos ABNT')
    parser.add_argument(
        '--mode',
        choices=['full', 'ocr', 'train', 'inference'],
        required=True,
        help='Modo de execução'
    )
    parser.add_argument('--config', default='configs/config.yaml', help='Arquivo de configuração')
    parser.add_argument('--pdf-dir', help='Diretório com PDFs (para OCR)')
    parser.add_argument('--dataset', help='Caminho para dataset (para treino)')
    parser.add_argument('--model-dir', help='Diretório do modelo (para inferência)')
    parser.add_argument('--text', help='Texto para classificar (para inferência)')
    
    args = parser.parse_args()
    
    # Inicializa pipeline
    pipeline = ABNTPipeline(config_path=args.config)
    
    # Executa modo selecionado
    if args.mode == 'full':
        if not args.pdf_dir or not args.dataset:
            parser.error("--pdf-dir e --dataset são obrigatórios no modo 'full'")
        
        pipeline.run_full_pipeline(
            pdf_dir=args.pdf_dir,
            dataset_path=args.dataset,
            skip_ocr=False
        )
    
    elif args.mode == 'ocr':
        if not args.pdf_dir:
            parser.error("--pdf-dir é obrigatório no modo 'ocr'")
        
        pipeline.step1_extract_text_from_pdfs(input_dir=args.pdf_dir)
    
    elif args.mode == 'train':
        if not args.dataset:
            parser.error("--dataset é obrigatório no modo 'train'")
        
        df = pipeline.step2_prepare_training_data(args.dataset)
        pipeline.step3_train_classifier(df)
    
    elif args.mode == 'inference':
        if not args.text:
            parser.error("--text é obrigatório no modo 'inference'")
        
        predictions = pipeline.step4_inference(
            texts=[args.text],
            model_dir=args.model_dir
        )
        
        print(f"\nTexto: {args.text}")
        print(f"Classificação: {predictions[0]}")


if __name__ == "__main__":
    main()