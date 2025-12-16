"""
Pipeline completa para classificação de normativos ABNT

Pipeline integra:
1. OCR (extração de texto de PDFs)
2. Pré-processamento
3. Treinamento de modelo BERT
4. Inferência em novos documentos
"""

import os
import yaml
import pandas as pd
from pathlib import Path
from typing import Optional, Dict
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path

from src.ocr_processor import PDFOCRProcessor
from src.text_preprocessing import (
    TextPreprocessor, 
    LabelEncoder,
    create_preprocessor_from_config,
    create_label_encoder_from_config
)
from src.pipeline_binary import ABNTPipeline as BinaryPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ABNTPipeline:
    """
    Pipeline completa para classificação de normativos ABNT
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
        logger.info("PIPELINE DE CLASSIFICAÇÃO DE NORMATIVOS ABNT")
        logger.info("="*60)
        
        # Inicializa componentes
        self.ocr_processor = None
        self.preprocessor = create_preprocessor_from_config(self.config)
        self.label_encoder = create_label_encoder_from_config(self.config)
        self.binary_pipeline = BinaryPipeline(config_path)
        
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
        
        logger.info(f"\n✓ Passo 1 concluído: {len(results)} arquivos processados")
        return results
    
    def step2_prepare_training_data(
        self,
        dataset_path: str,
        text_column: str = 'section_content',
        label_column: str = 'classification'
    ) -> pd.DataFrame:
        """
        PASSO 2: Prepara dados para treinamento
        
        Args:
            dataset_path: Caminho para arquivo CSV/Excel com dados
            text_column: Nome da coluna com texto
            label_column: Nome da coluna com labels
            
        Returns:
            DataFrame preparado
        """
        logger.info("\n" + "="*60)
        logger.info("PASSO 2: PREPARAÇÃO DOS DADOS")
        logger.info("="*60)
        
        # Carrega dataset
        logger.info(f"Carregando dataset: {dataset_path}")
        if dataset_path.endswith('.csv'):
            df = pd.read_csv(dataset_path)
        elif dataset_path.endswith('.xlsx'):
            df = pd.read_excel(dataset_path)
        else:
            raise ValueError("Formato de arquivo não suportado. Use .csv ou .xlsx")
        
        logger.info(f"✓ Dataset carregado: {len(df)} linhas")
        
        # Pré-processa texto
        df = self.preprocessor.prepare_for_training(
            df,
            text_column=text_column,
            label_column=label_column
        )
        
        # Codifica labels
        df = self.label_encoder.add_encoded_column(df, label_column=label_column)
        
        # Mostra distribuição de classes
        logger.info("\nDistribuição final de classes:")
        for label, count in df[label_column].value_counts().items():
            logger.info(f"  {label}: {count}")
        
        logger.info(f"\n✓ Passo 2 concluído: {len(df)} amostras prontas")
        return df
    
    def step3_train_classifier(
    self,
    df: pd.DataFrame,
    force_retrain: bool = False
    ):
        """
        PASSO 3: Treinamento dos 5 modelos binários independentes
        """
        logger.info("\n" + "="*60)
        logger.info("PASSO 3: TREINAMENTO DOS 5 MODELOS BINÁRIOS")
        logger.info("="*60)

        # 1. Preparar dataset binário (labels label_req, label_obj, ...)
        df_bin = self.binary_pipeline.prepare_dataset_from_df(df)

        # 2. Treinar todos os modelos
        metrics = self.binary_pipeline.train_all_models(
            df_bin,
            force_retrain=force_retrain
        )

        logger.info("\n✓ Passo 3 concluído: 5 modelos treinados")
        return metrics

    
    def step4_inference(
    self,
    texts: list,
    strategy: str = "max_confidence",
    threshold: float = 0.5
    ):
        """
        PASSO 4: Inferência usando 5 modelos binários
        """
        logger.info("\n" + "="*60)
        logger.info("PASSO 4: INFERÊNCIA (MODELOS BINÁRIOS)")
        logger.info("="*60)

        bp = self.binary_pipeline

        # Sanity check obrigatório
        assert hasattr(bp, "classes"), "binary_pipeline não tem 'classes'"
        assert hasattr(bp, "models_dir"), "binary_pipeline não tem 'models_dir'"

        predictions = []
        prob_matrix = []

        for text in texts:
            class_probs = {}

            for class_name, info in bp.classes.items():
                model_name = info.get("model_name")
                assert model_name is not None, f"model_name None para classe {class_name}"

                model_path = Path(bp.models_dir) / model_name / "final"

                # QUEBRA AQUI SE ESTIVER ERRADO
                assert model_path.exists(), (
                    f"Modelo não encontrado para classe '{class_name}'\n"
                    f"Esperado em: {model_path}"
                )

                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForSequenceClassification.from_pretrained(model_path)
                model.eval()

                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    padding=True,
                    max_length=512
                )

                with torch.no_grad():
                    outputs = model(**inputs)
                    prob = torch.softmax(outputs.logits, dim=1)[0, 1].item()

                class_probs[class_name] = prob

            # Estratégia de decisão
            if strategy == "max_confidence":
                pred = max(class_probs, key=class_probs.get)
            else:
                pred = "indefinido"

            predictions.append(pred)
            prob_matrix.append(class_probs)

        return predictions, prob_matrix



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
        logger.info("EXECUTANDO PIPELINE COMPLETA")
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
        logger.info(f"\nMétricas finais:")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
        
        return metrics


def main():
    """Exemplo de uso da pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Pipeline de classificação ABNT')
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
        
        predictions, _ = pipeline.step4_inference(
            texts=[args.text]
        )

        
        print(f"\nTexto: {args.text}")
        print(f"Classificação: {predictions[0]}")


if __name__ == "__main__":
    main()