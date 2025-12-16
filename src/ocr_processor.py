"""
Módulo de OCR para extração de texto de PDFs usando EasyOCR
"""

import os
import time
from pathlib import Path
from typing import List, Optional, Dict
import logging

try:
    import fitz  # PyMuPDF
    import easyocr
    from PIL import Image
    import numpy as np
except ImportError as e:
    print(f"Erro ao importar dependências de OCR: {e}")
    print("Execute: pip install pymupdf easyocr pillow")
    raise

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFOCRProcessor:
    """
    Processador de OCR para arquivos PDF usando EasyOCR com fallback PyMuPDF
    """
    
    def __init__(
        self, 
        languages: List[str] = ['pt'],
        gpu: bool = True,
        dpi: int = 300,
        confidence_threshold: float = 0.5
    ):
        """
        Inicializa o processador de OCR
        
        Args:
            languages: Lista de idiomas para o OCR (padrão: português)
            gpu: Se True, usa GPU se disponível
            dpi: Resolução DPI para conversão de PDF em imagem
            confidence_threshold: Limite de confiança mínimo para aceitar texto OCR
        """
        self.languages = languages
        self.gpu = gpu
        self.dpi = dpi
        self.confidence_threshold = confidence_threshold
        
        logger.info(f"Inicializando EasyOCR (idiomas: {languages}, GPU: {gpu})")
        self.reader = easyocr.Reader(languages, gpu=gpu)
        logger.info("EasyOCR inicializado com sucesso")
    
    def extract_text_from_pdf(
        self, 
        pdf_path: str, 
        use_ocr_fallback: bool = True
    ) -> str:
        """
        Extrai texto de um PDF, primeiro tentando PyMuPDF e depois OCR se necessário
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            use_ocr_fallback: Se True, usa OCR quando PyMuPDF não extrai texto suficiente
            
        Returns:
            Texto extraído do PDF
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF não encontrado: {pdf_path}")
        
        logger.info(f"Processando: {pdf_path}")
        
        # Tentativa 1: PyMuPDF (rápido para PDFs com texto nativo)
        text_pymupdf = self._extract_with_pymupdf(pdf_path)
        
        # Se extraiu texto suficiente, retorna
        if len(text_pymupdf.strip()) > 100:
            logger.info(f"✓ Texto extraído com PyMuPDF ({len(text_pymupdf)} caracteres)")
            return text_pymupdf
        
        # Tentativa 2: OCR (para PDFs escaneados ou com pouco texto)
        if use_ocr_fallback:
            logger.info("Texto insuficiente com PyMuPDF, usando OCR...")
            text_ocr = self._extract_with_ocr(pdf_path)
            logger.info(f"✓ Texto extraído com OCR ({len(text_ocr)} caracteres)")
            return text_ocr
        
        return text_pymupdf
    
    def _extract_with_pymupdf(self, pdf_path: str) -> str:
        """Extrai texto usando PyMuPDF (rápido)"""
        doc = fitz.open(pdf_path)
        text_parts = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            if text.strip():
                text_parts.append(text)
        
        doc.close()
        return "\n\n".join(text_parts)
    
    def _extract_with_ocr(self, pdf_path: str) -> str:
        """Extrai texto usando OCR (mais lento, mas funciona para PDFs escaneados)"""
        doc = fitz.open(pdf_path)
        text_parts = []
        
        for page_num in range(len(doc)):
            logger.info(f"  OCR página {page_num + 1}/{len(doc)}")
            page = doc[page_num]
            
            # Converte página para imagem
            mat = fitz.Matrix(self.dpi / 72, self.dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            
            # Aplica OCR
            img_array = np.array(img)
            results = self.reader.readtext(img_array)
            
            # Filtra por confiança e extrai texto
            page_text = []
            for (bbox, text, conf) in results:
                if conf >= self.confidence_threshold:
                    page_text.append(text)
            
            if page_text:
                text_parts.append(" ".join(page_text))
        
        doc.close()
        return "\n\n".join(text_parts)
    
    def process_directory(
        self, 
        input_dir: str, 
        output_dir: str,
        file_pattern: str = "*.pdf"
    ) -> Dict[str, str]:
        """
        Processa todos os PDFs de um diretório
        
        Args:
            input_dir: Diretório com os PDFs
            output_dir: Diretório para salvar os textos extraídos
            file_pattern: Padrão de arquivos a processar
            
        Returns:
            Dicionário {nome_arquivo: caminho_txt}
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        pdf_files = list(input_path.glob(file_pattern))
        logger.info(f"Encontrados {len(pdf_files)} arquivos PDF")
        
        results = {}
        
        for i, pdf_file in enumerate(pdf_files, 1):
            logger.info(f"\n[{i}/{len(pdf_files)}] Processando: {pdf_file.name}")
            start_time = time.time()
            
            try:
                # Extrai texto
                text = self.extract_text_from_pdf(str(pdf_file))
                
                # Salva em arquivo .txt
                txt_filename = pdf_file.stem + ".txt"
                txt_path = output_path / txt_filename
                
                with open(txt_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                
                elapsed = time.time() - start_time
                logger.info(f"✓ Salvo em: {txt_path} ({elapsed:.2f}s)")
                
                results[pdf_file.name] = str(txt_path)
                
            except Exception as e:
                logger.error(f"✗ Erro ao processar {pdf_file.name}: {e}")
                continue
        
        logger.info(f"\n✓ Processamento concluído: {len(results)}/{len(pdf_files)} arquivos")
        return results


def main():
    """Exemplo de uso do módulo OCR"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Extração de texto de PDFs usando OCR')
    parser.add_argument('--input', '-i', required=True, help='Diretório com PDFs')
    parser.add_argument('--output', '-o', required=True, help='Diretório de saída para textos')
    parser.add_argument('--gpu', action='store_true', help='Usar GPU se disponível')
    parser.add_argument('--dpi', type=int, default=300, help='DPI para conversão (padrão: 300)')
    
    args = parser.parse_args()
    
    # Inicializa processador
    processor = PDFOCRProcessor(
        languages=['pt'],
        gpu=args.gpu,
        dpi=args.dpi
    )
    
    # Processa diretório
    results = processor.process_directory(args.input, args.output)
    
    print(f"\n{'='*60}")
    print(f"Processamento concluído!")
    print(f"Total de arquivos: {len(results)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()