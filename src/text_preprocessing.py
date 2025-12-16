"""
Módulo de pré-processamento de texto para normativos ABNT
"""

import re
import pandas as pd
from typing import List, Optional, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Pré-processador de texto para limpeza e normalização de normativos
    """
    
    def __init__(
        self,
        remove_urls: bool = True,
        remove_section_numbers: bool = True,
        remove_notes: bool = True,
        normalize_whitespace: bool = True,
        min_text_length: int = 10
    ):
        """
        Inicializa o pré-processador
        
        Args:
            remove_urls: Remove URLs do texto
            remove_section_numbers: Remove numeração de seções
            remove_notes: Remove notas de entrada
            normalize_whitespace: Normaliza espaços em branco
            min_text_length: Comprimento mínimo de texto válido
        """
        self.remove_urls = remove_urls
        self.remove_section_numbers = remove_section_numbers
        self.remove_notes = remove_notes
        self.normalize_whitespace = normalize_whitespace
        self.min_text_length = min_text_length
        
        # Padrões regex para limpeza
        self._url_pattern = re.compile(r'https?://\S+|www\.\S+', flags=re.IGNORECASE)
        self._section_pattern = re.compile(r'(?m)^(\d+(?:\.\d+)*)(?:\s*[-–—:]|\s+)')
        self._note_pattern = re.compile(r'(?i)\bnota\s*\d*\s*de\s*entrada\s*:\s*')
        self._num_item_pattern = re.compile(r'(?m)^(?:[\da-z]\)|—\s*[\da-z]\)|\d+\.)')
        self._whitespace_pattern = re.compile(r'\s+')
    
    def clean_text(self, text: str) -> str:
        """
        Aplica limpeza completa no texto
        
        Args:
            text: Texto a ser limpo
            
        Returns:
            Texto limpo
        """
        if not text or not isinstance(text, str):
            return ""
        
        # Remove URLs
        if self.remove_urls:
            text = self._url_pattern.sub('', text)
        
        # Remove numeração de seções
        if self.remove_section_numbers:
            text = self._section_pattern.sub('', text)
            text = self._num_item_pattern.sub('', text)
        
        # Remove notas
        if self.remove_notes:
            text = self._note_pattern.sub('', text)
        
        # Normaliza espaços em branco
        if self.normalize_whitespace:
            text = self._whitespace_pattern.sub(' ', text)
            text = text.strip()
        
        return text
    
    def is_valid_text(self, text: str) -> bool:
        """
        Verifica se o texto é válido (comprimento mínimo)
        
        Args:
            text: Texto a verificar
            
        Returns:
            True se o texto é válido
        """
        if not text or not isinstance(text, str):
            return False
        
        return len(text.strip()) >= self.min_text_length
    
    def preprocess_dataframe(
        self, 
        df: pd.DataFrame,
        text_column: str = 'section_content',
        output_column: str = 'input_text'
    ) -> pd.DataFrame:
        """
        Pré-processa uma coluna de texto em um DataFrame
        
        Args:
            df: DataFrame com os dados
            text_column: Nome da coluna com o texto original
            output_column: Nome da coluna para o texto processado
            
        Returns:
            DataFrame com coluna de texto processado
        """
        logger.info(f"Pré-processando coluna '{text_column}'...")
        
        # Cria cópia para não modificar original
        df = df.copy()
        
        # Aplica limpeza
        df[output_column] = df[text_column].fillna('').apply(self.clean_text)
        
        # Marca textos válidos
        df['is_valid_text'] = df[output_column].apply(self.is_valid_text)
        
        valid_count = df['is_valid_text'].sum()
        total_count = len(df)
        
        logger.info(f"Textos válidos: {valid_count}/{total_count} ({100*valid_count/total_count:.1f}%)")
        
        return df
    
    def prepare_for_training(
        self,
        df: pd.DataFrame,
        text_column: str = 'section_content',
        label_column: str = 'classification',
        filter_invalid: bool = True
    ) -> pd.DataFrame:
        """
        Prepara DataFrame para treinamento
        
        Args:
            df: DataFrame com os dados
            text_column: Nome da coluna com texto
            label_column: Nome da coluna com labels
            filter_invalid: Se True, remove textos inválidos
            
        Returns:
            DataFrame preparado
        """
        # Pré-processa texto
        df = self.preprocess_dataframe(df, text_column=text_column)
        
        # Remove valores nulos em labels
        df = df.dropna(subset=[label_column])
        
        # Filtra textos inválidos se solicitado
        if filter_invalid:
            before = len(df)
            df = df[df['is_valid_text']].copy()
            after = len(df)
            logger.info(f"Removidos {before - after} textos inválidos")
        
        # Remove coluna auxiliar
        df = df.drop(columns=['is_valid_text'])
        
        return df


class LabelEncoder:
    """
    Codificador de labels para classificação
    """
    
    def __init__(self, label_to_id: dict):
        """
        Inicializa o codificador
        
        Args:
            label_to_id: Mapeamento de label para ID
        """
        self.label_to_id = label_to_id
        self.id_to_label = {v: k for k, v in label_to_id.items()}
        self.num_labels = len(label_to_id)
    
    def encode(self, labels: Union[str, List[str]]) -> Union[int, List[int]]:
        """
        Codifica label(s) para ID(s)
        
        Args:
            labels: Label ou lista de labels
            
        Returns:
            ID ou lista de IDs
        """
        if isinstance(labels, str):
            return self.label_to_id.get(labels, 0)  # 0 = "Outros" como fallback
        
        return [self.label_to_id.get(label, 0) for label in labels]
    
    def decode(self, ids: Union[int, List[int]]) -> Union[str, List[str]]:
        """
        Decodifica ID(s) para label(s)
        
        Args:
            ids: ID ou lista de IDs
            
        Returns:
            Label ou lista de labels
        """
        if isinstance(ids, int):
            return self.id_to_label.get(ids, "Outros")
        
        return [self.id_to_label.get(id, "Outros") for id in ids]
    
    def add_encoded_column(
        self,
        df: pd.DataFrame,
        label_column: str = 'classification',
        output_column: str = 'label_encoded'
    ) -> pd.DataFrame:
        """
        Adiciona coluna com labels codificados
        
        Args:
            df: DataFrame com os dados
            label_column: Nome da coluna com labels originais
            output_column: Nome da coluna para labels codificados
            
        Returns:
            DataFrame com coluna de labels codificados
        """
        df = df.copy()
        df[output_column] = self.encode(df[label_column].tolist())
        return df


def create_preprocessor_from_config(config: dict) -> TextPreprocessor:
    """
    Cria preprocessador a partir de configuração
    
    Args:
        config: Dicionário de configuração
        
    Returns:
        Instância de TextPreprocessor
    """
    preprocessing_config = config.get('preprocessing', {})
    
    return TextPreprocessor(
        remove_urls=preprocessing_config.get('remove_urls', True),
        remove_section_numbers=preprocessing_config.get('remove_section_numbers', True),
        remove_notes=preprocessing_config.get('remove_notes', True),
        normalize_whitespace=preprocessing_config.get('normalize_whitespace', True),
        min_text_length=preprocessing_config.get('min_text_length', 10)
    )


def create_label_encoder_from_config(config: dict) -> LabelEncoder:
    """
    Cria label encoder a partir de configuração
    
    Args:
        config: Dicionário de configuração
        
    Returns:
        Instância de LabelEncoder
    """
    labels_config = config.get('labels', {})
    label_to_id = labels_config.get('label_to_id', {})
    
    return LabelEncoder(label_to_id)