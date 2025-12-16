"""
Script de teste rápido da pipeline
"""

import sys
from pathlib import Path

# Força a raiz do projeto no PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_imports():
    print("="*60)
    print("TESTE 1: Importações")
    print("="*60)

    try:
        from src.ocr_processor import PDFOCRProcessor
        print("✅ ocr_processor importado")
    except Exception as e:
        print(f"❌ Erro ao importar ocr_processor: {e}")
        return False

    try:
        from src.text_preprocessing import TextPreprocessor
        print("✅ ocr_processor importado")
    except Exception as e:
        print(f"❌ Erro ao importar ocr_processor: {e}")
        return False
    
    try:
        from src.pipeline_binary import ABNTPipeline as BinaryPipeline
        print("✅ model importado")
    except Exception as e:
        print(f"❌ Erro ao importar model: {e}")
        return False

    try:
        from src.classification_pipeline import ABNTPipeline
        print("✅ pipeline importado")
    except Exception as e:
        print(f"❌ Erro ao importar pipeline: {e}")
        return False

    return True


def test_preprocessor():
    print("="*60)
    print("TESTE 2: Pré-processador")
    print("="*60)

    try:
        from src.text_preprocessing import TextPreprocessor

        pre = TextPreprocessor()
        texto = "  https://example.com  Teste   com     espaços   "
        assert pre.clean_text(texto) == "Teste com espaços"
        assert pre.is_valid_text("Texto válido")
        assert not pre.is_valid_text("abc")

        print("✅ Pré-processador funcionando")
        return True

    except Exception as e:
        print(f"❌ Erro no pré-processador: {e}")
        return False


def test_label_encoder():
    print("="*60)
    print("TESTE 3: Label Encoder")
    print("="*60)

    try:
        from src.text_preprocessing import LabelEncoder

        encoder = LabelEncoder({
            "Outros": 0,
            "Requisito(s)": 1,
            "Objetivo": 2,
        })

        assert encoder.encode("Requisito(s)") == 1
        assert encoder.decode(1) == "Requisito(s)"

        print("✅ LabelEncoder funcionando")
        return True

    except Exception as e:
        print(f"❌ Erro no label encoder: {e}")
        return False


def test_pipeline_init():
    print("="*60)
    print("TESTE 4: Inicialização da Pipeline")
    print("="*60)

    try:
        from src.classification_pipeline import ABNTPipeline
        pipeline = ABNTPipeline("configs/config.yaml")

        assert pipeline.preprocessor
        assert pipeline.label_encoder
        assert pipeline.config

        print("✅ Pipeline inicializada")
        return True

    except Exception as e:
        print(f"❌ Erro ao inicializar pipeline: {e}")
        return False


def test_torch():
    print("="*60)
    print("TESTE 5: PyTorch")
    print("="*60)

    import torch
    print(f"PyTorch {torch.__version__}")
    return True


def run_all():
    results = [
        test_imports(),
        test_preprocessor(),
        test_label_encoder(),
        test_pipeline_init(),
        test_torch()
    ]

    print("\nRESULTADO FINAL:")
    print("✅ SUCESSO" if all(results) else "❌ FALHOU")


if __name__ == "__main__":
    run_all()
