"""
Exemplo Prático Completo - Pipeline ABNT

Este script demonstra um uso real da pipeline:
1. Classifica seções de um normativo
2. Gera relatório por categoria
3. Exporta resultados em formato estruturado
"""

import sys
from pathlib import Path

# Adiciona a raiz do projeto ao PYTHONPATH
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from datetime import datetime
from src.classification_pipeline import ABNTPipeline



def exemplo_classificacao_simples():
    """
    Exemplo 1: Classificação simples de textos individuais
    """
    print("\n" + "="*60)
    print("EXEMPLO 1: Classificação de Textos Individuais")
    print("="*60 + "\n")
    
    # Inicializa pipeline
    pipeline = ABNTPipeline()
    
    # Textos de exemplo (seções de normativos)
    textos_exemplo = {
        "Seção 1": "Esta norma tem como objetivo estabelecer os requisitos mínimos para sistemas de gestão da qualidade em organizações de todos os tipos e tamanhos.",
        
        "Seção 2": "Os materiais utilizados na fabricação devem apresentar resistência à tração mínima de 500 MPa e alongamento mínimo de 15%, conforme especificado na ABNT NBR ISO 6892-1.",
        
        "Seção 3": "Para os efeitos deste documento, aplicam-se os termos e definições seguintes. Define-se como conformidade o atendimento a todos os requisitos especificados.",
        
        "Seção 4": "Esta norma baseia-se nos princípios fundamentais de gestão da qualidade: foco no cliente, liderança, engajamento das pessoas, abordagem de processo, melhoria, decisão baseada em evidências e gestão de relacionamento.",
        
        "Seção 5": "Os ensaios devem ser realizados em laboratório acreditado pela Cgcre/Inmetro, seguindo rigorosamente os procedimentos descritos nesta norma."
    }
    
    # Classifica cada seção
    print("📋 Classificando seções do normativo...\n")
    
    for nome_secao, texto in textos_exemplo.items():
        classificacao = pipeline.step4_inference([texto])[0]
        
        print(f"🔹 {nome_secao}")
        print(f"   Texto: {texto[:100]}...")
        print(f"   ➡️  Classificação: {classificacao}\n")


def exemplo_processamento_lote():
    """
    Exemplo 2: Processamento em lote de um CSV
    """
    print("\n" + "="*60)
    print("EXEMPLO 2: Processamento em Lote (CSV)")
    print("="*60 + "\n")
    
    # Dados de exemplo (em cenário real, carregaria de um CSV)
    dados = {
        'secao': ['1.1', '2.1', '2.2', '3.1', '3.2', '4.1', '4.2', '5.1'],
        'titulo': [
            'Objetivo',
            'Requisitos Gerais',
            'Especificações Técnicas',
            'Termos e Definições',
            'Vocabulário',
            'Princípios Básicos',
            'Diretrizes Fundamentais',
            'Métodos de Ensaio'
        ],
        'conteudo': [
            'Esta norma estabelece os requisitos para gestão da qualidade.',
            'Os produtos devem atender aos requisitos mínimos de segurança.',
            'A resistência deve ser de no mínimo 500 MPa.',
            'Conformidade: atendimento a todos os requisitos especificados.',
            'Qualidade: grau de atendimento aos requisitos.',
            'Esta norma baseia-se nos princípios de melhoria contínua.',
            'A abordagem de processo é fundamental para a qualidade.',
            'Os ensaios devem ser realizados conforme especificado.'
        ]
    }
    
    df = pd.DataFrame(dados)
    
    print("📊 Dataset original:")
    print(df.to_string(index=False))
    print()
    
    # Inicializa pipeline
    pipeline = ABNTPipeline()
    
    # Classifica todos os conteúdos
    print("🔮 Classificando conteúdos...\n")
    df['classificacao'] = pipeline.step4_inference(df['conteudo'].tolist())
    
    # Mostra resultados
    print("📊 Resultados da classificação:")
    print(df[['secao', 'titulo', 'classificacao']].to_string(index=False))
    print()
    
    # Estatísticas
    print("📈 Distribuição de classificações:")
    for classe, count in df['classificacao'].value_counts().items():
        print(f"   {classe}: {count} ({100*count/len(df):.1f}%)")
    
    return df


def exemplo_relatorio_por_categoria():
    """
    Exemplo 3: Gera relatório organizado por categoria
    """
    print("\n" + "="*60)
    print("EXEMPLO 3: Relatório por Categoria")
    print("="*60 + "\n")
    
    # Usa dados do exemplo anterior
    pipeline = ABNTPipeline()
    
    # Dados mais detalhados
    normativo = {
        'NBR': '15001',
        'Ano': '2024',
        'Titulo': 'Gestão da Qualidade - Requisitos',
        'Secoes': [
            {
                'numero': '1',
                'titulo': 'Escopo',
                'conteudo': 'Esta norma especifica requisitos para um sistema de gestão da qualidade.'
            },
            {
                'numero': '2.1',
                'titulo': 'Requisitos de Documentação',
                'conteudo': 'A organização deve estabelecer, documentar e manter requisitos do sistema.'
            },
            {
                'numero': '2.2',
                'titulo': 'Controle de Registros',
                'conteudo': 'Os registros devem ser mantidos conforme especificado na norma.'
            },
            {
                'numero': '3',
                'titulo': 'Termos e Definições',
                'conteudo': 'Para efeitos deste documento, aplicam-se os seguintes termos.'
            },
            {
                'numero': '4',
                'titulo': 'Sistema de Gestão',
                'conteudo': 'A organização deve estabelecer processos baseados em princípios de qualidade.'
            }
        ]
    }
    
    # Classifica cada seção
    for secao in normativo['Secoes']:
        classificacao = pipeline.step4_inference([secao['conteudo']])[0]
        secao['classificacao'] = classificacao
    
    # Gera relatório organizado
    print(f"📄 RELATÓRIO DE CLASSIFICAÇÃO")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"Norma: ABNT NBR {normativo['NBR']}/{normativo['Ano']}")
    print(f"Título: {normativo['Titulo']}")
    print(f"Data: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    print(f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")
    
    # Agrupa por classificação
    categorias = {}
    for secao in normativo['Secoes']:
        classe = secao['classificacao']
        if classe not in categorias:
            categorias[classe] = []
        categorias[classe].append(secao)
    
    # Imprime por categoria
    for categoria in ['Objetivo', 'Requisito(s)', 'Significado', 'Princípio', 'Outros']:
        if categoria in categorias:
            print(f"\n📌 {categoria.upper()}")
            print(f"{'─' * 58}")
            
            for secao in categorias[categoria]:
                print(f"\nSeção {secao['numero']}: {secao['titulo']}")
                print(f"Conteúdo: {secao['conteudo'][:80]}...")
    
    # Resumo
    print(f"\n{'━' * 60}")
    print(f"📊 RESUMO")
    print(f"{'━' * 60}")
    print(f"Total de seções: {len(normativo['Secoes'])}")
    for categoria, secoes in categorias.items():
        print(f"  {categoria}: {len(secoes)}")
    print()


def exemplo_exportar_resultados():
    """
    Exemplo 4: Exporta resultados em diferentes formatos
    """
    print("\n" + "="*60)
    print("EXEMPLO 4: Exportação de Resultados")
    print("="*60 + "\n")
    
    # Usa dados do exemplo 2
    df = exemplo_processamento_lote()
    
    # Criar diretório de saída
    output_dir = Path("data/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. CSV
    csv_path = output_dir / "classificacao_resultado.csv"
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ CSV salvo: {csv_path}")
    
    # 2. Excel com formatação
    excel_path = output_dir / "classificacao_resultado.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Classificações', index=False)
        
        # Estatísticas em outra aba
        stats = df['classificacao'].value_counts().reset_index()
        stats.columns = ['Classificação', 'Quantidade']
        stats.to_excel(writer, sheet_name='Estatísticas', index=False)
    
    print(f"✅ Excel salvo: {excel_path}")
    
    # 3. JSON estruturado
    json_path = output_dir / "classificacao_resultado.json"
    resultado_json = {
        'metadata': {
            'data_processamento': datetime.now().isoformat(),
            'total_secoes': len(df),
            'modelo': 'BERT - neuralmind/bert-base-portuguese-cased'
        },
        'classificacoes': df.to_dict(orient='records'),
        'estatisticas': df['classificacao'].value_counts().to_dict()
    }
    
    import json
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(resultado_json, f, ensure_ascii=False, indent=2)
    
    print(f"✅ JSON salvo: {json_path}")
    
    print(f"\n📁 Todos os resultados salvos em: {output_dir.absolute()}")


def main():
    """Executa todos os exemplos"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*12 + "EXEMPLOS PRÁTICOS - PIPELINE ABNT" + " "*13 + "║")
    print("╚" + "="*58 + "╝")
    
    try:
        # Exemplo 1
        exemplo_classificacao_simples()
        
        input("\nPressione ENTER para continuar para o Exemplo 2...")
        
        # Exemplo 2
        exemplo_processamento_lote()
        
        input("\nPressione ENTER para continuar para o Exemplo 3...")
        
        # Exemplo 3
        exemplo_relatorio_por_categoria()
        
        input("\nPressione ENTER para continuar para o Exemplo 4...")
        
        # Exemplo 4
        exemplo_exportar_resultados()
        
        print("\n" + "="*60)
        print("✅ TODOS OS EXEMPLOS EXECUTADOS COM SUCESSO!")
        print("="*60)
        print("\n💡 Dica: Adapte estes exemplos para seu caso de uso específico.")
        print("📚 Consulte README.md para mais informações.\n")
        
    except Exception as e:
        print(f"\n❌ Erro ao executar exemplos: {e}")
        print("\n⚠️  Certifique-se de ter um modelo treinado em 'models/bert_classifier_final/'")
        print("   Use os notebooks para treinar o modelo primeiro.\n")
        raise


if __name__ == "__main__":
    main()