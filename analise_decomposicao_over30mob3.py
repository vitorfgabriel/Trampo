"""
================================================================================
  ANÁLISE DE DECOMPOSIÇÃO MULTIDIMENSIONAL - over30mob3
  Decomposição Weight-Rate por Segmento: Rating × Renda × Alavancagem
================================================================================

Este script simula dados de concessão de cartões de crédito para duas safras
(M0 = 2024-01 e M1 = 2024-02) e executa uma análise de causa raiz sobre a
variação da taxa over30mob3 entre elas.

A segmentação é multidimensional, combinando:
  - rating_inicial         (A a F)
  - classificacao_renda    (Alta Renda, Média Renda, Baixa Renda, Aposentados)
  - faixa_alavancagem      (Baixa, Média, Alta)

Para cada segmento combinado aplica-se a Weight-Rate Analysis, decompondo o
delta em Efeito Mix e Efeito Performance, e o relatório final apresenta os
Top 5 segmentos que mais contribuíram para a piora.

Autor : Gerado automaticamente via Antigravity
Data  : 2026-03-24
================================================================================
"""

import sys
import io
import numpy as np
import pandas as pd
from typing import Tuple

# Forcar UTF-8 no stdout para Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# ------------------------------------------------------------------------------
# Configuracao de reprodutibilidade
# ------------------------------------------------------------------------------
np.random.seed(42)

# ==============================================================================
# PASSO 1 - GERACAO DA TABELA SIMULADA
# ==============================================================================

def gerar_dados_simulados(n_m0: int = 5_000, n_m1: int = 5_500) -> pd.DataFrame:
    """
    Gera um DataFrame com dados granulares de concessão de cartão de crédito
    para duas safras (M0 e M1).

    Na safra M1 é inserido um *bolsão de inadimplência* no segmento
    C | Baixa Renda | Alta (alavancagem), que deve aparecer como principal
    explicador da piora.

    Colunas geradas:
      id_cliente, safra_concessao, rating_inicial, renda_mensal,
      classificacao_renda, saldo_concedido, faixa_alavancagem,
      saldo_atraso_gt30_mob3
    """

    # --- Distribuição de Ratings por Safra ---
    dist_rating_m0 = {'A': 0.25, 'B': 0.30, 'C': 0.20, 'D': 0.12, 'E': 0.08, 'F': 0.05}
    dist_rating_m1 = {'A': 0.15, 'B': 0.20, 'C': 0.30, 'D': 0.17, 'E': 0.10, 'F': 0.08}

    # --- Distribuicao de Classificacao de Renda ---
    # M0: distribuicao padrao
    dist_renda_m0 = {'Alta Renda': 0.15, 'Media Renda': 0.40,
                     'Baixa Renda': 0.30, 'Aposentados': 0.15}
    # M1: concentracao maior em Baixa Renda (politica mais frouxa)
    dist_renda_m1 = {'Alta Renda': 0.10, 'Media Renda': 0.35,
                     'Baixa Renda': 0.40, 'Aposentados': 0.15}

    # --- Taxas base de inadimplencia (over30mob3) por rating ---
    prob_atraso_base_m0 = {'A': 0.02, 'B': 0.04, 'C': 0.08, 'D': 0.14, 'E': 0.22, 'F': 0.35}
    prob_atraso_base_m1 = {'A': 0.02, 'B': 0.045, 'C': 0.10, 'D': 0.16, 'E': 0.23, 'F': 0.36}

    # --- Limites medios por rating ---
    limite_medio = {'A': 15_000, 'B': 10_000, 'C': 7_000, 'D': 5_000, 'E': 3_500, 'F': 2_000}
    limite_std   = {'A': 5_000,  'B': 3_000,  'C': 2_000, 'D': 1_500, 'E': 1_000, 'F': 800}

    # --- Faixas de renda (para simular renda_mensal coerente) ---
    faixas_renda_range = {
        'Alta Renda':  (10_000, 30_000),
        'Media Renda': (4_000, 10_000),
        'Baixa Renda': (1_500, 4_000),
        'Aposentados': (2_500, 7_000),
    }

    def _prob_atraso_ajustada(rating, classif_renda, faixa_alav, prob_base, safra):
        """
        Retorna a probabilidade de inadimplência ajustada por dimensões
        adicionais de renda e alavancagem.

        Na safra M1, o segmento C | Baixa Renda | Alta recebe um boost
        brutal para simular o bolsão de inadimplência.
        """
        p = prob_base[rating]

        # Ajustes suaves por renda
        if classif_renda == 'Baixa Renda':
            p *= 1.15
        elif classif_renda == 'Alta Renda':
            p *= 0.85

        # Ajustes suaves por alavancagem
        if faixa_alav == 'Alta':
            p *= 1.20
        elif faixa_alav == 'Baixa':
            p *= 0.85

        # ====== BOLSÃO DE INADIMPLÊNCIA - SOMENTE M1 ======
        if safra == '2024-02' and rating == 'C' and classif_renda == 'Baixa Renda' and faixa_alav == 'Alta':
            p *= 3.5  # triplicar risco neste nicho

        return min(p, 0.95)  # cap em 95%

    def _gerar_safra(safra: str, n: int, dist_rating: dict,
                     dist_renda: dict, prob_base: dict) -> pd.DataFrame:

        ratings = list(dist_rating.keys())
        probs   = list(dist_rating.values())
        rating_col = np.random.choice(ratings, size=n, p=probs)

        # Classificação de renda
        renda_cats  = list(dist_renda.keys())
        renda_probs = list(dist_renda.values())
        renda_col   = np.random.choice(renda_cats, size=n, p=renda_probs)

        # Renda mensal coerente com a classificacao
        renda_mensal = np.array([
            np.random.uniform(*faixas_renda_range[rc]) for rc in renda_col
        ]).round(2)

        # Limite de concessao
        limite_col = np.array([
            max(500, np.random.normal(limite_medio[r], limite_std[r]))
            for r in rating_col
        ]).round(2)

        # Saldo concedido: entre 50% e 100% do limite
        utilizacao = np.random.uniform(0.50, 1.00, size=n)
        saldo_col  = (limite_col * utilizacao).round(2)

        # Faixa de alavancagem = saldo_concedido / renda_mensal
        razao_alav = saldo_col / renda_mensal
        faixa_alav_col = np.where(
            razao_alav < 0.30, 'Baixa',
            np.where(razao_alav <= 0.60, 'Media', 'Alta')
        )

        # Inadimplência com probabilidade ajustada por segmento
        inadimplente = np.array([
            np.random.random() < _prob_atraso_ajustada(
                rating_col[i], renda_col[i], faixa_alav_col[i], prob_base, safra)
            for i in range(n)
        ])

        pct_atraso = np.random.uniform(0.30, 1.00, size=n)
        saldo_atraso = np.where(inadimplente, (saldo_col * pct_atraso).round(2), 0.0)

        df = pd.DataFrame({
            'id_cliente':             np.arange(1, n + 1).astype(str),
            'safra_concessao':        safra,
            'rating_inicial':         rating_col,
            'renda_mensal':           renda_mensal,
            'classificacao_renda':    renda_col,
            'saldo_concedido':        saldo_col,
            'faixa_alavancagem':      faixa_alav_col,
            'saldo_atraso_gt30_mob3': saldo_atraso,
        })

        return df

    df_m0 = _gerar_safra('2024-01', n_m0, dist_rating_m0, dist_renda_m0, prob_atraso_base_m0)
    df_m1 = _gerar_safra('2024-02', n_m1, dist_rating_m1, dist_renda_m1, prob_atraso_base_m1)

    # IDs unicos entre safras
    df_m1['id_cliente'] = (df_m1['id_cliente'].astype(int) + n_m0).astype(str)

    df = pd.concat([df_m0, df_m1], ignore_index=True)
    return df


# ==============================================================================
# PASSO 2 - CALCULO DAS METRICAS AGREGADAS POR SEGMENTO MULTIDIMENSIONAL
# ==============================================================================

SEGMENT_COLS = ['rating_inicial', 'classificacao_renda', 'faixa_alavancagem']

def criar_chave_segmento(df: pd.DataFrame) -> pd.Series:
    """Cria chave única combinando as 3 dimensões: 'C | Baixa Renda | Alta'."""
    return df[SEGMENT_COLS].astype(str).agg(' | '.join, axis=1)


def calcular_metricas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Agrupa por safra_concessao × segmento combinado e calcula:
      - saldo_concedido_total, saldo_atraso_total
      - mix_pct  (% do saldo do segmento na safra)
      - taxa_over30mob3
    """
    df = df.copy()
    df['segmento'] = criar_chave_segmento(df)

    agg = (
        df
        .groupby(['safra_concessao', 'segmento'], observed=True)
        .agg(
            saldo_concedido_total=('saldo_concedido', 'sum'),
            saldo_atraso_total=('saldo_atraso_gt30_mob3', 'sum'),
            qtd_clientes=('id_cliente', 'count'),
        )
        .reset_index()
    )

    # Mix % por safra
    total_safra = agg.groupby('safra_concessao')['saldo_concedido_total'].transform('sum')
    agg['mix_pct'] = agg['saldo_concedido_total'] / total_safra

    # Taxa over30mob3 por segmento/safra
    agg['taxa_over30mob3'] = agg['saldo_atraso_total'] / agg['saldo_concedido_total']

    agg = agg.sort_values(['safra_concessao', 'segmento']).reset_index(drop=True)
    return agg


# ==============================================================================
# PASSO 2.1 - DETECCAO DE OUTLIERS
# ==============================================================================

def detectar_outliers(df: pd.DataFrame, col_valor: str = 'saldo_atraso_gt30_mob3',
                      fator_iqr: float = 3.0) -> pd.DataFrame:
    """
    Detecta outliers usando o método IQR sobre o saldo em atraso,
    filtrado apenas para clientes inadimplentes.
    """
    df_inad = df[df[col_valor] > 0].copy()
    if df_inad.empty:
        return pd.DataFrame()

    q1 = df_inad[col_valor].quantile(0.25)
    q3 = df_inad[col_valor].quantile(0.75)
    iqr = q3 - q1
    limite_sup = q3 + fator_iqr * iqr

    outliers = df_inad[df_inad[col_valor] > limite_sup].copy()
    outliers['limite_iqr_superior'] = limite_sup
    return outliers


# ==============================================================================
# PASSO 3 - DECOMPOSICAO MIX vs PERFORMANCE (MULTIDIMENSIONAL)
# ==============================================================================

def decompor_mix_performance(agg: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    Aplica a Weight-Rate Analysis para cada segmento combinado.

    Fórmulas:
      Efeito Mix(s)         = (Mix_M1(s) - Mix_M0(s)) × Taxa_M0(s)
      Efeito Performance(s) = Mix_M1(s) × (Taxa_M1(s) - Taxa_M0(s))
      Impacto Total(s)      = Efeito Mix(s) + Efeito Performance(s)

    Retorna
    -------
    detail : pd.DataFrame com a contribuição de cada segmento
    resumo : dict com os totais
    """
    safras = sorted(agg['safra_concessao'].unique())
    if len(safras) < 2:
        raise ValueError("São necessárias pelo menos 2 safras para decomposição.")

    m0_label, m1_label = safras[0], safras[1]

    df_m0 = agg[agg['safra_concessao'] == m0_label].set_index('segmento')
    df_m1 = agg[agg['safra_concessao'] == m1_label].set_index('segmento')

    todos_segmentos = sorted(set(df_m0.index) | set(df_m1.index))

    rows = []
    for s in todos_segmentos:
        mix_m0  = df_m0.loc[s, 'mix_pct']          if s in df_m0.index else 0.0
        mix_m1  = df_m1.loc[s, 'mix_pct']          if s in df_m1.index else 0.0
        taxa_m0 = df_m0.loc[s, 'taxa_over30mob3']  if s in df_m0.index else 0.0
        taxa_m1 = df_m1.loc[s, 'taxa_over30mob3']  if s in df_m1.index else 0.0

        efeito_mix  = (mix_m1 - mix_m0) * taxa_m0
        efeito_perf = mix_m1 * (taxa_m1 - taxa_m0)
        impacto_total = efeito_mix + efeito_perf

        rows.append({
            'segmento':             s,
            'mix_M0':               mix_m0,
            'mix_M1':               mix_m1,
            'delta_mix':            mix_m1 - mix_m0,
            'taxa_over30_M0':       taxa_m0,
            'taxa_over30_M1':       taxa_m1,
            'delta_taxa':           taxa_m1 - taxa_m0,
            'efeito_mix':           efeito_mix,
            'efeito_performance':   efeito_perf,
            'impacto_total':        impacto_total,
        })

    detail = pd.DataFrame(rows)

    # Taxas totais ponderadas
    taxa_total_m0 = df_m0['saldo_atraso_total'].sum() / df_m0['saldo_concedido_total'].sum()
    taxa_total_m1 = df_m1['saldo_atraso_total'].sum() / df_m1['saldo_concedido_total'].sum()
    delta_total   = taxa_total_m1 - taxa_total_m0

    efeito_mix_total  = detail['efeito_mix'].sum()
    efeito_perf_total = detail['efeito_performance'].sum()

    resumo = {
        'safra_m0':           m0_label,
        'safra_m1':           m1_label,
        'taxa_total_m0':      taxa_total_m0,
        'taxa_total_m1':      taxa_total_m1,
        'delta_total':        delta_total,
        'efeito_mix_total':   efeito_mix_total,
        'efeito_perf_total':  efeito_perf_total,
        'residuo':            delta_total - (efeito_mix_total + efeito_perf_total),
    }

    return detail, resumo


# ==============================================================================
# PASSO 4 - OUTPUT FORMATADO (TOP 5 SEGMENTOS + RELATÓRIO EXECUTIVO)
# ==============================================================================

def imprimir_relatorio(detail: pd.DataFrame, resumo: dict,
                       outliers: pd.DataFrame, df_raw: pd.DataFrame = None) -> None:
    """Imprime relatório executivo focado nos Top 5 segmentos."""

    sep  = '=' * 80
    sep2 = '-' * 80

    print(f"\n{sep}")
    print("  RELATÓRIO DE DECOMPOSIÇÃO MULTIDIMENSIONAL - over30mob3")
    print(f"  Safras comparadas: {resumo['safra_m0']} (M0) vs {resumo['safra_m1']} (M1)")
    print(sep)

    # -- Resumo do Delta --
    print(f"\n{sep2}")
    print("  1. VARIAÇÃO TOTAL DO over30mob3")
    print(sep2)
    print(f"  Taxa over30mob3 M0  : {resumo['taxa_total_m0']:.4%}")
    print(f"  Taxa over30mob3 M1  : {resumo['taxa_total_m1']:.4%}")
    print(f"  Delta Total         : {resumo['delta_total']:+.4%}")

    # -- Resumo da Decomposição --
    print(f"\n  +-----------------------------------------------------------+")
    print(f"  |  RESUMO DA DECOMPOSIÇÃO                                   |")
    print(f"  +-----------------------------------------------------------+")
    print(f"  |  Efeito Mix (total)         : {resumo['efeito_mix_total']:+.4%}                    |")
    print(f"  |  Efeito Performance (total) : {resumo['efeito_perf_total']:+.4%}                    |")
    print(f"  |  Resíduo                    : {resumo['residuo']:+.4%}                    |")
    print(f"  |  Delta Total                : {resumo['delta_total']:+.4%}                    |")
    print(f"  +-----------------------------------------------------------+")

    pct_mix  = (resumo['efeito_mix_total']  / resumo['delta_total'] * 100) if resumo['delta_total'] != 0 else 0
    pct_perf = (resumo['efeito_perf_total'] / resumo['delta_total'] * 100) if resumo['delta_total'] != 0 else 0
    print(f"\n  Contribuição Mix         : {pct_mix:.1f}% do delta")
    print(f"  Contribuição Performance : {pct_perf:.1f}% do delta")

    # -- Top 5 Segmentos --
    print(f"\n{sep2}")
    print("  2. TOP 5 SEGMENTOS QUE MAIS CONTRIBUÍRAM PARA O AUMENTO")
    print(sep2)

    top5 = detail.nlargest(5, 'impacto_total')

    for rank, (_, row) in enumerate(top5.iterrows(), start=1):
        seg     = row['segmento']
        imp_pp  = row['impacto_total']  * 100  # em p.p.
        mix_pp  = row['efeito_mix']     * 100
        perf_pp = row['efeito_performance'] * 100

        print(f"\n  #{rank}  {seg}")
        print(f"       Impacto Total : {imp_pp:+.4f} p.p.")
        print(f"       Efeito Mix    : {mix_pp:+.4f} p.p.  |  Efeito Performance : {perf_pp:+.4f} p.p.")

        # Frase executiva
        print(f"\n       >> O segmento [{seg}] foi responsável por {imp_pp:+.4f} p.p. de aumento")
        print(f"          na inadimplência total, sendo {mix_pp:+.4f} p.p. por efeito mix")
        print(f"          (concedemos mais) e {perf_pp:+.4f} p.p. por efeito performance")
        print(f"          (pioraram o comportamento).")

    # -- Interpretação --
    top1 = top5.iloc[0]
    print(f"\n{sep2}")
    print("  3. INTERPRETAÇÃO")
    print(sep2)
    print(f"  O segmento que mais contribuiu para a piora foi:")
    print(f"    >> {top1['segmento']}")
    print(f"  com impacto total de {top1['impacto_total']*100:+.4f} p.p.\n")

    if abs(resumo['efeito_mix_total']) > abs(resumo['efeito_perf_total']):
        print("  Em termos agregados, o EFEITO MIX foi dominante.")
        print("  A mudança na composição dos segmentos aprovados (afrouxamento)")
        print("  foi o principal fator de piora da inadimplência.")
    else:
        print("  Em termos agregados, o EFEITO PERFORMANCE foi dominante.")
        print("  A piora no comportamento de pagamento dentro dos segmentos")
        print("  foi o principal fator de aumento da inadimplência.")

    # -- Outliers --
    print(f"\n{sep2}")
    print("  4. DETECÇÃO DE OUTLIERS")
    print(sep2)
    if outliers.empty:
        print("  Nenhum outlier identificado.")
    else:
        print(f"  Foram detectados {len(outliers)} outlier(s).")
        if df_raw is not None:
            total_atraso_m1 = (
                df_raw[df_raw['safra_concessao'] == '2024-02']['saldo_atraso_gt30_mob3'].sum()
            )
            atraso_outliers = outliers['saldo_atraso_gt30_mob3'].sum()
            if total_atraso_m1 > 0:
                impacto = atraso_outliers / total_atraso_m1
                print(f"  Os outliers representam {impacto:.1%} do saldo em atraso da safra M1.")
                print("  Recomenda-se reavaliar excluindo esses registros.")

    print(f"\n{sep}")
    print("  FIM DO RELATÓRIO")
    print(f"{sep}\n")


# ==============================================================================
# EXECUÇÃO PRINCIPAL
# ==============================================================================

if __name__ == '__main__':
    # Passo 1 -- Gerar dados simulados
    print("[>] Gerando dados simulados...")
    df_global = gerar_dados_simulados()
    print(f"  Total de registros: {len(df_global):,}")
    print(f"  Safras: {df_global['safra_concessao'].unique().tolist()}")
    print(f"  Colunas: {df_global.columns.tolist()}")

    # Passo 2 -- Calcular metricas agregadas por segmento
    print("[>] Calculando métricas agregadas por segmento multidimensional...")
    agg = calcular_metricas(df_global)
    n_segmentos = agg['segmento'].nunique()
    print(f"  Total de segmentos únicos (Rating × Renda × Alavancagem): {n_segmentos}")

    # Passo 2.1 -- Detectar outliers
    print("[>] Detectando outliers...")
    outliers = detectar_outliers(df_global)

    # Passo 3 -- Decomposição Mix vs Performance (multidimensional)
    print("[>] Executando decomposição multidimensional Mix vs Performance...")
    detail, resumo = decompor_mix_performance(agg)

    # Passo 4 -- Imprimir relatório executivo (Top 5)
    imprimir_relatorio(detail, resumo, outliers, df_raw=df_global)
