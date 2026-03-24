"""
================================================================================
  ANÁLISE DE DECOMPOSIÇÃO v2.0 - over30mob3 (Machine Learning)
  Descoberta Automática de Segmentos via Decision Tree + RandomizedSearchCV
================================================================================

Este script utiliza a mesma simulação de dados da v1 (com categorias e "bolsão"
em M1), mas substitui a segmentação fixa por um algoritmo de Machine Learning.

Pipeline:
  1. Geração de dados (idêntica à v1)
  2. Transformação de categóricas em Dummy Variables (pd.get_dummies)
  3. Busca de hiperparâmetros (RandomizedSearchCV)
  4. Treinamento da árvore na Safra M1
  5. Extração de regras traduzidas para linguagem de negócios
  6. Detecção de Outliers
  7. Decomposição Weight-Rate nos segmentos ML-descobertos
  8. Relatório Executivo Completo (pronto para leitura por LLM Agents)

Autor : Gerado automaticamente via Antigravity
Data  : 2026-03-24
================================================================================
"""

import sys
import io
import numpy as np
import pandas as pd
from typing import Tuple, List, Dict

from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.model_selection import RandomizedSearchCV

# Forcar UTF-8 no stdout para Windows
if sys.stdout.encoding != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

np.random.seed(42)

# ==============================================================================
# PASSO 1 - GERAÇÃO DOS DADOS SIMULADOS (Cópia da v1)
# ==============================================================================

def gerar_dados_simulados(n_m0: int = 5_000, n_m1: int = 5_500) -> pd.DataFrame:
    dist_rating_m0 = {'A': 0.25, 'B': 0.30, 'C': 0.20, 'D': 0.12, 'E': 0.08, 'F': 0.05}
    dist_rating_m1 = {'A': 0.15, 'B': 0.20, 'C': 0.30, 'D': 0.17, 'E': 0.10, 'F': 0.08}

    dist_renda_m0 = {'Alta Renda': 0.15, 'Media Renda': 0.40, 'Baixa Renda': 0.30, 'Aposentados': 0.15}
    dist_renda_m1 = {'Alta Renda': 0.10, 'Media Renda': 0.35, 'Baixa Renda': 0.40, 'Aposentados': 0.15}

    prob_atraso_base_m0 = {'A': 0.02, 'B': 0.04, 'C': 0.08, 'D': 0.14, 'E': 0.22, 'F': 0.35}
    prob_atraso_base_m1 = {'A': 0.02, 'B': 0.045, 'C': 0.10, 'D': 0.16, 'E': 0.23, 'F': 0.36}

    limite_medio = {'A': 15_000, 'B': 10_000, 'C': 7_000, 'D': 5_000, 'E': 3_500, 'F': 2_000}
    limite_std   = {'A': 5_000,  'B': 3_000,  'C': 2_000, 'D': 1_500, 'E': 1_000, 'F': 800}

    faixas_renda_range = {
        'Alta Renda':  (10_000, 30_000), 'Media Renda': (4_000, 10_000),
        'Baixa Renda': (1_500, 4_000), 'Aposentados': (2_500, 7_000),
    }

    def _prob_atraso_ajustada(rating, classif_renda, faixa_alav, prob_base, safra):
        p = prob_base[rating]
        if classif_renda == 'Baixa Renda': p *= 1.15
        elif classif_renda == 'Alta Renda': p *= 0.85

        if faixa_alav == 'Alta': p *= 1.20
        elif faixa_alav == 'Baixa': p *= 0.85

        if safra == '2024-02' and rating == 'C' and classif_renda == 'Baixa Renda' and faixa_alav == 'Alta':
            p *= 3.5

        return min(p, 0.95)

    def _gerar_safra(safra: str, n: int, dist_rating: dict, dist_renda: dict, prob_base: dict):
        rating_col = np.random.choice(list(dist_rating.keys()), size=n, p=list(dist_rating.values()))
        renda_col  = np.random.choice(list(dist_renda.keys()), size=n, p=list(dist_renda.values()))

        renda_mensal = np.array([np.random.uniform(*faixas_renda_range[rc]) for rc in renda_col]).round(2)
        limite_col = np.array([max(500, np.random.normal(limite_medio[r], limite_std[r])) for r in rating_col]).round(2)
        saldo_col = (limite_col * np.random.uniform(0.50, 1.00, size=n)).round(2)

        razao_alav = saldo_col / renda_mensal
        faixa_alav_col = np.where(razao_alav < 0.30, 'Baixa', np.where(razao_alav <= 0.60, 'Media', 'Alta'))

        inadimplente = np.array([
            np.random.random() < _prob_atraso_ajustada(rating_col[i], renda_col[i], faixa_alav_col[i], prob_base, safra)
            for i in range(n)
        ])
        saldo_atraso = np.where(inadimplente, (saldo_col * np.random.uniform(0.30, 1.00, size=n)).round(2), 0.0)

        return pd.DataFrame({
            'id_cliente':             np.arange(1, n + 1).astype(str),
            'safra_concessao':        safra,
            'rating_inicial':         rating_col,
            'renda_mensal':           renda_mensal,
            'classificacao_renda':    renda_col,
            'saldo_concedido':        saldo_col,
            'faixa_alavancagem':      faixa_alav_col,
            'saldo_atraso_gt30_mob3': saldo_atraso,
            'inadimplente_mob3':      inadimplente.astype(int)
        })

    df_m0 = _gerar_safra('2024-01', n_m0, dist_rating_m0, dist_renda_m0, prob_atraso_base_m0)
    df_m1 = _gerar_safra('2024-02', n_m1, dist_rating_m1, dist_renda_m1, prob_atraso_base_m1)
    df_m1['id_cliente'] = (df_m1['id_cliente'].astype(int) + n_m0).astype(str)

    df = pd.concat([df_m0, df_m1], ignore_index=True)
    
    # Inserir outliers na safra M1 para enriquecer a analise
    outliers = pd.DataFrame({
        'id_cliente':             [str(n_m0 + n_m1 + 1), str(n_m0 + n_m1 + 2)],
        'safra_concessao':        ['2024-02', '2024-02'],
        'rating_inicial':         ['B', 'C'],
        'renda_mensal':           [50_000.00, 60_000.00],
        'classificacao_renda':    ['Alta Renda', 'Alta Renda'],
        'faixa_alavancagem':      ['Alta', 'Alta'],
        'saldo_concedido':        [150_000.00, 200_000.00],
        'saldo_atraso_gt30_mob3': [150_000.00, 200_000.00],
        'inadimplente_mob3':      [1, 1]
    })
    
    df = pd.concat([df, outliers], ignore_index=True)
    return df

# ==============================================================================
# PASSO 2.1 - DETECÇÃO DE OUTLIERS
# ==============================================================================

def detectar_outliers(df: pd.DataFrame, col_valor: str = 'saldo_atraso_gt30_mob3',
                      fator_iqr: float = 3.0) -> pd.DataFrame:
    df_inad = df[df[col_valor] > 0].copy()
    if df_inad.empty: return pd.DataFrame()

    q1 = df_inad[col_valor].quantile(0.25)
    q3 = df_inad[col_valor].quantile(0.75)
    iqr = q3 - q1
    limite_sup = q3 + fator_iqr * iqr

    outliers = df_inad[df_inad[col_valor] > limite_sup].copy()
    outliers['limite_iqr_superior'] = limite_sup
    return outliers

# ==============================================================================
# PASSO 3 - TREINAMENTO DA ÁRVORE COM RANDOM SEARCH E EXTRAÇÃO
# ==============================================================================

def preparar_features(df: pd.DataFrame, feature_cols: List[str]) -> Tuple[pd.DataFrame, List[str]]:
    X = pd.get_dummies(df[feature_cols])
    return X, X.columns.tolist()

def treinar_arvore_hyperopt(df_m1: pd.DataFrame, X_m1: pd.DataFrame) -> Tuple[DecisionTreeClassifier, dict]:
    y = df_m1['inadimplente_mob3'].values
    param_grid = {
        'max_depth': [2, 3, 4],
        'min_samples_leaf': [0.01, 0.03, 0.05, 0.10],
        'criterion': ['gini', 'entropy']
    }
    dt = DecisionTreeClassifier(class_weight='balanced', random_state=42)
    rs = RandomizedSearchCV(dt, param_distributions=param_grid,
                            n_iter=10, cv=3, random_state=42, n_jobs=-1,
                            scoring='roc_auc')
    rs.fit(X_m1, y)
    return rs.best_estimator_, rs.best_params_

def extrair_regras_amigaveis(model: DecisionTreeClassifier, feature_names: List[str], top_n: int = 3) -> List[Dict]:
    tree = model.tree_
    n_nodes = tree.node_count
    
    folhas = []
    for node_id in range(n_nodes):
        if tree.children_left[node_id] == tree.children_right[node_id]:
            counts = tree.value[node_id][0]
            taxa = counts[1] / counts.sum() if counts.sum() > 0 else 0
            folhas.append({
                'leaf_id': node_id,
                'taxa_inad': taxa,
                'n_samples': int(counts.sum())
            })
            
    folhas = sorted(folhas, key=lambda x: x['taxa_inad'], reverse=True)[:top_n]

    def _dfs_path(target_leaf):
        path = []
        def dfs(node, current_path):
            if node == target_leaf:
                path.extend(current_path)
                return True
            if tree.children_left[node] == tree.children_right[node]: return False
            if dfs(tree.children_left[node], current_path + [(node, '<=')]): return True
            if dfs(tree.children_right[node], current_path + [(node, '>')]): return True
            return False
        dfs(0, [])
        return path

    resultado = []
    for info in folhas:
        caminho = _dfs_path(info['leaf_id'])
        rules = []
        raw_ops = []
        
        for node, op in caminho:
            feat_name = feature_names[tree.feature[node]]
            thr = tree.threshold[node]
            
            if "_" in feat_name and not feat_name.startswith('renda') and not feat_name.startswith('saldo'):
                base, valor = feat_name.rsplit('_', 1)
                rule_str = f"[{base}] NÃO É '{valor}'" if op == '<=' else f"[{base}] É '{valor}'"
            else:
                rule_str = f"{feat_name} {op} {thr:,.2f}"
                
            rules.append(rule_str)
            raw_ops.append((feat_name, op, thr))
            
        info['rules'] = rules
        info['rule_text'] = ' E '.join(rules)
        info['raw_ops'] = raw_ops
        resultado.append(info)
        
    return resultado

def aplicar_regras(df: pd.DataFrame, df_encoded: pd.DataFrame, regras: List[Dict]) -> pd.DataFrame:
    df_out = df.copy()
    df_out['segmento_tree'] = 'Outros'
    for idx, regra in enumerate(regras, start=1):
        mask = pd.Series(True, index=df_encoded.index)
        for feat, op, thr in regra['raw_ops']:
            if op == '<=':  mask &= (df_encoded[feat] <= thr)
            else:           mask &= (df_encoded[feat] > thr)
        
        label = f'Segmento ML {idx}'
        df_out.loc[mask & (df_out['segmento_tree'] == 'Outros'), 'segmento_tree'] = label
    return df_out

# ==============================================================================
# PASSO 4 - DECOMPOSIÇÃO (MIX vs PERFORMANCE)
# ==============================================================================

def calcular_decomposicao(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    agg = df.groupby(['safra_concessao', 'segmento_tree'], observed=True).agg(
        saldo_concedido=('saldo_concedido', 'sum'),
        saldo_atraso=('saldo_atraso_gt30_mob3', 'sum'),
        qtd=('id_cliente', 'count'),
    ).reset_index()

    agg['mix_pct'] = agg['saldo_concedido'] / agg.groupby('safra_concessao')['saldo_concedido'].transform('sum')
    agg['taxa_over30mob3'] = agg['saldo_atraso'] / agg['saldo_concedido']

    m0, m1 = '2024-01', '2024-02'
    df_m0 = agg[agg['safra_concessao'] == m0].set_index('segmento_tree')
    df_m1 = agg[agg['safra_concessao'] == m1].set_index('segmento_tree')
    segmentos = sorted(set(df_m0.index) | set(df_m1.index))

    linhas = []
    for s in segmentos:
        mix0  = df_m0.loc[s, 'mix_pct'] if s in df_m0.index else 0.0
        mix1  = df_m1.loc[s, 'mix_pct'] if s in df_m1.index else 0.0
        taxa0 = df_m0.loc[s, 'taxa_over30mob3'] if s in df_m0.index else 0.0
        taxa1 = df_m1.loc[s, 'taxa_over30mob3'] if s in df_m1.index else 0.0

        ef_mix = (mix1 - mix0) * taxa0
        ef_perf = mix1 * (taxa1 - taxa0)

        linhas.append({
            'segmento': s,
            'efeito_mix': ef_mix,
            'efeito_performance': ef_perf,
            'impacto_total': ef_mix + ef_perf
        })
        
    detail = pd.DataFrame(linhas)

    tx0 = df_m0['saldo_atraso'].sum() / df_m0['saldo_concedido'].sum()
    tx1 = df_m1['saldo_atraso'].sum() / df_m1['saldo_concedido'].sum()
    delta = tx1 - tx0

    mix_total = detail['efeito_mix'].sum()
    perf_total = detail['efeito_performance'].sum()

    resumo = {
        'safra_m0': m0, 'safra_m1': m1,
        'taxa_total_m0': tx0, 'taxa_total_m1': tx1, 'delta_total': delta,
        'efeito_mix_total': mix_total, 'efeito_perf_total': perf_total,
        'residuo': delta - (mix_total + perf_total)
    }
    return detail, resumo


# ==============================================================================
# PASSO 5 - OUTPUT FORMATADO PARA LLM
# ==============================================================================

def imprimir_relatorio(regras: List[Dict], detail: pd.DataFrame, 
                       resumo: dict, outliers: pd.DataFrame, df_raw: pd.DataFrame) -> None:
    """Imprime relatório executivo no formato solicitado para o agente interpretador."""
    sep  = '=' * 80
    sep2 = '-' * 80

    print(f"\n{sep}")
    print("  RELATÓRIO DE DECOMPOSIÇÃO ML v2.0 - over30mob3")
    print(f"  Safras comparadas: {resumo['safra_m0']} (M0) vs {resumo['safra_m1']} (M1)")
    print(sep)

    # -- 1. Variação Total --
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

    if resumo['delta_total'] != 0:
        pct_mix  = (resumo['efeito_mix_total']  / resumo['delta_total'] * 100)
        pct_perf = (resumo['efeito_perf_total'] / resumo['delta_total'] * 100)
    else:
        pct_mix = pct_perf = 0

    print(f"\n  Contribuição Mix         : {pct_mix:.1f}% do delta")
    print(f"  Contribuição Performance : {pct_perf:.1f}% do delta")

    # -- 2. Segmentos de Maior Impacto --
    print(f"\n{sep2}")
    print("  2. SEGMENTOS DA ÁRVORE QUE MAIS CONTRIBUÍRAM PARA O AUMENTO")
    print(sep2)

    df_show = detail.sort_values('impacto_total', ascending=False)
    
    # Criar um dicionário mapa para facilitar a busca de regra de negócio
    regras_map = {f"Segmento ML {i+1}": r['rule_text'] for i, r in enumerate(regras)}

    for rank, (_, row) in enumerate(df_show.head(5).iterrows(), start=1):
        seg     = row['segmento']
        imp_pp  = row['impacto_total']  * 100
        mix_pp  = row['efeito_mix']     * 100
        perf_pp = row['efeito_performance'] * 100
        
        regra_text = regras_map.get(seg, "Todos os demais clientes")

        print(f"\n  #{rank}  {seg}")
        print(f"       Regra do Modelo: {regra_text}")
        print(f"       Impacto Total : {imp_pp:+.4f} p.p.")
        print(f"       Efeito Mix    : {mix_pp:+.4f} p.p.  |  Efeito Performance : {perf_pp:+.4f} p.p.")

        # Frase executiva padrão
        print(f"\n       >> O segmento [{seg}] foi responsável por {imp_pp:+.4f} p.p. de aumento")
        print(f"          na inadimplência total, sendo {mix_pp:+.4f} p.p. por efeito mix")
        print(f"          (concedemos mais) e {perf_pp:+.4f} p.p. por efeito performance")
        print(f"          (pioraram o comportamento).")

    # -- 3. Interpretação --
    top1 = df_show.iloc[0]
    print(f"\n{sep2}")
    print("  3. INTERPRETAÇÃO")
    print(sep2)
    print(f"  O segmento que mais contribuiu para a piora foi:")
    print(f"    >> {top1['segmento']}")
    print(f"  (Regra: {regras_map.get(top1['segmento'], 'Base')})")
    print(f"  com impacto total de {top1['impacto_total']*100:+.4f} p.p.\n")

    if abs(resumo['efeito_mix_total']) > abs(resumo['efeito_perf_total']):
        print("  Em termos agregados, o EFEITO MIX foi dominante.")
        print("  A mudança na composição dos segmentos aprovados (afrouxamento)")
        print("  foi o principal fator de piora da inadimplência.")
    else:
        print("  Em termos agregados, o EFEITO PERFORMANCE foi dominante.")
        print("  A piora no comportamento de pagamento dentro dos segmentos")
        print("  foi o principal fator de aumento da inadimplência.")

    # -- 4. Outliers --
    print(f"\n{sep2}")
    print("  4. DETECÇÃO DE OUTLIERS")
    print(sep2)
    if outliers.empty:
        print("  Nenhum outlier identificado.")
    else:
        print(f"  Foram detectados {len(outliers)} outlier(s).")
        total_atraso_m1 = df_raw[df_raw['safra_concessao'] == '2024-02']['saldo_atraso_gt30_mob3'].sum()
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
    # Passo 1
    df = gerar_dados_simulados()
    
    # Passo 2
    cols_modelo = ['rating_inicial', 'classificacao_renda', 'faixa_alavancagem', 'renda_mensal', 'saldo_concedido']
    X_full, feature_names = preparar_features(df, cols_modelo)

    # Passo 2.1
    outliers = detectar_outliers(df)

    # Passo 3
    mask_m1 = df['safra_concessao'] == '2024-02'
    df_m1, X_m1 = df[mask_m1], X_full[mask_m1]
    
    best_model, _ = treinar_arvore_hyperopt(df_m1, X_m1)
    regras = extrair_regras_amigaveis(best_model, feature_names, top_n=3)
    
    # Passo 4
    df_final = aplicar_regras(df, X_full, regras)
    detail, resumo = calcular_decomposicao(df_final)

    # Passo 5
    imprimir_relatorio(regras, detail, resumo, outliers, df)
