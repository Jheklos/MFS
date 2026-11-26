# -*- coding: utf-8 -*-
"""
Script de Avaliação de Parâmetros LSTM (Versão CSV/Pandas)
Funcionalidades:
- Leitura nativa de CSV via Pandas (Ignora 1ª coluna, usa 2ª como alvo)
- K-Fold Cross Validation com LSTM (TensorFlow/Keras)
- Desvio Padrão Real nas Matrizes de Confusão
- Relatório e Logs totalmente em Português
- PRESERVAÇÃO EXATA do layout HTML/CSS + PRINTS LATEX NO TERMINAL
- MAX_TIME infinito

"""

import pandas as pd
import numpy as np
import argparse
import sys
import os
import math
from time import process_time, time
from jinja2 import Template
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import KFold
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, Callback
from tensorflow.keras.optimizers import Adam

# Suprimir warnings do TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

#========================================================================
# MÉTRICAS & UTILITÁRIOS
#========================================================================

def calculate_detection_metrics(cm):
    """Calcula métricas de detecção (assumindo matriz 2x2: Benigno=0, Malware=1)."""
    if cm is None or cm.shape != (2, 2): return None
    TN, FP, FN, TP = float(cm[0, 0]), float(cm[0, 1]), float(cm[1, 0]), float(cm[1, 1])
    total = TN + FP + FN + TP
    if total == 0: return None
    
    metrics = {
        'accuracy': (TP + TN) / total,
        'detection_rate': TP / (TP + FN) if (TP + FN) > 0 else 0,
        'false_positive_rate': FP / (FP + TN) if (FP + TN) > 0 else 0,
        'precision': TP / (TP + FP) if (TP + FP) > 0 else 0,
        'f1_score': 0,
        'TP': int(TP), 'TN': int(TN), 'FP': int(FP), 'FN': int(FN)
    }
    if metrics['precision'] + metrics['detection_rate'] > 0:
        metrics['f1_score'] = 2 * (metrics['precision'] * metrics['detection_rate']) / \
                              (metrics['precision'] + metrics['detection_rate'])
    return metrics

def print_detection_metrics(metrics, title="Métricas"):
    if metrics is None: return
    print(f"\n{'─'*60}\n  📊 {title}\n{'─'*60}")
    print(f"    Taxa de Detecção (Recall):   {metrics['detection_rate']*100:6.2f}%")
    print(f"    Taxa de Falsos Positivos:    {metrics['false_positive_rate']*100:6.2f}%")
    print(f"    Precisão:                    {metrics['precision']*100:6.2f}%")
    print(f"    F1-Score:                    {metrics['f1_score']*100:6.2f}%")
    print(f"    Matriz de Confusão (Méd):    [TN: {metrics['TN']}, FP: {metrics['FP']}]")
    print(f"                                 [FN: {metrics['FN']}, TP: {metrics['TP']}]")
    print(f"{'─'*60}\n")

def print_progress_info(current_iter, total_iter, start_time, detail_str=""):
    percent = 100.0 * current_iter / total_iter if total_iter > 0 else 0
    elapsed = time() - start_time
    rem_str = format_time((elapsed / current_iter) * (total_iter - current_iter)) if current_iter > 0 else "..."
    
    bar_len = 30
    filled = int(bar_len * current_iter / total_iter) if total_iter > 0 else 0
    bar = '█' * filled + '░' * (bar_len - filled)
    sys.stdout.write(f"\r  ⏱️  [{bar}] {percent:.1f}% | {format_time(elapsed)} < {rem_str} | {detail_str}")
    sys.stdout.flush()

def format_time(seconds):
    if seconds < 60: return f"{int(seconds)}s"
    elif seconds < 3600: return f"{int(seconds//60)}m {int(seconds%60)}s"
    return f"{int(seconds//3600)}h {int((seconds%3600)//60)}m"

#========================================================================
# LEITURA DO DATASET (CSV COM PANDAS)
#========================================================================

def load_csv_dataset(filepath, sep=';'):
    """
    Lê dataset CSV, ignora a 1ª coluna (nomes dos arquivos) 
    e usa a 2ª coluna como alvo (1 = Malware, 0 = Benigno).
    """
    print(f"📂 Carregando dataset: {filepath} (Separador: '{sep}')")
    df = pd.read_csv(filepath, sep=sep)
    
    if df.shape[1] < 2:
        raise ValueError(f"O dataset deve ter pelo menos 2 colunas. Encontradas: {df.shape[1]}. Verifique se o separador ('{sep}') está correto.")
    
    # 1. Ignorar a primeira coluna (índice 0: nomes dos arquivos)
    df = df.iloc[:, 1:]
    
    # 2. A nova primeira coluna (originalmente a 2ª) é a classe alvo
    target_col = df.columns[0]
    y = df[target_col].values
    
    # 3. O restante das colunas são as features
    X = df.drop(columns=[target_col]).values
    
    print(f"   ✅ Sucesso: {X.shape[0]} amostras, {X.shape[1]} features.")
    print(f"   📊 Distribuição de classes: {dict(zip(*np.unique(y, return_counts=True)))}")
    return y, X

#========================================================================
# DIAGNÓSTICO E ESTIMATIVA
#========================================================================

def estimate_and_filter_configs(X, configs_to_test, k_folds):
    n_samples, n_features = X.shape
    base_factor = 5.0e-6  # Fator base ajustado para LSTM (mais lento que RF)
    #MAX_TIME = 28800  # 8 horas (LSTM é mais lento)
    MAX_TIME = float('inf') #caso nao queira que pule
    
    configs_kept = []
    skipped_info = {}
    
    print(f"\n{'='*80}\n⏱️  ESTIMATIVA DE TEMPO INTELIGENTE\n{'='*80}")
    total_est = 0
    total_iters = 0
    
    for cfg in configs_to_test:
        units, dropout, epochs = cfg
        iters_config = k_folds
        
        # Estimativa simplificada de complexidade do LSTM
        est_time = base_factor * units * n_samples * n_features * epochs * iters_config
        
        cfg_name = config_str(cfg)
        
        if est_time > MAX_TIME:
            skipped_info[cfg] = {'reason': 'Descartado (Muito Lento)', 'detail': f'Est: {format_time(est_time)}'}
            print(f"  ⚠️  Pulando {cfg_name}: Est. {format_time(est_time)} > Limite")
            continue
        
        total_est += est_time
        total_iters += iters_config
        configs_kept.append(cfg)
        print(f"  > Aceito {cfg_name:<35}: ~{format_time(est_time)}")

    print(f"\n  ⏱️  Tempo Total Est.: ~{format_time(total_est)}")
    print("="*80 + "\n")
    return configs_kept, skipped_info, total_iters

def diagnose_lstm_performance(results, config_name):
    diagnosis = {'status': 'unknown', 'problem': None, 'explanation': '', 'recommendation': ''}
    if not results: return diagnosis

    acc_test = results.get('accuracy_test', 0)
    acc_train = results.get('accuracy_train', 0)
    std = results.get('std_test', 0)
    cm = results.get('confusion_matrix_test', None)
    
    det_rate, fpr = 0, 0
    if cm is not None and cm.size == 4:
        TN, FP, FN, TP = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        pos, neg = TP + FN, TN + FP
        det_rate = TP / pos if pos > 0 else 0
        fpr = FP / neg if neg > 0 else 0

    if acc_train > 99.0 and (acc_train - acc_test) > 15.0:
        diagnosis['status'] = 'critical'
        diagnosis['problem'] = 'Overfitting Severo'
        diagnosis['explanation'] = f"A LSTM memorizou o treino ({acc_train:.1f}%) mas falha em generalizar ({acc_test:.1f}%)."
        diagnosis['recommendation'] = "Aumentar dropout ou reduzir epochs/units."
    elif acc_train < 60.0 and acc_test < 60.0:
        diagnosis['status'] = 'critical'
        diagnosis['problem'] = 'Underfitting'
        diagnosis['explanation'] = f"O modelo falhou em aprender padrões básicos (Acc: {acc_train:.1f}%)."
        diagnosis['recommendation'] = "Aumentar units ou epochs."
    elif det_rate < 0.05:
        diagnosis['status'] = 'critical'
        diagnosis['problem'] = 'Colapso de Classe'
        diagnosis['explanation'] = "O modelo prediz tudo como uma única classe (provavelmente a majoritária)."
        diagnosis['recommendation'] = "Usar class_weight='balanced' ou ajustar learning rate."
    elif std > 12.0:
        diagnosis['status'] = 'unstable'
        diagnosis['problem'] = 'Alta Variância'
        diagnosis['explanation'] = f"Resultados flutuam drasticamente (±{std:.1f}%) entre os folds."
        diagnosis['recommendation'] = "Aumentar epochs ou ajustar learning rate."
    elif acc_test > 90.0:
        diagnosis['status'] = 'good'
        diagnosis['problem'] = None
        diagnosis['explanation'] = f"Performance Excelente ({acc_test:.1f}%) com detecção balanceada."
        diagnosis['recommendation'] = "Modelo adequado para produção."
    else:
        diagnosis['status'] = 'good'
        diagnosis['problem'] = None
        diagnosis['explanation'] = f"Modelo estável com acurácia decente ({acc_test:.1f}%)."
        diagnosis['recommendation'] = "Tente ajustar units ou dropout."
    return diagnosis

#========================================================================
# PLOTAGEM E LSTM CORE
#========================================================================

def config_str(cfg):
    units, dropout, epochs = cfg
    return f"units={units}, dropout={dropout}, epochs={epochs}"

def plot_and_save_cm(cm_mean, cm_std, title, filename):
    if cm_mean is None: return
    cm_sum = cm_mean.sum(axis=1)[:, np.newaxis]
    with np.errstate(divide='ignore', invalid='ignore'):
        cm_pct = cm_mean.astype('float') / cm_sum * 100
    cm_pct = np.nan_to_num(cm_pct)
    
    if cm_std is not None:
        with np.errstate(divide='ignore', invalid='ignore'):
             cm_std_pct = cm_std.astype('float') / cm_sum * 100
        cm_std_pct = np.nan_to_num(cm_std_pct)
        annot = (np.asarray(["{0:.1f}%\n±{1:.2f}%".format(m, s) for m, s in zip(cm_pct.flatten(), cm_std_pct.flatten())])).reshape(cm_pct.shape)
    else:
        annot = np.array([[f'{v:.1f}%' for v in r] for r in cm_pct])

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_pct, annot=annot, fmt='', cmap=plt.cm.Blues, cbar_kws={'label': 'Porcentagem (%)'}, annot_kws={"size": 12, "weight": "bold"})
    
    # Rótulos atualizados para refletir 0=Benigno, 1=Malware
    plt.yticks([0.5, 1.5], ['Benigno (0)', 'Malware (1)'], va='center', fontsize=10)
    plt.xticks([0.5, 1.5], ['Prev 0', 'Prev 1'], fontsize=10)
    
    plt.title(title, fontsize=11, pad=15, fontweight='bold')
    plt.ylabel('Rótulo Real', fontsize=10, fontweight='bold')
    plt.xlabel('Rótulo Previsto', fontsize=10, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

class ProgressCallback(Callback):
    def __init__(self, callback_fn):
        super().__init__()
        self.callback_fn = callback_fn
    
    def on_epoch_end(self, epoch, logs=None):
        if self.callback_fn:
            self.callback_fn()

def lstmKfold(y, X, units, dropout, epochs, k_folds, callback=None):
    np.random.seed(1)
    tf.random.set_seed(1)
    
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=1)
    acc_tr, acc_te, t_tr, t_te = [], [], [], []
    cms_te = []
    labels = np.unique(y)
    
    # Normalizar features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Reshape para LSTM: [samples, timesteps, features]
    # Tratando cada feature como um timestep
    n_samples, n_features = X_scaled.shape
    X_lstm = X_scaled.reshape((n_samples, n_features, 1))
    
    for tr_idx, te_idx in kf.split(X_lstm):
        X_tr, X_te = X_lstm[tr_idx], X_lstm[te_idx]
        y_tr, y_te = y[tr_idx], y[te_idx]
        
        t0 = process_time()
        
        # Construir modelo LSTM
        model = Sequential([
            LSTM(units, input_shape=(n_features, 1), return_sequences=False),
            Dropout(dropout),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001),
                     loss='binary_crossentropy',
                     metrics=['accuracy'])
        
        # Early stopping para evitar overfitting
        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        
        # Callback de progresso
        progress_cb = ProgressCallback(callback) if callback else None
        callbacks = [early_stop]
        if progress_cb:
            callbacks.append(progress_cb)
        
        # Treinar modelo
        model.fit(X_tr, y_tr,
                 epochs=epochs,
                 batch_size=32,
                 validation_split=0.2,
                 callbacks=callbacks,
                 verbose=0)
        
        t1 = process_time()
        
        # Predições
        p_lbl_tr = (model.predict(X_tr, verbose=0) > 0.5).astype(int).flatten()
        t2 = process_time()
        p_lbl_te = (model.predict(X_te, verbose=0) > 0.5).astype(int).flatten()
        t3 = process_time()
        
        acc_tr.append(accuracy_score(y_tr, p_lbl_tr) * 100.0)
        acc_te.append(accuracy_score(y_te, p_lbl_te) * 100.0)
        t_tr.append(t1 - t0)
        t_te.append(t3 - t2)
        cms_te.append(confusion_matrix(y_te, p_lbl_te, labels=labels))
    
           
    return np.mean(acc_tr), np.std(acc_tr), np.mean(acc_te), np.std(acc_te), \
           np.mean(t_tr), np.std(t_tr), np.mean(t_te), np.std(t_te), \
           np.std(cms_te, axis=0), np.mean(cms_te, axis=0), acc_tr, acc_te

class lstmParameters():
    def main(self, dataset_path, sep=';'):
        y, X = load_csv_dataset(dataset_path, sep)

        # Grid de configurações LSTM
        configs_to_test = [
            (32, 0.2, 50),
            (32, 0.3, 100),
            (64, 0.2, 50),
            (64, 0.3, 100),
            (128, 0.3, 50),
            (128, 0.4, 100)
        ]
        k_folds = 10
        
        configs_run, skip_info, tot_iters = estimate_and_filter_configs(X, configs_to_test, k_folds)
        if not configs_run: return None, {}, skip_info

        min_acc, max_acc = 101, -1
        max_res, min_res = {}, {}
        res = {}
        all_runs = []  # 👈 NOVO: Lista para acumular todas as configurações
        start_t = time()
        curr_iter = 0
        def cb(): 
            nonlocal curr_iter
            curr_iter += 1
            print_progress_info(curr_iter, tot_iters, start_t, "Executando...")

        for cfg in configs_run:
            units, dropout, epochs = cfg
            print_progress_info(curr_iter, tot_iters, start_t, f"Config: {config_str(cfg)}")
            
            # 👇 MODIFICADO: Agora recebe folds_tr e folds_te também
            (mtr, str_, mte, ste, mttr, sttr, mtte, stte, stm, mcm, folds_tr, folds_te) = \
                lstmKfold(y, X, units, dropout, epochs, k_folds, cb)
            
            sys.stdout.write("\r" + " "*100 + "\r")
            
            dm = calculate_detection_metrics(mcm)
            print(f"✅ Concluído: {config_str(cfg)} | Acc Teste: {mte:.2f}% ± {ste:.2f}%")
            if dm: print_detection_metrics(dm, f"Resultados {config_str(cfg)}")
            
            diag = diagnose_lstm_performance({'accuracy_train': mtr, 'accuracy_test': mte, 'std_test': ste, 'confusion_matrix_test': mcm}, config_str(cfg))
            
            dat = {
                "accuracy_train": mtr, "std_train": str_, "accuracy_test": mte, "std_test": ste,
                "time_train": mttr, "std_time_train": sttr, "time_test": mtte, "std_time_test": stte,
                "units": units, "dropout": dropout, "epochs": epochs,
                "confusion_matrix_test": mcm, "confusion_matrix_std": stm, 
                "diagnosis": diag, "config_id": cfg,
                "folds_acc_train": folds_tr,   # 👈 NOVO
                "folds_acc_test": folds_te     # 👈 NOVO
            }
            
            res[cfg] = {"max_test": dat, "min_test": dat}
            all_runs.append(dat)               # 👈 NOVO: acumula esta configuração
            
            if mte > max_acc: max_acc = mte; max_res = dat.copy()
            if mte < min_acc: min_acc = mte; min_res = dat.copy()

        print_progress_info(tot_iters, tot_iters, start_t, "Pronto!")
        print("\n")
        glob = {"max": max_res, "min": min_res}
        self.print_terminal_summary(glob, y)
        # 👇 NOVO: Imprime acurácia de cada dobra
        self.print_fold_accuracies(all_runs, k_folds=k_folds, latex=True, csv_path='lstm_acc_por_dobra.csv')
        return glob, res, skip_info

    def print_terminal_summary(self, global_results, y):
        def fmt(m, s): return f"{m:.2f} ± {s:.2f}"
        best, worst = global_results['max'], global_results['min']
        
        print("\n==========================================")
        print("RESUMO (formatado para HTML / LaTeX-like)")
        print("==========================================")
        print(f"& Melhor: {config_str(best['config_id'])} & {fmt(best['accuracy_train'], best['std_train'])} & {fmt(best['accuracy_test'], best['std_test'])} & {fmt(best['time_train'], best['std_time_train'])} & {fmt(best['time_test'], best['std_time_test'])} \\\\")
        print(f"& Pior:   {config_str(worst['config_id'])} & {fmt(worst['accuracy_train'], worst['std_train'])} & {fmt(worst['accuracy_test'], worst['std_test'])} & {fmt(worst['time_train'], worst['std_time_train'])} & {fmt(worst['time_test'], worst['std_time_test'])} \\\\")
        print("==========================================\n")

        # ==========================================
        # CONVERSÃO PARA PORCENTAGEM (MÉDIA E DESVIO)
        # ==========================================
        def to_percent(cm_mean, cm_std):
            pct_mean = np.zeros_like(cm_mean, dtype=float)
            pct_std = np.zeros_like(cm_std, dtype=float)
            for i in range(cm_mean.shape[0]):
                row_sum = cm_mean[i].sum()
                if row_sum > 0:
                    pct_mean[i, :] = (cm_mean[i, :] / row_sum) * 100.0
                    pct_std[i, :] = (cm_std[i, :] / row_sum) * 100.0
            return pct_mean, pct_std

        bm_abs = best.get('confusion_matrix_test')
        bs_abs = best.get('confusion_matrix_std')
        wm_abs = worst.get('confusion_matrix_test')
        ws_abs = worst.get('confusion_matrix_std')
        
        if bm_abs is None or wm_abs is None:
            print("Aviso: matriz de confusão melhor/pior não disponível.")
            return

        bm, bs = to_percent(bm_abs, bs_abs)
        wm, ws = to_percent(wm_abs, ws_abs)
        
        labels = sorted(np.unique(y))
        n = bm.shape[0]
        
        # ==========================================
        # 1) MATRIZES DE CONFUSÃO (ordem natural dos rótulos)
        # ==========================================
        print("MATRIZES DE CONFUSÃO (porcentagem) — formato LaTeX-like\n")
        for i in range(n):
            row_label = labels[i] if labels is not None else f"R{i}"
            best_elems = [f"{bm[i,j]:.2f} ± {bs[i,j]:.2f}" for j in range(n)]
            worst_elems = [f"{wm[i,j]:.2f} ± {ws[i,j]:.2f}" for j in range(n)]
            
            line_parts = [f" & {row_label} & "]
            line_parts.append(" & ".join(best_elems))
            line_parts.append(" & ")
            line_parts.append(" & ".join(worst_elems))
            line = "".join(line_parts) + " \\\\"
            print(line)
        print("\n(As células são mostradas como: média ± desvio padrão — porcentagem por linha)\n")
            
        # ==========================================
        # 2) LÓGICA ROBUSTA PARA DATASET BINÁRIO (0=Benigno, 1=Malware)
        # ==========================================
        if len(labels) == 2:
            sorted_labels = sorted(labels)
            
            class_names = {
                sorted_labels[0]: "B.",
                sorted_labels[1]: "M."
            }
            
            ordem_classes = [sorted_labels[1], sorted_labels[0]]
            
            def get_idx(label_val):
                return int(np.where(labels == label_val)[0][0])

            # ==========================================
            # 2a) MATRIZES NA ORDEM "M" (Maligno em cima)
            # ==========================================
            print("MATRIZES DE CONFUSÃO (porcentagem) — formato LaTeX-like M \n")
            for i in ordem_classes:
                row_label = class_names[i]
                idx_i = get_idx(i)
                
                best_elems = []
                worst_elems = []
                for j in ordem_classes:
                    idx_j = get_idx(j)
                    if i == j:
                        best_elems.append(f"\\textbf{{{bm[idx_i, idx_j]:.2f} ± {bs[idx_i, idx_j]:.2f}}}")
                        worst_elems.append(f"\\textbf{{{wm[idx_i, idx_j]:.2f} ± {ws[idx_i, idx_j]:.2f}}}")
                    else:
                        best_elems.append(f"{bm[idx_i, idx_j]:.2f} ± {bs[idx_i, idx_j]:.2f}")
                        worst_elems.append(f"{wm[idx_i, idx_j]:.2f} ± {ws[idx_i, idx_j]:.2f}")
                
                line_parts = [f" & {row_label} & "]
                line_parts.append(" & ".join(best_elems))
                line_parts.append(" & ")
                line_parts.append(" & ".join(worst_elems))
                print("".join(line_parts) + " \\\\")

            # ==========================================
            # 2b) MATRIZES NA ORDEM "M INVERTIDA"
            # ==========================================
            print("\nMATRIZES DE CONFUSÃO (porcentagem) — formato LaTeX-like M invertida \n")
            for i in ordem_classes:
                row_label = class_names[i]
                idx_i = get_idx(i)
                
                best_elems = []
                worst_elems = []
                for j in ordem_classes:
                    idx_j = get_idx(j)
                    if i == j:
                        best_elems.append(f"\\textbf{{{bm[idx_i, idx_j]:.2f} ± {bs[idx_i, idx_j]:.2f}}}")
                        worst_elems.append(f"\\textbf{{{wm[idx_i, idx_j]:.2f} ± {ws[idx_i, idx_j]:.2f}}}")
                    else:
                        best_elems.append(f"{bm[idx_j, idx_i]:.2f} ± {bs[idx_j, idx_i]:.2f}")
                        worst_elems.append(f"{wm[idx_j, idx_i]:.2f} ± {ws[idx_j, idx_i]:.2f}")
                
                line_parts = [f" & {row_label} & "]
                line_parts.append(" & ".join(best_elems))
                line_parts.append(" & ")
                line_parts.append(" & ".join(worst_elems))
                print("".join(line_parts) + " \\\\")

    def print_fold_accuracies(self, all_runs, k_folds=10, latex=False, csv_path=None):
        """Imprime a acurácia individual de cada dobra (teste) para cada configuração do LSTM."""
        if not all_runs:
            return

        print("\n" + "=" * 78)
        print(f"📋 ACURÁCIA INDIVIDUAL POR DOBRA (LSTM - {k_folds}-Fold)")
        print("=" * 78)

        for r in all_runs:
            folds = r.get('folds_acc_test', [])
            folds_tr = r.get('folds_acc_train', [])
            cfg_name = config_str(r['config_id'])
            
            print(f"\n  Config: {cfg_name}")
            print("  " + "-" * 62)
            print(f"  {'Dobra':<8}{'Acc Treino (%)':>18}{'Acc Teste (%)':>18}")
            print("  " + "-" * 62)
            for i, acc in enumerate(folds, start=1):
                acc_t = folds_tr[i - 1] if i - 1 < len(folds_tr) else float('nan')
                print(f"  {i:<8}{acc_t:>18.2f}{acc:>18.2f}")
            print("  " + "-" * 62)
            if len(folds) > 0:
                print(f"  {'Média':<8}{np.mean(folds_tr):>18.2f}{np.mean(folds):>18.2f}")
                print(f"  {'Desvio':<8}{np.std(folds_tr):>18.2f}{np.std(folds):>18.2f}")
                print(f"  {'Mín/Máx':<8}{'':>18}{min(folds):>8.2f} /{max(folds):>9.2f}")
        print("\n" + "=" * 78 + "\n")

        # ---- Versão LaTeX (uma linha por configuração) ----
        if latex:
            print("ACURÁCIA POR DOBRA — formato LaTeX-like\n")
            header = " & Config & " + " & ".join(f"F{i}" for i in range(1, k_folds + 1))
            print(header + " & Média ± DP \\\\")
            for r in all_runs:
                folds = r.get('folds_acc_test', [])
                cfg_name = config_str(r['config_id'])
                cells = " & ".join(f"{v:.2f}" for v in folds)
                print(f" & {cfg_name} & {cells} & {np.mean(folds):.2f} ± {np.std(folds):.2f} \\\\")
            print()

        # ---- Exporta CSV ----
        if csv_path:
            with open(csv_path, 'w', encoding='utf-8') as f:
                f.write("units,dropout,epochs," + ",".join(f"Fold_{i}" for i in range(1, k_folds + 1)) + ",Media,Desvio\n")
                for r in all_runs:
                    folds = r.get('folds_acc_test', [])
                    f.write(f"{r['units']},{r['dropout']},{r['epochs']},"
                            + ",".join(f"{v:.4f}" for v in folds)
                            + f",{np.mean(folds):.4f},{np.std(folds):.4f}\n")
            print(f"✅ Acurácias por dobra do LSTM salvas em: {csv_path}\n")

#========================================================================
# GERAÇÃO DO RELATÓRIO HTML
#========================================================================
def generate_html_report(global_results, config_results, skipped_info, output_file='lstm_report.html'):
    if not global_results or not global_results.get('max'): return
    script_dir = os.path.dirname(os.path.abspath(__file__))
    img_dir = os.path.join(script_dir, 'lstm_report_images')
    os.makedirs(img_dir, exist_ok=True)
    
    best_cfg = global_results['max']['config_id']
    img_best = os.path.join('lstm_report_images', 'cm_best.png')
    plot_and_save_cm(global_results['max']['confusion_matrix_test'], global_results['max']['confusion_matrix_std'], f"Melhor: {config_str(best_cfg)}", os.path.join(script_dir, img_best))

    html_template = r"""
    <!DOCTYPE html>
    <html lang="pt-br">
    <head>
        <meta charset="UTF-8"><title>Dashboard LSTM</title>
        <style>
            body { font-family: 'Segoe UI', sans-serif; background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); min-height: 100vh; color: #333; margin: 0; padding: 20px; }
            .container { max-width: 1200px; margin: 0 auto; }
            .header { background: rgba(255,255,255,0.95); border-radius: 15px; padding: 30px; text-align: center; margin-bottom: 30px; }
            .header h1 { color: #1e3c72; margin: 0; }
            .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(350px, 1fr)); gap: 20px; }
            .card { background: rgba(255,255,255,0.95); border-radius: 15px; padding: 25px; box-shadow: 0 8px 32px rgba(0,0,0,0.1); }
            .card.best { border-left: 8px solid #28a745; }
            .card.worst { border-left: 8px solid #dc3545; }
            .metric { display: flex; justify-content: space-between; padding: 10px 0; border-bottom: 1px solid #eee; }
            .metric:last-child { border-bottom: none; }
            .val { font-weight: bold; color: #1e3c72; }
            img { max-width: 100%; border-radius: 8px; margin-top: 15px; }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>LSTM - Relatório de Avaliação</h1>
                <p>Avaliação de hiperparâmetros via K-Fold Cross Validation (0=Benigno, 1=Malware)</p>
            </div>
            <div class="grid">
                <div class="card best">
                    <h2>🏆 Melhor Configuração</h2>
                    <div class="metric"><span>Parâmetros:</span><span class="val">{{ global_results.max.units }} units, dropout={{ global_results.max.dropout }}, epochs={{ global_results.max.epochs }}</span></div>
                    <div class="metric"><span>Acurácia Treino:</span><span class="val">{{ "%.2f"|format(global_results.max.accuracy_train) }}% ± {{ "%.2f"|format(global_results.max.std_train) }}%</span></div>
                    <div class="metric"><span>Acurácia Teste:</span><span class="val">{{ "%.2f"|format(global_results.max.accuracy_test) }}% ± {{ "%.2f"|format(global_results.max.std_test) }}%</span></div>
                    <div class="metric"><span>Tempo Treino:</span><span class="val">{{ "%.2f"|format(global_results.max.time_train) }}s</span></div>
                    <img src="{{ img_best }}" alt="Matriz de Confusão Melhor">
                </div>
                <div class="card worst">
                    <h2>📉 Pior Configuração</h2>
                    <div class="metric"><span>Parâmetros:</span><span class="val">{{ global_results.min.units }} units, dropout={{ global_results.min.dropout }}, epochs={{ global_results.min.epochs }}</span></div>
                    <div class="metric"><span>Acurácia Treino:</span><span class="val">{{ "%.2f"|format(global_results.min.accuracy_train) }}% ± {{ "%.2f"|format(global_results.min.std_train) }}%</span></div>
                    <div class="metric"><span>Acurácia Teste:</span><span class="val">{{ "%.2f"|format(global_results.min.accuracy_test) }}% ± {{ "%.2f"|format(global_results.min.std_test) }}%</span></div>
                    <div class="metric"><span>Tempo Treino:</span><span class="val">{{ "%.2f"|format(global_results.min.time_train) }}s</span></div>
                </div>
            </div>
        </div>
    </body>
    </html>
    """
    
    template = Template(html_template)
    rendered = template.render(global_results=global_results, img_best=img_best)
    
    output_path = os.path.join(script_dir, output_file)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(rendered)
    print(f"✅ Relatório HTML gerado com sucesso: {output_path}")

#========================================================================
# CLI
#========================================================================
def setOpts(argv):
    parser = argparse.ArgumentParser(description='Testador de Parâmetros LSTM (CSV)')
    parser.add_argument('-dataset', dest='dataset', required=True, help='Caminho para o arquivo CSV.')
    parser.add_argument('-sep', dest='sep', default=';', help='Separador do CSV (padrão: ";"). Use "," se for vírgula.')
    return parser.parse_args(argv)

if __name__ == "__main__":
    args = setOpts(sys.argv[1:])
    experiment = lstmParameters()
    glob, res, skip = experiment.main(args.dataset, args.sep)
    generate_html_report(glob, res, skip)
