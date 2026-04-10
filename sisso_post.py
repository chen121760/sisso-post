# sisso_post.py
"""
Post‑processing utility for SISSO output files.

This script automates the workflow you described:
    0.  Creates a working directory (default: "sisso_workdir")
    1.  Reads `train.dat`, renames the header columns a, b, c… and saves
        the mapping with character counts.
    2.  Copies the required files (`train.dat`, `verify.dat`,
        `SIS_subspaces/Uspace.expressions`, and the matching
        `top*D002`/`top*D002_coeff`) into the working directory.
    3.  Replaces the original feature names in `Uspace.expressions` with
        their new letter names (longest names replaced first) and writes
        `feature.csv` with index, renamed formula, and SIS_score.
    4.  Builds linear models from `top*D002` + `top*D002_coeff`, using the
        features from **feature.csv**, and stores them in `models.csv`
        along with the RMSE / MaxAE reported by SISSO.
    5.  Evaluates the top‑N models (user selectable) on `train.dat` &
        `verify.dat`, computes RMSE, MaxAE, R² for train, and appends the
        metrics to `models.csv`.
    6.  Generates scatter plots (b_pred vs b_true) for each evaluated
        model, saving them as `plots/fitting_###.png`.

Run with ‑h/‑‑help for CLI options.

Dependencies
------------
* Python >= 3.8
* pandas, numpy, matplotlib
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import glob
import math
from pathlib import Path
from string import ascii_lowercase
from itertools import product

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import logging

# ╭──────────────────────────────────────────────╮
# │                 Utilities                    │
# ╰──────────────────────────────────────────────╯

def generate_letter_series(n: int) -> list[str]:
    """Return a list ["a", "b", ...] long enough to cover *n* names."""
    if n <= 26:
        return list(ascii_lowercase[:n])
    letters = list(ascii_lowercase)
    two_letter = ["".join(p) for p in product(ascii_lowercase, repeat=2)]
    return letters + two_letter[: n - len(letters)]


def read_header_names(path: Path) -> list[str]:
    """Read the first whitespace‑separated line from *path* as names."""
    with path.open("r") as f:
        header_line = f.readline().strip()
    return header_line.split()


def make_name_map(original: list[str]) -> pd.DataFrame:
    """Return DF with columns original_name, new_name, char_len."""
    letters = generate_letter_series(len(original))
    df = pd.DataFrame({
        "original_name": original,
        "new_name": letters,
    })
    df["char_len"] = df.original_name.str.len()
    return df


def copy_required_files(workdir: Path, train: Path, verify: Path) -> tuple[Path, Path, Path, Path]:
    """Copy and return paths for train, verify, top_file, coeff_file."""
    workdir.mkdir(exist_ok=True)

    # Copy train/verify
    train_copy = workdir / train.name
    verify_copy = workdir / verify.name
    shutil.copy2(train, train_copy)
    shutil.copy2(verify, verify_copy)

    # Find top*D00* (+ coeff) relative to current dir (Models or pwd)
    top_pattern = "top*D00*"
    coeff_pattern = "top*D00*_coeff"

    top_candidates = glob.glob(f"**/{top_pattern}", recursive=True)
    if not top_candidates:
        raise FileNotFoundError("No top*D00* file found")
    top_path = Path(sorted(top_candidates)[0])

    coeff_candidates = glob.glob(f"**/{coeff_pattern}", recursive=True)
    if not coeff_candidates:
        raise FileNotFoundError("No top*D00*_coeff file found")
    coeff_path = Path(sorted(coeff_candidates)[0])

    top_copy = workdir / top_path.name
    coeff_copy = workdir / coeff_path.name
    shutil.copy2(top_path, top_copy)
    shutil.copy2(coeff_path, coeff_copy)

    # Uspace.expressions
    uspace_src = Path("SIS_subspaces/Uspace.expressions")
    if not uspace_src.exists():
        raise FileNotFoundError("SIS_subspaces/Uspace.expressions not found")
    uspace_copy = workdir / uspace_src.name
    shutil.copy2(uspace_src, uspace_copy)

    return train_copy, verify_copy, top_copy, coeff_copy


def replace_feature_names(expr: str, mapping: pd.DataFrame) -> str:
    """Replace original names in *expr* with new names."""
    original_expr = expr
    
    for _, row in mapping.sort_values("char_len", ascending=False).iterrows():
        original_name = row.original_name
        new_name = row.new_name
        
        # 使用更精确的正则表达式替换
        parts = expr.split("(")
        for i in range(len(parts)):
            if i > 0:  # 添加回开括号
                parts[i] = "(" + parts[i]
            
            # 替换表达式中的名称
            # 处理连字符问题
            pattern = f"(^|[^A-Za-z0-9_\\-]){re.escape(original_name)}([^A-Za-z0-9_\\-]|$)"
            parts[i] = re.sub(pattern, f"\\1{new_name}\\2", parts[i])
        
        expr = "".join(parts)
        
        # 如果正则替换失败，尝试直接替换完整名称
        if original_name in expr:
            expr = expr.replace(original_name, new_name)
    
    # 调试输出
    if expr != original_expr:
        print(f"替换: '{original_expr}' -> '{expr}'")
    
    return expr

def build_feature_csv(uspace_path: Path, mapping: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    """Parse Uspace.expressions and write feature.csv; return DF."""
    ids = []
    formulas_new = []
    sis_scores = []
    formulas_orig = []

    with uspace_path.open() as f:
        for idx, line in enumerate(f, start=1):
            if not line.strip():
                continue
            expr_part, _, score_part = line.partition("SIS_score")
            expr = expr_part.strip()
            score = float(score_part.split("=")[-1]) if score_part else float("nan")
            formulas_orig.append(expr)
            formulas_new.append(replace_feature_names(expr, mapping))
            ids.append(idx)
            sis_scores.append(score)

    df = pd.DataFrame({
        "feature_id": ids,
        "formula_original": formulas_orig,
        "formula": formulas_new,
        "SIS_score": sis_scores,
    })
    df.to_csv(out_csv, index=False)
    return df

# ╭──────────────────────────────────────────────╮
# │          Model assembly & evaluation         │
# ╰──────────────────────────────────────────────╯

FUNC_MAP = {
    "log": np.log,
    "exp": np.exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "cbrt": np.cbrt,  # 添加cbrt函数
}


def process_data_file(file_path: Path, mapping_df: pd.DataFrame) -> pd.DataFrame:
    """处理数据文件，转换特征名称"""
    # 读取原始数据，第一列保持为字符串，其他列转换为float
    df = pd.read_csv(file_path, sep=r'\s+', skiprows=1, names=mapping_df.original_name.tolist())
    
    # 将除第一列外的所有列转换为float
    for col in df.columns[1:]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # 创建新的DataFrame，使用新的特征名称
    new_df = pd.DataFrame()
    for orig_name, new_name in zip(mapping_df.original_name, mapping_df.new_name):
        new_df[new_name] = df[orig_name]
    
    return new_df

def safe_eval_formula(df: pd.DataFrame, formula: str) -> pd.Series:
    """
    只用 numpy 向量化 eval，不用 pandas 的 eval。
    """
    # 预处理公式
    expr = formula.replace('^', '**')
    expr = re.sub(r'\(([^()]+)\)', r'(\1)', expr)
    expr = re.sub(r'(\*\*-1)', r'**-1', expr)
    expr = re.sub(r'\s+', '', expr)

    # 构建安全环境
    safe_dict = {**FUNC_MAP}
    for col in df.columns[1:]:
        safe_dict[col] = df[col].values.astype(float)
    if 'name' in df.columns:
        safe_dict['name'] = df['name'].values

    try:
        # 向量化整体 eval
        return pd.Series(eval(expr, {"__builtins__": {}}, safe_dict))
    except Exception as e:
        print(f"警告: 向量化评估失败 ({e})，尝试逐行评估")
        try:
            results = []
            for i in range(len(df)):
                row_dict = {**FUNC_MAP}
                for col in df.columns:
                    # 将整数转换为浮点数
                    row_dict[col] = float(df.iloc[i][col])
                results.append(eval(expr, {"__builtins__": {}}, row_dict))
            return pd.Series(results)
        except Exception as e:
            print(f"警告: 所有评估方法都失败了 ({e})")
            return pd.Series([float('nan')] * len(df))


def parse_top_file(top_path: Path) -> tuple[list[int], list[float], list[float], list[list[int]]]:
    """Return rank list, RMSE list, MaxAE list, feature_id list per model."""
    ranks, rmses, maxaes, feature_lists = [], [], [], []
    with top_path.open() as f:
        next(f)  # header
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            rank = int(parts[0])
            rmse = float(parts[1])
            maxae = float(parts[2])
            
            # 改进的特征ID提取 - 直接处理括号内的内容
            model_expr = " ".join(parts[3:])
            
            # 查找括号内的所有内容
            match = re.search(r'\(\s*(.*?)\s*\)', model_expr)
            if match:
                # 获取括号内的内容
                bracket_content = match.group(1)
                # 提取所有数字
                ids = re.findall(r'\d+', bracket_content)
                ids = [int(id) for id in ids]
            else:
                # 如果没有括号，尝试其他方式
                ids = re.findall(r'\d+', model_expr)
                # 排除第一个数字（如果它是rank）
                if ids and int(ids[0]) == rank:
                    ids = ids[1:]
                ids = [int(id) for id in ids]
            
            # 调试输出
            print(f"模型{rank}: 提取的特征ID = {ids}, 来自 '{model_expr}'")
            
            ranks.append(rank)
            rmses.append(rmse)
            maxaes.append(maxae)
            feature_lists.append(ids)
    return ranks, rmses, maxaes, feature_lists

def parse_coeff_file(coeff_path: Path) -> list[list[float]]:
    """Return list of coefficient lists per model."""
    coeffs = []
    with coeff_path.open() as f:
        next(f)  # header
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            # 跳过第一列（模型序号），只取后面的系数
            coeff_row = list(map(float, parts[1:]))
            coeffs.append(coeff_row)
    return coeffs

def create_formula_record(
    workdir: Path,
    ranks: list[int],
    feature_lists: list[list[int]],
    feature_df: pd.DataFrame,
    coeffs: list[list[float]]
) -> pd.DataFrame:
    """创建公式记录CSV文件"""
    records = []
    for rank, feature_ids, coeff in zip(ranks, feature_lists, coeffs):
        # 获取特征对应的公式
        feature_formulas = []
        for fid in feature_ids:
            if fid in feature_df['feature_id'].values:
                formula = feature_df[feature_df['feature_id'] == fid]['formula'].iloc[0]
                feature_formulas.append(formula)
            else:
                feature_formulas.append(f"未知特征_{fid}")
        
        # 构建记录
        record = {
            'model_rank': rank,
            'feature_ids': ','.join(map(str, feature_ids)),
            'feature_formulas': ';'.join(feature_formulas),
            'coefficients': ','.join(map(str, coeff))
        }
        records.append(record)
        
        # 打印调试信息
        print(f"模型 {rank}: 特征ID = {feature_ids}, 特征公式 = {feature_formulas}, 系数 = {coeff}")
    
    # 创建DataFrame并保存
    formula_df = pd.DataFrame(records)
    formula_df.to_csv(workdir / "formula_records.csv", index=False, encoding='utf-8')
    return formula_df

def assemble_model_formulas(
    feature_df: pd.DataFrame, 
    feature_lists: list[list[int]], 
    coeffs: list[list[float]],
) -> tuple[list[str], list[str]]:
    """Return lists (formula_new, formula_original) per model."""
    id_to_new = feature_df.set_index("feature_id").formula.to_dict()
    id_to_orig = feature_df.set_index("feature_id").formula_original.to_dict()
    
    # 调试输出
    print("\n特征列表和系数:")
    for i, (ids, coef) in enumerate(zip(feature_lists, coeffs)):
        print(f"模型 {i+1}: 特征ID = {ids}, 系数 = {coef}")
    
    formulas_new, formulas_orig = [], []
    for i, (ids, coef) in enumerate(zip(feature_lists, coeffs)):
        try:
            # 检查系数和特征ID数量是否匹配
            if len(coef) != len(ids) + 1:
                print(f"警告: 模型 {i+1} - 系数数量({len(coef)})与特征ID数量({len(ids)}) + 1不匹配")
                
                # 尝试自动修复
                if len(coef) > len(ids) + 1:
                    # 系数太多，截断
                    coef = coef[:len(ids)+1]
                    print(f"  已截断系数列表: {coef}")
                elif len(coef) < len(ids) + 1:
                    # 系数太少，填充
                    coef = coef + [0.0] * (len(ids) + 1 - len(coef))
                    print(f"  已填充系数列表: {coef}")
            
            const = coef[0]
            terms_new = []
            terms_orig = []
            
            for c, i in zip(coef[1:], ids):
                if i in id_to_new and i in id_to_orig:
                    # 替换公式中的^为**
                    new_formula = id_to_new[i].replace('^', '**')
                    orig_formula = id_to_orig[i].replace('^', '**')
                    terms_new.append(f"({c})*({new_formula})")
                    terms_orig.append(f"({c})*({orig_formula})")
                else:
                    print(f"警告: 特征ID {i}在特征映射中未找到")
                    terms_new.append(f"({c})*(未知_{i})")
                    terms_orig.append(f"({c})*(未知_{i})")
            
            formula_new = f"({const}) + " + " + ".join(terms_new)
            formula_orig = f"({const}) + " + " + ".join(terms_orig)
            
            formulas_new.append(formula_new)
            formulas_orig.append(formula_orig)
        except Exception as e:
            print(f"错误在模型 {i+1}: {e}")
            # 使用占位符避免完全失败
            formulas_new.append(f"错误_模型_{i+1}")
            formulas_orig.append(f"错误_模型_{i+1}")
    
    return formulas_new, formulas_orig


def compute_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    maxae = float(np.max(np.abs(err)))
    r2 = float(1.0 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2))
    return {"RMSE": rmse, "MaxAE": maxae, "R2": r2}


def plot_fit(
    train_true: pd.Series,
    train_pred: pd.Series,
    verify_true: pd.Series,
    verify_pred: pd.Series,
    metrics_train: dict[str, float],
    metrics_verify: dict[str, float],
    model_rank: int,
    out_dir: Path,
    formula_original: str,  # 添加原始公式参数
):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(train_pred, train_true, s=10, alpha=0.5, label="Train", color="steelblue")
    ax.scatter(verify_pred, verify_true, s=10, alpha=0.5, label="Verify", color="red")
    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, linestyle="--", color="gray")
    # 添加x=0和y=0的参考线
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("b_pred")
    ax.set_ylabel("b_true")
    
    # 更新标题显示，包含原始公式
    title = f"Model {model_rank}\n{formula_original}"
    ax.set_title(title, fontsize=8, pad=10)  # 调整字体大小和标题与图表的距离

    textstr = (
        f"Train: RMSE={metrics_train['RMSE']:.2f}\n"
        f"         MaxAE={metrics_train['MaxAE']:.2f}\n"
        f"         R²={metrics_train['R2']:.3f}\n"
        f"Verify: RMSE={metrics_verify['RMSE']:.2f}\n"
        f"         MaxAE={metrics_verify['MaxAE']:.2f}"
    )
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, va="top", ha="left")
    ax.legend()
    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / f"RMSE_{metrics_verify['RMSE']:.2f}_fitting_{model_rank:03d}.png", dpi=300, bbox_inches='tight')  # 添加bbox_inches='tight'以确保标题完整显示
    plt.close(fig)

# ╭──────────────────────────────────────────────╮
# │                    Main                     │
# ╰──────────────────────────────────────────────╯

def setup_logging(workdir: Path):
    """设置日志记录"""
    log_file = workdir / "sisso_post.log"
    
    # 配置根日志记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    # 清除现有的处理器
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # 创建文件处理器
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    
    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 设置日志格式
    formatter = logging.Formatter('%(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 配置根日志记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)
    
    return file_handler.stream

def main():
    parser = argparse.ArgumentParser(description="Post‑process SISSO results.")
    parser.add_argument("--workdir", default="sisso_workdir", help="Output directory")
    parser.add_argument("--train", default="train.dat", help="Path to train.dat")
    parser.add_argument("--verify", default="verify.dat", help="Path to verify.dat")
    parser.add_argument("--top", type=int, default=None, help="Evaluate top‑N models (will prompt if omitted)")
    args = parser.parse_args()

    workdir = Path(args.workdir)
    # 如果工作目录存在，先删除
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(exist_ok=True)
    
    # 设置日志
    setup_logging(workdir)
    
    train_path = Path(args.train)
    verify_path = Path(args.verify)
    
    # 0 & 1: mapping
    original_names = read_header_names(train_path)
    mapping_df = make_name_map(original_names)
    mapping_df.to_csv(workdir / "name_map.csv", index=False, encoding='utf-8')

    # 2: copy files
    train_copy, verify_copy, top_copy, coeff_copy = copy_required_files(workdir, train_path, verify_path)

    # 3: replace feature names & feature.csv
    feature_csv_path = workdir / "feature.csv"
    feature_df = build_feature_csv(workdir / "Uspace.expressions", mapping_df, feature_csv_path)

    # 4: assemble model formulas
    ranks, rmses, maxaes, feature_lists = parse_top_file(top_copy)
    coeffs = parse_coeff_file(coeff_copy)
    
    # 创建公式记录CSV
    formula_df = create_formula_record(workdir, ranks, feature_lists, feature_df, coeffs)
    
    formula_new, formula_orig = assemble_model_formulas(feature_df, feature_lists, coeffs)

    models_df = pd.DataFrame({
        "rank": ranks,
        "formula": formula_new,
        "formula_original": formula_orig,
        "RMSE_sisso": rmses,
        "MaxAE_sisso": maxaes,
    })

    # 先找出最大特征数
    max_dim = max(len(fl) for fl in feature_lists)
    for i in range(max_dim):
        models_df[f'feature_id_{i+1}'] = [fl[i] if len(fl) > i else None for fl in feature_lists]

    # 5: evaluation top‑N models
    if args.top is None:
        args.top = int(input(f"Evaluate how many top models? (max {len(models_df)}): "))
    top_n = min(args.top, len(models_df))

    # 处理数据文件，转换特征名称
    logging.info("正在处理训练和验证数据集...")
    df_train = process_data_file(train_copy, mapping_df)
    df_verify = process_data_file(verify_copy, mapping_df)
    logging.info("数据集处理完成")

    y_train = df_train["b"]
    y_verify = df_verify["b"]

    plot_dir = workdir / "plots"
    metrics_train_list, metrics_verify_list = [], []
    for i in range(top_n):
        rank = models_df.loc[i, "rank"]
        formula = models_df.loc[i, "formula"]
        formula_original = models_df.loc[i, "formula_original"]  # 获取原始公式
        logging.info(f"\n正在评估模型 {rank}...")
        logging.info(f"公式: {formula}")
        
        try:
            y_pred_train = safe_eval_formula(df_train, formula)
            y_pred_verify = safe_eval_formula(df_verify, formula)

            m_train = compute_metrics(y_train, y_pred_train)
            m_verify = compute_metrics(y_verify, y_pred_verify)
            metrics_train_list.append(m_train)
            metrics_verify_list.append(m_verify)

            plot_fit(y_train, y_pred_train, y_verify, y_pred_verify, m_train, m_verify, rank, plot_dir, formula_original)
            logging.info(f"模型 {rank} 评估完成")
        except Exception as e:
            logging.warning(f"警告: 模型 {rank} 评估失败: {e}")
            metrics_train_list.append({"RMSE": float("nan"), "MaxAE": float("nan"), "R2": float("nan")})
            metrics_verify_list.append({"RMSE": float("nan"), "MaxAE": float("nan")})

    # append metrics to models_df (NaN for unevaluated rows)
    for col in ["RMSE_train", "MaxAE_train", "R2_train", "RMSE_verify", "MaxAE_verify"]:
        models_df[col] = np.nan

    for i in range(top_n):
        models_df.loc[i, ["RMSE_train", "MaxAE_train", "R2_train"]] = [
            metrics_train_list[i]["RMSE"],
            metrics_train_list[i]["MaxAE"],
            metrics_train_list[i]["R2"],
        ]
        models_df.loc[i, ["RMSE_verify", "MaxAE_verify"]] = [
            metrics_verify_list[i]["RMSE"],
            metrics_verify_list[i]["MaxAE"],
        ]

    models_df.to_csv(workdir / "models.csv", index=False)
    logging.info(f"Finished. Outputs saved to {workdir.resolve()}")


if __name__ == "__main__":
    main()