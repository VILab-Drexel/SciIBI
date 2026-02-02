#!/usr/bin/env python3
"""
Evaluation script to compare model predictions with ground truth labels.
Calculates accuracy, precision, recall, F1 score for both Layer 1 and Layer 2.
"""

import os
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)
from collections import defaultdict
import argparse


class PredictionEvaluator:
    """Evaluates model predictions against ground truth labels."""

    def __init__(self, ground_truth_path: str = None):
        """
        Initialize evaluator with ground truth data.

        Args:
            ground_truth_path: Path to CSV file with ground truth labels.
                              Uses SCIIBI_GT_PATH env var or ./data/labels.csv as default
        """
        if ground_truth_path is None:
            data_root = os.environ.get('SCIIBI_DATA_ROOT', './data')
            ground_truth_path = os.environ.get('SCIIBI_GT_PATH', f'{data_root}/labels_normalized.csv')
        """
        Initialize evaluator with ground truth data.

        Args:
            ground_truth_path: Path to CSV file with ground truth labels
        """
        self.df_gt = pd.read_csv(ground_truth_path)
        self.clip_to_gt = self._build_ground_truth_map()

    def _build_ground_truth_map(self) -> Dict[str, Dict]:
        """Build a mapping from clip_name to ground truth labels."""
        gt_map = {}
        for _, row in self.df_gt.iterrows():
            clip_name = row['clip_name']
            gt_map[clip_name] = {
                'layer1': row['label_normalized'],
                'layer2': row['subcategory'] if pd.notna(row['subcategory']) else None
            }
        return gt_map

    def load_predictions(self, result_file: str) -> List[Dict]:
        """Load predictions from experiment result file."""
        with open(result_file, 'r') as f:
            data = json.load(f)
        return data['results']

    def extract_labels(self, predictions: List[Dict]) -> Tuple[List, List, List, List]:
        """
        Extract ground truth and predicted labels for both layers.

        IMPORTANT: This implements CASCADED CLASSIFICATION evaluation:
        - L1: Standard classification evaluation
        - L2: If L1 is wrong, L2 is automatically wrong (even if L2 prediction matches GT)
        - L2 accuracy is calculated over ALL samples with L2 GT, not just L1-correct samples

        This reflects the reality that L2 classification depends on correct L1 classification.

        Returns:
            (y_true_l1, y_pred_l1, y_true_l2, y_pred_l2)
        """
        y_true_l1, y_pred_l1 = [], []
        y_true_l2, y_pred_l2 = [], []

        for pred in predictions:
            clip_name = pred['clip_name']

            # Skip if not in ground truth
            if clip_name not in self.clip_to_gt:
                continue

            gt = self.clip_to_gt[clip_name]

            # Layer 1 evaluation (standard)
            if pred['layer1'] and pred['layer1']['prediction']:
                y_true_l1.append(gt['layer1'])
                y_pred_l1.append(pred['layer1']['prediction'])
                l1_pred = pred['layer1']['prediction']
            else:
                l1_pred = None

            # Layer 2 evaluation (CASCADED)
            # L2 is evaluated for ALL samples with L2 ground truth
            # If L1 is wrong, L2 is automatically wrong (marked as -1)
            if gt['layer2'] is not None:
                gt_sub = int(float(gt['layer2']))
                y_true_l2.append(gt_sub)

                # Check if L1 prediction is correct
                l1_correct = (l1_pred == gt['layer1']) if l1_pred is not None else False

                if l1_correct:
                    # L1 correct: use actual L2 prediction
                    if pred['layer2'] and pred['layer2']['prediction']:
                        pred_sub = int(pred['layer2']['prediction'])
                        y_pred_l2.append(pred_sub)
                    else:
                        # L1 correct but L2 missing: mark as wrong (-1)
                        y_pred_l2.append(-1)
                else:
                    # L1 wrong: L2 is automatically wrong (mark as -1)
                    # This ensures L2 accuracy reflects cascaded performance
                    y_pred_l2.append(-1)

        return y_true_l1, y_pred_l1, y_true_l2, y_pred_l2

    def calculate_metrics(self, y_true: List, y_pred: List, labels: List = None) -> Dict:
        """
        Calculate comprehensive metrics.

        Returns:
            Dictionary with accuracy, precision, recall, F1, and confusion matrix
        """
        if not y_true or not y_pred:
            return {
                'accuracy': 0.0,
                'macro_precision': 0.0,
                'macro_recall': 0.0,
                'macro_f1': 0.0,
                'weighted_precision': 0.0,
                'weighted_recall': 0.0,
                'weighted_f1': 0.0,
                'num_samples': 0,
                'confusion_matrix': [],
                'per_class_metrics': {}
            }

        # Accuracy
        accuracy = accuracy_score(y_true, y_pred)

        # Precision, Recall, F1 (macro and weighted)
        precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )
        precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', zero_division=0
        )

        # Per-class metrics
        if labels is None:
            labels = sorted(set(y_true) | set(y_pred))

        precision_per_class, recall_per_class, f1_per_class, support = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, zero_division=0
        )

        per_class_metrics = {}
        for i, label in enumerate(labels):
            per_class_metrics[str(label)] = {
                'precision': float(precision_per_class[i]),
                'recall': float(recall_per_class[i]),
                'f1': float(f1_per_class[i]),
                'support': int(support[i])
            }

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        return {
            'accuracy': float(accuracy),
            'macro_precision': float(precision_macro),
            'macro_recall': float(recall_macro),
            'macro_f1': float(f1_macro),
            'weighted_precision': float(precision_weighted),
            'weighted_recall': float(recall_weighted),
            'weighted_f1': float(f1_weighted),
            'num_samples': len(y_true),
            'confusion_matrix': cm.tolist(),
            'labels': labels,
            'per_class_metrics': per_class_metrics
        }

    def evaluate_model(self, result_file: str, model_name: str = None) -> Dict:
        """
        Evaluate a single model's predictions.

        Args:
            result_file: Path to experiment result JSON file
            model_name: Optional model name (extracted from path if not provided)

        Returns:
            Dictionary with evaluation metrics for both layers
        """
        if model_name is None:
            model_name = Path(result_file).parent.name

        predictions = self.load_predictions(result_file)
        y_true_l1, y_pred_l1, y_true_l2, y_pred_l2 = self.extract_labels(predictions)

        # Layer 1 labels
        layer1_labels = ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']

        # Layer 2 labels
        layer2_labels = [1, 2, 3, 4]

        # Calculate metrics
        layer1_metrics = self.calculate_metrics(y_true_l1, y_pred_l1, layer1_labels)
        layer2_metrics = self.calculate_metrics(y_true_l2, y_pred_l2, layer2_labels)

        return {
            'model_name': model_name,
            'layer1': layer1_metrics,
            'layer2': layer2_metrics
        }

    def generate_report(self, evaluation: Dict) -> str:
        """Generate a text report from evaluation results."""
        model_name = evaluation['model_name']
        l1 = evaluation['layer1']
        l2 = evaluation['layer2']

        report = f"""
{'='*70}
EVALUATION REPORT: {model_name}
{'='*70}

LAYER 1: Main Category Classification
----------------------------------------------------------------------
Samples Evaluated: {l1['num_samples']}

Overall Metrics:
  Accuracy:           {l1['accuracy']:.4f} ({l1['accuracy']*100:.2f}%)
  Macro Precision:    {l1['macro_precision']:.4f}
  Macro Recall:       {l1['macro_recall']:.4f}
  Macro F1:           {l1['macro_f1']:.4f}
  Weighted Precision: {l1['weighted_precision']:.4f}
  Weighted Recall:    {l1['weighted_recall']:.4f}
  Weighted F1:        {l1['weighted_f1']:.4f}

Per-Class Metrics:
"""
        for label in ['Big Idea', 'Discourse 1', 'Discourse 2', 'Discourse 3']:
            if label in l1['per_class_metrics']:
                m = l1['per_class_metrics'][label]
                report += f"  {label:15s} - P: {m['precision']:.4f}  R: {m['recall']:.4f}  F1: {m['f1']:.4f}  Support: {m['support']}\n"

        report += f"""
LAYER 2: Subcategory Classification
----------------------------------------------------------------------
Samples Evaluated: {l2['num_samples']}

Overall Metrics:
  Accuracy:           {l2['accuracy']:.4f} ({l2['accuracy']*100:.2f}%)
  Macro Precision:    {l2['macro_precision']:.4f}
  Macro Recall:       {l2['macro_recall']:.4f}
  Macro F1:           {l2['macro_f1']:.4f}
  Weighted Precision: {l2['weighted_precision']:.4f}
  Weighted Recall:    {l2['weighted_recall']:.4f}
  Weighted F1:        {l2['weighted_f1']:.4f}

Per-Class Metrics:
"""
        for label in [1, 2, 3, 4]:
            label_str = str(label)
            if label_str in l2['per_class_metrics']:
                m = l2['per_class_metrics'][label_str]
                report += f"  Subcategory {label} - P: {m['precision']:.4f}  R: {m['recall']:.4f}  F1: {m['f1']:.4f}  Support: {m['support']}\n"

        report += "\n" + "="*70 + "\n"

        return report

    def compare_models(self, evaluations: List[Dict]) -> pd.DataFrame:
        """
        Create a comparison table for multiple models.

        Args:
            evaluations: List of evaluation dictionaries

        Returns:
            DataFrame with comparison metrics
        """
        rows = []
        for eval_dict in evaluations:
            model_name = eval_dict['model_name']
            l1 = eval_dict['layer1']
            l2 = eval_dict['layer2']

            row = {
                'Model': model_name,
                'L1_Samples': l1['num_samples'],
                'L1_Accuracy': l1['accuracy'],
                'L1_Precision': l1['macro_precision'],
                'L1_Recall': l1['macro_recall'],
                'L1_F1': l1['macro_f1'],
                'L2_Samples': l2['num_samples'],
                'L2_Accuracy': l2['accuracy'],
                'L2_Precision': l2['macro_precision'],
                'L2_Recall': l2['macro_recall'],
                'L2_F1': l2['macro_f1'],
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        return df


def main():
    parser = argparse.ArgumentParser(description='Evaluate model predictions against ground truth')
    parser.add_argument('--result-files', nargs='+', help='Path(s) to result JSON files')
    parser.add_argument('--output-dir', default='results/evaluation', help='Output directory for reports')
    parser.add_argument('--model-names', nargs='+', help='Model names (same order as result files)')

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize evaluator
    evaluator = PredictionEvaluator()

    # Evaluate each model
    evaluations = []
    for i, result_file in enumerate(args.result_files):
        model_name = args.model_names[i] if args.model_names else None
        print(f"\nEvaluating {model_name or result_file}...")

        evaluation = evaluator.evaluate_model(result_file, model_name)
        evaluations.append(evaluation)

        # Generate and save individual report
        report = evaluator.generate_report(evaluation)
        print(report)

        report_file = output_dir / f"{evaluation['model_name']}_evaluation.txt"
        with open(report_file, 'w') as f:
            f.write(report)

        # Save detailed metrics as JSON
        json_file = output_dir / f"{evaluation['model_name']}_metrics.json"
        with open(json_file, 'w') as f:
            json.dump(evaluation, f, indent=2)

    # Generate comparison table
    if len(evaluations) > 1:
        print("\n" + "="*70)
        print("MODEL COMPARISON TABLE")
        print("="*70 + "\n")

        comparison_df = evaluator.compare_models(evaluations)
        print(comparison_df.to_string(index=False))

        # Save comparison table
        comparison_df.to_csv(output_dir / 'model_comparison.csv', index=False)

        # Generate markdown table
        markdown_table = comparison_df.to_markdown(index=False, floatfmt='.4f')
        with open(output_dir / 'model_comparison.md', 'w') as f:
            f.write("# Model Comparison\n\n")
            f.write(markdown_table)

        print(f"\nComparison table saved to {output_dir / 'model_comparison.csv'}")


if __name__ == '__main__':
    main()
