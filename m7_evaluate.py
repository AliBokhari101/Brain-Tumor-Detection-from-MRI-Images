from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def evaluate_model(model_name, y_test, predictions, y_prob=None):
    cm = confusion_matrix(y_test, predictions)
    print(f'\n--- {model_name} ---')
    print(classification_report(y_test, predictions))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Meningioma', 'Glioma', 'Pituitary'],
                yticklabels=['Meningioma', 'Glioma', 'Pituitary'])
    plt.title(f'{model_name} Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig(f'{model_name}_confusion_matrix.png')
    plt.show()

    return classification_report(y_test, predictions, output_dict=True)

def compare_models(results_dict):
    print('\n========== MODEL COMPARISON ==========')
    print(f'{"Model":<20}{"Accuracy":<12}{"Precision":<12}{"Recall":<12}{"F1-Score":<12}')
    print('-' * 68)
    for model_name, report in results_dict.items():
        accuracy = report['accuracy']
        precision = report['macro avg']['precision']
        recall = report['macro avg']['recall']
        f1 = report['macro avg']['f1-score']
        print(f'{model_name:<20}{accuracy:<12.4f}{precision:<12.4f}{recall:<12.4f}{f1:<12.4f}')