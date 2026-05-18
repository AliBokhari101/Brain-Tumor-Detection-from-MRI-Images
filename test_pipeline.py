from m1_loader import load_dataset
from m2_preprocess import preprocess_image, preprocess_all
from m3_features import extract_features
from m3_features import extract_all_features
from m4_split import train_test_split
from sklearn.preprocessing import StandardScaler
from m4_split import split_and_scale
from m5_train import train_models
from m7_evaluate import evaluate_model, compare_models
from m6_tune import tune_svm
import joblib


images, labels = load_dataset('D:/ML PROJECT/dataset')
feature_matrix = extract_all_features(images)
features = extract_features(images[0])


X_train, X_test, y_train, y_test = split_and_scale(feature_matrix, labels)
svm_model, rf_model, knn_model, nb_model, xgb_model, svm_acc, rf_acc, knn_acc, nb_acc, xgb_acc = train_models(X_train, X_test, y_train, y_test)

results = {}

models = {
    'SVM': svm_model,
    'Random Forest': rf_model,
    'KNN': knn_model,
    'Naive Bayes': nb_model,
    'XGBoost': xgb_model
}

y_test_eval = y_test.copy()

for model_name, model in models.items():
    if model_name == 'XGBoost':
        predictions = model.predict(X_test) + 1
        y_prob = model.predict_proba(X_test)
    else:
        predictions = model.predict(X_test)
        y_prob = model.predict_proba(X_test)
    results[model_name] = evaluate_model(model_name, y_test, predictions, y_prob)

compare_models(results)

best_svm = tune_svm(X_train, y_train)
best_predictions = best_svm.predict(X_test)
best_prob = best_svm.predict_proba(X_test)
results['SVM Tuned'] = evaluate_model('SVM Tuned', y_test, best_predictions, best_prob)
compare_models(results)

joblib.dump(best_svm, 'D:/ML PROJECT/svm_model.pkl')
print('SVM model saved')
