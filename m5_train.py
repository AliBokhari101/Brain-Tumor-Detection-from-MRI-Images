from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.decomposition import PCA


def train_models(X_train, X_test, y_train, y_test):
    svm_model = SVC(probability=True)
    svm_model.fit(X_train, y_train)
    svm_predictions = svm_model.predict(X_test)
    svm_accuracy = accuracy_score(y_test, svm_predictions)
    print('SVM Accuracy:', svm_accuracy)

    rf_model = RandomForestClassifier()
    rf_model.fit(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)
    rf_accuracy = accuracy_score(y_test, rf_predictions)
    print('RF Accuracy:', rf_accuracy)

    knn_model = KNeighborsClassifier()
    knn_model.fit(X_train, y_train)
    knn_predictions = knn_model.predict(X_test)
    knn_accuracy = accuracy_score(y_test, knn_predictions)
    print('KNN Accuracy:', knn_accuracy)

    nb_model = GaussianNB()
    pca = PCA(n_components=100)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    nb_model.fit(X_train_pca, y_train)
    nb_predictions = nb_model.predict(X_test_pca)
    nb_accuracy = accuracy_score(y_test, nb_predictions)
    print('NB Accuracy:', nb_accuracy)

    y_train_xgb = y_train - 1
    y_test_xgb = y_test - 1

    xg_model = XGBClassifier()
    xg_model.fit(X_train, y_train_xgb)
    xg_predictions = xg_model.predict(X_test)
    xg_accuracy = accuracy_score(y_test_xgb, xg_predictions)
    print('XG Accuracy:', xg_accuracy)

    return svm_model, rf_model, knn_model, nb_model, xg_model, svm_accuracy, rf_accuracy, knn_accuracy, nb_accuracy, xg_accuracy







