from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
import joblib


def split_and_scale(X,y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    pca = PCA(n_components=100)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)
    joblib.dump(scaler, 'D:/ML PROJECT/scaler.pkl')
    joblib.dump(pca, 'D:/ML PROJECT/pca.pkl')

    return X_train, X_test, y_train, y_test

