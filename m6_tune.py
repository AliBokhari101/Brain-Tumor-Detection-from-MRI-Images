from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

def tune_svm(X_train, y_train):
    param_grid = {
        'C': [0.1, 1, 10],
        'gamma': ['scale', 'auto'],
        'kernel': ['rbf', 'linear']
    }
    grid_search = GridSearchCV(SVC(), param_grid, cv=3, scoring='accuracy', verbose=1)
    grid_search.fit(X_train, y_train)
    print('Best Parameters:', grid_search.best_params_)
    print('Best CV Accuracy:', grid_search.best_score_)
    return grid_search.best_estimator_