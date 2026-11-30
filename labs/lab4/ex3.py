import time
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.utils.utility import standardizer
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD

SEED = 42

#1.
data = loadmat("shuttle.mat")
X, y = data["X"], data["y"].ravel()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=SEED, stratify=y
)

X_train, X_test = standardizer(X_train, X_test)

contamination = float(y_train.mean())
n_features = X_train.shape[1]
print(f"Train: {X_train.shape}, test: {X_test.shape}, contamination: {contamination:.4f}")

def evaluate(name, model):
    t0 = time.time()
    model.fit(X_train)
    pred = model.predict(X_test)
    scores = model.decision_function(X_test)
    ba = balanced_accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, scores)
    print(f"{name:<38} BA = {ba:.4f}, ROC AUC = {auc:.4f}, {time.time() - t0:.0f}s")
    return ba, auc

def make_deepsvdd(hidden_neurons, use_ae=False, epochs=100):
    kwargs = dict(hidden_neurons=hidden_neurons, use_ae=use_ae, epochs=epochs, contamination=contamination,
                  random_state=SEED, verbose=0)
    try:
        return DeepSVDD(n_features=n_features, **kwargs)
    except TypeError:
        return DeepSVDD(**kwargs)

#2. 
evaluate("OCSVM (rbf)", OCSVM(kernel="rbf", contamination=contamination))

#2,3.
architectures = {
    "DeepSVDD [8, 4]": dict(hidden_neurons=[8, 4]),
    "DeepSVDD [9, 6, 3]": dict(hidden_neurons=[9, 6, 3]),
    "DeepSVDD [8, 6, 4, 2]": dict(hidden_neurons=[8, 6, 4, 2]),
    "DeepSVDD [8, 4] + AE": dict(hidden_neurons=[8, 4], use_ae=True)
}
results = {name: evaluate(name, make_deepsvdd(**cfg))
           for name, cfg in architectures.items()}