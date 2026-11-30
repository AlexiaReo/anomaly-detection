import os
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD

CONTAMINATION = 0.15
SEED = 42
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

#1.
X_train, X_test, y_train, y_test = generate_data(
    n_train=300, n_test=200, n_features=3, 
    contamination=CONTAMINATION, random_state=SEED)

def plot_results(model_name, X_train, y_train, p_train, X_test, y_test, p_test):
    panels = [
        (X_train, y_train, "Train - ground truth"),
        (X_train, p_train, "Train - predicted"),
        (X_test, y_test, "Test - ground truth"),
        (X_test, p_test, "Test - predicted")
    ]
    fig = plt.figure(figsize=(15, 15))
    for i, (X, y, title) in enumerate(panels, start=1):
        ax = fig.add_subplot(2, 2, i, projection='3d')
        ax.scatter(X[y == 0,0], X[y == 0,1], X[y == 0,2],
                   c="tab:blue", s=15, label="Inliers")
        ax.scatter(X[y == 1,0], X[y == 1,1], X[y == 1,2],
                   c="tab:orange", s=15, label="Outliers")
        ax.set_title(title)
        ax.legend()
    fig.suptitle(model_name)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"{model_name.replace(' ', '_')}.png"), dpi=120)
    
def run(model_name, model):
    model.fit(X_train)
    p_train = model.labels_
    p_test = model.predict(X_test)
    scores_test = model.decision_function(X_test)
    ba = balanced_accuracy_score(y_test, p_test)
    auc = roc_auc_score(y_test, scores_test)
    print(f"{model_name:<22} balanced accuracy = {ba:.4f}, ROC AUC = {auc:.4f}")
    plot_results(model_name, X_train, y_train, p_train, X_test, y_test, p_test)

#2,3.
run("OCSVM linear", OCSVM(kernel="linear", contamination=CONTAMINATION))
#4.
run("OCSVM rbf", OCSVM(kernel="rbf", contamination=CONTAMINATION))

#5.
try:
    deep = DeepSVDD(n_features=3, contamination=CONTAMINATION, epochs=50, random_state=SEED, verbose=0)
except TypeError:
    deep = DeepSVDD( contamination=CONTAMINATION, epochs=50, random_state=SEED, verbose=0)

run("Deep SVDD", deep)

plt.show()
