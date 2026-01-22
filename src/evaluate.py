# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.metrics import (
#     classification_report,
#     confusion_matrix,
#     roc_auc_score,
#     precision_recall_curve,
#     auc,
#     RocCurveDisplay
# )

# def evaluate_model(model, X_test, y_test):
#     y_pred = model.predict(X_test)
#     y_prob = model.predict_proba(X_test)[:, 1]

#     print(classification_report(y_test, y_pred))
#     print("ROC-AUC:", roc_auc_score(y_test, y_prob))

#     RocCurveDisplay.from_estimator(model, X_test, y_test)
#     plt.show()

#     precision, recall, _ = precision_recall_curve(y_test, y_prob)
#     pr_auc = auc(recall, precision)

#     plt.plot(recall, precision, label=f'PR AUC = {pr_auc:.2f}')
#     plt.xlabel("Recall")
#     plt.ylabel("Precision")
#     plt.legend()
#     plt.show()

#     cm = confusion_matrix(y_test, y_pred)
#     sns.heatmap(cm, annot=True, fmt='d')
#     plt.show()

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    auc,
    RocCurveDisplay
)

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

    # ROC Curve
    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.savefig("roc_curve.png")
    plt.close()

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)

    plt.plot(recall, precision, label=f'PR AUC = {pr_auc:.2f}')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.savefig("precision_recall_curve.png")
    plt.close()

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d')
    plt.savefig("confusion_matrix.png")
    plt.close()
