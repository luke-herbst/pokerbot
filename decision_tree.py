from ucimlrepo import fetch_ucirepo 
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt
  
# fetch dataset 
poker_hand = fetch_ucirepo(id=158) 
  
# data (as pandas dataframes) 
X = poker_hand.data.features 
y = poker_hand.data.targets

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)

# Decision Tree training
clf = DecisionTreeClassifier(criterion="entropy", random_state=1)
clf.fit(X_train, y_train)

# Evaluation metrics
from sklearn import metrics
y_pred = clf.predict(X_test)
print(f"Test Accuracy: {metrics.accuracy_score(y_test, y_pred):.4f}")
print(f"Train Accuracy: {clf.score(X_train, y_train):.4f}")
print(f"Number of leaves: {clf.get_n_leaves()}")
print(f"Number of nodes: {clf.tree_.node_count}")

clf_improved = DecisionTreeClassifier(
    criterion='entropy',
    splitter='random',
    max_depth=40,
    min_samples_split=50,
    max_leaf_nodes=None,
    random_state=1
)

# Train model
clf_improved.fit(X_train, y_train)

# Generate predictions
y_pred = clf_improved.predict(X_test)

# Print results
print(f"Improved Test Accuracy: {metrics.accuracy_score(y_test, y_pred):.4f}")
print(f"Improved Train Accuracy: {clf_improved.score(X_train, y_train):.4f}")
print(f"Improved Number of leaves: {clf_improved.get_n_leaves()}")
print(f"Improved Number of nodes: {clf_improved.tree_.node_count}")

metrics_names = ['Test Accuracy', 'Train Accuracy']
original_values = [
    metrics.accuracy_score(y_test, clf.predict(X_test)),
    clf.score(X_train, y_train)
]
improved_values = [
    metrics.accuracy_score(y_test, clf_improved.predict(X_test)),
    clf_improved.score(X_train, y_train)
]

model_filename = 'hand_tree.pkl'
joblib.dump(clf_improved, model_filename)
print(f"Saved improved Decision Tree to '{model_filename}'")

# Plotting comparison
x = np.arange(len(metrics_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10,6))
rects1 = ax.bar(x - width/2, original_values, width, label='Original')
rects2 = ax.bar(x + width/2, improved_values, width, label='Improved')

ax.set_ylabel('Values')
ax.set_title('Decision Tree Performance Comparison')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names)
ax.legend()

# Add value labels
for rect in rects1 + rects2:
    height = rect.get_height()
    ax.annotate(f'{height:.2f}',
                xy=(rect.get_x() + rect.get_width()/2, height),
                xytext=(0, 3),
                textcoords='offset points',
                ha='center', va='bottom')

plt.tight_layout()
plt.show()