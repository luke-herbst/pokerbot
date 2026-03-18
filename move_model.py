import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

data_df = pd.read_csv("data/games/data_full.csv")

data_df = data_df.dropna(subset=['move'], how='all')

print(data_df.head())

fold_count = len(data_df.loc[data_df['move'] == 0])
call_count = len(data_df.loc[data_df['move'] == 1])
bet_count = len(data_df.loc[data_df['move'] == 2])
print(f'Folds: {fold_count}\nCalls: {call_count}\nBets: {bet_count}')

x = data_df[['percentage_of_total_chips_hand', 'percentage_of_hand_bet_pot','percentage_of_total_chips_in_pot','current_stage','player_hand_ranking']].to_numpy()
y = data_df['move'].to_numpy()

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size = .9, test_size = .1, random_state = 1, stratify=y)

Sequential = tf.keras.models.Sequential
Dense = tf.keras.layers.Dense
Dropout = tf.keras.layers.Dropout
Adam = tf.keras.optimizers.Adam

input_layer = Dense(5, activation="linear")
dense_layer_1 = Dense(500, activation="relu")
dropout_layer_1 = Dropout(.05)
dense_layer_2 = Dense(300, activation="relu")
dropout_layer_2 = Dropout(.05)
dense_layer_3 = Dense(150, activation="relu")
dropout_layer_3 = Dropout(.05)
dense_layer_4 = Dense(50, activation="relu")
dense_layer_5 = Dense(15, activation="relu")
output_layer = Dense(3, activation="softmax")


model = Sequential()

# Add All Initialized Layers in Effective Sequence
model.add(input_layer)
model.add(dense_layer_1)
model.add(dropout_layer_1)
model.add(dense_layer_2)
model.add(dropout_layer_2)
model.add(dense_layer_3)
model.add(dense_layer_4)
model.add(dropout_layer_3)
model.add(dense_layer_5)
model.add(output_layer)

model.compile(optimizer=Adam(learning_rate=0.001), loss="sparse_categorical_crossentropy", metrics=["accuracy"])

history = model.fit(x_train, y_train, epochs=100, batch_size=250)

y_pred = np.argmax(model.predict(x_test), axis=1)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")

cmat = confusion_matrix(y_true=y_test, 
                        y_pred=y_pred)

ax = plt.subplot()
sns.heatmap(cmat, annot=True, fmt="g", cmap="YlGnBu", linewidths=0.5, ax=ax)
  
ax.set_title("Confusion Matrix")
ax.set_xlabel("Predicted Labels")
ax.set_ylabel("True Labels")
  

labels=['Fold','Call','Check']
if labels:
    ax.xaxis.set_ticklabels(labels)
    ax.yaxis.set_ticklabels(labels)
plt.show()

model.save('poker_move_model.keras')