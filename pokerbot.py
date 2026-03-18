import random
import numpy as np
import joblib
from tensorflow.keras.models import load_model

class PokerBot:
    def __init__(self):
        # Load decision‐tree and neural‐net models
        self.hand_tree_model = joblib.load('hand_tree.pkl')
        self.neural_net_model = load_model('poker_move_model.keras')

    def classify_hand(self, features):
        # Predict hand strength class (0–9)
        return self.hand_tree_model.predict(features.reshape(1, -1))

    def neural_net_predict(self, features):
        # Predict action: 0=fold, 1=call/check, 2=raise
        pred = self.neural_net_model.predict(features.reshape(1, -1), verbose=0)
        return np.argmax(pred)

    def decide_bluff_action(self, player, to_call, game):
        # Extract and flatten features
        features = player.get_features(game).flatten()
        # Use first 10 features for hand class (adjust if your feature size differs)
        hand_class = self.classify_hand(features[:10])
        nn_action = self.neural_net_predict(features)

        # Bluff if hand is weak (class <3), NN suggests raise, and random <30%
        if hand_class < 3 and nn_action == 2 and random.random() < 0.3:
            amount = min(player.chips, game.pot // 2 + 10)
            return ('raise', amount)

        # Otherwise follow the NN’s recommendation
        if nn_action == 0:
            return 'fold'
        elif nn_action == 1:
            if to_call > 0 and player.chips >= to_call:
                return 'call'
            return 'check' if to_call == 0 else 'fold'
        else:  # nn_action == 2
            max_raise = max(10, min(player.chips - to_call, game.pot))
            if player.chips > to_call + 10:
                return ('raise', max_raise)
            if to_call == 0:
                return 'check'
            return 'call' if player.chips >= to_call else 'fold'
