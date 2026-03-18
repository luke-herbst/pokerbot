import random
import numpy as np
import joblib
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model

from player import Player
from deck import Deck
from game import PokerGame

class RandomBot(Player):
    def __init__(self, name):
        super().__init__(name, is_human=False)

    def bot_decide(self, to_call, game):
        weights = [1436, 548, 552]  # fold, call, raise
        action = random.choices(['fold','call','raise'], weights=weights, k=1)[0]
        if action=='raise':
            amt = min(self.chips, to_call+20)
            return ('raise', amt)
        return 'call' if action=='call' and to_call>0 else ('check' if action=='call' else 'fold')


class BluffBot(Player):
    def __init__(self, name):
        super().__init__(name, is_human=False)
        self.hand_tree = joblib.load('hand_tree.pkl')
        self.nn_model  = load_model('poker_move_model.keras')

    def _extract_tree_features(self, game):
        # suit/rank maps per UCI spec
        suit_map = {'H':1,'S':2,'D':3,'C':4}
        rank_map = {'A':1,'2':2,'3':3,'4':4,'5':5,'6':6,
                    '7':7,'8':8,'9':9,'10':10,'J':11,'Q':12,'K':13}

        # gather up to 5 cards
        cards = self.hole_cards + game.community_cards
        features = []
        for c in cards[:5]:
            if isinstance(c, str):
                # e.g. "QS" or "10H"
                rank_str = c[:-1]
                suit_str = c[-1]
            else:
                # card object with .rank/.suit attributes
                rank_str = str(c.rank)
                suit_str = c.suit

            features.append(suit_map.get(suit_str, 0))
            features.append(rank_map.get(rank_str, 0))

        # pad to exactly 5 cards → 10 features
        while len(features) < 10:
            features.extend([0,0])

        return np.array(features, dtype=int).reshape(1, -1)

    def _classify_hand(self, game):
        fv = self._extract_tree_features(game)
        return int(self.hand_tree.predict(fv)[0])

    def _nn_action(self, game):
        fv = self.get_features(game)  # your existing 5‐dim extractor
        probs = self.nn_model.predict(fv, verbose=0)[0]
        return int(np.argmax(probs))   # 0=fold,1=call/check,2=raise

    def bot_decide(self, to_call, game):
        hand_class = self._classify_hand(game)
        nn_act     = self._nn_action(game)

        # Bluff: very weak hand (<3) but NN says "raise", 30% of the time
        if hand_class < 3 and nn_act == 2 and random.random() < 0.3:
            bluff_amt = min(self.chips, game.pot//2 + 10)
            return ('raise', bluff_amt)

        # Otherwise obey NN
        if nn_act == 0:
            return 'fold'
        if nn_act == 1:
            return 'call' if to_call>0 else 'check'

        # nn_act == 2 => raise
        max_raise = max(10, min(self.chips-to_call, game.pot))
        if self.chips > to_call + 10:
            return ('raise', max_raise)
        return 'call' if to_call>0 and self.chips>=to_call else 'check'


def simulate(rounds=100):
    bluff_bot = BluffBot("Bluffbot")
    rand_bot  = RandomBot("Random")
    game = PokerGame([bluff_bot, rand_bot], rounds=rounds)

    history = []
    for _ in range(rounds):
        game.play_round()
        history.append(bluff_bot.chips)
        bluff_bot.reset_for_round()
        rand_bot.reset_for_round()
    return history

if __name__ == '__main__':
    rounds = 100
    traj = simulate(rounds)
    plt.figure(figsize=(10,5))
    plt.plot(range(1,rounds+1), traj, marker='o')
    plt.title("BluffBot Chip Count Over Rounds")
    plt.xlabel("Round #"); plt.ylabel("Chips"); plt.grid(True)
    plt.show()
