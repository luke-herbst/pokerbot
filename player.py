import random
import numpy as np
import joblib
import pandas as pd
from tensorflow.keras.models import load_model

class Player:
    def __init__(self, name, is_human=False):
        self.name        = name
        self.is_human    = is_human
        self.hole_cards  = []
        self.folded      = False
        self.chips       = 1000
        self.current_bet = 0
        self.small_blind = False
        self.big_blind   = False

        if not is_human:
            # load neural net and decision tree
            self.model     = load_model('poker_move_model.keras')
            self.hand_tree = joblib.load('hand_tree.pkl')
        else:
            self.model     = None
            self.hand_tree = None

    def reset_for_round(self):
        self.hole_cards  = []
        self.folded      = False
        self.current_bet = 0

    def __repr__(self):
        return f"{self.name} ({'Human' if self.is_human else 'AI'})"

    def get_features(self, game):
        total = game.pot + sum(p.chips for p in game.players)
        hand_score = game.evaluate_hand(self.hole_cards + game.community_cards)[0]
        return np.array([
            self.chips / total if total else 0,
            self.current_bet / game.pot if game.pot else 0,
            game.pot / total if total else 0,
            game.current_stage,
            hand_score
        ]).reshape(1, -1)
    
    def human_decide(self, to_call):
        print(f"\n{self.name}'s turn. You have {self.chips} chips.")
        print(f"Your cards: {self.hole_cards}")
        if to_call > 0:
            ans = input(f"Do you want to call {to_call}, raise, or fold? ").strip().lower()
            if ans == 'raise':
                amt = int(input("Raise amount: "))
                return ('raise', amt)
            elif ans == 'fold':
                return 'fold'
            else:
                return 'call'
        else:
            ans = input("Check or raise? ").strip().lower()
            if ans == 'raise':
                amt = int(input("Raise amount: "))
                return ('raise', amt)
            else:
                return 'check'

    def _extract_tree_features(self, game):
        # UCI specs S1,C1,...,S5,C5
        suit_map = {'H':1,'S':2,'D':3,'C':4}
        rank_map = {'A':1,'2':2,'3':3,'4':4,'5':5,'6':6,
                    '7':7,'8':8,'9':9,'10':10,'J':11,'Q':12,'K':13}

        cards = self.hole_cards + game.community_cards
        feats = []
        for c in cards[:5]:
            # handle either "QS" strings or objects with .rank/.suit
            if isinstance(c, str):
                rank_str, suit_str = c[:-1], c[-1]
            else:
                rank_str, suit_str = str(c.rank), c.suit[0]
            feats.append(suit_map.get(suit_str,0))
            feats.append(rank_map.get(rank_str,0))

        # pad out to 5 cards → 10 values
        while len(feats) < 10:
            feats.extend([0,0])

        return np.array(feats, dtype=int).reshape(1, -1)

    def _classify_hand(self, game):
        fv = self._extract_tree_features(game)       
        cols = self.hand_tree.feature_names_in_   
        df  = pd.DataFrame(fv, columns=cols)
        return int(self.hand_tree.predict(df)[0])

    def _nn_action(self, game):
        fv = self.get_features(game)
        probs = self.model.predict(fv, verbose=0)[0]
        return int(np.argmax(probs))  # 0=fold,1=call,2=raise

    def decide_action(self, to_call, game):
        if self.is_human:
            return self.human_decide(to_call)

        # CLASSIFY + PREDICT
        hand_class = self._classify_hand(game)
        nn_act     = self._nn_action(game)

        # BLUFF on very weak hands (<3) when NN says RAISE
        if hand_class < 3 and nn_act == 2 and random.random() < 0.3:
            amt = min(self.chips, game.pot // 2 + 10)
            return ('raise', amt)

        # FOLLOW NN otherwise
        if nn_act == 0:
            return 'fold'
        if nn_act == 1:
            return 'call' if to_call > 0 else 'check'

        # nn_act == 2 → raise
        max_r = max(10, min(self.chips - to_call, game.pot))
        if self.chips > to_call + 10:
            return ('raise', max_r)
        return 'call' if to_call > 0 and self.chips >= to_call else 'check'
