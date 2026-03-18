import random
from collections import Counter
from deck import Deck
from player import Player

SUITS = ['h', 's', 'd', 'c']
RANK_MAP = {'A':1, '2':2, '3':3, '4':4, '5':5, '6':6, '7':7, 
            '8':8, '9':9, 'T':10, 'J':11, 'Q':12, 'K':13}
SUIT_MAP = {'h':1, 's':2, 'd':3, 'c':4}

class PokerGame:
    def __init__(self, players, rounds):
        self.players = players
        self.deck = Deck()
        self.community_cards = []
        self.rounds = rounds
        self.pot = 0
        self.current_bet = 0
        self.current_stage = 0  # 0=pre-flop, 1=flop, 2=turn, 3=river

    def start_new_round(self):
        self.deck = Deck()
        self.community_cards = []
        self.current_bet = 0
        self.current_stage = 0

        for player in self.players:
            player.reset_for_round()
            player.hole_cards = self.deck.deal(2)

        print("\n--- New Round ---")
        for player in self.players:
            if player.is_human:
                print(f"{player.name}'s cards: {player.hole_cards}")

    def run_betting_round(self):
        print(f"\n--- {'Pre-flop' if self.current_stage == 0 else ['Flop', 'Turn', 'River'][self.current_stage-1]} Betting ---")
        active_players = [p for p in self.players if not p.folded]
        players_to_act = active_players.copy()
        last_raiser = None
        need_to_call = False

        while players_to_act and len(active_players) > 1:
            player = players_to_act.pop(0)
            if player.folded:
                continue

            to_call = self.current_bet - player.current_bet
            action = player.decide_action(to_call, self)

            if action == 'fold':
                player.folded = True
                print(f"{player.name} folds.")
                active_players.remove(player)
            elif action == 'call':
                call_amount = min(to_call, player.chips)
                player.chips -= call_amount
                self.pot += call_amount
                player.current_bet += call_amount
                print(f"{player.name} calls {call_amount}")
                need_to_call = False
            elif action == 'check':
                print(f"{player.name} checks")
            elif isinstance(action, tuple) and action[0] == 'raise':
                raise_amount = action[1]
                total_bet = to_call + raise_amount
                player.chips -= total_bet
                self.pot += total_bet
                self.current_bet = player.current_bet + raise_amount
                player.current_bet = self.current_bet
                print(f"{player.name} raises {raise_amount}")
                
                # Reset betting order for remaining players
                players_to_act = [
                    p for p in active_players 
                    if p != player and not p.folded
                ]
                last_raiser = player
                need_to_call = True

            # End betting if all have called last raise
            if not players_to_act and need_to_call:
                players_to_act = [
                    p for p in active_players 
                    if p != last_raiser and not p.folded
                ]
                need_to_call = False

        # Reset current bet for next round
        self.current_bet = 0
        for player in self.players:
            player.current_bet = 0


    def deal_community_cards(self, count):
        self.deck.deal(1)  # Burn card
        new_cards = self.deck.deal(count)
        self.community_cards += new_cards
        return new_cards

    def play_round(self):
        self.start_new_round()
        
        # Pre-flop betting
        self.run_betting_round()
        
        # Flop
        self.current_stage = 1
        flop = self.deal_community_cards(3)
        print(f"\n--- Flop ---\n{flop}")
        self.run_betting_round()
        
        # Turn
        self.current_stage = 2
        turn = self.deal_community_cards(1)
        print(f"\n--- Turn ---\n{turn}")
        self.run_betting_round()
        
        # River
        self.current_stage = 3
        river = self.deal_community_cards(1)
        print(f"\n--- River ---\n{river}")
        self.run_betting_round()
        
        self.determine_winner()

    def determine_winner(self):
        active_players = [p for p in self.players if not p.folded]
        
        if len(active_players) == 1:
            winner = active_players[0]
            print(f"{winner.name} wins {self.pot} by default!")
            winner.chips += self.pot
            self.pot = 0
            return

        # Evaluate hands using model's numerical ranking
        best_hand = None
        winners = []
        for player in active_players:
            hand = player.hole_cards + self.community_cards
            score = self.evaluate_hand(hand)
            print(f"{player.name}: {player.hole_cards} - {self.hand_name(score[0])}")

            if not best_hand or self.compare_hands(score, best_hand) > 0:
                best_hand = score
                winners = [player]
            elif self.compare_hands(score, best_hand) == 0:
                winners.append(player)

        # Split pot among winners
        prize = self.pot // len(winners)
        for winner in winners:
            winner.chips += prize
        print(f"{' & '.join([w.name for w in winners])} win(s) {prize} each with {self.hand_name(best_hand[0])}")
        self.pot = 0

    def evaluate_hand(self, cards):
        # Convert cards to numerical values using model's mapping
        ranks = sorted([RANK_MAP[c.rank] for c in cards], reverse=True)
        suits = [SUIT_MAP[c.suit] for c in cards]
        rank_counter = Counter(ranks)

        # Straight and flush checks
        is_flush = len(set(suits)) == 1
        unique_ranks = sorted(set(ranks), reverse=True)
        is_straight = False
        straight_high = 0

        # Check for straight (including Ace-low)
        if len(unique_ranks) >= 5:
            # Normal straight check
            for i in range(len(unique_ranks) - 4):
                if unique_ranks[i] - unique_ranks[i+4] == 4:
                    is_straight = True
                    straight_high = unique_ranks[i]
                    break
            # Special case for Ace-low straight (A-2-3-4-5)
            if set([1, 2, 3, 4, 5]).issubset(ranks):
                is_straight = True
                straight_high = 5

        # Hand rankings using model's numerical values
        if is_flush and is_straight:
            if straight_high == 5 and 1 in ranks:  # Ace-low straight flush
                return (9, 5)
            return (9, straight_high) if straight_high != 1 else (9, 14)  # Handle Ace-high
        if 4 in rank_counter.values():
            quad_rank = [r for r, count in rank_counter.items() if count == 4][0]
            return (8, quad_rank)
        if sorted(rank_counter.values(), reverse=True)[:2] == [3, 2]:
            trips = [r for r, count in rank_counter.items() if count == 3][0]
            pair = [r for r, count in rank_counter.items() if count == 2][0]
            return (7, trips, pair)
        if is_flush:
            return (6, ranks[:5])
        if is_straight:
            return (5, straight_high)
        if 3 in rank_counter.values():
            trips = [r for r, count in rank_counter.items() if count == 3][0]
            return (4, trips)
        if list(rank_counter.values()).count(2) >= 2:
            pairs = sorted([r for r, count in rank_counter.items() if count == 2], reverse=True)[:2]
            return (3, tuple(pairs))
        if 2 in rank_counter.values():
            pair = [r for r, count in rank_counter.items() if count == 2][0]
            return (2, pair)
        return (1, ranks[:5])

    def compare_hands(self, hand1, hand2):
        if hand1[0] != hand2[0]:
            return hand1[0] - hand2[0]
        return self.compare_kickers(hand1[1], hand2[1])

    def compare_kickers(self, k1, k2):
        if isinstance(k1, int) and isinstance(k2, int):
            return k1 - k2
        if isinstance(k1, tuple) and isinstance(k2, tuple):
            for a, b in zip(k1, k2):
                if a != b:
                    return a - b
            return 0
        if isinstance(k1, list) and isinstance(k2, list):
            for a, b in zip(k1, k2):
                if a != b:
                    return a - b
            return 0
        return 0

    def hand_name(self, rank):
        names = {
            1: "High Card",
            2: "Pair",
            3: "Two Pair",
            4: "Three of a Kind",
            5: "Straight",
            6: "Flush",
            7: "Full House",
            8: "Four of a Kind",
            9: "Straight Flush"
        }
        return names.get(rank, "Unknown Hand")

    def play(self):
        for _ in range(self.rounds):
            self.play_round()
            print("\n--- Chip Counts ---")
            for player in self.players:
                print(f"{player.name}: {player.chips}")
            input("\nPress Enter to continue...")
