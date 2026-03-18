import random

class Card:
    def __init__(self, suit, rank):
        self.suit = suit.lower()  # Store as lowercase
        self.rank = rank
        
    def __repr__(self):
        # Display 10 instead of T and uppercase suit
        display_rank = '10' if self.rank == 'T' else self.rank
        return f"{display_rank}{self.suit.upper()}"

class Deck:
    def __init__(self):
        self.cards = []
        suits = ['h', 's', 'd', 'c']  # Use lowercase internally
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
        
        for suit in suits:
            for rank in ranks:
                self.cards.append(Card(suit, rank))
        random.shuffle(self.cards)
    
    def deal(self, num_cards):
        """Remove and return the top n cards from the deck"""
        dealt = []
        for _ in range(num_cards):
            if self.cards:
                dealt.append(self.cards.pop())
        return dealt
