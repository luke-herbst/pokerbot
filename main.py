from deck import Deck
from player import Player
from game import PokerGame


if __name__ == "__main__":
    players = [
        Player("Luke", is_human=True),
        Player("Bot1"),
        Player("Bot2")
    ]
    rounds = 1

    game = PokerGame(players, rounds)
    game.play()