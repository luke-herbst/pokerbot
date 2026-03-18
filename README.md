# Poker Playing Algorithm

**Final Project for B351 Intro to Artificial Intelligence**  
**By Nandha Gopikannan, Lucas Herbst, and Aryan Kalidindi**

A Python-based poker AI capable of playing No-Limit Texas Hold ’Em against bots or human players, featuring data preprocessing, a decision-tree hand classifier, a neural move predictor, and bluffing logic, with built-in simulations.

---

## Purpose

This repository implements a complete poker engine and AI agents:

- Preprocess raw hand history data.
- Classify hand strength via a decision tree.
- Predict moves with a sequential neural network.
- Integrate both models into a pokerbot with bluffing.
- Run 100-round simulations against a weighted random bot.
- Play actual games against 2 bots using the pokerbot algorithm.

## Required Libraries

This project depends on the following Python packages:

- **random**
- **numpy**
- **joblib**
- **scikit-learn**
- **tensorflow**
- **matplotlib**
- **seaborn**
- **ucimlrepo**

Install them all at once via pip:

```bash
pip install numpy joblib scikit-learn tensorflow matplotlib seaborn ucimlrepo
```

## How to play against the algorithm

### 1. Run the Game Engine Program

    Execute the main.py script in your terminal or preferred Python environment.

### 2. Type your choice of move into the terminal

    You have one of 3 options on any turn that isn't the preflop or flop; fold, check or raise. To make your choice, simply type the word full lowercase in, ie if you want to check just type 'check', but without the apostrophes. If you would like to raise, first type in raise and you'll get a second prompt afterwards asking for the amount you'd like to raise.

### 3. Play through the round

    The program plays through a full round of poker, and shows you the outcome in the end. If you'd like to play multiple rounds, simply edit the 'rounds' variable in the main.py file, and you can play multiple rounds.

## How to run simulations of the algorithm

### 1. Run simulation_with_bluff.py

    Run this script to see the results of a simulation of 100 rounds where the algorithm plays an opponent. The algorithm competes with a random weighted probabilitity algorithm, that randomly selects moves based on the number of times those moves were played in the data. The result of the scripts is a plot that shows the bots winnings over 100 rounds.

## Core Components

- **decision_tree.py**  
  Train or load a decision-tree classifier for hand strength.

- **move_model.py**  
  Train or load a sequential neural network to predict moves.

- **pokerbot.py**  
  Combines decision tree & NN, adds bluff logic.

- **game.py** & **deck.py**  
  Implement poker rules, deck operations, betting rounds.

- **player.py**  
  Defines the player and bot logic.

- **simulation_with_bluff.py**  
  Automate 100-round matches vs a weighted random bot.
