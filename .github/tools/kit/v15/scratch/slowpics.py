"""How long each picture of a made-up game takes: slowpics.py SEED SEATS WIDTHxHEIGHT ROUNDS [PROFILE_ABOVE_MS [LINES]]
Prints the spread, and for each number of cards in the longest hand of another player how long those pictures take."""
import sys, time, cProfile, pstats, collections, io
import numpy as np, cv2
cv2.setNumThreads(1)
from blackjack_coach.rules import Rules
