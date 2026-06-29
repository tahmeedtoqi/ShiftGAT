from shiftgat.common import *


def one_hot(value, choices):
    enc = [0] * (len(choices) + 1)
    enc[choices.index(value) if value in choices else -1] = 1
    return enc
